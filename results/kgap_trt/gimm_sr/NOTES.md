# gimm-vfi kernels: the decoder's convblock on sr_conv epilogues (O41, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, kernels mode, commit 88fdecef2 + worktree (this change). Published libraries only
(`sr_conv@131811dfa1c4`, `sr_ops@bdc1ebcdeb83`): no new binary. Switch: `SR_DECODER` in
`src/fastforks/interpolation/models/gimm_vfi/model.py` (on).

## Where the time goes (prof_before.log, `q126.sh`, `prof_mod.py`)

gimm-vfi-r at 1080 x 1920: 1181.8 ms, no TRT row. The full-size `amt_final_decoder.convblock` (273 -> 256 convrelu,
3 ResBlocks of 256 with 64 side channels, 256 -> 24; 17 3x3 convs, in 4 row bands of 2^19 pixels + 2 x 17 halo rows)
took 473 ms: the `cudnn_hacc` convs ~320 ms (already ~88 TFLOPS), PReLU passes 62 ms, fp16 residual adds and
side-channel copies ~50 ms, `nhwcAddPadding` (273 channels) 18 ms. The RAFT update block (2 x 20 steps) is 240 ms,
fnet + cnet ~100 ms.

## Change

`_sr_convblock`: every conv of the convblock runs `sr_conv` (fp16 accumulation, as `cudnn_hacc`) with its PReLU in the
epilogue (mode 2); conv5 adds the ResBlock input in its epilogue (mode 1, scale 1) and `sr_ops.bias_activation` applies
the block's PReLU in place; the 64-channel side convs write a scratch tensor copied back into the slice. `_decoder`
pads the input buffer 273 -> 280 channels (zeros; the first conv's weights are zero-padded to match). Three 256-channel
buffers rotate through the ResBlocks.

## Results (ab.log, `q127.sh`, `ab.py`; A B A B in one model instance)

| case | before ms | after ms | peak over weights MiB | max / mean diff |
|---|---|---|---|---|
| one band 307 x 1920 (convblock only) | 122.9 | 109.4 | - | 0.031 / 1.3e-3 (activations up to 5.5) |
| gimm-vfi-r 1080 x 1920 | 1182.4 | 1124.8 | 3243 -> 3087 | 1.4e-3 / 1.6e-4 (frame in [0, 1]) |

Not bit-equal to the `cudnn_hacc` path (other fp16 accumulation order). Kernels goldens of gimm-vfi-r and
gimm-vfi-r-p pass and were re-recorded (`q128.sh`, golden.log; `[validated]` now lists sr_conv and sr_ops).
CPU checks (`cpu.sh`, cpu_tests.log): 5 failures, none from this change (test_contract mlx x2, isnet x2 and
sam-3d-body `test_kernels_validated` records of other workstreams).

## Next (not done)

- Halo: the 4 bands compute 1182 rows for 1080 (8.6 %); shrinking the computed rows by one per conv on interior band
  edges would save about half of that (~19 ms), larger bands would cost ~+900 MiB peak.
- RAFT update block, 240 ms: fp32-accumulate cuDNN convs at 1/8; the RAFT family's kernels engine
  (`flow/models/raft/kernels/engine.py`, cutlass_conv fused GRU epilogues) would need moving to `shared/`.
