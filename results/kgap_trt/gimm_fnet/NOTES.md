# gimm-vfi kernels: RAFT's encoders on the RAFT engine, reflect convs on cudnn_hacc (O44, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, kernels mode, commit ddd2ba289 + worktree (this change). Published libraries only
(`raft_flow`, `cutlass_conv`, `cudnn_hacc`): no new binary. Switch: `ENGINE_ENCODERS` in
`src/fastforks/interpolation/models/gimm_vfi/model.py` (on).

## Why

Profile after O43 (`../gimm_enc/prof_o43.log`, `../gimm_enc/q136.sh`): fnet 70.6 ms (was 53 before O43: torch's
InstanceNorm copies a channels-last input back to NCHW, 32.5 ms of `aten::copy_`), cnet 2 x 24.7 ms, and the two
reflect-padded output convs of the latent encoders (`cnn_encoder.7`, `res_conv.5`) ~17 ms each on cuDNN fp32-accumulate.

## Change

- fnet / cnet: GIMM's RAFT encoders have torchvision raft_large's layout (instance-norm feature encoder, batch-norm
  context encoder), so `_engine_state` now also maps their weights and the engine runs them (`_encode`): fp16 NHWC,
  the engine's InstanceNorm kernels, folded BatchNorm in `cutlass_conv` epilogues. `Engine.encoder(..., taps=)`
  (shared, optional) returns the layer outputs the decoder takes from cnet (`return_feature`). Inputs whose H, W are
  not multiples of 8 or below 16 cells at 1/8 keep the module path. The engine's `encoders=False` option (O42, only
  gimm used it) is removed.
- reflect convs: `_hacc_reflect_conv` writes the reflection padding by slice copies into a channels-last fp16 buffer
  and runs `cudnn_hacc` unpadded (bit-exact padding, `PAD_EXACT True` in ab_refl.log). `F.pad(mode="reflect")` on
  channels-last gained nothing (ab_refl.log: fpad 874 ms vs slice 848 ms).

## Results (ab.log, ab_refl.log; `q137.sh`-`q139.sh`, `ab.py`, `ab_refl.py`; A B A B in one model instance)

| case | O43 ms | + engine encoders | + reflect hacc (O44) | peak over resident MiB | max / mean diff vs O43 path |
|---|---|---|---|---|---|
| gimm-vfi-r 1080 x 1920 | 940.4 | 875.9 | 849.1 | 3055 -> 3055 | 2.5e-3 / 1.1e-4 (engine step), 7.6e-4 / 8.3e-5 (reflect step) |
| gimm-vfi-r 544 x 960 | 226.7 | 216.6 | 209.9 | 1352 -> 1352 | 2.6e-3 / 1.1e-4 |

No TRT row for gimm-vfi. Goldens (golden.log): gimm-vfi-r / -r-p pass before re-record, re-recorded, pass after;
raft-large and raft-small (shared engine) pass unchanged. CPU checks (`cpu.sh`, cpu_tests.log): 5 failures, all
pre-existing (test_contract mlx x2, `test_kernels_validated` isnet x2 and sam-3d-body-dinov3-h).

## Next (not done)

- Decoder band halo shrink (O41 notes, ~19 ms).
- amt_final_decoder convblock is ~80 % of fp16 peak (sr_conv 363 ms of 939 ms); the rest is spread thin.
