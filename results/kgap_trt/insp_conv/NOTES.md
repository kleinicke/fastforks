# O49: InSPyReNet context and decoder channels-last (2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode, commit bb493c301 + worktree (this change). 1080 x 1920 input,
`inspyrenet` (1024 network, `sr_size` path, eager, no CUDA graph). Published libraries only (`fvm_conv`): no new binary.
This covers the coordinator's "fused NHWC conv+add (inspyrenet)" candidate.

## Why

Profile (`prof.py`, `q158.sh`, `prof.log`): the context modules (`PAA_e`) and the decoder (`PAA_d`) ran every fp16
conv through cuDNN NCHW. Each conv paid an `nchwToNhwc` / `nhwcToNchw` transpose (232 + 177 launches per call at
384) plus a separate bias pass. The Hattn / Wattn query, key and value 1x1 convs ran one by one, the residual and the
concat were copies, and every `gamma * out + x` was its own elementwise pass.

## Change (`matting/models/inspyrenet/model.py`, switch `Kernels.paa_nhwc = True`, only at >= `SR_MIN_SIZE`)

- `_paa_e`: the four input 1x1 convs (branch0 and conv0 of branches 1-3) become one stacked GEMM, and `conv_res` a
  second one. The branch outputs are written in place into the channel slices of that GEMM's output, so no concat.
- The branch 1x(k) / (k)x1 convs and `conv_cat` run on `fvm_conv` (`conv_ops.conv_fused`), with the residual add and
  ReLU in the epilogue. `conv_cat` takes `conv_res` as its residual.
- The dilated conv3 stays on cuDNN (`F.conv2d`, channels-last weights, so no transposes).
- `_attn2`: Hattn + Wattn of a square map as one stacked q/k/v GEMM, with the gammas folded into the value weights,
  then 2 softmaxes and 2 `baddbmm` per image: `2a + gamma_h O_h + gamma_w O_w` in one output buffer.
- `_paa_d`: the same, for the decoder.
- `_sica` takes the channels-last inputs (`.contiguous()`).

A `cudnn_hacc` conv3 was 0.5 ms faster (46.9 ms, variant 7 / 3 in `ab.log`). It is left out because `cudnn_hacc` is
not on the matting card. The golden `_declared_launches` check failed with "inspyrenet@1: launched undeclared kernel
libraries: ['cudnn_hacc']" (`golden.log`, q163/q164). The card's kernel list is per family, so adding the library
there would also change inspyrenet-fast's kernel set and its measured graph profile.

Note: the check only sees `CubinModule.launch` and `cudnn_hacc`. `fvm_conv`, `sr_conv` and `vit_gemm` launch through
shared libraries, so they are not seen. `sr_conv` and `vit_gemm` were already used by inspyrenet 1024 without being
on the card; this was the case before this change.

## Results

Shipped switch A/B (`abm.py`, `q165.sh`, `abm.log`; wall ms, median of 7 x 50, two runs):

| ref | before | after | peak MiB (eager, per call) |
|---|---|---|---|
| inspyrenet (1024) | 52.44 / 52.45 | 47.44 / 47.49 | 1075 -> 1077 |
| inspyrenet-fast (384) | unchanged (switch inactive below `SR_MIN_SIZE`; its graph profile is untouched) | | |

Prototype variants (`nhwc.py`, `ab.py`, `ab.log`):

| variant | ms |
|---|---|
| v0 (before) | 52.7 |
| PAA_e + PAA_d, `cudnn_hacc` conv3 (v3) | 46.9 |
| + `sr_conv` dense 3x3 (v7) | 47.0 |
| `F.conv2d` conv3 (v15, shipped) | 47.5 |

The 1924 MiB peaks in `ab.log` come from the A/B process, which holds the v0 alphas and leftovers. The real per-call
peaks are in `mem.log` / `gmem.log` and `abm.log`.

## Accuracy

- AIM-500, every 25th image (20 images), alpha MAD vs GT: 17.457e-3 -> 17.456e-3. Against the old path: max 0.0254,
  mean 1.7e-5.
- Goldens (`golden.log`, q165): 4/4 inspyrenet pass without a re-record.
- CPU checks (`cpu_tests.log`): 5 failures, all pre-existing (test_contract mlx x2, `test_kernels_validated` isnet x2,
  sam-3d-body-dinov3-h).

## Next (not done)

- inspyrenet-fast (384): the same rewrite would need a re-measured graph profile (`_measured_graphs.py` is owned by
  another workstream).
- The `cudnn_hacc` dilated conv3 (-0.5 ms) would need per-variant card kernels, or `cudnn_hacc` declared for the
  whole family together with a re-measured inspyrenet-fast profile.
