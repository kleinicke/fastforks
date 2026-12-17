# flowseek-t kernels: 7 x 7 depthwise conv + LayerNorm in one launch (dw_conv, gated; LOG 200)

Base eadaf3a9e (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06/07.

## Why

Each of the 4 update iterations runs two ConvNeXt refine blocks on the 768-channel [hidden | context | motion] map
(1/8 resolution: 135 x 240 at 1080p). Their front was a cuDNN fp16 depthwise 7 x 7 conv, then `F.layer_norm` in fp32
over a permuted view: 1.68 ms per block at 1080p, 8 blocks per call.

## Change

- `dw_conv.dw7_layer_norm` (new `dw7_ln_c768` in `dw_conv.cu`): the depthwise conv, rounded to fp16, then a
  two-pass fp32 LayerNorm, written packed `[N, H, W, 768]` for the pwconv1 GEMM.
  - The conv has `dwconv`'s bits (the dw_k7_s1 tap order from the bias).
  - Schedule: a thread holds 8 channels of 4 consecutive pixels, so each input vector is loaded once per tap row.
    96 x 4 threads per block, fp16 weights widened at use: 80 registers, 2 blocks per SM.
  - Batched via grid y. A channel slice of a wider channels-last map is accepted (16-byte pixels).
- `flowseek.model.Kernels`: when the card lists `dw_conv`, `_refine_fused` uses it.
  - The [7, 7, 768] weight is cached per block.
  - No card lists `dw_conv` (it is local-only, like LOG 196-198's gates). Enabling it means adding it to
    `[modes.kernels]` and re-recording the `[validated]` builds.

## Kernel variants (`mb.py` -> `mb.log`, 1 x 768 channels, ms, median of 50)

| variant | 135 x 240 | 90 x 160 |
|---|---|---|
| cuDNN dwconv + F.layer_norm (before) | 1.678 | 0.751 |
| dw_conv.dwconv + F.layer_norm | 0.990 | 0.459 |
| fused, 8 px / thread, fp32 weights in registers (160 regs) | 0.724 | 0.411 |
| fused, 4 px / thread, fp16 weights, 2 blocks / SM (taken) | **0.696** | **0.330** |
| fused, vertical 4 x 2 tiles, 4 blocks / SM | 0.686 | 0.324 |

- Other variants were 12-63 % slower than the one taken: 8 px with fp16 weights, 4 px with 1 block / SM, and vertical
  tiles 4 x 8, 8 x 4, 2 x 4, 2 x 8.
- Vertical 4 x 2 tiles were 1-2 % faster, but not worth the second index path, so not taken.
- Error against an fp32 conv + LayerNorm: before mean 2.35e-4 / max 6.3e-3; fused mean 1.91e-4 / max 4.2e-3.
- Fused vs `dwconv` + `F.layer_norm`: max |d| 3.9e-3 (1 ulp), 0.01 % of values differ.

## A/B whole call (`ab.py`, one model per process)

- Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5. Rows are in `ab.jsonl`.
- Before is the same tree without `dw_conv`.

| path, input | before ms | + dw_conv ms | gain | first call s | peak over resident MiB (both) |
|---|---|---|---|---|---|
| card 1080x1920 | 142.099 | 134.497 | -5.3 % | 0.436 -> 0.283 | 633.4 |
| card 720x1280 | 66.348 | 62.526 | -5.8 % | 0.385 -> 0.229 | 300.4 |
| all gates 1080x1920 | 126.465 | 118.784 | -6.1 % | 0.440 -> 0.284 | 603.9 |
| all gates 720x1280 | 58.848 | 55.524 | -5.6 % | 0.395 -> 0.241 | 270.2 |

- "all gates" = fvm_conv, cutlass_conv, fastbb (LOG 196-198).
- First call is faster because cuDNN's depthwise plan search is gone.

## Accuracy (`acc.py` -> `acc.log`)

Mean |error| against fp32 portable on the bench input:

| path | 1080p before | 1080p after | 720p before | 720p after |
|---|---|---|---|---|
| card | 3.960e-3 | 3.963e-3 | 5.644e-3 | 5.627e-3 |
| all gates | 3.884e-3 | 3.890e-3 | 5.846e-3 | 5.825e-3 |

The two random-noise pairs of `ab.py` are ill-posed: both before and after differ from fp32 by ~28 px mean. So the
0.19 px mean |d| between before and after there is noise.

## Exactness (`q200.sh` -> `golden.log`)

- **GPU goldens**, mean / p99 in px, bound 0.0077 / 0.041:

  | ref | card (LOG 199) | card + dw_conv | all gates (LOG 199) | all gates + dw_conv |
  |---|---|---|---|---|
  | flowseek-t | 0.0071346 / 0.040329 | 0.0071233 / **0.041107 (fails)** | 0.0068084 / 0.037992 | 0.0068237 / 0.038208 |
  | flowseek-t-things | 0.0044701 / 0.020845 | 0.004484 / 0.020525 | 0.0045729 / 0.020409 | 0.0045917 / 0.020689 |
  | flowseek-t-things-notartan | 0.0029931 / 0.013324 | 0.0030066 / 0.01329 | 0.002982 / 0.01371 | 0.0029846 / 0.013526 |

- The card-path flowseek-t p99 already sat at 0.0403 of 0.041 (LOG 198). With dw_conv alone it crosses the bound by
  0.3 %, while its mean improves.
- With all gates every ref passes. So `dw_conv` should be enabled together with fvm_conv / cutlass_conv / fastbb,
  not alone (or the flowseek-t p99 bound needs re-recording).
- **Tests:**
  - test_flow_flowseek with SEGON=dw_conv: 8 passed on GPU.
  - New GPU test `test_kernel_fuzz::test_dw7_layer_norm` (fast, 0.38 s worst): 6 seeds pass with
    `FASTFORKS_FUZZ_SEEDS=6`, test_dw_conv still bit-equal.
  - CPU light (test_flow_flowseek, test_kernel_fuzz, policy, contract, docs): 2898 passed, 238 skipped.
- `../flowseek_vit/segon.py` now also prints the rows `gpu_errors` checks (`ERRORS ...`), before the assertions.
