# LOG 207: vitpose kernels: patch conv on 4 channels-last channels (live), flash_hacc attention and cudnn_hacc decoder (gated)

RTX 5060 Ti, base 01946e42a + change, 2026-12-07.

## Why
Profile `rescan4/prof0.log` (vitpose-base, 16 crops of 256 x 192, kernels 11.33 ms vs TRT 8.88): the token GEMMs
already run at about 74 TFLOP/s (fvm_conv, 7.05 ms). What is left: SDPA 0.91 ms (12 calls), the cuDNN deconv dgrad
about 1.0 ms, the patch conv (sm80_xmma, C = 3) 0.33 ms and LayerNorm 0.54 ms (bandwidth bound).

## Change (`src/fastforks/pose/models/vitpose/model.py`, `Kernels`)
- Live: the patch conv reads the normalized crops from a channels-last fp16 buffer with a zero 4th channel. The
  weight is zero-padded the same way. The normalization writes straight into the buffer, so no extra pass is added.
  It is still cuDNN with fp32 accumulation.
- Gated: when the card lists `flash_hacc` (it does not yet), the attention runs as `flash_hacc.attention(tiles=1)`,
  fp16-accumulate P V. This only applies to the native head dims, so vitpose-base and plus-base/large/huge use it.
  Plus-small has d = 32, which is padded to 64 and runs slower than SDPA (5.344 -> 5.550 ms), so it keeps SDPA.
- Gated: when the card lists `cudnn_hacc`, the classic decoder's two deconvs run on `deconv_half_acc` with bias and
  ReLU in place. The graph cache then captures after `cudnn_hacc.capture_after()`.
- `tests/test_pose_graphs.py::test_replay_matches_eager` now runs the cache's `capture_after` eager calls before
  the capturing call. It assumed a capture on call 2 and failed on cudnn_hacc plans.

## Microbench (`mb0.log`, us per call)
| op | torch | new |
|---|---|---|
| attention [16, 12, 192, 64] | 77.3 (SDPA) | 38.7 (flash_hacc tiles 1) |
| deconv 768 -> 256 at 16 x 12 + bias + ReLU | 521.9 | 335.9 (cudnn_hacc) |
| deconv 256 -> 256 at 32 x 24 + bias + ReLU | 722.3 | 453.3 |
| patch conv NCHW C = 3 | 357.8 | 182.6 (NHWC, C = 4); NHWC C = 3 275.0, C = 8 262.7; same error vs fp32 |

## Whole call (`ab.log` / `ab.jsonl`, step q5)
1080x1920 bench input, kernels mode, protocol. Before = HEAD src, mid = this change as shipped, after = + flash_hacc,cudnn_hacc.

| ref | before ms | mid (live) | after (gated libs on) | TRT | peak over resident MiB |
|---|---|---|---|---|---|
| vitpose-base | 11.304 | 11.155 (-1.3 %) | 10.148 (-10.2 %) | 8.88 | 35.4 / 35.4 / 35.4 |
| vitpose-plus-small | 5.490 | 5.446 (-0.8 %) | 5.055 (-7.9 %, deconvs only) | | 35.1 / 35.1 / 35.1 |
| vitpose-base-simple | 11.502 | 11.386 (-1.0 %) | 10.829 (-5.9 %, attention only) | | 35.9 / 35.1 / 35.1 |
| vitpose-plus-huge | 61.961 | 61.913 (-0.1 %) | 60.300 (-2.7 %) | | 35.1 / 35.1 / 35.1 |

First call (vitpose-base) 0.324 -> 0.317 -> 0.283 s. The outputs are not bit-equal: the scores differ by at most
5e-4 to 1.2e-3.

## Exactness (`golden.log`, all 6 vitpose kernels goldens pass, keypoint_scores mean, bound 0.012)
| ref | HEAD | mid | after |
|---|---|---|---|
| base | 0.00345 | 0.00258 | 0.00360 |
| base-simple | 0.00499 | 0.00322 | 0.00392 |
| plus-small | 0.00240 | 0.00306 | 0.00319 |
| plus-base | 0.00385 | 0.00366 | 0.00211 |

The keypoints mean stays at 0.017-0.081 px (bound 0.13).

Tests (`tests.log`):
- GPU: test_vitpose_stream plus the vitpose test_pose_graphs, with and without the gated libs, 7 passed each.
- CPU light: policy, contract, docs, kernels_structure, cards, heatmap_decode; 2964 passed.

## Rejected
Steps q2 and q3 used a temporary `FF_VP_PATCH` switch that has since been removed.

| patch variant | gain | why rejected |
|---|---|---|
| im2col + fused fvm_conv GEMM (fp16 accumulate) | 0.26 ms | base-simple keypoint_scores mean 0.0131 > bound 0.012 (K = 768 summed in fp16) |
| im2col + cuBLAS with fp32 accumulation | 0.07 ms more than C = 4 (10.048 vs ~10.15 ms) | goldens pass, but peak over resident rises 35 -> 67 MiB: the cuBLAS workspace; this runner made no cuBLAS call before |

## Enabling
After the libs are published for this card, add `flash_hacc` and `cudnn_hacc` to vitpose `[modes.kernels]`, then
re-record the validated builds and goldens.
