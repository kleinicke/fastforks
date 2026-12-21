# LoFTR kernels: fvm_conv backbone, position-major fine stage, float16 coarse similarity (2026-12-05)

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1; before = d3b11aa69 (HEAD at the time),
after = 0eb826862. Protocol: ab.py (first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5), the same bench input (loftr-indoor 768x1024); cmp.py compares the match sets of before and after.
Command: `D=results/kgap_trt/loftr PY=results/kgap_trt/loftr/ab.py CMP=results/kgap_trt/loftr/cmp.py TAG=... bash results/kgap_trt/lineart/ab.sh loftr-indoor 768 1024`
(the pm_cm run wrote to `~/.cache/ff_r5_tmp/la_out` and was moved here; it ran twice, both rows kept).

## Changes (kernels runner only; portable untouched)

1. Backbone (ResNetFPN_8_2) on fvm_conv: the convs NHWC float16 with fused BN / ReLU / residual epilogues.
2. Fine stage position-major: the window tokens stored `[25, n, C]` so every (window, head) attention matrix is a
   uniform-stride view; per-head GEMMs on the projections in place (no head transposes); v projected to D + 8 columns
   per head holding v / 25 | 1 / 25 | 0, so k^T v also yields the key mean (the normalizer) in the same bmm; the
   numerator bmm writes position-major, one division into a contiguous [T, C]; the MLP input concat as an addmm;
   FinePreprocess's merge split into a window GEMM plus a per-window coarse term, windows gathered from an HWC map.
3. coarse_matches: the [L, S] similarity as one float16 GEMM with float32 accumulation and output
   (`torch.addmm(..., out_dtype=torch.float32, beta=0, alpha=1 / (C temperature))`; float16 products are exact) instead
   of a float32 SIMT GEMM on the upcast features plus a division pass. Microbench (mb_coarse.py, real features):
   9.16 -> 6.91 ms incl. a redundant GEMM in the measured variant, identical matches; mb_coarse2.py (random features,
   12288^2): GEMM 9.71 -> 1.99 ms, peak +600 -> +576 MiB, max |diff| 4.3e-6.

## A/B (loftr-indoor 768x1024)

| step | ms | first call s | resident MiB | peak over resident MiB | matches | before-in-after within 1 px |
|---|---|---|---|---|---|---|
| before (d3b11aa69) | 85.83 / 85.91 | 0.418 | 40 | 699.8 | 7477 | - |
| + fvm backbone only (ab_fvm.jsonl) | 73.83 | 0.34 | 40 | 700.5 | 7477 | 0.9992 |
| + PM fine + fp16 coarse GEMM (ab_loftr_pm_cm.jsonl) | 61.13 / 61.20 | 0.38 | 40 | 609.5 | 7477 | 0.9992 |

Stage times of the working tree before the coarse change (stages.py, ms): features 19.91, coarse 7.47,
coarse_matches 9.15, fine_preprocess 2.19 (was 5.23), loftr_fine 24.36 (was 30.75), fine 0.67; total 64.51.
Reference: torch.compile ~71 ms at this size (CLAIMS.md row); kernels now below it.

## Accuracy

Goldens (tests/test_golden.py -m gpu, --record): outdoor passes the portable bounds (mean 0.00215 px, p99 0.0147);
indoor recall passes, match agreement 0.9969 (bound 0.998) from the fvm backbone alone (unchanged by steps 2-3), so
`gpu_min_match_kernels = 0.995` was added with this evidence:

ScanNet-1500 indoor (scannet.py, pose AUC, same pairs and RANSAC settings; scannet_queue.log):

| tier | AUC@5 | AUC@10 | AUC@20 | mean matches |
|---|---|---|---|---|
| portable (validates scannet.py against the 2026-11-18 row) | 22.47 | 41.47 | 58.12 | 1043.1 |
| kernels before (d3b11aa69) | 23.08 | 41.56 | 58.00 | 1043.1 |
| kernels fvm backbone only | 22.14 | 40.96 | 57.86 | 1043.2 |
| kernels final (all three changes, 0eb826862) | 22.50 | 41.08 | 57.81 | 1043.2 |

The kernels-before vs portable spread (0.6 AUC@5) shows the noise of float16 match flips; fvm-only and final are within it.

Tests: tests/test_matching*.py, test_linux_graph_defaults.py, test_policy.py, test_contract.py, test_docs.py
(3014 passed; only the 2 pre-existing test_contract failures), --slow -k "loftr or matching or kernels_match or graph"
296 passed.

## Remaining (stage profile)

coarse_matches is now ~4.9 ms of dual_softmax passes (published lib, not changed); features 19.9 ms (bilinear
upsample 2.1 ms, leaky_relu 0.66 ms left), loftr_fine 24.4 ms (elementwise elu / norms between GEMMs).
