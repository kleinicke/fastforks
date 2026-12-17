# SD2 family kernels (marigold / lotus / stablenormal / depthfm), 2026-12-05/06

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1. Input 994x1482 (synthetic image), protocol of
`results/kgap_trt/lineart/ab.sh` (first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; before = HEAD
archive, after = working tree; `D=$PWD/results/kgap_trt/sd2 TAG=<tag> bash results/kgap_trt/lineart/ab.sh REF 994 1482 ...`).
Gap at start: marigold-depth-v1-1 kernels 186.7 ms vs TRT 171.8 ms.

## Kept: VAE bands store the residual add into the band (189c34986)

`_vae_norm_conv`: the band's residual is added by the conv output store into the band slice, not `add_` + `copy_`.
ab_band.jsonl, bit-identical (ab_band_exact.log):

| model | before ms | after ms | peak over resident MiB |
|---|---|---|---|
| marigold-depth-v1-1 | 186.89 | 186.42 | 604.1 = |
| stablenormal-turbo | 128.00 | 127.58 | 512.4 = |

## Rejected: conv + bias + residual as one cuDNN graph (resfuse_proto.py)

cuDNN has no precompiled engine for conv + bias + add with a second tensor; every fused plan is runtime-compiled
(NVRTC), 0.3-0.5 s per geometry on the first call (~40 geometries per model), for < 0.1 ms per conv. Not pursued.

## Rejected: timed (tuned) conv + bias plans (diff kept: tuned_bias_plans_rejected.diff)

cudnn_hacc `tune` extended to conv + bias plans, gated by FLOPs in `Fast.conv` (biastune.py, tunecost.py, tuneacc.py).
Per-geometry sums of one marigold call (biastune_acc_marigold.log): first plan 95.91 ms, fastest 86.47 ms, fastest with
mean |error| vs float32 <= 1.1x the first plan's 93.95 ms. The fast plans are mostly non-split-K fp16-accumulate plans with
1.3-2.5x the error of the first (split-K) plan.

| gate (TUNE_FLOPS) | marigold ms | lotus ms | first call | file |
|---|---|---|---|---|
| none (HEAD) | 186.4 | 113.9 | 0.50 s | ab_tune20.jsonl |
| all convs | 178.5 | 111.3 | 2.67 s | tune_sweep.jsonl |
| < 50 GFLOP | 178.8 | 111.2 | 1.34 s | tune_sweep.jsonl |
| < 20 GFLOP | 179.8 | 111.8 | 0.84 s | ab_tune20.jsonl |

stablenormal 127.7 -> 124.6 ms, depthfm (per-sample FLOP gate) 2166.8 -> 2165.5 ms. Rejected because the speed comes
from less accurate plans: the depthfm-v1 kernels golden fails (mean 0.0219 > bound 0.02, HEAD 0.0074; tuneacc_depthfm128.log:
512 -> 512 3x3 at 16x16 mean error 9.5e-4 -> 1.6e-3, 256 -> 256 at 64x64 9.2e-4 -> 1.3e-3), and the accurate part
(~2 ms, mostly the 3-channel VAE stem) does not survive in the model (below).
Note for the owner: the existing `tune=True` users (uvdoc via shared/cnn_kernels) pick plans by time only, with the same
accuracy blind spot.

## Rejected: 3-channel VAE stem off the generic implicit-GEMM plan

Isolated, the stem conv (x 1x3x515x768, w 128x3x3x3) takes 1.366 ms on cudnn_hacc's first plan (eng11) vs 0.271 ms on
the fastest (more accurate, error x0.85). In the model the gain is mostly gone:

| model | before ms | torch cuDNN stem (ab_stem) | tuned cudnn_hacc stem (ab_stem2) |
|---|---|---|---|
| marigold-depth-v1-1 | 186.75 / 186.57 | 186.52 | 186.43 |
| lotus-normal-d-v1-1 | 114.08 / 114.15 | 113.85 | 113.79 |
| stablenormal-turbo | 127.75 / 127.64 | 127.40 | 127.18 |

-0.1..-0.45 ms (<= 0.35 %), output not bit-identical (p99 1e-3); not kept.

## Remaining gap

marigold 186.4 ms vs TRT 171.8: the convs sit on cuDNN's first precompiled fp16-accumulate plans; the fastest plan of
equal accuracy saves ~2 ms of 96 ms conv time (biastune_acc_marigold.log), the large VAE convs are within 1 %. No accurate
change > 1 % found on the conv side.
