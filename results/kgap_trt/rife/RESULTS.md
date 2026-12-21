# RIFE kernels: NCHW input, cat-free sources, cuDNN stem convs (2026-12-05, RTX 5060 Ti, Linux, torch 2.14.1+cu130, kernels mode)

Code commit 259a4209a on dev/v0.4.1 (before: 8ced66016). Applies to rife-4.25, rife-4.26 and rife-4.25-lite.

## Profile before (`waft/bprof.py`, prof_rife-4.25*.log)

rife-4.25 1080x1920: 19.57 ms, 428 launches; ~46 % copies + elementwise: fp32 grid_sample warps 3.27 ms, direct_copy
2.15 ms (19x), fp32 upsample 1.43 ms, float16 copies 1.05 ms, two 3-channel stem convs as `implicit_convolve_hhgemm`
0.64 ms. `lines.py` (cuda events per source line, eager) attributes the copies.

## Change

1. `Kernels.__call__` concatenates the pair into an NCHW fp16 buffer (batched cat kernel) instead of a channels-last
   `out` (strided copy); `_sources` then reads contiguous image slices.
2. `_sources` writes both images (one copy, no cat) and each side's `encode` features straight into the float32
   sources (no feature cat buffer).
3. The two 3-channel stem convs (`Head.cnn0`) stay on cuDNN: `cudnn_hacc` runs them as a generic implicit GEMM.
   Not bit-exact (fp32 instead of fp16 accumulation in these two convs); goldens pass.

## A/B (waft/ab.py: bench_inputs, first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5)

Commands: `D=$PWD/results/kgap_trt/rife PY=results/kgap_trt/waft/ab.py TAG=2026-12-05r6 bash results/kgap_trt/lineart/ab.sh rife-4.25 1080 1920`
and `TAG=2026-12-05r7 ... ab.sh rife-4.25-lite 1080 1920 rife-4.26 1080 1920 rife-4.25 720 1280`

| model | input | before ms | after ms | peak over resident MiB | first call s | output max / p99 diff |
|---|---|---|---|---|---|---|
| rife-4.25 | 1080x1920 | 19.56 | **18.24** (-6.8 %) | 546.3 -> 546.3 | 1.22* -> 0.21 | 4.4e-3 / 4.9e-4 |
| rife-4.26 | 1080x1920 | 19.58 | **18.29** (-6.6 %) | 546.3 -> 546.3 | 0.26 -> 0.21 | 3.4e-3 / 4.9e-4 |
| rife-4.25-lite | 1080x1920 | 15.87 | **14.53** (-8.5 %) | 529.7 -> 529.7 | 0.25 -> 0.21 | 5.6e-2 / 2.4e-3 |
| rife-4.25 | 720x1280 | 9.72 | **9.67** (-0.5 %) | 244.1 -> 244.1 | 0.25 -> 0.21 | 2.0e-3 / 4.9e-4 |

\* cold cuDNN cache in that run; 0.26 s in the other runs. Bench inputs are noise, which the warps amplify (the
model comment notes 0.95 run-to-run on noise from cuDNN atomics); goldens (`tests/test_golden.py -k rife`, 6 passed)
and `tests/test_interpolation_rife.py` pass. Steps 1+2 alone (r5): 19.56 -> 18.66 ms, bit-exact; step 1 alone (r4):
19.57 -> 19.11 ms, bit-exact.

TRT: rife-4.25-lite 14.14 ms (final/table_h_2026-12-04.tsv): kernels now 14.53 ms (1.03x, was 1.12x).

## Rejected (rife-4.25 1080x1920, vs HEAD 19.56 ms)

| attempt | ms | peak MiB | output |
|---|---|---|---|
| r1: block input allocated channels-last (no `.contiguous` before conv0) | 22.27 | 521.0 | bit-exact |
| r2: lastconv `ConvTranspose2d(c, 52, 4, 2, 1)` + PixelShuffle folded into one `(c, 16, 8, 4, 2)` deconv, periodic bias | 23.34 | 549.4 | bit-exact |
| r3: shape grids cached outside the CUDA graph | 19.25 | 574.2 (+28) | bit-exact |

r1: channel-slice writes into a channels-last buffer are strided copies (same lesson as ema-vfi). r2: cuDNN's
stride-4 dgrad is much slower. r3: -0.3 ms for +28 MiB, and a cleared cache would free grids a live graph replays.
