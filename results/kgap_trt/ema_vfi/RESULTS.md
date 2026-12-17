# ema-vfi kernels: channels-last appearance features (2026-12-05, RTX 5060 Ti, Linux, torch 2.14.1+cu130, kernels mode)

Code commit 2acbebd90 on dev/v0.4.1 (before: 81e0aaca8). Applies to ema-vfi, -t, -small and -small-t.

## Change

The attention stages' appearance features `norm(x).reshape(b, h, w, c).permute(0, 3, 1, 2)` were made contiguous
(NCHW): a transposing copy per stage (1080p small: [2,128,136,240] 0.38 ms, [2,256,68,120] 0.1 ms). The convs then
copied them back to NHWC, and the warps of these features took the non-packed path. On eager CUDA with
channels-last convs, the features now stay as the NHWC view. Export, compile and CPU paths are unchanged.

## A/B (waft/ab.py: bench_inputs, first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5)

Command: `D=$PWD/results/kgap_trt/ema_vfi PY=results/kgap_trt/waft/ab.py TAG=2026-12-05e3 bash results/kgap_trt/lineart/ab.sh ema-vfi-small 1080 1920 ema-vfi 1080 1920 ema-vfi-small 540 960 ema-vfi 540 960`

| model | input | before ms | after ms | peak over resident MiB | output |
|---|---|---|---|---|---|
| ema-vfi-small | 1080x1920 | 48.60 | **47.44** (-2.4 %) | 942.1 -> 942.8 | bit-exact |
| ema-vfi | 1080x1920 | 127.80 | **125.43** (-1.9 %) | 1411.3 -> 1412.5 | bit-exact |
| ema-vfi-small | 540x960 | 11.01 | **10.74** (-2.5 %) | 260.7 -> 260.3 | bit-exact |
| ema-vfi | 540x960 | 29.99 | **29.46** (-1.8 %) | 378.9 -> 379.6 | bit-exact |

TRT rows (prof README): 124.12 / 43.67 ms at 1080p.

## Rejected (e1, e2; all bit-exact)

e1: all layout changes together, 48.54 -> 52.55 ms. e2 (`variants.py`: HEAD plus one change each, ema-vfi-small
1080x1920, HEAD 48.55 ms):

| only this change | ms | peak MiB |
|---|---|---|
| NHWC features (kept) | 47.41 | 942.8 |
| `ema_warp.stack`: prefix cat into a channels-last buffer (`cat(out=)`) | 58.69 | 941.5 |
| head: double PixelShuffle as one permute into NHWC | 50.16 | 941.7 |
| head: cat into a channels-last buffer | 59.06 | 941.5 |
| head feature cat into a channels-last buffer | 49.94 | 941.5 |
| U-Net pad zeros materialized NHWC instead of an expand | 52.52 | 969.3 |

`torch.cat(..., out=<channels-last buffer>)` leaves the batched cat kernel (much slower than a cat into NCHW plus
the conv's NHWC copy). Avoiding the remaining NCHW cats needs a kernel that writes channel slices (an `ema_warp` /
`sr_ops` symbol, a release rebuild).
