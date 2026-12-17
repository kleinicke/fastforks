# Cas-GwcNet sampled cost volume: `cascade_volume` (gated off, 2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux, capped `gpulock-low` units, base HEAD 4bc630d75. New binary
`cascade_volume@505aba65adf2` (`tools/build_kernels.py cascade_volume --cuda-home <pip nvidia/cu13, nvcc 13.0.88>`,
sm_80/86/89/90/100/120 + compute_80). Not published: `FAST_VOLUME = False` in `stereo/models/cas_gwcnet/model.py`,
so nothing changes until it is uploaded.

What: both cascade stages build their volume (group-wise correlation over 8-channel groups + left/right concat
features, sampled at per-pixel disparity hypotheses) with `cfnet_volume.cascade_half`, one thread per output element.
The new kernel gives each thread one pixel and output channel and loops over the disparity planes: row math and the
group's 8 left features once per pixel, each of the four bilinear taps of a group as one 16-byte load. Same float
expressions as `cfnet_volume` (bit-equal). Falls back to `cfnet_volume` for other group widths or unaligned planes.

Commands: microbench `cv_ab.py` (old vs new kernel, bit-equality + timings); in-model
`VOL={0,1} PARITY=1 XENV="VOL PARITY" bash results/kgap_trt/ocr_v5rec/env.sh U vol_ab.py REF:HxW ...` (`vol_ab.py`
sets the gate, then runs the scratch `force_ab.py`: first call, 3 warm-ups, peak reset, median of 3 x 5). Raw rows:
`ab_2026-12-06.jsonl`.

Microbench (gc model shapes at 544x960, bit-equal):

| stage | shape (out) | cfnet_volume ms | cascade_volume ms | write floor ms |
|---|---|---:|---:|---:|
| 1 | (1,64,12,136,240), 40 groups | 2.28 | 0.67 | 0.12 |
| 2 | (1,32,12,272,480), 20 groups, per-pixel samples | 6.29 | 1.43 | 0.24 |

In-model:

| ref | input | gate off ms | gate on ms | peak alloc MiB | reserved MiB |
|---|---|---:|---:|---|---|
| cas-gwcnet-gc-sceneflow | 544x960 | 69.031 | 62.363 | 446.0 -> 446.0 | 780 -> 780 |
| cas-gwcnet-gc-sceneflow | 994x1482 | 210.016 | 190.085 | 1272.5 -> 1272.5 | 2252 -> 2252 |
| cas-gwcnet-c-sceneflow | 544x960 | 55.889 | 53.398 | 427.4 -> 427.4 | 604 -> 604 |
| cas-gwcnet-gc-sceneflow | 256x384 (graph pin) | 12.538 | 11.634 | 33.5 -> 33.5 | 194 -> 194 |

First call 0.151 -> 0.146 s (544x960). Graph vs eager identical. GPU goldens with the gate on (`vol_golden.py`:
gate on, card launch-declaration check skipped since the library is not on the cards): cas-gwcnet 4 passed.
`tests/test_cascade_volume.py`: bit-equal to `cfnet_volume.cascade` (groups 5/4/0, per-pixel and broadcast samples,
b=2) and declines 16-wide groups; 4 passed.

Tried and reverted (no gain or slower): integer fp16->fp32 conversion, `__restrict__` + `#pragma unroll 4`, tap
reuse across neighbouring planes, a 32-bit index template (1.60 vs 1.43 ms on stage 2).
