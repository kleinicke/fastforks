# restoration: gfpgan-v1.4 kernels (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode, torch 2.14.1+cu130)

Code commits 78ff3ba47 (channels-last single face) and c145bd8ea (seg_up skip add) on dev/v0.4.1.

## Profile (results/kgap_trt/lineart/prof.py gfpgan-v1.4 kernels 512 512; before)

13.89 ms, 350 launches (site rows: compile 12.47, TRT 15.83). Top: NCHW `upsample_bilinear2d_out_frame` 14x 2.55 ms,
NHWC upsample 28x 1.57 ms, direct_copy 10x 1.23 ms, add 29x 0.81 ms. Cause (interp_probe.py, stride_probe.py): the
`reshape(1, b * c, h, w)` / `reshape(b, oc, h, w)` around the grouped modulated conv gives a one-face batch a batch
stride of C, which `upsample_bilinear2d` reads as NCHW; the next cudnn_hacc conv copied its input back to NHWC.
After both changes: 11.42 ms; remaining top: NHWC bilinear upsample 35x ~3.2 ms, cuDNN fprop ~5.5 ms.

## Changes

1. `_modconv`: one face skips the reshapes (78ff3ba47).
2. The up ResBlocks' `out + upsample(skip(x))` is one `seg_up.up_add` pass (c145bd8ea); APPROVED graph pin lists
   seg_up@3e44e71200cd (scratch/graph_parity.py: graph-on vs eager identical, 4 admitted calls).

## A/B (ab.py: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5)

Command: `TAG=2026-12-05gf1 bash results/kgap_trt/lineart/ab.sh gfpgan-v1.4 512 512` (then gf2 for change 2).

| step | before ms | after ms | resident MiB | peak over resident MiB | first call s |
|---|---|---|---|---|---|
| 1 channels-last (gf1) | 13.900 | 11.839 | 174 -> 174 | 47.0 -> 47.0 | 0.069 -> 0.067 |
| 2 seg_up add (gf2) | 11.844 | 11.419 | 174 -> 174 | 47.0 -> 47.0 | 0.067 -> 0.068 |

Total 13.90 -> 11.42 ms (below compile 12.47 and TRT 15.83). Bit-exact (ab_*_exact.log: max 0).
GPU goldens portable + kernels pass (re-recorded for the kernel set); tests/test_restoration_gfpgan.py --slow 6 passed,
test_linux_graph_defaults 30 passed; policy/contract/docs -k "gfpgan or restoration or kernels_match or graph" --slow
178 passed.

Rejected: encoder 0.5x bilinear as avg_pool2d(2) (bit-identical, eager 14.40 -> 14.31 ms, < 1 %: not worth changing
the shared portable path). proto_upadd.py has both prototypes.
