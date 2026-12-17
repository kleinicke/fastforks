# LOG 208: patch-embedding convs on 4 channels-last channels for every ViT family (rejected)

RTX 5060 Ti, base fe23a9cd3, torch 2.14.1+cu130, cuDNN 92400, 2026-12-07.

## Idea
LOG 207 sped up vitpose's patch conv by reading a zero-padded channels-last fp16 C = 4 copy of the input.
cuDNN runs C = 4 at twice the C = 3 speed. The plan was to generalize this:
- a shared `PatchConv4` in `_core/layout.py`;
- use it in the shared `FastViT.tokens` (DINOv2 families) and in vitpose;
- then the timm FastModel ViT path.

## Microbench (mb.py / mb0.log, us per conv)
| shape | NCHW | NHWC3 | C4 + copy |
|---|---|---|---|
| 1024x1024 k16 N768 | 484 | 381 | 253 |
| B1 518x518 k14 N1024 | 178 | 130 | 100 |
| 1022x1918 k14 N1024 | 1179 | 810 | 765 |
| B1 518x518 k14 N384 | 80 | 50 | 70 |

The error is identical in every case. At small images or small N, the copy costs more than the conv saves.

## Whole call (ab.py / q1.sh, rows ab.log / ab.jsonl; kernels mode, protocol)
| ref | input | before ms | after ms | peak / resident MiB | outputs |
|---|---|---|---|---|---|
| dinov2-vits14 | 224 | 0.883 | 0.890 | 34.3 / 46.7 unchanged | bit-equal (path not taken) |
| dinov2-vitb14 | 224 | 1.547 | 1.550 | unchanged | bit-equal (path not taken) |
| megaloc | 480x640 | 3.356 | 3.332 | unchanged | bit-equal (path not taken) |
| boq-dinov2 | 480x640 | 2.894 | 2.889 | unchanged | bit-equal (path not taken) |
| depth-anything-v2-s | 994x1482 | 4.656 | 4.648 | unchanged | bit-equal (FusedViT: own patch GEMM) |
| moge-2-vits-normal | 994x1482 | 28.354 | 28.350 | unchanged | bit-equal (own patch GEMM) |
| foundationstereo-vit-s | 480x640 | 244.518 | 244.207 | 548.4 / 153.1 -> 153.7 | max 1.6e-3 |
| vggt-1b | 518x518 | 711.553 | 712.209 | 1220.4 / 2771.9 -> 2773.4 | max 5.0e-3 |
| vitpose-plus-small | 1080x1920 | 5.452 | 5.411 | unchanged | bit-equal (refactor of LOG 207) |

The fast DINOv2 paths that matter already avoid the conv:
- FusedViT, moge, unik3d, lingbot_depth and depth_pro run their own im2col patch GEMM.
- dinov2, megaloc and boq never reach `FastViT.tokens`' conv.

Only foundationstereo and vggt took the new path. Both moved by noise (-0.13 % / +0.09 %), lost bit-equality, and kept
an extra padded weight copy resident (+0.6 / +1.5 MiB). Their patch conv is a tiny part of the call.

The timm FastModel ViTs (classification at 224-384, N 384-1024) sit in the region where NHWC3 already matches or beats
C4 + copy, so that path was not wired.

## Decision
All source changes reverted (no gain; the vitpose-only shared helper would be bloat). LOG 207's vitpose path stays
as it is.
