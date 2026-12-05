# segmentation: bisenet-face-parsing kernels, rejected attempt (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode)

Gap row (final/table_h_2026-12-04.tsv, 1024x2048): kernels 2.38 ms, compile 2.09, TRT 1.40.
Attempt: kernels path `fused = True`, i.e. the image-size bilinear resize + argmax of the scores by `seg_up` (the
sapiens / dinov2_linear pattern) instead of PyTorch's resize + argmax. Code reverted, nothing committed.

Command: `TAG=2026-12-05bs1 bash results/kgap_trt/lineart/ab.sh bisenet-face-parsing 1024 2048 bisenet-face-parsing 512 512`
(before = HEAD 7206bc93a, A/B script results/kgap_trt/lineart/ab.py, labels compared).

| attempt | input | before ms | after ms | peak over resident MiB | labels |
|---|---|---|---|---|---|
| bs1 fused, scores left channels-last | 1024x2048 | 2.351 | 2.745 | 128.5 -> 41.5 | identical |
| bs1 | 512x512 | 2.503 | 2.464 | 25.5 -> 25.5 | identical |
| bs2 fused, scores NCHW contiguous | 1024x2048 | 2.360 | 3.034 | 128.5 -> 41.5 | identical |

Rejected: 17-29 % slower at 1024x2048 (seg_up's resize + argmax over the 19 classes is slower than PyTorch's
NCHW bilinear + argmax at this size), only the peak drops (-87 MiB). Kept for a possible owner decision if memory
matters more than speed for this model.
