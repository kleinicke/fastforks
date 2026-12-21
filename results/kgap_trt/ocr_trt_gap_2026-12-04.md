# PP-OCR: why the site TRT row is 10-40x faster than Kernels at 1080x1920 (2026-12-04)

GPU RTX 5060 Ti 16 GB (sm_120), torch cu130, fp16, page 1080x1920 (`tests/test_files/table.jpg` content, 22 text lines).
Commits: 7fa69fca9 (host boxes), 8b591b674 (ocr_levels kernels), df3f770e6 (v6 fused 1x1 epilogues + channels-last rec).
Scripts (untracked, worktree `wt-v031-clean`): `scratch/ocr/det_only.py`, `prof2.py`, `hostprof.py`, `ab_cl.py`, `ab_v5cl.py`, `trt_rec.py`,
each run as `gpulock-low timeout 175 .venv/bin/python scratch/ocr/<script> <refs>` in a capped systemd unit (MemoryMax 20G). Raw: `scratch/ocr/out/*.txt`.
Timings: median of >= 20 warm calls after warm-up; peak = torch max_memory_allocated / reserved.

## Answer: the two rows do not measure the same thing

`tools/speed_check.py trt_step` exports `model.module()` with `example_inputs` at the `_net_input` shape, which for OCR is the
detector input (1x3x1088x1920). The site TRT row is **the detector network only**. The Kernels row is the **whole OCR call**:
detector + DB post-process + quad crops + 4 recogniser batches (22 lines, 6/6/6/4 x 48 x ~2700) + CTC decode.

| ref | site Kernels full | site TRT (det only) | (a) det Kernels vs TRT | (a) rec batch 6x48x2688 Kernels vs TRT | (b) rec, 4 batches (Kernels) | (c) host (DB, crops, decode) |
|---|---|---|---|---|---|---|
| ppocrv6-medium | 172.4 | 17.4 | 27.82 vs 17.4 (1.60x) | 22.24 vs 13.5 (1.65x) | ~88 (was 103) | ~12 (was ~29) |
| ppocrv6-small | 79.2 | 4.5 | 9.63 vs 4.5 (2.1x) | 8.13 vs 4.63 (1.76x) | ~33 | ~15 |
| ppocrv6-tiny | 45.5 | 2.0 | 8.23 vs 2.0 (4.1x) | 3.07 vs 1.40 (2.2x) | ~12 | ~12 |
| ppocrv5-mobile | 96.3 | 2.68 | 7.11 vs 2.68 (2.65x) | 16.05 (Kernels; TRT not built) | ~64 | ~9 |
| ppocrv5-server | 198.5 | 25.07 | 56.23 vs 25.07 (2.2x) | 30.36 (Kernels; TRT not built) | ~121 | ~7 |

All in ms. (b) = 4 rec batches (from the per-batch time; measured total for v6-medium: 103.4 ms NCHW, ~88 ms channels-last).
(c) = full call (now) minus det minus rec batches, derived, +-3 ms.

So of the 10-40x: the **pipeline scope (b + c)** accounts for 75-90 % of the Kernels time.
The like-for-like **kernel gap (a)** is 1.6-4.1x on the detector and 1.65-2.2x on the recogniser.
The tiny/mobile models have the largest ratio because they are launch-bound: ~450 launches per det call; TRT fuses them into a few tactics.

## Like-for-like TRT pipeline row (estimate composed from measured parts)

TRT det + 4 x TRT rec batch + the same host steps (TRT has no DB/crop/CTC; those stay in PyTorch in any TRT deployment):

| ref | Kernels full now (df3f770e6) | TRT pipeline estimate | gap |
|---|---|---|---|
| ppocrv6-medium | 127.5 | 17.4 + 4 x 13.5 + 12 = 83 | 1.53x |
| ppocrv6-small | 57.5 | 4.5 + 4 x 4.63 + 15 = 38 | 1.51x |
| ppocrv6-tiny | 32.4 | 2.0 + 4 x 1.40 + 12 = 20 | 1.62x |

The 4th batch has 4 lines, not 6, so the TRT estimate is a slight upper bound.
TRT rec engines: ONNX export 3-5 s plus build 38-46 s per model and shape. Device memory 196-498 MB. Max |logit diff| vs Kernels 0.015-0.38, argmax agreement 1.0 (`trtrec4.txt`).

## What was fixed (before -> after, full call, 1080x1920, fp16 kernels)

| change | effect |
|---|---|
| host: min-label connected components kernel | components 3.58 -> 0.89 ms |
| host: quad crops as one warp kernel | crop_quads 8.9 -> 1.19 ms |
| host: rec line normalisation kernel | rec_batches prep 6.0 -> 1.25 ms |
| host: min_area_rect precomputed calipers | DB boxes 9.06 -> 8.22 ms |
| v6 rec channels-last + fused 1x1 epilogues | v6-medium 148.46 -> 127.52 ms, peak 2739/3188 -> 2595/3104 MB |
| | v6-small 59.0 -> 57.52 ms, 1366/1948 -> 1228/1938 MB |
| | v6-tiny 34.32 -> 32.42 ms, 747/830 -> 694/880 MB |

Texts and boxes are identical in all A/Bs. Rec logits max |d| is 0.011-0.044 and argmax agreement is 1.0 (`ab_cl.txt`).

Negative result: v5 channels-last rec (`v5cl.txt`) changed nothing: mobile 80.71 -> 79.88 ms, server 183.8 -> 184.12 ms.
It also cost +1.3 GB peak on mobile (1638 -> 2969 MB alloc), so it was not applied.

## Remaining kernel gap (a), where the time goes

v6-medium det: 446 launches, wall 34.3 ms, GPU 27.8 ms (`prof2.txt`).
- The top items are full-resolution 3x3 convs at 544x960 (1.3 ms each), the 2x2 stride-2 stem convs at 545x961, max_pool, pad and cat.
- TRT fuses pad+conv and cat+conv and picks better tactics for the odd 545x961 stem. These are per-network fusions, not a shared pattern.

v6 rec is GEMM-bound (fp16_accumulate cuBLAS); the remaining 1.65x is TRT's fused attention + layernorm.
