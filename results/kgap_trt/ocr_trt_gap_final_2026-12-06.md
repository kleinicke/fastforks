# PP-OCR Kernels vs TensorRT: consolidated gap write-up (2026-12-06)

Supersedes, as the summary: `ocr_trt_gap_2026-12-04.md` (scope analysis) and `ocr_trt_rec/RESULTS.md` (TRT rec
engines, pipeline rows). Item details: `ocr_graph/`, `ocr_host/`, `ocr_v5det/`, `ocr_v5rec/`, `ocr_v6/` RESULTS
files. LOG entries 64-96.

- Commit 7a97db0d3 + worktree; the uncommitted changes touch no OCR code. Branch dev/v0.4.1.
- RTX 5060 Ti 16 GB (sm_120), torch 2.14.1+cu130, fp16. `FASTFORKS_KERNEL_PATH=build/kernels`: the unpublished
  ocr_levels builds. Date 2026-12-06.
- Command: `bash ocr_trt_rec/final_measure_2026-12-06.sh`, i.e. `ocr_v5rec/ab.py REF` in a capped unit
  (MemoryMax 20G) under `gpulock-low`. Raw rows: `ocr_trt_rec/final_2026-12-06.jsonl`.
- Input: speed_check `text_page(1080, 1920)`, 22 text lines.
- Protocol: first call, 3 warm-ups, peak reset; full call = median of 3 rounds x median of 5. det / rec are the
  medians of the stage timers.
- TRT numbers:
  - det: the site TensorRT rows (2026-12-04, detector network at 1088 x 1920).
  - rec: one 6-line batch engine per model (`ocr_trt_rec/trt_rec.py`, 2026-12-05), counted 4 times.

## 1. Scope: why the site row says 10-58x

The site TRT row exports `module()`, which for OCR is **only the detector network**. The Kernels row is the **whole
call**: page prep, detector, DB post-process (boxes), quad crops, 4 recogniser batches and CTC decode. Any TRT
deployment still runs the post-processing, crops and decode outside the engine.

So the like-for-like row is: TRT det + 4 x TRT rec batch + the same host steps. The 4th batch has 4 lines, not 6, so
the TRT estimate slightly overstates TRT time.

## 2. Like-for-like row at HEAD

All times in ms. Host = full - det - rec. "Site Kernels 12-04" is the full call before the O-items.

| ref | Kernels full (det / rec / host) | TRT pipeline estimate | Kernels / TRT | site Kernels 12-04 | peak over resident MiB |
|---|---|---|---|---|---|
| ppocrv6-tiny | 18.01 (3.39 / 5.57 / 9.05) | 2.00 + 4 x 1.39 + 9.05 = 16.6 | 1.08x | 44.8 | 82 |
| ppocrv6-small | 32.29 (4.15 / 17.86 / 10.28) | 4.49 + 4 x 4.62 + 10.28 = 33.2 | 0.97x | 78.9 | 114 |
| ppocrv6-medium | 70.67 (12.68 / 49.24 / 8.75) | 17.37 + 4 x 13.52 + 8.75 = 80.2 | 0.88x | 172.9 | 242 |
| ppocrv5-mobile | 34.17 (3.00 / 20.52 / 10.65) | 2.68 + 4 x 6.41 + 10.65 = 39.0 | 0.88x | 155.7 | 177 |
| ppocrv5-server | 85.47 (23.14 / 53.08 / 9.25) | 25.07 + 4 x 13.44 + 9.25 = 88.1 | 0.97x | 231.2 | 348 |

- Reproduces the 2026-12-05 row at 32de35814 within 0.2 ms: 17.97 / 32.24 / 70.49 / 34.15 / 85.33.
- Texts are identical to that row: 22 lines, same texts_md5 per ref.
- Memory: TRT engines need 196-620 MB of device memory for the rec engine alone (`ocr_trt_rec/RESULTS.md`). Kernels
  peaks over resident are 82-348 MiB for the whole call.

Per stage, Kernels vs TRT:

| ref | det | rec (4 batches) |
|---|---|---|
| ppocrv6-tiny | 3.39 vs 2.00 (1.70x) | 5.57 vs 5.56 (1.00x) |
| ppocrv6-small | 4.15 vs 4.49 (0.92x) | 17.86 vs 18.48 (0.97x) |
| ppocrv6-medium | 12.68 vs 17.37 (0.73x) | 49.24 vs 54.08 (0.91x) |
| ppocrv5-mobile | 3.00 vs 2.68 (1.12x) | 20.52 vs 25.64 (0.80x) |
| ppocrv5-server | 23.14 vs 25.07 (0.92x) | 53.08 vs 53.76 (0.99x) |

## 3. What was closed (2026-12-04 -> 12-06)

Full-call ms are on the same page, fp16 kernels. All changes are bit-equal to the path they replace, or give
identical texts. The many unpublished `ocr_levels` builds are listed in LOG.

| area | items | effect |
|---|---|---|
| host: components, quad crops, line normalisation, calipers | pre-O items (12-04 doc) | crops 8.9 -> 1.19, components 3.58 -> 0.89, rec prep 6.0 -> 1.25 ms |
| host DB post-process: fill_poly runs, box_score, min_area_rect, CTC decode, perspectives, unclip | O57, O76-O81 | host ~12-29 -> 9-10 ms; e.g. v6-tiny full 28.99 -> 18.2 over these items with the kernel items |
| page prep: resize + normalise + cast in one kernel, straight to channels-last fp16 | O58, O75 | -0.4..-1.7 ms; peak -12 MiB (v6) |
| v6 det/rec graph: SE gates + scale, NHWC concat with folded upsample / max pool, residual adds, depthwise 5/7/9, conv_small stems, IntraCL merge, DB head in one kernel, stem conv into the concat buffer, BN + hardswish folds | O59-O71, O74 | v6-tiny det 5.87 -> 3.39; v6-medium det 27.8 -> 12.7, rec ~88 -> 49 ms |
| v5-mobile det on fvm_conv, DB head in one kernel | O56, O68 | det 7.11 -> 3.00 ms |
| CTC tail: bias + softmax + greedy max in one launch; rec lines straight to fp16 | O72, O73 | v6-small full 39.38 -> 36.41, peak 181 -> 126 MiB |
| v5-server rec: HGNet blocks into concat buffers, pools on fvm_conv, depthwise on ocr_levels | O83, O84, O86, O87 | full 95.98 -> 85.33 ms; peak 366 -> 348 MiB |

Net effect: site row 12-04 -> now: v6 tiny 44.8 -> 18.0, small 78.9 -> 32.3, medium 172.9 -> 70.7, v5-mobile
155.7 -> 34.2, v5-server 231.2 -> 85.5 ms. Kernels / TRT pipeline went from 1.5-1.6x (12-04 estimate) to
0.88-1.08x.

Rejected (no gain, reverted):
- v5 channels-last rec: +1.3 GB peak.
- O82 batched round-join offsets: within noise.
- O85 padded CTC GEMM.
- Pixel-budget detector strips in fp16: 3-5 % slower.

## 4. What remains

- **v6-tiny detector, 3.39 vs 2.00 ms: the only stage above TRT by more than 0.3 ms.**
  - It is launch-bound: ~120 small kernels per call on a 1088 x 1920 page, against a few fused TRT tactics.
  - Every per-op fusion with a measurable gain is done (O59-O71).
  - A CUDA graph cannot take the whole call: the box count is data-dependent and the host sits between det and rec.
  - A det-only graph was not admitted, because the detector input size follows the page size. That would need a
    per-size key.
- **Host, 8.8-10.7 ms per page: the same in both rows, so not a TRT gap.**
  - It is the largest remaining share for v6-tiny (50 %) and v5-mobile (31 %).
  - What is left: the DB boxes on the CPU (`boxes_from_rows`, ~3.7 ms on tiny), the device -> host copy of the
    binary map, crop and decode bookkeeping.
  - Further cuts need the DB contour stage on the GPU, a new binary.
- **v5-mobile detector, 3.00 vs 2.68 ms (0.3 ms).** Same launch-bound pattern; not worth a new kernel.
- **fp16 safety** (separate audit, `ocr_fp16/RESWEEP_2026-12-06.md`): no NaN / inf at any size up to 16 MP pages in
  any mode; texts as in portable fp32 up to reading-order swaps.
