# ppocr like-for-like TRT pipeline row, refreshed (2026-12-05)

GPU RTX 5060 Ti (sm_120), commit 564f64701 (dev/v0.4.1), fp16, page 1080x1920 `text_page`, 22 lines.

Commands:
- TRT rec: `XPP=$HOME/.cache/ff_r5_tmp/trtpath bash results/kgap_trt/ocr_v5rec/env.sh trtrec results/kgap_trt/ocr_trt_rec/trt_rec.py REF`
  (gpulock-low, 20G unit; output `trt_rec_2026-12-05.txt`). Rec batch 6x3x48x2688; ONNX of the portable fp16 recogniser, TRT fp16 engine.
- Kernels full / det / rec: `TAG=2026-12-05zc|zd bash results/kgap_trt/ocr_host/ab_host.sh REF@1` ("after" side; `../ocr_host/ab_2026-12-05zc.jsonl`, `ab_2026-12-05zd.jsonl`).
- TRT det: from `../ocr_trt_gap_2026-12-04.md` (site TRT det-only rows, same page).

Protocol: first call, 3 warm-ups, median of 3 rounds x median of 5.

## Recogniser batch (6 lines), Kernels vs TRT

| ref | Kernels ms | TRT ms | Kernels peak MB | TRT device MB | TRT build s (ONNX + build) | argmax agree |
|---|---|---|---|---|---|---|
| ppocrv6-tiny | 1.50 | 1.39 | 36 | 196 | 3.3 + 38.3 | 0.9965 |
| ppocrv6-small | 4.83 | 4.62 | 81 | 466 | 4.1 + 43.0 | 1.0 |
| ppocrv6-medium | 12.80 | 13.52 | 104 | 498 | 4.3 + 42.1 | 1.0 |
| ppocrv5-mobile | 6.41 | 6.41 | 185 | 460 | 4.7 + 117.8 | 1.0 |
| ppocrv5-server | 16.16 | 13.44 | 343 | 620 | 5.5 + 20.5 | 1.0 |

The Kernels recogniser returns the fused CTC-tail output (v6) or logits (v5) while the portable/TRT graph returns probabilities,
so `max_abs_diff_vs_kernels` (12-18) compares different output conventions; only argmax agreement is meaningful.
v6-tiny: 0.35 % of frames differ in argmax (fp16 near-ties between two fp16 implementations); the decoded page texts of Kernels match the goldens.

## Pipeline row: TRT det + 4 x TRT rec batch + the same host steps

Host = Kernels full - det - rec (DB post-process, crops, CTC decode; any TRT deployment keeps these in PyTorch).

| ref | Kernels full (det / rec / host) | TRT pipeline estimate | Kernels vs TRT | 2026-12-04 row |
|---|---|---|---|---|
| ppocrv6-tiny | 17.91 (3.28 / 5.29 / 9.34) | 2.0 + 4 x 1.39 + 9.34 = 16.9 | 1.06x | 32.4 vs 20 (1.62x) |
| ppocrv6-small | 32.69 (4.21 / 18.38 / 10.10) | 4.5 + 4 x 4.62 + 10.10 = 33.1 | 0.99x | 57.5 vs 38 (1.51x) |
| ppocrv6-medium | 70.83 (12.77 / 49.75 / 8.31) | 17.4 + 4 x 13.52 + 8.31 = 79.8 | 0.89x | 127.5 vs 83 (1.53x) |
| ppocrv5-mobile | 36.02 (3.01 / 22.62 / 10.39) | 2.68 + 4 x 6.41 + 10.39 = 38.7 | 0.93x | not built |
| ppocrv5-server | 96.21 (24.65 / 62.10 / 9.46) | 25.07 + 4 x 13.44 + 9.46 = 88.3 | 1.09x | not built |

The 4th batch has 4 lines, not 6, so the TRT estimate is a slight upper bound.
Peak memory over resident (Kernels, full call): v6 tiny 82, small 114, medium 242, v5-mobile 177, v5-server 366 MiB; a TRT rec engine alone needs 196-620 MB device memory.

Result: the like-for-like gap is closed for v6-small/medium and v5-mobile (Kernels faster); v6-tiny is within 1 ms (det 3.28 vs 2.0 is launch-bound);
v5-server remains 1.09x, all of it in the recogniser batch (16.16 vs 13.44 ms; its detector is level, 24.65 vs 25.07).

## Pipeline row after O83-O87 (2026-12-05, commit 32de35814)

Kernels full / det / rec from `../ocr_host/ab_2026-12-05o87b.jsonl` ("after" side, same protocol and page); TRT det and rec batch
rows unchanged from above; host = Kernels full - det - rec.

| ref | Kernels full (det / rec / host) | TRT pipeline estimate | Kernels vs TRT | row above |
|---|---|---|---|---|
| ppocrv6-tiny | 17.97 (3.39 / 5.61 / 8.97) | 2.0 + 4 x 1.39 + 8.97 = 16.5 | 1.09x | 1.06x |
| ppocrv6-small | 32.24 (4.15 / 17.85 / 10.24) | 4.5 + 4 x 4.62 + 10.24 = 33.2 | 0.97x | 0.99x |
| ppocrv6-medium | 70.49 (12.68 / 49.11 / 8.70) | 17.4 + 4 x 13.52 + 8.70 = 80.2 | 0.88x | 0.89x |
| ppocrv5-mobile | 34.15 (3.00 / 20.46 / 10.69) | 2.68 + 4 x 6.41 + 10.69 = 39.0 | 0.88x | 0.93x |
| ppocrv5-server | 85.33 (23.08 / 52.77 / 9.48) | 25.07 + 4 x 13.44 + 9.48 = 88.3 | 0.97x | 1.09x |

Peak over resident (Kernels): v6 tiny 82, small 114, medium 242, v5-mobile 177, v5-server 348 MiB (v5-server was 366).
Result: Kernels is at or below the like-for-like TRT pipeline for every ppocr ref except v6-tiny (1.09x: its detector, 3.39 vs 2.0 ms,
and its rec batches are launch-bound; host time per launch, not GPU time, sets the gap).
