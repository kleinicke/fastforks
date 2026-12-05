# ppocr kernels: launch-bound v6-tiny, CUDA graphs and SE gates (O59), 2026-12-05

GPU RTX 5060 Ti 16 GB (sm_120), torch cu130, 1080x1920 `text_page`, kernels mode fp16. Protocol of `../ocr_v5rec/ab.py`
(first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5); peak = MiB over resident.

## Where the v6-tiny time goes (base a7ba1b0cd, `gpu_vs_wall.py`, log `gpu_vs_wall_2026-12-05.log`)

| model | det wall | det GPU | det launches | det with a manual graph | rec wall | rec GPU | rec launches |
|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 5.85 | 3.67 | 214 | 3.64 | 10.45 | 7.10 | 336 |
| ppocrv6-small | 7.51 | 6.76 | 222 | 6.71 | 23.13 | 23.19 | 668 |
| ppocrv6-medium | 17.98 | 18.07 | 231 | 17.99 | 54.83 | 55.23 | 720 |
| ppocrv5-mobile | 3.33 | 3.07 | 118 | 3.04 | 23.99 | 24.22 | 592 |
| ppocrv5-server | 24.50 | 24.61 | 203 | 24.46 | 62.98 | 63.36 | 676 |

Only v6-tiny is host-bound. Its `SmallShapeGraphs` never replay on Linux: graphs need an entry in
`_core/_measured_graphs.py` APPROVED (binary tags, checkpoint digest, receipt), and ppocr has none. Raising the pixel
limit (`ab_graph.py`, `ab_2026-12-05.jsonl`) changes nothing for that reason. Adding entries is an owner decision
(manual graph: det 5.85 -> 3.64 ms, pool ~18 MiB).

## SE gates in two launches (O59)

The v6 det/rec SE blocks (`se_steps.py`) ran mean, 1x1 relu (GEMM + bias_act), 1x1 (GEMM + bias_act), hardsigmoid
(3 ops), multiply: ~8 launches and Program steps per block (tiny det 13 blocks, rec 3). `Program.se_gates` replaces the
two 1x1 layers and the hardsigmoid by one `se_gate` step: `ocr_levels.se_fc_f16` twice (blocks over output rows,
one warp per row, fp32 sums, every step rounded to fp16 as the separate ops). New unpublished ocr_levels id 7fa8d46d2dc7
(pip CUDA 13.0). Fires on all v6 models (`se_count.py`, sizes `se_sizes.py`: C x R from 16x4 to 896x224).

A first one-block-per-image version (one launch) was 0.1-0.6 ms slower on small/medium (`ab_2026-12-05d.jsonl`: each warp
walked up to 28 rows of 896 serially); the multi-block two-launch version is faster on all three.

Command: `TAG=2026-12-05e bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(raw `../ocr_host/ab_2026-12-05e.jsonl`; before = `git archive a7ba1b0cd src`, after = working tree)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 26.34 | 23.54 | 5.87 | 3.95 | 8.83 | 7.18 | 94 / 94 | identical |
| ppocrv6-small | 43.66 | 43.17 | 6.80 | 6.71 | 23.12 | 22.96 | 181 / 181 | identical |
| ppocrv6-medium | 84.91 | 84.33 | 18.11 | 18.03 | 54.91 | 54.52 | 286 / 286 | identical |

First call 0.52 -> 0.48 s (tiny). Tiny det now 3.95 ms, near the manual-graph 3.64 ms without a graph.

Exactness: `tests/test_kernel_fuzz.py::test_ocr_se_gate` (C up to 700, R up to 180, batch 1/6) vs fp32-sum + fp16-rounded
reference, atol 4e-3 (summation order only); ppocrv6 tests + ocr fuzz tests 41 passed; recognised texts identical
(md5 above). The GPU goldens for ppocr are not available locally (`FASTFORKS_GOLDEN_PATH`), skipped.
