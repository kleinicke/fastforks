# GwcNet kernels: cost volume in one `cfnet_volume` kernel (2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux, capped `gpulock-low` units. Before = HEAD 1813d7f39 (`git archive`),
after = the commit that adds this file. Command: `bash results/kgap_trt/ocr_v5rec/env.sh U force_ab.py REF:HxW ...`
(scratch A/B script: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; PARITY=1 also runs the
graph-admitted output against forced eager). Raw rows: `ab_2026-12-06.jsonl`.

Profile before (gap_scan2/prof.py, gwcnet-gc 544x960, GPU 66.3 ms): the per-disparity volume loop was 47 fp16 muls
6.9 ms + 48 means 1.4 ms + part of 147 copies 2.4 ms. Change: kernels mode calls the published
`cfnet_volume.volume` (`coarse_half`, already used by CFNet / Cas-GwcNet; no new binary) for the group-wise
correlation + concat volume; group products are summed in float32 instead of rounded to fp16 one by one. Portable
keeps the loop.

| ref | input | before ms | after ms | peak over resident MiB | reserved MiB |
|---|---|---:|---:|---|---|
| gwcnet-gc-sceneflow | 544x960 | 67.270 | 61.021 | 533.0 -> 533.0 | 672 -> 674 |
| gwcnet-gc-sceneflow | 994x1482 | 204.963 | 182.529 | 1467.5 -> 1467.5 | 2020 -> 1960 |
| gwcnet-g-sceneflow | 544x960 | 61.136 | 55.087 | 350.1 -> 350.1 | 658 -> 638 |
| gwcnet-gc-sceneflow (graph pin) | 256x384 | 11.416 | 11.031 | 38.4 -> 38.4 | 214 -> 194 |

Graph pin `_GWCNET_GC` now lists `cfnet_volume@705cd0d85dc1:sm_120`; at 256x384 20 calls admitted, graph output
bit-identical to eager. GPU goldens (`-m gpu --record -k "gwcnet and not cas"`): 4 passed; kernels gwcnet-g mean
0.00386 -> 0.00384 px, p99 0.01355 -> 0.0129; gwcnet-gc mean 0.00497 -> 0.00500, p99 0.01727 -> 0.01784 (bound
0.05 / 0.5). New GPU test `test_cfnet_volume.py::test_gwcnet_fused_volume_matches_disparity_loop` (with and
without concat, more disparities than columns): passes; tests/test_linux_graph_defaults.py + test_policy.py pass.

Next in this tail: the trilinear upsample + softmax + regression (`regress.py`, gwcnet / psmnet / cas-gwcnet) is
6.5 + 4.2 + 0.8 ms of 66 at 544x960; a fused kernel needs a new binary.
