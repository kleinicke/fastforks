# swin_mlp: fused Swin MLP half (LayerNorm, fc1, GELU, fc2, residual) for the SR kernels runners

Date 2026-12-09, RTX 5060 Ti 16 GB (sm_120), torch 2.14.1+cu130, base commit 02ec4433c (branch dev/v0.4.2-kernels),
kernel build `swin_mlp@f0043017a56f`.

## Kernel alone (one block's MLP half, 270400 rows = 520 x 520 tokens, fp16, median of timed runs)

`FASTFORKS_KERNEL_PATH=build/kernels python results/kopt_2026-12-09/bench_swin_mlp.py` (under gpulock, MemoryMax 8G).
"unfused" = the kernels runner's previous path (fp16-accumulate cuBLAS + LayerNorm + GELU + add). Max error vs fp32.

| C (kernel) | unfused ms | fused ms | peak extra MB | max err unfused / fused |
|---|---|---|---|---|
| 144 (pre_144, 12 warps) | 3.375 | 1.461 | 371 -> 74 | 0.00440 / 0.00436 |
| 180 (pre_192, 8 warps) | 4.501 | 2.219 | 465 -> 93 | 0.00464 / 0.00437 |
| 240 (pre_240, 7 warps) | 5.767 | 3.740 | 620 -> 124 | 0.00473 / 0.00435 |
| 180 post-norm (post_192) | 4.510 | 2.124 | 465 -> 93 | 0.0151 / 0.00971 |

Design choices (measured, C 180): fc2 accumulates 4 chunks (k = 64) in fp16 per fp32 add: 1 / 2 / 4 / 8 chunks or
fp32 mma 2.40 / 2.30 / 2.23 / 2.20 / 2.51 ms; full fp16 accumulation is faster but less accurate (C 180 test max err
0.0244 vs 0.0141 unfused), 4 chunks keeps it below the unfused path. C 144: 12 warps 1.46 ms vs 16 warps 1.57 ms (16
spills the fp32 sums). C 240: 7 warps 3.74 ms, 6 warps 4.24 ms.

## End to end, kernels mode (`tools/speed_check.py run --modes kernels --only ...`, 512x512, rows in speed_swin_mlp.jsonl)

| ref | before ms | after ms | peak alloc/reserved MB before -> after | first call s |
|---|---|---|---|---|
| swinir-m-x4 | 442.8 | 360.7 (-18.5 %) | 1192/1440 -> 947/966 | 0.611 -> 0.533 |
| swinir-l-x4-real | 803.9 | 676.6 (-15.8 %) | 1602/1926 -> 1286/1358 | 0.924 -> 0.806 |
| swin2sr-x4 | 510.6 | 424.8 (-16.8 %) | 1225/2592 -> 1234/1746 | 0.616 -> 0.543 |
| swin2sr-x2 | 488.6 | 400.8 (-18.0 %) | 1171/1532 -> 1178/1364 | 0.606 -> 0.526 |
| hat-s-x4 | 594.4 | 527.7 (-11.2 %) | 818/1278 -> 824/914 | 0.815 -> 0.749 |
| hat-x4 | 822.1 | 746.3 (-9.2 %) | 1044/1364 -> 1053/1164 | 1.082 -> 1.004 |
| drct-x4 | 603.5 | 590.2 (-2.2 %) | 1526/2900 -> 1527/1630 | 0.697 -> 0.656 |
| drct-l-x4 | 1175.1 | 1148.8 (-2.2 %) | 1569/2944 -> 1572/1674 | 1.228 -> 1.204 |

Before = the committed floor rows (docs/data/speed.jsonl, same protocol and GPU). DRCT gains little: only the first
of its five Swin blocks per group has C 180; the others are 212 / 244 / 276 / 308 wide (dense growth), no kernel.
Portable mode runs the same code as before (unattached blocks take the module calls). GPU goldens of swinir / hat / drct / swin2sr, both
modes, pass (24 tests); the kernels mean / p99 errors are equal or lower than before (golden.toml records).
