# New kernels modes, native Ubuntu, 2026-12-02

RTX 5060 Ti, torch 2.14.1+cu130, commit 8f22f9cd0. `python tools/speed_check.py run --only <21 refs> --modes portable kernels` (rows: `2026-12-02_speed_newkernels.jsonl` portable, `2026-12-02_speed_newkernels_k.jsonl` kernels). ms = median of 3 rounds x 5 calls; MB = peak reserved.

| ref | input | portable ms | kernels ms | speedup | MB portable -> kernels |
|---|---|---|---|---|---|
| cellpose-sam | 2048x2048 | 2535.22 | 2127.44 | 1.19x | 1552 -> 1558 |
| cellpose-sam | 383x512 | 169.20 | 145.78 | 1.16x | 834 -> 760 |
| cellpose-sam | 677x677 | 390.72 | 326.16 | 1.20x | 930 -> 836 |
| clip-b16-openai-text | 480x640 | 4.33 | 3.53 | 1.23x | 350 -> 350 |
| clip-b32-openai-text | 480x640 | 4.35 | 3.49 | 1.25x | 350 -> 350 |
| clip-l14-openai-text | 480x640 | 7.87 | 6.84 | 1.15x | 866 -> 886 |
| lvface-b | 480x640 | 6.40 | 5.93 | 1.08x | 276 -> 278 |
| lvface-l | 480x640 | 6.84 | 6.52 | 1.05x | 546 -> 546 |
| lvface-s | 480x640 | 3.59 | 3.39 | 1.06x | 190 -> 232 |
| lvface-t | 480x640 | 3.44 | 3.38 | 1.02x | 100 -> 102 |
| sapiens2-normal-0.4b | 1024x768 | 158.54 | 136.46 | 1.16x | 1500 -> 1540 |
| sapiens2-normal-0.4b | 2048x1536 | 158.90 | 136.98 | 1.16x | 1540 -> 1560 |
| sapiens2-normal-1b | 1024x768 | 374.90 | 325.57 | 1.15x | 3564 -> 3586 |
| sapiens2-normal-1b | 2048x1536 | 376.10 | 327.04 | 1.15x | 3604 -> 3626 |
| sapiens2-pose-0.4b | 335x500 | 392.06 | 316.75 | 1.24x | 1560 -> 1660 |
| sapiens2-pose-1b | 335x500 | 1098.68 | 914.12 | 1.20x | 3966 -> 3726 |
| sapiens2-seg-0.4b | 1024x768 | 119.52 | 98.19 | 1.22x | 1140 -> 1180 |
| sapiens2-seg-0.4b | 2048x1536 | 122.28 | 101.63 | 1.20x | 1160 -> 1200 |
| sapiens2-seg-1b | 1024x768 | 332.06 | 283.81 | 1.17x | 3186 -> 3166 |
| sapiens2-seg-1b | 2048x1536 | 334.31 | 287.01 | 1.16x | 3186 -> 3206 |
| siglip2-b16-256-text | 480x640 | 4.90 | 4.16 | 1.18x | 766 -> 786 |
| siglip2-l16-256-text | 480x640 | 8.26 | 7.13 | 1.16x | 1748 -> 1748 |
| triposr | 512x512 | 359.38 | 111.99 | 3.21x | 1786 -> 1046 |
| vjepa2-vitg-fpc64-256 | 224x224 | 15.19 | 16.39 | 0.93x | 1988 -> 1988 |
| vjepa2-vitl-fpc64-256 | 224x224 | 8.19 | 5.13 | 1.60x | 626 -> 626 |
| zipdepth-base | 518x770 | 3.00 | 2.65 | 1.13x | 92 -> 114 |
| zipdepth-base | 994x1482 | 3.25 | 2.69 | 1.21x | 112 -> 114 |
| zipdepth-base-npu | 518x770 | 3.06 | 2.71 | 1.13x | 92 -> 94 |
| zipdepth-base-npu | 994x1482 | 3.10 | 2.73 | 1.14x | 112 -> 114 |

vjepa2-vitg: kernels 16.44 ms vs portable 15.20 ms (0.92x, re-measured twice, `2026-12-02_speed_vjepa2_recheck.jsonl`): slower, under repair; no floor row until it is not slower.

Note: sapiens2-pose kernels rows (0.4b 1.24x, 1b 1.20x vs portable, same synthetic 3-box input) are NOT in docs/data/speed.jsonl: the floor's pose portable/upstream rows use one real COCO person box, so the inputs are not comparable. Re-measure all three modes on one input to add them.
