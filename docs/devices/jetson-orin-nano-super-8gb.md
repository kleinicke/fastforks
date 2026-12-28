# Jetson Orin Nano Super 8 GB

<!-- device:begin (tools/gen_docs.py, from docs/data/devices.toml and docs/data/speed/jetson-orin-nano-super-8gb.jsonl) -->

| | |
|---|---|
| device | Jetson Orin Nano Super 8 GB |
| backend | cuda |
| memory | 8 GB unified |
| hardware | Ampere, sm_87, 6-core Arm CPU, 25 W power mode |
| software | JetPack 6 (L4T 36.4.7), torch 2.11, CUDA 12.6 kernels, cuDNN 9.3 |
| torch (rows) | 2.11.0 |
| measured | 2026-12-13 to 2026-12-28 |
| rows | 1304 in `docs/data/speed/jetson-orin-nano-super-8gb.jsonl` |

Speed survey: the models and dtypes measured here, as recorded. Cells are median ms; every column names its dtype. `unsupported` = the card does not offer that mode or dtype on this backend, `failed` = it ran and raised, `OOM` = out of memory, – = not tested; `(golden fail)` = it ran but its result failed the golden check on this device (never counted as fastest). Speed-up = kernels against the fastest original and the fastest `portable` row of the same model (any dtype); memory = the peak of that mode's fastest row, measured the way the column says (not comparable with another device's). One input per model, the task's standard one. Each model links to its model page; [benchmarks](../benchmarks.md) has the method and the reference device.

Protocol: first call, 15 warm-up, peak of all calls, median of 3 rounds x median of 5.
Protocol: first call, 3 warm-up, peak reset, median of 3 rounds x median of 5.

## Stereo

### Stereo, synthetic, 994x1482

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|
| [`aanet-plus-sceneflow`](../models/stereo.md#aanet) | 1337 | – | 342 | 3.9x | 1107 / 1196 | 578 / 720 |
| [`aanet-sceneflow`](../models/stereo.md#aanet) | 867 | – | 314 | 2.8x | 810 / 962 | 477 / 580 |
| [`bridgedepth-rvc-pretrain`](../models/stereo.md#bridgedepth) | 2907 | – | 2499 | 1.2x | 2315 / 2774 | 1467 / 1742 |
| [`bridgedepth-sf`](../models/stereo.md#bridgedepth) | 2776 | – | 2279 | 1.2x | 2265 / 2724 | 1440 / 1728 |
| [`c-fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 3006 | – | 1197 | 2.5x | 2080 / 3264 | 1101 / 1234 |
| [`c-foundationstereo-s`](../models/stereo.md#c_foundationstereo) | 28086 | – | 12997 | 2.2x | 3194 / 4062 | 2204 / 3276 |
| [`cas-gwcnet-c-sceneflow`](../models/stereo.md#cas_gwcnet) | 2510 | – | 1065 | 2.4x | 1675 / 2486 | 1481 / 1856 |
| [`cas-gwcnet-gc-sceneflow`](../models/stereo.md#cas_gwcnet) | 3229 | – | 1281 | 2.5x | 2093 / 4428 | 1480 / 2554 |
| [`cfnet-sceneflow`](../models/stereo.md#cfnet) | 3169 | – | 1113 | 2.8x | 1823 / 2496 | 1004 / 1444 |
| [`crestereo-eth3d`](../models/stereo.md#crestereo) | 4612 | – | 1593 | 2.9x | 778 / 906 | 608 / 690 |
| [`defom-stereo-vitl-sceneflow`](../models/stereo.md#defom_stereo) | – | 7617 | 4626 | 1.6x | 3095 / 3674 | 2390 / 2916 |
| [`dlnr-middlebury`](../models/stereo.md#dlnr) | 2586 | – | 1571 | 1.6x | 1483 / 3350 | 836 / 1422 |
| [`dlnr-sceneflow`](../models/stereo.md#dlnr) | 2569 | – | 1571 | 1.6x | 1483 / 3350 | 836 / 1422 |
| [`fast-acvnet-generalization`](../models/stereo.md#fast_acvnet) | 438 | – | 250 | 1.8x | 666 / 1066 | 517 / 644 |
| [`fast-acvnet-kitti12`](../models/stereo.md#fast_acvnet) | 438 | – | 250 | 1.8x | 666 / 1066 | 517 / 642 |
| [`fast-acvnet-kitti15`](../models/stereo.md#fast_acvnet) | 438 | – | 250 | 1.8x | 666 / 1066 | 517 / 642 |
| [`fast-acvnet-plus-generalization`](../models/stereo.md#fast_acvnet) | 460 | – | 227 | 2.0x | 665 / 1068 | 515 / 642 |
| [`fast-acvnet-plus-kitti12`](../models/stereo.md#fast_acvnet) | 460 | – | 228 | 2.0x | 665 / 1068 | 515 / 640 |
| [`fast-acvnet-plus-kitti15`](../models/stereo.md#fast_acvnet) | 459 | – | 228 | 2.0x | 665 / 1068 | 515 / 642 |
| [`fast-acvnet-plus-sceneflow`](../models/stereo.md#fast_acvnet) | 461 | – | 228 | 2.0x | 665 / 1068 | 515 / 642 |
| [`fast-acvnet-sceneflow`](../models/stereo.md#fast_acvnet) | 438 | – | 250 | 1.8x | 666 / 1066 | 517 / 642 |
| [`fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 3005 | – | 1197 | 2.5x | 2080 / 3264 | 1101 / 1234 |
| [`foundationstereo-vit-l`](../models/stereo.md#foundationstereo) | 18510 | – | 15201 | 1.2x | 2402 / 3320 | 2301 / 2926 |
| [`foundationstereo-vit-s`](../models/stereo.md#foundationstereo) | 15762 | – | 11839 | 1.3x | 1797 / 2752 | 1643 / 2660 |
| [`great-igev-eth3d`](../models/stereo.md#great_igev) | 7641 | – | 2578 | 3.0x | 1368 / 1560 | 1106 / 1276 |
| [`great-igev-kitti`](../models/stereo.md#great_igev) | 7645 | – | 2578 | 3.0x | 1368 / 1560 | 1106 / 1276 |
| [`great-igev-middlebury`](../models/stereo.md#great_igev) | 14312 | – | 3564 | 4.0x | 1579 / 1718 | 1479 / 1642 |
| [`great-igev-sceneflow`](../models/stereo.md#great_igev) | 7640 | – | 2578 | 3.0x | 1368 / 1560 | 1106 / 1278 |
| [`gwcnet-g-sceneflow`](../models/stereo.md#gwcnet) | 2347 | – | 948 | 2.5x | 1590 / 2434 | 1378 / 2068 |
| [`gwcnet-gc-sceneflow`](../models/stereo.md#gwcnet) | 2422 | – | 1026 | 2.4x | 1801 / 2856 | 1801 / 2208 |
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | 534 | – | 187 | 2.9x | 867 / 1902 | 623 / 754 |
| [`hitnet-middlebury-d400`](../models/stereo.md#hitnet) | 1370 | – | 397 | 3.5x | 1701 / 3220 | 1207 / 1600 |
| [`igev-plusplus-eth3d`](../models/stereo.md#igev_plusplus) | 7305 | – | 2636 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-plusplus-kitti12`](../models/stereo.md#igev_plusplus) | 7308 | – | 2637 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-plusplus-kitti15`](../models/stereo.md#igev_plusplus) | 7317 | – | 3122 | 2.3x | 1562 / 2122 | 963 / 1476 |
| [`igev-plusplus-middlebury`](../models/stereo.md#igev_plusplus) | 7315 | – | 3098 | 2.4x | 1562 / 2122 | 963 / 1476 |
| [`igev-plusplus-sceneflow`](../models/stereo.md#igev_plusplus) | 7317 | – | 3186 | 2.3x | 1562 / 2122 | 963 / 1476 |
| [`igev-stereo-eth3d`](../models/stereo.md#igev_stereo) | 4836 | – | 2205 | 2.2x | 1205 / 1484 | 803 / 1162 |
| [`igev-stereo-kitti12`](../models/stereo.md#igev_stereo) | 4838 | – | 2215 | 2.2x | 1205 / 1484 | 803 / 1162 |
| [`igev-stereo-kitti15`](../models/stereo.md#igev_stereo) | 4839 | – | 2215 | 2.2x | 1205 / 1484 | 803 / 1162 |
| [`igev-stereo-middlebury`](../models/stereo.md#igev_stereo) | 4836 | – | 2215 | 2.2x | 1205 / 1484 | 803 / 1162 |
| [`igev-stereo-sceneflow`](../models/stereo.md#igev_stereo) | 4833 | – | 1964 | 2.5x | 1202 / 1412 | 797 / 1028 |
| [`las2-h`](../models/stereo.md#las2) | 949 | – | 436 | 2.2x | 982 / 1042 | 858 / 948 |
| [`las2-l`](../models/stereo.md#las2) | 466 | – | 255 | 1.8x | 619 / 674 | 274 / 380 |
| [`las2-m`](../models/stereo.md#las2) | 285 | – | 136 | 2.1x | 552 / 624 | 207 / 274 |
| [`las2-s`](../models/stereo.md#las2) | 226 | – | 74.5 | 3.0x | 533 / 566 | 176 / 240 |
| [`mocha-v1-sceneflow`](../models/stereo.md#mocha_stereo) | 7739 | – | 3899 | 2.0x | 1603 / 1924 | 1376 / 1686 |
| [`mocha-v2-sceneflow`](../models/stereo.md#mocha_stereo) | – | – | 3790 | – | – | 1376 / 1744 |
| [`monster-mix-all`](../models/stereo.md#monster) | 12096 | – | 4941 | 2.4x | 1922 / 2224 | 1860 / 2192 |
| [`monster-plusplus-mix-all`](../models/stereo.md#monster_plusplus) | 12623 | – | 5043 | 2.5x | 2165 / 2604 | 1856 / 2166 |
| [`monster-sceneflow`](../models/stereo.md#monster) | 12070 | – | 4905 | 2.5x | 1923 / 2250 | 1860 / 2192 |
| [`nmrf-sceneflow`](../models/stereo.md#nmrf) | 1561 | – | 615 | 2.5x | 973 / 1052 | 639 / 804 |
| [`psmnet-sceneflow`](../models/stereo.md#psmnet) | 3282 | – | 804 | 4.1x | 1889 / 2332 | 1744 / 1862 |
| [`raft-stereo-eth3d`](../models/stereo.md#raft_stereo) | 4269 | – | 1986 | 2.1x | 1354 / 1668 | 724 / 754 |
| [`raft-stereo-middlebury`](../models/stereo.md#raft_stereo) | 4268 | – | 2004 | 2.1x | 1354 / 1668 | 724 / 754 |
| [`raft-stereo-sceneflow`](../models/stereo.md#raft_stereo) | 4267 | – | 1985 | 2.2x | 1354 / 1668 | 724 / 754 |
| [`rt-monster-plusplus-mix-all`](../models/stereo.md#rt_monster_plusplus) | 782 | – | 416 | 1.9x | 1038 / 1250 | 876 / 1052 |
| [`s2m2-l`](../models/stereo.md#s2m2) | 5658 | – | 2934 (golden fail) | – | 3573 / 3832 | – |
| [`s2m2-m`](../models/stereo.md#s2m2) | OOM | – | 1954 | – | – | 912 / 1648 |
| [`s2m2-s`](../models/stereo.md#s2m2) | 2069 | – | 939 | 2.2x | 1662 / 1908 | 740 / 1352 |
| [`s2m2-xl`](../models/stereo.md#s2m2) | OOM | – | 4817 | – | – | 1707 / 1804 |
| [`selective-igev-eth3d-finetune`](../models/stereo.md#selective_igev) | 6257 | – | 2265 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-eth3d-train`](../models/stereo.md#selective_igev) | 6256 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-kitti12`](../models/stereo.md#selective_igev) | 6255 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-kitti15`](../models/stereo.md#selective_igev) | 6254 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-middlebury-finetune`](../models/stereo.md#selective_igev) | 6258 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-middlebury-train`](../models/stereo.md#selective_igev) | 6259 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-sceneflow`](../models/stereo.md#selective_igev) | 6255 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`waft-stereo-b`](../models/stereo.md#waft_stereo) | 7784 | – | 2064 | 3.8x | 2989 / 4070 | 1307 / 1624 |
| [`waft-stereo-s`](../models/stereo.md#waft_stereo) | 4637 | – | 1474 | 3.1x | 1587 / 1916 | 844 / 1050 |

## Depth

### Depth, synthetic, 1024x768

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`sapiens2-normal-0.4b`](../models/depth.md#sapiens2_normal) | 1021 | 729 | 1.4x | 1374 / 1768 | 1365 / 1812 |
| [`sapiens2-normal-1b`](../models/depth.md#sapiens2_normal) | 2396 | 1658 | 1.4x | 3446 / 3976 | 3437 / 4144 |

### Depth, synthetic, 994x1482

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`any2full-b`](../models/depth.md#any2full) | 203 | – | 148 | – | 1.4x | 533 / 626 | 419 / 554 |
| [`any2full-l`](../models/depth.md#any2full) | 445 | – | 343 | – | 1.3x | 1164 / 1344 | 1019 / 1210 |
| [`any2full-s`](../models/depth.md#any2full) | 95.9 | – | 70.2 | – | 1.4x | 258 / 310 | 169 / 242 |
| [`da3-giant-1.1`](../models/depth.md#depth_anything_3) | 505 | – | 390 | – | 1.3x | 2481 / 2658 | 2468 / 2716 |
| [`da3-large-1.1`](../models/depth.md#depth_anything_3) | 201 | – | 143 | – | 1.4x | 817 / 894 | 805 / 890 |
| [`da3-small`](../models/depth.md#depth_anything_3) | 44.7 | – | 24.4 | – | 1.8x | 134 / 230 | 134 / 190 |
| [`da3metric-large`](../models/depth.md#depth_anything_3) | 164 | – | 112 | – | 1.5x | 767 / 842 | 755 / 878 |
| [`da3mono-large`](../models/depth.md#depth_anything_3) | 163 | – | 113 | – | 1.4x | 767 / 842 | 755 / 878 |
| [`da3nested-giant-large-1.1`](../models/depth.md#depth_anything_3) | OOM | – | 493 | – | – | – | 3115 / 3318 |
| [`depth-anything-v2-b`](../models/depth.md#depth_anything_v2) | 126 | – | 78.3 | – | 1.6x | 431 / 500 | 330 / 440 |
| [`depth-anything-v2-l`](../models/depth.md#depth_anything_v2) | 339 | – | 234 | – | 1.4x | 1003 / 1158 | 874 / 1030 |
| [`depth-anything-v2-metric-hypersim-b`](../models/depth.md#depth_anything_v2) | 126 | – | 78.5 (golden fail) | – | – | 431 / 500 | – |
| [`depth-anything-v2-metric-hypersim-l`](../models/depth.md#depth_anything_v2) | 328 | – | 235 | – | 1.4x | 1003 / 1160 | 874 / 1030 |
| [`depth-anything-v2-metric-hypersim-s`](../models/depth.md#depth_anything_v2) | 60.0 | – | 32.8 (golden fail) | – | – | 221 / 264 | – |
| [`depth-anything-v2-metric-vkitti-b`](../models/depth.md#depth_anything_v2) | 126 | – | 81.8 (golden fail) | – | – | 431 / 500 | – |
| [`depth-anything-v2-metric-vkitti-l`](../models/depth.md#depth_anything_v2) | 335 | – | 235 | – | 1.4x | 1003 / 1158 | 874 / 1030 |
| [`depth-anything-v2-metric-vkitti-s`](../models/depth.md#depth_anything_v2) | 59.7 | – | 32.6 | – | 1.8x | 221 / 264 | 139 / 192 |
| [`depth-anything-v2-s`](../models/depth.md#depth_anything_v2) | 59.6 | – | 32.1 | – | 1.9x | 221 / 264 | 136 / 206 |
| [`depth-pro`](../models/depth.md#depth_pro) | 2892 | – | 2323 | – | 1.2x | 3020 / 3246 | 2197 / 2472 |
| [`depthfm-v1`](../models/depth.md#depthfm) | OOM | – | OOM | – | – | – | – |
| [`distill-any-depth-b`](../models/depth.md#depth_anything_v2) | 130 | – | 79.8 | – | 1.6x | 431 / 500 | 330 / 440 |
| [`distill-any-depth-l`](../models/depth.md#depth_anything_v2) | 328 | – | 234 | – | 1.4x | 1003 / 1158 | 874 / 1030 |
| [`distill-any-depth-s`](../models/depth.md#depth_anything_v2) | 59.6 | – | 31.9 (golden fail) | – | – | 221 / 264 | – |
| [`lingbot-depth`](../models/depth.md#lingbot_depth) | 1623 | – | 1317 | – | 1.2x | 1490 / 1738 | 1112 / 1180 |
| [`lingbot-depth-dc`](../models/depth.md#lingbot_depth) | 1617 | – | 1273 | – | 1.3x | 1490 / 1738 | 1112 / 1180 |
| [`lotus-normal-d-v1-1`](../models/depth.md#lotus) | 1491 | – | 847 | – | 1.8x | 2627 / 3214 | 2448 / 2634 |
| [`lotus-normal-g-v1-1`](../models/depth.md#lotus) | 1476 | – | 839 | – | 1.8x | 2628 / 2820 | 2448 / 3026 |
| [`marigold-depth-v1-1`](../models/depth.md#marigold) | 2478 | – | 1340 | – | 1.8x | 2626 / 3340 | 2448 / 2778 |
| [`marigold-normals-lcm-v0-1`](../models/depth.md#marigold_normals) | 1546 | – | 874 | – | 1.8x | 2643 / 3104 | 2347 / 2770 |
| [`marigold-normals-v1-1`](../models/depth.md#marigold_normals) | 1537 | – | 778 | – | 2.0x | 2623 / 2920 | 2222 / 2386 |
| [`marigold-v2-depth`](../models/depth.md#marigold_v2) | – | failed | – | failed | – | – | – |
| [`metric3d-vit-large`](../models/depth.md#metric3d) | 1028 | – | 781 | – | 1.3x | 1119 / 1288 | 1140 / 1280 |
| [`midas-dpt-beit-large-512`](../models/depth.md#midas) | 456 | – | 437 | – | 1.0x | 937 / 1100 | 975 / 1148 |
| [`moge-2-vitb-normal`](../models/depth.md#moge) | 522 | – | 281 | – | 1.9x | 671 / 980 | 626 / 764 |
| [`moge-2-vitl-normal`](../models/depth.md#moge) | 877 | – | 558 | – | 1.6x | 1110 / 1458 | 1064 / 1204 |
| [`moge-2-vits-normal`](../models/depth.md#moge) | 411 | – | 207 | – | 2.0x | 512 / 804 | 475 / 614 |
| [`moge-3-vitl`](../models/depth.md#moge) | 2651 | – | 1275 | – | 2.1x | 1343 / 1714 | 1290 / 1426 |
| [`omni-dc`](../models/depth.md#omni_dc) | 2570 | – | 2246 | – | 1.1x | 2694 / 3702 | 2730 / 3376 |
| [`pointdit-b-512`](../models/depth.md#pointdit) | 240 | – | 165 | – | 1.5x | 435 / 488 | 423 / 508 |
| [`pointdit-l-512`](../models/depth.md#pointdit) | 756 | – | 491 | – | 1.5x | 1276 / 1378 | 1271 / 1562 |
| [`prompt-depth-anything-l`](../models/depth.md#prompt_depth_anything) | 656 | – | 486 | – | 1.3x | 1069 / 1342 | 1053 / 1450 |
| [`prompt-depth-anything-s`](../models/depth.md#prompt_depth_anything) | 114 | – | 81.4 | – | 1.4x | 282 / 400 | 223 / 366 |
| [`stablenormal-turbo`](../models/depth.md#stablenormal) | 1654 | – | 939 | – | 1.8x | 3322 / 3694 | 3031 / 3170 |
| [`unidepth-v2-vitl14`](../models/depth.md#unidepth_v2) | 612 (golden fail) | – | 506 (golden fail) | – | – | – | – |
| [`unik3d-vitl`](../models/depth.md#unik3d) | 688 | – | 516 | – | 1.3x | 1042 / 1240 | 962 / 1246 |
| [`video-depth-anything-metric-s`](../models/depth.md#video_depth_anything) | 1305 | – | 166 | – | 7.8x | 1060 / 1752 | 468 / 618 |
| [`video-depth-anything-s`](../models/depth.md#video_depth_anything) | 1305 | – | 166 | – | 7.8x | 1060 / 1752 | 469 / 618 |
| [`zipdepth-base`](../models/depth.md#zipdepth) | 18.6 | – | 7.50 | – | 2.5x | 69 / 92 | 80 / 136 |
| [`zipdepth-base-npu`](../models/depth.md#zipdepth) | 16.9 | – | 5.78 | – | 2.9x | 69 / 92 | 73 / 136 |
| [`zoedepth-nk`](../models/depth.md#zoedepth) | 801 | – | 332 | – | 2.4x | 1823 / 1972 | 2054 / 2366 |

## Classification

### Classification, synthetic, 224x224

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](../models/classification.md#alexnet) | 4.55 | 3.13 | 1.5x | 129 / 306 | 129 / 330 |
| [`coatnet_0_rw_224.sw_in1k`](../models/classification.md#coatnet) | 28.1 | 7.02 | 4.0x | 83 / 110 | 71 / 156 |
| [`coatnet_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 46.3 | 11.4 | 4.1x | 127 / 152 | 106 / 200 |
| [`coatnet_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 47.7 | 18.6 | 2.6x | 215 / 248 | 182 / 288 |
| [`coatnet_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 32.2 | 5.27 | 6.1x | 56 / 66 | 48 / 94 |
| [`coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 46.3 | 31.9 | 1.5x | 127 / 152 | 114 / 176 |
| [`coatnet_rmlp_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 44.9 | 11.0 | 4.1x | 124 / 150 | 106 / 200 |
| [`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 49.1 | 43.6 | 1.1x | 215 / 248 | 201 / 272 |
| [`coatnet_rmlp_2_rw_224.sw_in1k`](../models/classification.md#coatnet) | 49.8 | 14.8 | 3.4x | 215 / 248 | 192 / 296 |
| [`coatnet_rmlp_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 31.7 | 5.66 | 5.6x | 60 / 88 | 45 / 94 |
| [`convnext_base.fb_in1k`](../models/classification.md#convnext) | 27.9 | 20.3 | 1.4x | 189 / 272 | 193 / 218 |
| [`convnext_base.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 27.9 | 10.8 | 2.6x | 189 / 272 | 193 / 222 |
| [`convnext_base.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 34.6 | 24.3 | 1.4x | 207 / 270 | 208 / 236 |
| [`convnext_large.fb_in1k`](../models/classification.md#convnext) | 28.6 | 17.6 | 1.6x | 408 / 450 | 409 / 470 |
| [`convnext_large.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 28.1 | 17.6 | 1.6x | 408 / 450 | 409 / 470 |
| [`convnext_large.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 56.8 | 41.8 | 1.4x | 432 / 486 | 432 / 472 |
| [`convnext_small.fb_in1k`](../models/classification.md#convnext) | 28.5 | 8.52 | 3.4x | 122 / 232 | 118 / 158 |
| [`convnext_small.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 30.8 | 8.78 | 3.5x | 122 / 232 | 118 / 158 |
| [`convnext_small.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 28.0 | 17.6 | 1.6x | 137 / 234 | 131 / 156 |
| [`convnext_tiny.fb_in1k`](../models/classification.md#convnext) | 15.5 | 5.64 | 2.8x | 77 / 130 | 74 / 116 |
| [`convnext_tiny.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 15.7 | 5.69 | 2.8x | 77 / 130 | 74 / 116 |
| [`convnext_tiny.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 16.5 | 10.8 | 1.5x | 93 / 132 | 87 / 114 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](../models/classification.md#convnextv2) | 50.4 | 14.7 | 3.4x | 190 / 272 | 193 / 298 |
| [`davit_base.msft_in1k`](../models/classification.md#davit) | 54.6 | 13.2 | 4.1x | 196 / 290 | 193 / 310 |
| [`davit_small.msft_in1k`](../models/classification.md#davit) | 50.6 | 10.6 | 4.8x | 119 / 234 | 116 / 256 |
| [`davit_tiny.msft_in1k`](../models/classification.md#davit) | 27.4 | 6.76 | 4.1x | 77 / 140 | 74 / 162 |
| [`deit_base_patch16_224.fb_in1k`](../models/classification.md#deit) | 14.6 | 8.56 | 1.7x | 191 / 348 | 188 / 232 |
| [`densenet121.tv_in1k`](../models/classification.md#densenet) | 7.66 | 4.42 | 1.7x | 36 / 76 | 30 / 76 |
| [`dinov2_vitl14_lc`](../models/classification.md#dinov2_linear_cls) | 31.4 | 31.5 | 1.0x | 602 / 704 | 603 / 646 |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | 25.0 | 3.17 | 7.9x | 23 / 44 | 20 / 50 |
| [`efficientformer_l1.snap_dist_in1k`](../models/classification.md#efficientformer) | 4.12 | 2.84 | 1.5x | 44 / 88 | 35 / 88 |
| [`efficientformer_l3.snap_dist_in1k`](../models/classification.md#efficientformer) | 26.5 | 5.20 | 5.1x | 80 / 120 | 77 / 144 |
| [`efficientformer_l7.snap_dist_in1k`](../models/classification.md#efficientformer) | 40.0 | 31.6 | 1.3x | 186 / 318 | 183 / 318 |
| [`efficientformerv2_l.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 62.8 | 7.21 | 8.7x | 65 / 186 | 65 / 196 |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 25.8 | 3.10 | 8.3x | 21 / 60 | 21 / 64 |
| [`efficientformerv2_s1.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 30.9 | 3.60 | 8.6x | 28 / 66 | 28 / 70 |
| [`efficientformerv2_s2.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 45.9 | 5.11 | 9.0x | 43 / 88 | 44 / 92 |
| [`efficientnet_b0.tv_in1k`](../models/classification.md#efficientnet) | 4.38 | 2.98 | 1.5x | 30 / 60 | 25 / 60 |
| [`efficientnet_b4.tv_in1k`](../models/classification.md#efficientnet) | 49.5 | 11.7 | 4.2x | 64 / 84 | 55 / 110 |
| [`efficientnet_v2_s.tv_in1k`](../models/classification.md#efficientnetv2) | 50.5 | 9.48 | 5.3x | 59 / 72 | 59 / 98 |
| [`efficientvit_b2.r288_in1k`](../models/classification.md#efficientvit) | 37.8 | 5.72 | 6.6x | 64 / 86 | 62 / 110 |
| [`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`](../models/classification.md#eva02) | 54.0 | 34.8 | 1.6x | 213 / 248 | 214 / 248 |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](../models/classification.md#eva02) | 189 | 114 | 1.7x | 637 / 738 | 634 / 818 |
| [`falconsai-nsfw-vit`](../models/classification.md#nsfw_vit) | 13.9 | 8.38 | 1.7x | 190 / 346 | 186 / 212 |
| [`focalnet_base_lrf.ms_in1k`](../models/classification.md#focalnet) | 71.5 | 17.2 | 4.2x | 200 / 238 | 197 / 260 |
| [`focalnet_base_srf.ms_in1k`](../models/classification.md#focalnet) | 65.8 | 15.0 | 4.4x | 199 / 236 | 195 / 258 |
| [`focalnet_small_lrf.ms_in1k`](../models/classification.md#focalnet) | 70.3 | 13.4 | 5.2x | 117 / 174 | 113 / 206 |
| [`focalnet_small_srf.ms_in1k`](../models/classification.md#focalnet) | 64.3 | 11.9 | 5.4x | 116 / 174 | 111 / 202 |
| [`focalnet_tiny_lrf.ms_in1k`](../models/classification.md#focalnet) | 37.5 | 8.49 | 4.4x | 74 / 100 | 69 / 124 |
| [`focalnet_tiny_srf.ms_in1k`](../models/classification.md#focalnet) | 33.5 | 7.55 | 4.4x | 74 / 100 | 68 / 124 |
| [`freepik-nsfw-eva02-base`](../models/classification.md#eva02) | 54.1 | 34.7 | 1.6x | 212 / 248 | 213 / 248 |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 2.81 | 2.03 | 1.4x | 32 / 54 | 23 / 54 |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 17.7 | 2.75 | 6.4x | 27 / 50 | 24 / 74 |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 23.2 | 3.44 | 6.8x | 37 / 46 | 34 / 70 |
| [`hgnetv2_b3.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 27.7 | 3.95 | 7.0x | 46 / 76 | 44 / 80 |
| [`hgnetv2_b4.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 22.4 | 4.07 | 5.5x | 54 / 88 | 51 / 114 |
| [`hgnetv2_b5.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 35.7 | 5.90 | 6.1x | 95 / 122 | 93 / 148 |
| [`hgnetv2_b6.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 46.8 | 11.4 | 4.1x | 167 / 204 | 162 / 230 |
| [`inception_v3.tv_in1k`](../models/classification.md#inception_v3) | 26.2 | 5.70 | 4.6x | 99 / 128 | 96 / 132 |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 14.9 | 2.19 | 6.8x | 20 / 32 | 19 / 54 |
| [`mobilenet_v3_large.tv2_in1k`](../models/classification.md#mobilenetv3) | 2.81 | 2.30 | 1.2x | 31 / 76 | 23 / 76 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 8.91 | 2.02 | 4.4x | 21 / 30 | 20 / 54 |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](../models/classification.md#mobilenetv4) | 3.25 | 2.69 | 1.2x | 39 / 88 | 31 / 86 |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | 9.92 | 1.78 | 5.6x | 15 / 28 | 16 / 52 |
| [`regnety_160.tv2_in1k`](../models/classification.md#regnet) | 35.2 | 10.0 | 3.5x | 192 / 244 | 179 / 274 |
| [`repvit_m0_9.dist_300e_in1k`](../models/classification.md#repvit) | 3.65 | 2.79 | 1.3x | 30 / 58 | 21 / 40 |
| [`repvit_m0_9.dist_450e_in1k`](../models/classification.md#repvit) | 25.9 | 2.96 | 8.8x | 22 / 36 | 22 / 40 |
| [`repvit_m1_0.dist_300e_in1k`](../models/classification.md#repvit) | 26.1 | 3.10 | 8.4x | 25 / 40 | 25 / 42 |
| [`repvit_m1_0.dist_450e_in1k`](../models/classification.md#repvit) | 26.2 | 3.08 | 8.5x | 25 / 40 | 25 / 42 |
| [`repvit_m1_1.dist_300e_in1k`](../models/classification.md#repvit) | 24.1 | 3.10 | 7.8x | 28 / 44 | 28 / 46 |
| [`repvit_m1_1.dist_450e_in1k`](../models/classification.md#repvit) | 24.0 | 3.06 | 7.8x | 28 / 44 | 28 / 46 |
| [`repvit_m1_5.dist_300e_in1k`](../models/classification.md#repvit) | 42.3 | 4.33 | 9.8x | 39 / 56 | 39 / 58 |
| [`repvit_m1_5.dist_450e_in1k`](../models/classification.md#repvit) | 42.8 | 4.36 | 9.8x | 39 / 56 | 39 / 58 |
| [`repvit_m2_3.dist_300e_in1k`](../models/classification.md#repvit) | 53.9 | 7.17 | 7.5x | 57 / 106 | 56 / 130 |
| [`repvit_m2_3.dist_450e_in1k`](../models/classification.md#repvit) | 54.7 | 7.14 | 7.7x | 57 / 106 | 56 / 130 |
| [`resnet152.tv2_in1k`](../models/classification.md#resnet) | 43.5 | 7.68 | 5.7x | 133 / 198 | 129 / 222 |
| [`resnet18.tv_in1k`](../models/classification.md#resnet) | 3.03 | 2.39 | 1.3x | 43 / 72 | 35 / 72 |
| [`resnet50.tv2_in1k`](../models/classification.md#resnet) | 15.4 | 3.98 | 3.9x | 66 / 78 | 63 / 104 |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 17.9 | 3.15 | 5.7x | 16 / 28 | 32 / 58 |
| [`shvit_s1.in1k`](../models/classification.md#shvit) | 2.99 | 2.37 | 1.3x | 32 / 62 | 23 / 44 |
| [`shvit_s2.in1k`](../models/classification.md#shvit) | 29.9 | 2.99 | 10.0x | 33 / 48 | 34 / 72 |
| [`shvit_s3.in1k`](../models/classification.md#shvit) | 3.64 | 2.81 | 1.3x | 47 / 76 | 38 / 74 |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 9.05 | 1.72 | 5.3x | 7 / 28 | 8 / 14 |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 19.3 | 2.62 | 7.4x | 18 / 36 | 18 / 42 |
| [`starnet_s2.in1k`](../models/classification.md#starnet) | 14.7 | 2.37 | 6.2x | 20 / 34 | 19 / 40 |
| [`starnet_s3.in1k`](../models/classification.md#starnet) | 20.6 | 2.86 | 7.2x | 24 / 42 | 24 / 48 |
| [`starnet_s4.in1k`](../models/classification.md#starnet) | 27.4 | 3.52 | 7.8x | 27 / 44 | 27 / 48 |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](../models/classification.md#swin) | 48.1 | 11.4 | 4.2x | 196 / 292 | 204 / 240 |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 21.1 | 4.29 | 4.9x | 42 / 66 | 38 / 66 |
| [`tiny_vit_21m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 21.6 | 6.00 | 3.6x | 66 / 88 | 62 / 90 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 4.43 | 3.25 | 1.4x | 38 / 66 | 34 / 60 |
| [`vgg16.tv_in1k`](../models/classification.md#vgg) | 11.8 | 9.68 | 1.2x | 289 / 656 | 287 / 656 |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](../models/classification.md#vit) | 14.3 | 8.58 | 1.7x | 191 / 348 | 188 / 232 |
| [`vit_so400m_patch14_siglip_378.webli_ft_in1k`](../models/classification.md#siglip) | 105 | 105 | 1.0x | 878 / 1048 | 868 / 904 |

### Classification, synthetic, 256x256

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`fastvit_sa24.apple_dist_in1k`](../models/classification.md#fastvit) | 28.7 | 5.65 | 5.1x | 63 / 86 | 61 / 110 |
| [`fastvit_t12.apple_dist_in1k`](../models/classification.md#fastvit) | 14.7 | 3.43 | 4.3x | 31 / 58 | 29 / 62 |
| [`fastvit_t8.apple_dist_in1k`](../models/classification.md#fastvit) | 13.5 | 2.97 | 4.5x | 23 / 34 | 22 / 58 |
| [`shvit_s4.in1k`](../models/classification.md#shvit) | 38.2 | 3.38 | 11.3x | 45 / 60 | 45 / 82 |

### Classification, synthetic, 384x384

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 51.8 | 38.4 | 1.3x | 438 / 472 | 361 / 718 |
| [`tiny_vit_21m_384.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 20.8 | 13.6 | 1.5x | 138 / 184 | 113 / 142 |

### Classification, synthetic, 448x448

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`wd-convnext-tagger-v3`](../models/classification.md#wd_tagger) | 45.2 | 36.0 | 1.3x | 238 / 292 | 241 / 276 |
| [`wd-eva02-large-tagger-v3`](../models/classification.md#wd_tagger) | 189 | 114 | 1.7x | 663 / 862 | 656 / 838 |
| [`wd-vit-large-tagger-v3`](../models/classification.md#wd_tagger) | 92.0 | 91.7 | 1.0x | 648 / 746 | 651 / 664 |
| [`wd-vit-tagger-v3`](../models/classification.md#wd_tagger) | 27.8 | 26.5 | 1.1x | 227 / 342 | 222 / 238 |

### Classification, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`tiny_vit_21m_512.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 28.4 | 24.9 | 1.1x | 291 / 324 | 235 / 248 |

## Segmentation

### Segmentation, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bisenet-face-parsing`](../models/segmentation.md#bisenet) | 15.4 | 9.71 | 1.6x | 51 / 72 | 61 / 116 |
| [`segformer-b2-clothes`](../models/segmentation.md#segformer) | 48.7 | 36.9 | 1.3x | 129 / 176 | 104 / 156 |
| [`segformer-b5-face-parsing`](../models/segmentation.md#segformer) | 108 | 98.0 | 1.1x | 252 / 300 | 242 / 294 |

### Segmentation, synthetic, 1024x768

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`sapiens2-seg-0.4b`](../models/segmentation.md#sapiens2) | 817 | 525 | 1.6x | 1092 / 1290 | 1083 / 1268 |
| [`sapiens2-seg-1b`](../models/segmentation.md#sapiens2) | 2168 | 1423 | 1.5x | 3123 / 3466 | 3114 / 3576 |

### Segmentation, synthetic, 1024x2048

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`deeplabv3-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 310 | 203 | 1.5x | 414 / 644 | 358 / 386 |
| [`deeplabv3plus-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 347 | 164 | 2.1x | 400 / 628 | 361 / 440 |
| [`dinov2-b-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 235 | 174 | 1.4x | 599 / 776 | 607 / 770 |
| [`dinov2-l-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 555 | 432 | 1.3x | 1007 / 1254 | 1015 / 1240 |
| [`dinov2-s-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 142 | 104 | 1.4x | 470 / 532 | 473 / 518 |
| [`eomt-l-dinov2-ade20k`](../models/segmentation.md#eomt) | 309 | 251 | 1.2x | 1335 / 1646 | 936 / 1272 |
| [`eomt-l-dinov3-ade20k`](../models/segmentation.md#eomt) | 359 | 301 | 1.2x | 1333 / 1650 | 935 / 1268 |
| [`fcn-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 272 | 156 | 1.7x | 330 / 568 | 292 / 362 |
| [`hrnet-w48-fcn-ade20k`](../models/segmentation.md#mmseg) | 214 | 102 | 2.1x | 335 / 540 | 268 / 342 |
| [`mask2former-swinl-ade20k`](../models/segmentation.md#mask2former) | 804 | 429 | 1.9x | 1047 / 1610 | 898 / 1228 |
| [`oneformer-swinl-ade20k`](../models/segmentation.md#oneformer) | 1061 | 596 | 1.8x | 1752 / 2338 | 1658 / 1938 |
| [`pspnet-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 297 | 184 | 1.6x | 353 / 582 | 338 / 396 |
| [`sapiens-seg-0.3b-goliath`](../models/segmentation.md#sapiens) | 693 | 555 | 1.2x | 1267 / 1540 | 1555 / 1804 |
| [`sapiens-seg-1b-goliath`](../models/segmentation.md#sapiens) | 1376 | 1271 | 1.1x | 2871 / 3242 | 3159 / 3494 |
| [`segformer-b0-ade20k`](../models/segmentation.md#segformer) | 98.8 | 20.4 | 4.9x | 225 / 266 | 84 / 158 |
| [`segformer-b5-ade20k`](../models/segmentation.md#segformer) | 329 | 170 | 1.9x | 422 / 620 | 339 / 468 |
| [`segnext-mscan-b-ade20k`](../models/segmentation.md#segnext) | 275 | 103 | 2.7x | 262 / 332 | 170 / 214 |
| [`segnext-mscan-l-ade20k`](../models/segmentation.md#segnext) | 414 | 169 | 2.4x | 305 / 398 | 256 / 300 |
| [`segnext-mscan-s-ade20k`](../models/segmentation.md#segnext) | 178 | 35.1 | 5.1x | 235 / 282 | 150 / 206 |
| [`segnext-mscan-t-ade20k`](../models/segmentation.md#segnext) | 144 | 48.3 | 3.0x | 217 / 248 | 88 / 114 |

## Matting

### Matting, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ben2`](../models/matting.md#ben2) | 744 | 408 | 1.8x | 1154 / 2058 | 936 / 1058 |
| [`birefnet`](../models/matting.md#birefnet) | 907 | 506 | 1.8x | 987 / 1260 | 1055 / 1114 |
| [`birefnet-hr-matting`](../models/matting.md#birefnet) | 3442 | 1541 | 2.2x | 2560 / 2760 | 2027 / 2488 |
| [`birefnet-lite`](../models/matting.md#birefnet) | 407 | 179 | 2.3x | 557 / 596 | 439 / 494 |
| [`birefnet-matting`](../models/matting.md#birefnet) | 903 | 391 | 2.3x | 989 / 1096 | 867 / 988 |
| [`birefnet-portrait`](../models/matting.md#birefnet) | 903 | 393 | 2.3x | 989 / 1096 | 867 / 988 |
| [`inspyrenet`](../models/matting.md#inspyrenet) | 706 | 307 | 2.3x | 1138 / 1898 | 1056 / 1480 |
| [`inspyrenet-fast`](../models/matting.md#inspyrenet) | 178 | 132 | 1.3x | 347 / 478 | 348 / 430 |
| [`isnet`](../models/matting.md#isnet) | 130 | 63.6 | 2.0x | 500 / 510 | 223 / 322 |
| [`isnet-general-use`](../models/matting.md#isnet) | 129 | 63.5 | 2.0x | 500 / 510 | 223 / 322 |
| [`matanyone`](../models/matting.md#matanyone) | 5796 | 3258 | 1.8x | 2062 / 2684 | 1405 / 1816 |
| [`rmbg-2.0`](../models/matting.md#birefnet) | 909 | 505 | 1.8x | 987 / 1260 | 1055 / 1114 |
| [`u2net`](../models/matting.md#u2net) | 52.0 | 29.3 | 1.8x | 240 / 278 | 173 / 238 |
| [`u2net-human-seg`](../models/matting.md#u2net) | 52.1 | 29.4 | 1.8x | 240 / 278 | 173 / 238 |
| [`u2netp`](../models/matting.md#u2net) | 47.7 | 15.9 | 3.0x | 139 / 178 | 84 / 126 |
| [`vitmatte-b`](../models/matting.md#vitmatte) | 1054 | 560 | 1.9x | 724 / 1234 | 738 / 958 |
| [`vitmatte-s`](../models/matting.md#vitmatte) | 629 | 307 | 2.1x | 573 / 914 | 602 / 728 |

## Edges

### Edges, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anyline`](../models/edges.md#anyline) | 269 | 76.9 | 3.5x | 654 / 690 | 225 / 248 |
| [`hed`](../models/edges.md#hed) | 66.2 | 37.8 | 1.8x | 192 / 224 | 169 / 224 |
| [`lineart`](../models/edges.md#lineart) | 136 | 71.2 | 1.9x | 223 / 382 | 222 / 264 |
| [`lineart-anime`](../models/edges.md#lineart_anime) | 57.4 | 29.9 | 1.9x | 220 / 260 | 218 / 266 |
| [`lineart-coarse`](../models/edges.md#lineart) | 136 | 71.0 | 1.9x | 223 / 382 | 223 / 316 |
| [`mlsd`](../models/edges.md#mlsd) | 53.1 | 35.3 | 1.5x | 133 / 208 | 142 / 204 |
| [`pidinet`](../models/edges.md#pidinet) | 96.5 | 66.2 | 1.5x | 331 / 390 | 259 / 302 |
| [`teed`](../models/edges.md#teed) | 36.8 | 10.9 | 3.4x | 124 / 168 | 56 / 72 |

## Promptable segmentation

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`clipseg`](../models/promptable_segmentation.md#clipseg) | 20.4 | 16.7 | 1.2x | 310 / 344 | 315 / 402 |
| [`edgetam`](../models/promptable_segmentation.md#edgetam) | 53.2 | 27.9 | 1.9x | 100 / 142 | 125 / 232 |
| [`efficientvit-sam-l0`](../models/promptable_segmentation.md#efficientvit_sam) | 51.0 (golden fail) | 44.9 | – | – | 140 / 164 |
| [`efficientvit-sam-l1`](../models/promptable_segmentation.md#efficientvit_sam) | 59.0 | 51.1 | 1.2x | 164 / 206 | 166 / 194 |
| [`efficientvit-sam-l2`](../models/promptable_segmentation.md#efficientvit_sam) | 69.0 | 58.3 | 1.2x | 190 / 222 | 192 / 226 |
| [`efficientvit-sam-xl0`](../models/promptable_segmentation.md#efficientvit_sam) | 118 | 97.9 | 1.2x | 401 / 514 | 348 / 370 |
| [`efficientvit-sam-xl1`](../models/promptable_segmentation.md#efficientvit_sam) | 177 | 148 (golden fail) | – | 573 / 664 | – |
| [`insid3-vitl16`](../models/promptable_segmentation.md#insid3) | 1502 | 1153 | 1.3x | 963 / 1758 | 963 / 1758 |
| [`mobile-sam`](../models/promptable_segmentation.md#mobile_sam) | 76.3 | 38.9 (golden fail) | – | 140 / 170 | – |
| [`sam-hq-vit-b`](../models/promptable_segmentation.md#sam_hq) | 301 | 203 (golden fail) | – | 350 / 486 | – |
| [`sam-hq-vit-h`](../models/promptable_segmentation.md#sam_hq) | 1255 | 854 | 1.5x | 1446 / 1732 | 1451 / 1670 |
| [`sam-hq-vit-l`](../models/promptable_segmentation.md#sam_hq) | 730 | 461 | 1.6x | 798 / 1072 | 771 / 862 |
| [`sam-vit-b`](../models/promptable_segmentation.md#sam) | 283 | 185 | 1.5x | 341 / 470 | 321 / 346 |
| [`sam-vit-h`](../models/promptable_segmentation.md#sam) | 1232 | 836 | 1.5x | 1430 / 1676 | 1436 / 1632 |
| [`sam-vit-l`](../models/promptable_segmentation.md#sam) | 717 | 442 | 1.6x | 783 / 958 | 758 / 862 |
| [`sam2.1-hiera-base-plus`](../models/promptable_segmentation.md#sam2) | 231 | 147 | 1.6x | 379 / 522 | 344 / 466 |
| [`sam2.1-hiera-large`](../models/promptable_segmentation.md#sam2) | 455 | 315 | 1.4x | 709 / 908 | 664 / 836 |
| [`sam2.1-hiera-small`](../models/promptable_segmentation.md#sam2) | 131 | 89.2 | 1.5x | 284 / 396 | 254 / 348 |
| [`sam2.1-hiera-tiny`](../models/promptable_segmentation.md#sam2) | 116 | 78.3 | 1.5x | 271 / 370 | 241 / 322 |
| [`sam3`](../models/promptable_segmentation.md#sam3) | 995 | 749 | 1.3x | 1825 / 2010 | 1826 / 1936 |
| [`sam3.1`](../models/promptable_segmentation.md#sam3) | 998 | 751 | 1.3x | 1825 / 2010 | 1826 / 1904 |

## Detection

### Detection, synthetic, 383x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`cellpose-sam`](../models/detection.md#cellpose_sam) | 1053 | 819 | 1.3x | 778 / 900 | 712 / 790 |

### Detection, synthetic, 800x1344

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`deepforest-bird`](../models/detection.md#deepforest) | 136 | 62.4 | 2.2x | 222 / 256 | 191 / 218 |
| [`deepforest-tree`](../models/detection.md#deepforest) | 138 | 64.4 | 2.1x | 222 / 256 | 191 / 218 |
| [`deim-l-coco`](../models/detection.md#dfine) | 82.5 | 33.2 | 2.5x | 122 / 140 | 124 / 164 |
| [`deim-m-coco`](../models/detection.md#dfine) | 70.7 | 25.1 | 2.8x | 96 / 124 | 100 / 140 |
| [`deim-n-coco`](../models/detection.md#dfine) | 47.4 | 9.90 | 4.8x | 44 / 64 | 41 / 90 |
| [`deim-s-coco`](../models/detection.md#dfine) | 54.7 | 16.2 | 3.4x | 74 / 104 | 82 / 120 |
| [`deim-x-coco`](../models/detection.md#dfine) | 95.2 | 71.6 | 1.3x | 199 / 236 | 204 / 220 |
| [`detr-r101-coco`](../models/detection.md#detr) | 124 | 66.8 | 1.9x | 298 / 358 | 217 / 254 |
| [`detr-r50-coco`](../models/detection.md#detr) | 87.8 | 42.3 | 2.1x | 261 / 320 | 180 / 218 |
| [`dfine-l-coco`](../models/detection.md#dfine) | 85.4 | 63.3 | 1.3x | 122 / 140 | 134 / 148 |
| [`dfine-l-obj2coco`](../models/detection.md#dfine) | 78.3 | 21.9 | 3.6x | 120 / 134 | 115 / 144 |
| [`dfine-m-coco`](../models/detection.md#dfine) | 68.1 | 24.9 | 2.7x | 107 / 144 | 100 / 140 |
| [`dfine-m-obj2coco`](../models/detection.md#dfine) | 63.5 | 16.4 | 3.9x | 94 / 122 | 92 / 124 |
| [`dfine-n-coco`](../models/detection.md#dfine) | 48.9 | 9.82 | 5.0x | 69 / 92 | 41 / 90 |
| [`dfine-s-coco`](../models/detection.md#dfine) | 54.4 | 16.3 | 3.3x | 85 / 126 | 82 / 122 |
| [`dfine-s-obj2coco`](../models/detection.md#dfine) | 50.8 | 10.2 | 5.0x | 73 / 90 | 72 / 96 |
| [`dfine-x-coco`](../models/detection.md#dfine) | 90.8 | 52.0 | 1.7x | 199 / 236 | 195 / 242 |
| [`dfine-x-obj2coco`](../models/detection.md#dfine) | 87.3 | 37.8 | 2.3x | 195 / 220 | 191 / 228 |
| [`faster-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 156 | 122 | 1.3x | 311 / 400 | 323 / 426 |
| [`grounding-dino-base`](../models/detection.md#grounding_dino) | 965 | 428 | 2.3x | 975 / 1332 | 1055 / 1276 |
| [`grounding-dino-tiny`](../models/detection.md#grounding_dino) | 786 | 311 | 2.5x | 844 / 1118 | 847 / 1074 |
| [`llmdet-base`](../models/detection.md#grounding_dino) | 965 | 428 | 2.3x | 977 / 1334 | 1056 / 1278 |
| [`llmdet-large`](../models/detection.md#grounding_dino) | 3378 | 1251 | 2.7x | 1984 / 2470 | 2040 / 2570 |
| [`llmdet-tiny`](../models/detection.md#grounding_dino) | 794 | 310 | 2.6x | 832 / 1106 | 836 / 1062 |
| [`lw-detr-large-coco`](../models/detection.md#lwdetr) | 49.2 | 43.9 | 1.1x | 166 / 198 | 166 / 242 |
| [`lw-detr-medium-coco`](../models/detection.md#lwdetr) | 42.9 | 29.2 | 1.5x | 102 / 112 | 101 / 156 |
| [`lw-detr-small-coco`](../models/detection.md#lwdetr) | 41.4 | 20.7 | 2.0x | 77 / 116 | 82 / 140 |
| [`lw-detr-tiny-coco`](../models/detection.md#lwdetr) | 32.3 | 11.5 | 2.8x | 57 / 72 | 62 / 96 |
| [`lw-detr-xlarge-coco`](../models/detection.md#lwdetr) | 82.1 | 74.2 | 1.1x | 313 / 344 | 315 / 336 |
| [`mask-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 165 | 123 | 1.3x | 334 / 430 | 335 / 414 |
| [`mm-grounding-dino-base`](../models/detection.md#grounding_dino) | 957 | 427 | 2.2x | 977 / 1334 | 1056 / 1278 |
| [`mm-grounding-dino-large`](../models/detection.md#grounding_dino) | 3396 | 1251 | 2.7x | 1987 / 2476 | 2040 / 2570 |
| [`mm-grounding-dino-tiny`](../models/detection.md#grounding_dino) | 793 (golden fail) | 310 | – | – | 836 / 1062 |
| [`owlv2-b16`](../models/detection.md#owlv2) | 191 | 159 | 1.2x | 409 / 466 | 429 / 480 |
| [`owlv2-l14`](../models/detection.md#owlv2) | 830 | 699 | 1.2x | 1014 / 1194 | 1054 / 1180 |
| [`rf-detr-l-coco`](../models/detection.md#rfdetr) | 52.3 | 29.4 | 1.8x | 130 / 146 | 130 / 194 |
| [`rf-detr-m-coco`](../models/detection.md#rfdetr) | 49.4 | 22.5 | 2.2x | 115 / 134 | 115 / 160 |
| [`rf-detr-n-coco`](../models/detection.md#rfdetr) | 44.5 | 11.3 | 3.9x | 95 / 116 | 95 / 124 |
| [`rf-detr-s-coco`](../models/detection.md#rfdetr) | 48.9 | 17.1 | 2.9x | 107 / 126 | 107 / 134 |
| [`rf-detr-seg-2xl-coco`](../models/detection.md#rfdetr) | 175 | 94.2 | 1.9x | 188 / 348 | 188 / 352 |
| [`rf-detr-seg-l-coco`](../models/detection.md#rfdetr) | 83.5 | 36.5 | 2.3x | 128 / 168 | 128 / 176 |
| [`rf-detr-seg-m-coco`](../models/detection.md#rfdetr) | 74.7 | 29.9 | 2.5x | 119 / 154 | 120 / 162 |
| [`rf-detr-seg-n-coco`](../models/detection.md#rfdetr) | 56.4 | 16.2 | 3.5x | 102 / 124 | 102 / 148 |
| [`rf-detr-seg-s-coco`](../models/detection.md#rfdetr) | 62.4 | 21.3 | 2.9x | 110 / 134 | 109 / 162 |
| [`rf-detr-seg-xl-coco`](../models/detection.md#rfdetr) | 113 | 73.5 | 1.5x | 156 / 220 | 156 / 224 |
| [`rtdetrv2-l-coco`](../models/detection.md#rtdetrv2) | 64.3 | 36.8 | 1.7x | 136 / 170 | 162 / 256 |
| [`rtdetrv2-m-coco`](../models/detection.md#rtdetrv2) | 50.3 | 35.9 | 1.4x | 115 / 146 | 133 / 162 |
| [`rtdetrv2-ms-coco`](../models/detection.md#rtdetrv2) | 52.4 | 30.7 | 1.7x | 125 / 158 | 138 / 202 |
| [`rtdetrv2-s-coco`](../models/detection.md#rtdetrv2) | 39.9 | 29.5 | 1.4x | 105 / 150 | 105 / 126 |
| [`rtdetrv2-x-coco`](../models/detection.md#rtdetrv2) | 85.8 | 57.9 | 1.5x | 213 / 252 | 229 / 272 |
| [`rtdetrv4-l-coco`](../models/detection.md#dfine) | 80.7 | 33.5 | 2.4x | 122 / 140 | 124 / 164 |
| [`rtdetrv4-m-coco`](../models/detection.md#dfine) | 76.3 | 25.3 | 3.0x | 96 / 122 | 100 / 140 |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | 55.6 | 16.2 | 3.4x | 85 / 126 | 82 / 120 |
| [`rtdetrv4-x-coco`](../models/detection.md#dfine) | 97.3 | 53.0 | 1.8x | 199 / 236 | 195 / 242 |
| [`rtmdet-l-coco`](../models/detection.md#rtmdet) | 52.0 | 41.9 | 1.2x | 160 / 198 | 143 / 190 |
| [`rtmdet-m-coco`](../models/detection.md#rtmdet) | 38.2 | 28.5 | 1.3x | 93 / 112 | 76 / 110 |
| [`rtmdet-m-person`](../models/detection.md#rtmdet) | 36.2 | 26.9 | 1.3x | 93 / 112 | 76 / 108 |
| [`rtmdet-nano-person`](../models/detection.md#rtmdet) | 37.0 | 6.07 | 6.1x | 9 / 22 | 9 / 46 |
| [`rtmdet-s-coco`](../models/detection.md#rtmdet) | 30.4 | 15.8 | 1.9x | 49 / 82 | 40 / 114 |
| [`rtmdet-tiny-coco`](../models/detection.md#rtmdet) | 28.2 | 10.8 | 2.6x | 36 / 56 | 33 / 82 |
| [`rtmdet-x-coco`](../models/detection.md#rtmdet) | 86.9 | 73.5 | 1.2x | 261 / 304 | 237 / 330 |
| [`tatr-detection`](../models/detection.md#table_transformer) | 21.0 | 10.9 | 1.9x | 96 / 144 | 84 / 104 |
| [`tatr-structure`](../models/detection.md#table_transformer) | 28.2 | 16.0 | 1.8x | 112 / 166 | 94 / 124 |
| [`tatr-structure-v1.1`](../models/detection.md#table_transformer) | 28.3 | 16.1 | 1.8x | 112 / 166 | 94 / 124 |
| [`yolox-l`](../models/detection.md#yolox) | 43.9 | 38.5 | 1.1x | 152 / 184 | 143 / 168 |
| [`yolox-m`](../models/detection.md#yolox) | 31.2 | 23.6 | 1.3x | 88 / 112 | 78 / 112 |
| [`yolox-s`](../models/detection.md#yolox) | 25.7 | 13.8 | 1.9x | 47 / 60 | 41 / 110 |
| [`yolox-tiny`](../models/detection.md#yolox) | 25.8 | 6.32 | 4.1x | 22 / 36 | 27 / 80 |
| [`yolox-x`](../models/detection.md#yolox) | 72.0 | 64.3 | 1.1x | 252 / 288 | 237 / 306 |

## Ocr

### Ocr, synthetic, 32x128

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`parseq`](../models/ocr.md#parseq) | 38.6 | 7.51 | 5.1x | 60 / 80 | 60 / 128 |
| [`parseq-tiny`](../models/ocr.md#parseq) | 38.1 | 5.03 | 7.6x | 23 / 34 | 23 / 78 |

### Ocr, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ppocrv5-mobile`](../models/ocr.md#ppocrv5) | 784 | 259 | 3.0x | 280 / 528 | 210 / 472 |
| [`ppocrv5-server`](../models/ocr.md#ppocrv5) | 1729 | 728 | 2.4x | 533 / 816 | 456 / 1160 |
| [`ppocrv6-medium`](../models/ocr.md#ppocrv6) | 1486 | 665 | 2.2x | 642 / 914 | 329 / 466 |
| [`ppocrv6-small`](../models/ocr.md#ppocrv6) | 710 | 259 | 2.7x | 271 / 560 | 149 / 386 |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | 347 | 109 | 3.2x | 239 / 328 | 105 / 162 |

## Vision language

### Vision language, synthetic, 480x640

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`florence-2-base`](../models/vision_language.md#florence2) | 536 | 140 | 3.8x | 621 / 646 | 569 / 652 |
| [`florence-2-base-ft`](../models/vision_language.md#florence2) | 520 | 138 | 3.8x | 621 / 646 | 570 / 650 |
| [`florence-2-large`](../models/vision_language.md#florence2) | 956 | 367 | 2.6x | 1822 / 1834 | 1715 / 1778 |
| [`florence-2-large-ft`](../models/vision_language.md#florence2) | 1013 | 375 | 2.7x | 1810 / 1834 | 1703 / 1772 |

## Pose

### Pose, face photo (mediapipe-assets portrait.jpg), 256x256

| model | time (ms): portable fp16 | peak memory (MiB, allocated / reserved, fastest dtype): portable |
|---|---|---|
| [`mediapipe-face-landmarker`](../models/pose.md#mediapipe_face) | 8.88 | 7 / 54 |

### Pose, synthetic, 256x256

| model | time (ms): kernels fp32 |
|---|---|
| [`mediapipe-face-landmarker`](../models/pose.md#mediapipe_face) | unsupported |

Note: the card has no kernels mode.

### Pose, synthetic, 335x500

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`sapiens2-pose-0.4b`](../models/pose.md#sapiens2_pose) | 2538 | 1479 | 1.7x | 1384 / 2040 | 1232 / 1616 |
| [`sapiens2-pose-1b`](../models/pose.md#sapiens2_pose) | OOM | 4245 | – | – | 3464 / 4174 |

### Pose, synthetic, 360x640

| model | time (ms): portable fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`gem-x-body`](../models/pose.md#gemx) | OOM | 354 | – | – | 2049 / 2126 |
| [`nlf-l`](../models/pose.md#nlf) | 266 | 116 | 2.3x | 580 / 688 | 286 / 400 |

### Pose, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|
| [`gnm-landmarks-s`](../models/pose.md#gnm_landmarks) | – | 50.5 | 30.6 | 1.7x | 220 / 242 | 152 / 204 |
| [`sam-3d-body-dinov3-h`](../models/pose.md#sam3dbody) | OOM | – | 3188 | – | – | 2305 / 2652 |

### Pose, hand photo (mediapipe-assets woman_hands.jpg, two hands), 640x960

| model | time (ms): portable fp16 | peak memory (MiB, allocated / reserved, fastest dtype): portable |
|---|---|---|
| [`mediapipe-hand-landmarker`](../models/pose.md#mediapipe_hand) | 12.7 | 43 / 86 |

### Pose, synthetic, 640x960

| model | time (ms): kernels fp32 |
|---|---|
| [`mediapipe-hand-landmarker`](../models/pose.md#mediapipe_hand) | unsupported |

Note: the card has no kernels mode.

### Pose, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`dwpose-l`](../models/pose.md#rtmpose) | 59.9 | 41.5 | 1.4x | 179 / 230 | 161 / 204 |
| [`dwpose-l-384`](../models/pose.md#rtmpose) | 126 | 87.3 | 1.4x | 279 / 400 | 241 / 330 |
| [`dwpose-m`](../models/pose.md#rtmpose) | 44.5 | 29.1 | 1.5x | 130 / 176 | 122 / 156 |
| [`dwpose-s`](../models/pose.md#rtmpose) | 28.6 | 16.1 | 1.8x | 96 / 132 | 95 / 122 |
| [`dwpose-t`](../models/pose.md#rtmpose) | 25.6 | 15.4 | 1.7x | 81 / 118 | 85 / 112 |
| [`hrnet-w32`](../models/pose.md#hrnet) | 117 | 59.7 | 2.0x | 196 / 240 | 161 / 224 |
| [`hrnet-w32-384`](../models/pose.md#hrnet) | 254 | 130 | 2.0x | 342 / 404 | 262 / 404 |
| [`hrnet-w48`](../models/pose.md#hrnet) | 187 | 104 | 1.8x | 263 / 304 | 228 / 294 |
| [`hrnet-w48-384`](../models/pose.md#hrnet) | 404 | 224 | 1.8x | 408 / 466 | 328 / 440 |
| [`retinaface-mobilenet0.25`](../models/pose.md#retinaface) | 21.0 | 15.9 | 1.3x | 86 / 106 | 106 / 126 |
| [`retinaface-resnet50`](../models/pose.md#retinaface) | 152 | 79.1 | 1.9x | 411 / 456 | 384 / 476 |
| [`rf-detr-keypoint-preview`](../models/pose.md#rfdetr_keypoint) | 71.8 | 46.1 | 1.6x | 153 / 194 | 153 / 218 |
| [`rtmo-l`](../models/pose.md#rtmo) | 48.3 | 39.6 | 1.2x | 186 / 216 | 161 / 186 |
| [`rtmo-m`](../models/pose.md#rtmo) | 45.9 (golden fail) | 34.4 | – | – | 119 / 168 |
| [`rtmo-s`](../models/pose.md#rtmo) | 32.1 | 10.6 | 3.0x | 119 / 142 | 80 / 130 |
| [`rtmo-t`](../models/pose.md#rtmo) | 31.6 (golden fail) | 6.65 (golden fail) | – | – | – |
| [`rtmpose-l`](../models/pose.md#rtmpose) | 56.4 | 39.1 | 1.4x | 166 / 228 | 153 / 210 |
| [`rtmpose-l-384`](../models/pose.md#rtmpose) | 121 | 81.7 | 1.5x | 267 / 428 | 231 / 336 |
| [`rtmpose-l-halpe26`](../models/pose.md#rtmpose) | 56.4 | 39.2 | 1.4x | 168 / 228 | 152 / 210 |
| [`rtmpose-l-halpe26-384`](../models/pose.md#rtmpose) | 121 | 81.7 | 1.5x | 269 / 376 | 231 / 338 |
| [`rtmpose-m`](../models/pose.md#rtmpose) | 41.6 | 22.2 | 1.9x | 129 / 178 | 121 / 198 |
| [`rtmpose-m-384`](../models/pose.md#rtmpose) | 85.7 | 44.2 | 1.9x | 200 / 234 | 179 / 254 |
| [`rtmpose-m-ap10k`](../models/pose.md#rtmpose) | 53.0 | 27.4 | 1.9x | 150 / 220 | 142 / 198 |
| [`rtmpose-m-face6`](../models/pose.md#rtmpose) | 55.9 | 37.5 | 1.5x | 151 / 196 | 139 / 172 |
| [`rtmpose-m-halpe26`](../models/pose.md#rtmpose) | 41.4 | 22.3 | 1.9x | 130 / 178 | 121 / 196 |
| [`rtmpose-m-halpe26-384`](../models/pose.md#rtmpose) | 85.8 | 44.3 | 1.9x | 201 / 234 | 179 / 254 |
| [`rtmpose-m-hand5`](../models/pose.md#rtmpose) | 53.0 | 27.5 | 1.9x | 151 / 220 | 142 / 198 |
| [`rtmpose-s`](../models/pose.md#rtmpose) | 26.1 | 14.0 | 1.9x | 90 / 122 | 88 / 120 |
| [`rtmpose-s-face6`](../models/pose.md#rtmpose) | 35.1 (golden fail) | 19.9 | – | – | 107 / 146 |
| [`rtmpose-s-halpe26`](../models/pose.md#rtmpose) | 26.1 | 14.3 | 1.8x | 91 / 110 | 90 / 108 |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 23.1 | 13.5 | 1.7x | 77 / 94 | 82 / 94 |
| [`rtmpose-t-face6`](../models/pose.md#rtmpose) | 31.1 | 18.7 | 1.7x | 94 / 112 | 98 / 118 |
| [`rtmpose-t-halpe26`](../models/pose.md#rtmpose) | 23.6 | 13.7 | 1.7x | 78 / 94 | 82 / 94 |
| [`rtmpose-x-halpe26-384`](../models/pose.md#rtmpose) | 201 | 154 (golden fail) | – | 350 / 462 | – |
| [`rtmw-l`](../models/pose.md#rtmpose) | 112 | 64.2 | 1.7x | 224 / 324 | 208 / 264 |
| [`rtmw-l-384`](../models/pose.md#rtmpose) | 220 (golden fail) | 138 | – | – | 287 / 372 |
| [`rtmw-m`](../models/pose.md#rtmpose) | 77.5 (golden fail) | 43.8 | – | – | 149 / 202 |
| [`rtmw-x`](../models/pose.md#rtmpose) | 167 | 107 (golden fail) | – | 307 / 440 | – |
| [`rtmw-x-384`](../models/pose.md#rtmpose) | 336 | 230 | 1.5x | 430 / 718 | 410 / 468 |
| [`vitpose-base`](../models/pose.md#vitpose) | 107 | 86.6 | 1.2x | 283 / 366 | 302 / 372 |
| [`vitpose-base-simple`](../models/pose.md#vitpose) | 118 | 79.6 | 1.5x | 298 / 372 | 296 / 318 |
| [`vitpose-plus-base`](../models/pose.md#vitpose) | 109 | 85.0 | 1.3x | 283 / 366 | 302 / 372 |
| [`vitpose-plus-huge`](../models/pose.md#vitpose) | OOM | 450 | – | – | 1390 / 1538 |
| [`vitpose-plus-large`](../models/pose.md#vitpose) | 284 | 244 | 1.2x | 715 / 778 | 738 / 796 |
| [`vitpose-plus-small`](../models/pose.md#vitpose) | 50.2 | 38.0 | 1.3x | 142 / 190 | 152 / 190 |
| [`yunet-n`](../models/pose.md#yunet) | 27.9 | 14.6 | 1.9x | 96 / 114 | 80 / 86 |
| [`yunet-s`](../models/pose.md#yunet) | 24.0 | 12.1 | 2.0x | 96 / 114 | 80 / 86 |

## Features

### Features, synthetic, 224x224

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bioclip`](../models/features.md#bioclip) | 14.9 | 8.16 | 1.8x | 191 / 368 | 187 / 216 |
| [`bioclip-2`](../models/features.md#bioclip) | 33.0 | 32.3 | 1.0x | 600 / 706 | 600 / 630 |
| [`c-radio-v3-b`](../models/features.md#c_radio) | 14.8 | 8.48 | 1.7x | 223 / 396 | 220 / 256 |
| [`c-radio-v3-g`](../models/features.md#c_radio) | 76.8 | 71.0 | 1.1x | 2277 / 2604 | 2266 / 2370 |
| [`c-radio-v3-h`](../models/features.md#c_radio) | 43.5 | 43.9 | 1.0x | 1308 / 1540 | 1286 / 1422 |
| [`c-radio-v3-l`](../models/features.md#c_radio) | 28.2 | 22.9 | 1.2x | 647 / 768 | 646 / 708 |
| [`c-radio-v4-h`](../models/features.md#c_radio) | 47.4 | 47.8 | 1.0x | 1308 / 1540 | 1286 / 1422 |
| [`c-radio-v4-so400m`](../models/features.md#c_radio) | 33.3 | 33.5 | 1.0x | 879 / 1076 | 872 / 920 |
| [`clip-b16-laion2b`](../models/features.md#clip) | 14.5 | 8.35 | 1.7x | 191 / 368 | 187 / 216 |
| [`clip-b16-openai`](../models/features.md#clip) | 15.5 | 8.29 | 1.9x | 193 / 368 | 187 / 236 |
| [`clip-h14-378-dfn5b`](../models/features.md#clip) | 69.7 | 55.8 | 1.2x | 1252 / 1436 | 1229 / 1360 |
| [`clip-h14-dfn5b`](../models/features.md#clip) | 69.0 | 55.3 | 1.2x | 1253 / 1540 | 1228 / 1342 |
| [`clip-h14-laion2b`](../models/features.md#clip) | 64.6 | 55.5 | 1.2x | 1251 / 1540 | 1227 / 1344 |
| [`clip-l14-336-openai`](../models/features.md#clip) | 36.5 | 29.1 | 1.3x | 602 / 704 | 601 / 670 |
| [`clip-l14-datacompxl`](../models/features.md#clip) | 33.5 | 31.9 | 1.0x | 600 / 706 | 600 / 630 |
| [`clip-l14-dfn2b`](../models/features.md#clip) | 35.3 | 33.1 | 1.1x | 602 / 706 | 600 / 646 |
| [`clip-l14-laion2b`](../models/features.md#clip) | 32.7 | 30.1 | 1.1x | 600 / 706 | 600 / 630 |
| [`clip-l14-openai`](../models/features.md#clip) | 36.0 | 30.0 | 1.2x | 602 / 706 | 600 / 646 |
| [`convnext_base.fb_in22k`](../models/features.md#convnext_features) | 28.1 | 10.6 | 2.7x | 187 / 272 | 190 / 220 |
| [`convnext_large.fb_in22k`](../models/features.md#convnext_features) | 27.5 | 20.1 | 1.4x | 405 / 450 | 403 / 444 |
| [`convnext_small.fb_in22k`](../models/features.md#convnext_features) | 28.4 | 8.49 | 3.4x | 121 / 232 | 115 / 158 |
| [`convnext_tiny.fb_in22k`](../models/features.md#convnext_features) | 15.4 | 5.36 | 2.9x | 75 / 130 | 71 / 116 |
| [`dinov2-vitb14`](../models/features.md#dinov2) | 15.5 | 10.7 | 1.5x | 188 / 208 | 192 / 232 |
| [`dinov2-vitb14-reg`](../models/features.md#dinov2) | 13.9 | 10.6 | 1.3x | 189 / 208 | 192 / 232 |
| [`dinov2-vitg14`](../models/features.md#dinov2) | 122 | 109 | 1.1x | 2212 / 2354 | 2214 / 2356 |
| [`dinov2-vitg14-reg`](../models/features.md#dinov2) | 117 | 109 | 1.1x | 2215 / 2354 | 2214 / 2356 |
| [`dinov2-vitl14`](../models/features.md#dinov2) | 38.2 | 29.9 | 1.3x | 600 / 626 | 606 / 628 |
| [`dinov2-vitl14-reg`](../models/features.md#dinov2) | 35.2 | 30.2 | 1.2x | 603 / 648 | 606 / 628 |
| [`dinov2-vits14`](../models/features.md#dinov2) | 13.2 | 4.71 | 2.8x | 56 / 60 | 58 / 84 |
| [`dinov2-vits14-reg`](../models/features.md#dinov2) | 13.6 | 4.73 | 2.9x | 57 / 60 | 58 / 84 |
| [`dinov3-convnext-base`](../models/features.md#dinov3_convnext) | 26.6 | 15.0 | 1.8x | 187 / 194 | 191 / 222 |
| [`dinov3-convnext-large`](../models/features.md#dinov3_convnext) | 27.6 | 21.4 | 1.3x | 398 / 440 | 405 / 444 |
| [`dinov3-convnext-small`](../models/features.md#dinov3_convnext) | 26.0 | 12.5 | 2.1x | 113 / 130 | 115 / 156 |
| [`dinov3-convnext-tiny`](../models/features.md#dinov3_convnext) | 13.9 | 6.25 | 2.2x | 70 / 90 | 71 / 114 |
| [`dinov3-vitb16`](../models/features.md#dinov3) | 19.3 | 10.6 | 1.8x | 185 / 208 | 173 / 210 |
| [`dinov3-vith16plus`](../models/features.md#dinov3) | 70.4 | 57.0 | 1.2x | 1656 / 1748 | 1652 / 1750 |
| [`dinov3-vitl16`](../models/features.md#dinov3) | 34.1 | 23.0 | 1.5x | 594 / 628 | 592 / 652 |
| [`dinov3-vits16`](../models/features.md#dinov3) | 16.6 | 3.92 | 4.2x | 54 / 68 | 44 / 62 |
| [`pe-core-b16-224`](../models/features.md#perception_encoder) | 22.6 | 17.6 | 1.3x | 208 / 348 | 202 / 208 |
| [`pe-core-l14-336`](../models/features.md#perception_encoder) | 43.4 | 32.7 | 1.3x | 627 / 706 | 627 / 650 |
| [`pe-core-s16-384`](../models/features.md#perception_encoder) | 22.2 | 4.50 (golden fail) | – | 60 / 124 | – |
| [`pe-core-t16-384`](../models/features.md#perception_encoder) | 4.00 | 3.23 | 1.2x | 34 / 60 | 24 / 40 |
| [`pe-spatial-b16-512`](../models/features.md#perception_encoder) | 21.1 | 8.59 | 2.5x | 192 / 348 | 188 / 232 |
| [`pe-spatial-g14-448`](../models/features.md#perception_encoder) | – | 122 | – | – | 3561 / 3856 |
| [`pe-spatial-l14-448`](../models/features.md#perception_encoder) | 42.8 | 31.8 | 1.3x | 602 / 706 | 602 / 630 |
| [`pe-spatial-s16-512`](../models/features.md#perception_encoder) | 22.7 | 4.36 | 5.2x | 56 / 122 | 56 / 88 |
| [`pe-spatial-t16-512`](../models/features.md#perception_encoder) | 21.9 | 2.87 | 7.6x | 23 / 42 | 23 / 42 |
| [`siglip2-b16-256`](../models/features.md#siglip2) | 16.0 | 8.42 | 1.9x | 205 / 368 | 200 / 232 |
| [`siglip2-b16-512`](../models/features.md#siglip2) | 15.8 | 8.41 | 1.9x | 206 / 346 | 201 / 232 |
| [`siglip2-g16-256`](../models/features.md#siglip2) | 75.7 | 69.1 | 1.1x | 2241 / 2328 | 2241 / 2330 |
| [`siglip2-g16-384`](../models/features.md#siglip2) | 75.2 | 69.3 | 1.1x | 2242 / 2328 | 2243 / 2328 |
| [`siglip2-l16-256`](../models/features.md#siglip2) | 28.0 | 22.7 | 1.2x | 620 / 724 | 621 / 674 |
| [`siglip2-l16-512`](../models/features.md#siglip2) | 26.6 | 22.6 | 1.2x | 624 / 720 | 623 / 674 |
| [`siglip2-so400m14-224`](../models/features.md#siglip2) | 35.6 | 36.4 | 1.0x | 855 / 1034 | 847 / 870 |
| [`siglip2-so400m14-378`](../models/features.md#siglip2) | 35.9 | 36.5 | 1.0x | 856 / 1052 | 848 / 870 |
| [`siglip2-so400m16-256`](../models/features.md#siglip2) | 33.2 | 32.2 | 1.0x | 853 / 1052 | 846 / 894 |
| [`siglip2-so400m16-512`](../models/features.md#siglip2) | 33.3 | 32.2 | 1.0x | 856 / 1032 | 847 / 894 |
| [`tipsv2-b14`](../models/features.md#tipsv2) | 13.4 | 10.8 | 1.2x | 187 / 206 | 190 / 232 |
| [`tipsv2-l14`](../models/features.md#tipsv2) | 33.5 | 30.4 | 1.1x | 599 / 626 | 602 / 628 |
| [`vjepa2-vitg-fpc64-256`](../models/features.md#vjepa2) | 82.8 | 99.9 | 0.8x | 1964 / 2122 | 1960 / 2122 |
| [`vjepa2-vitl-fpc64-256`](../models/features.md#vjepa2) | 41.9 | 32.1 | 1.3x | 599 / 628 | 595 / 628 |

## Retrieval

### Retrieval, synthetic, 480x640

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bioclip-2-text`](../models/retrieval.md#image_text) | 36.9 | 32.7 | 1.1x | 843 / 864 | 846 / 958 |
| [`bioclip-text`](../models/retrieval.md#image_text) | 19.3 | 15.3 | 1.3x | 313 / 342 | 310 / 362 |
| [`boq-dinov2`](../models/retrieval.md#boq) | 31.1 | 19.7 (golden fail) | – | 215 / 234 | – |
| [`clip-b16-openai-text`](../models/retrieval.md#image_text) | 19.2 | 9.41 | 2.0x | 313 / 342 | 309 / 386 |
| [`clip-b32-openai-text`](../models/retrieval.md#image_text) | 19.4 | 7.48 | 2.6x | 318 / 342 | 311 / 384 |
| [`clip-l14-openai-text`](../models/retrieval.md#image_text) | 36.2 | 31.7 | 1.1x | 845 / 864 | 846 / 958 |
| [`lvface-b`](../models/retrieval.md#lvface) | 28.4 | 8.98 | 3.2x | 233 / 250 | 234 / 274 |
| [`lvface-l`](../models/retrieval.md#lvface) | 30.5 | 15.5 | 2.0x | 517 / 530 | 518 / 554 |
| [`lvface-s`](../models/retrieval.md#lvface) | 16.2 | 5.79 | 2.8x | 160 / 184 | 161 / 188 |
| [`lvface-t`](../models/retrieval.md#lvface) | 16.0 | 3.04 | 5.3x | 50 / 60 | 51 / 84 |
| [`megaloc`](../models/retrieval.md#megaloc) | 32.8 | 21.6 | 1.5x | 468 / 480 | 470 / 482 |
| [`siglip2-b16-256-text`](../models/retrieval.md#image_text) | 21.0 | 17.4 | 1.2x | 751 / 764 | 748 / 802 |
| [`siglip2-l16-256-text`](../models/retrieval.md#image_text) | 40.1 | 31.4 | 1.3x | 1702 / 1728 | 1704 / 1804 |

## Calibration

### Calibration, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anycalib-pinhole`](../models/calibration.md#anycalib) | 227 | 128 | 1.8x | 685 / 726 | 688 / 776 |
| [`geocalib-pinhole`](../models/calibration.md#geocalib) | 326 | 213 | 1.5x | 298 / 386 | 261 / 454 |

## Multiview

### Multiview, synthetic, 256x448

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`resplat-small-dl3dv`](../models/multiview.md#resplat) | 10131 | 1972 | 5.1x | 876 / 1548 | 926 / 1838 |

### Multiview, synthetic, 336x518

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anysplat`](../models/multiview.md#anysplat) | OOM | OOM | – | – | – |
| [`depthsplat-small-re10k`](../models/multiview.md#depthsplat) | 929 | 579 | 1.6x | 747 / 1196 | 546 / 1190 |
| [`mapanything-apache`](../models/multiview.md#mapanything) | 3400 | 3246 | 1.0x | 3253 / 3934 | 3153 / 3786 |
| [`pi3`](../models/multiview.md#pi3) | 4992 | 4199 | 1.2x | 2188 / 2398 | 2196 / 2462 |
| [`vggt-1b`](../models/multiview.md#vggt) | 4127 | 3447 | 1.2x | 3486 / 4210 | 3679 / 4318 |
| [`vggt-omega-1b-512`](../models/multiview.md#vggt_omega) | 4644 | 2993 | 1.6x | 3116 / 3456 | 2958 / 3070 |

### Multiview, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`triposr`](../models/multiview.md#triposr) | 1842 | 674 | 2.7x | 1603 / 1884 | 1027 / 1130 |

### Multiview, synthetic, 448x672

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`mvsanywhere`](../models/multiview.md#mvsanywhere) | 954 | 737 | 1.3x | 710 / 984 | 629 / 742 |

### Multiview, synthetic, 480x640

| model | time (ms): portable fp16 | kernels fp16 |
|---|---|---|
| [`lingbot-map`](../models/multiview.md#lingbot_map) | OOM | 3772 (golden fail) |

### Multiview, synthetic, 1536x1024

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`patchmatchnet`](../models/multiview.md#patchmatchnet) | 2126 | 242 | 8.8x | 1017 / 1480 | 654 / 704 |

### Multiview, synthetic, 8x512x640

| model | time (ms): portable fp16 | portable bf16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`da3-small-multiview`](../models/multiview.md#depth_anything_3_multiview) | 375 | – | – | 257 | 1.5x | 372 / 404 | 381 / 444 |
| [`mvsplat-re10k`](../models/multiview.md#mvsplat) | 1096 | – | – | 470 | 2.3x | 1197 / 1412 | 806 / 890 |
| [`pi3x`](../models/multiview.md#pi3x) | – | OOM | unsupported | – | – | – | – |
| [`resplat-base-re10k`](../models/multiview.md#resplat) | OOM | – | – | 6008 | – | – | 2981 / 3444 |

Note: the card has no kernels mode.

## Flow

### Flow, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`flowformer-small-chairs`](../models/flow.md#flowformer) | 77061 | – | 6957 | – | 11.1x | 1679 / 4486 | 1184 / 1800 |
| [`flowformer-small-sintel`](../models/flow.md#flowformer) | 34775 | – | 6953 | – | 5.0x | 1527 / 3464 | 1184 / 1800 |
| [`flowformer-small-things`](../models/flow.md#flowformer) | 34786 | – | 6963 | – | 5.0x | 1527 / 3464 | 1184 / 1800 |
| [`flowseek-t`](../models/flow.md#flowseek) | – | 2303 | – | 1249 | 1.8x | 2132 / 2674 | 744 / 1216 |
| [`flowseek-t-things`](../models/flow.md#flowseek) | – | 2306 | – | 1255 | 1.8x | 2132 / 2674 | 744 / 1216 |
| [`flowseek-t-things-notartan`](../models/flow.md#flowseek) | – | 2306 | – | 1250 | 1.8x | 2132 / 2674 | 744 / 1216 |
| [`gmflow-scale1-mixdata`](../models/flow.md#gmflow) | – | 2453 | – | 1169 | 2.1x | 1935 / 2538 | 556 / 650 |
| [`gmflow-scale1-things`](../models/flow.md#gmflow) | – | 2452 | – | 1168 | 2.1x | 1935 / 2538 | 556 / 650 |
| [`gmflow-scale2-mixdata`](../models/flow.md#gmflow) | – | 5547 | – | 2202 | 2.5x | 2815 / 3558 | 1251 / 1362 |
| [`gmflow-scale2-regrefine6-kitti`](../models/flow.md#gmflow) | – | 9839 | – | 2875 | 3.4x | 2952 / 3566 | 1265 / 1374 |
| [`gmflow-scale2-regrefine6-mixdata`](../models/flow.md#gmflow) | – | 9841 | – | 2875 | 3.4x | 2952 / 3566 | 1265 / 1374 |
| [`gmflow-scale2-regrefine6-sintelft`](../models/flow.md#gmflow) | – | 9841 | – | 2876 | 3.4x | 2952 / 3566 | 1265 / 1374 |
| [`gmflow-scale2-regrefine6-things`](../models/flow.md#gmflow) | – | 9846 | – | 2874 | 3.4x | 2952 / 3566 | 1265 / 1374 |
| [`gmflow-scale2-sintel`](../models/flow.md#gmflow) | – | 5547 | – | 2202 | 2.5x | 2815 / 3558 | 1251 / 1362 |
| [`gmflow-scale2-things`](../models/flow.md#gmflow) | – | 5548 | – | 2202 | 2.5x | 2815 / 3558 | 1251 / 1362 |
| [`megaflow`](../models/flow.md#megaflow) | – | 7455 | – | 4381 | 1.7x | 2609 / 3020 | 2619 / 2890 |
| [`memflow`](../models/flow.md#memflow) | – | 7811 | – | 1562 | 5.0x | 2026 / 2074 | 1341 / 1460 |
| [`memflow-kitti`](../models/flow.md#memflow) | – | 7810 | – | 1561 | 5.0x | 2026 / 2074 | 1341 / 1460 |
| [`memflow-sintel`](../models/flow.md#memflow) | – | 7812 | – | 1562 | 5.0x | 2026 / 2074 | 1341 / 1460 |
| [`memfof`](../models/flow.md#memfof) | – | 2253 | – | 1375 | 1.6x | 1546 / 1962 | 732 / 960 |
| [`memfof-kitti`](../models/flow.md#memfof) | – | OOM | – | 6068 | – | – | 3255 / 3538 |
| [`memfof-sintel`](../models/flow.md#memfof) | – | OOM | – | 6955 | – | – | 3798 / 4034 |
| [`memfof-spring`](../models/flow.md#memfof) | – | 2259 | – | 1361 | 1.7x | 1546 / 1962 | 732 / 960 |
| [`neuflow-v2`](../models/flow.md#neuflow_v2) | – | 397 | – | 185 | 2.2x | 2286 / 2336 | 278 / 318 |
| [`neuflow-v2-sintel`](../models/flow.md#neuflow_v2) | – | 416 | – | 296 | 1.4x | 2307 / 2674 | 468 / 608 |
| [`neuflow-v2-things`](../models/flow.md#neuflow_v2) | – | 415 | – | 297 | 1.4x | 2307 / 2674 | 468 / 608 |
| [`raft-large`](../models/flow.md#raft) | – | 2948 | – | 460 | 6.4x | 1935 / 2030 | 328 / 372 |
| [`raft-large-kitti`](../models/flow.md#raft) | – | 2948 | – | 459 | 6.4x | 1935 / 2030 | 328 / 372 |
| [`raft-large-things`](../models/flow.md#raft) | – | 2950 | – | 460 | 6.4x | 1935 / 2030 | 328 / 372 |
| [`raft-small`](../models/flow.md#raft) | – | 1386 | – | 236 | 5.9x | 1787 / 1964 | 208 / 220 |
| [`recover-cx`](../models/flow.md#recover) | – | 710 | – | 478 | 1.5x | 716 / 1000 | 575 / 690 |
| [`recover-mn`](../models/flow.md#recover) | – | 338 | – | 201 | 1.7x | 526 / 902 | 293 / 440 |
| [`recover-rn`](../models/flow.md#recover) | – | 409 | – | 268 | 1.5x | 537 / 884 | 408 / 500 |
| [`sea-raft-m`](../models/flow.md#sea_raft) | – | 1594 | – | 513 | 3.1x | 2004 / 2590 | 335 / 398 |
| [`sea-raft-m-kitti`](../models/flow.md#sea_raft) | – | 1594 | – | 513 | 3.1x | 2004 / 2588 | 335 / 398 |
| [`sea-raft-m-spring`](../models/flow.md#sea_raft) | – | 300 | – | 140 | 2.1x | 567 / 694 | 149 / 174 |
| [`sea-raft-m-things`](../models/flow.md#sea_raft) | – | 1594 | – | 513 | 3.1x | 2004 / 2588 | 335 / 398 |
| [`sea-raft-s`](../models/flow.md#sea_raft) | – | 1339 | – | 356 | 3.8x | 1963 / 2544 | 314 / 376 |
| [`sea-raft-s-kitti`](../models/flow.md#sea_raft) | – | 1339 | – | 355 | 3.8x | 1963 / 2544 | 314 / 376 |
| [`sea-raft-s-spring`](../models/flow.md#sea_raft) | – | 235 | – | 98.7 | 2.4x | 525 / 672 | 128 / 152 |
| [`waft-a1`](../models/flow.md#waft) | – | 4128 | – | 2749 | 1.5x | 1814 / 2944 | 1211 / 2414 |
| [`waft-a1-kitti`](../models/flow.md#waft) | – | 4133 | – | 2751 | 1.5x | 1814 / 2944 | 1211 / 2414 |
| [`waft-a1-sintel`](../models/flow.md#waft) | – | 4129 | – | 2752 | 1.5x | 1814 / 2526 | 1211 / 2414 |

## Matching

### Matching, synthetic, 768x1024

| model | time (ms): portable fp32 | portable fp16 | portable bf16 | kernels fp32 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| [`aliked-flexglue`](../models/matching.md#flexglue) | – | 870 | – | – | 658 | – | 1.3x | 1404 / 1496 | 517 / 754 |
| [`aliked-lightglue`](../models/matching.md#lightglue) | 249 | – | – | – | 42.1 | – | 5.9x | 1277 / 1408 | 210 / 242 |
| [`dedode-v2-b`](../models/matching.md#dedode) | – | 1812 | – | – | 1248 (golden fail) | – | – | 1143 / 2208 | – |
| [`dedode-v2-g`](../models/matching.md#dedode) | – | 2638 | – | – | 2076 | – | 1.3x | 1742 / 2218 | 1546 / 2192 |
| [`disk-lightglue`](../models/matching.md#lightglue) | 536 | – | – | – | 263 | – | 2.0x | 1929 / 2602 | 512 / 588 |
| [`loftr-indoor`](../models/matching.md#loftr) | – | 722 | – | – | 476 | – | 1.5x | 717 / 1416 | 628 / 900 |
| [`loftr-outdoor`](../models/matching.md#loftr) | – | 716 | – | – | 319 | – | 2.2x | 711 / 804 | 583 / 646 |
| [`loma-b`](../models/matching.md#loma) | – | – | 2107 | – | 1587 | – | 1.3x | 1523 / 2420 | 1121 / 1396 |
| [`loma-b128`](../models/matching.md#loma) | – | – | 1191 | – | 728 | – | 1.6x | 857 / 1222 | 463 / 796 |
| [`loma-b64`](../models/matching.md#loma) | – | – | 1050 | – | 665 | – | 1.6x | 834 / 1180 | 450 / 662 |
| [`loma-g`](../models/matching.md#loma) | – | – | 2389 | – | 1834 | – | 1.3x | 2200 / 2820 | 1460 / 1668 |
| [`loma-l`](../models/matching.md#loma) | – | – | 2174 | – | 1604 | – | 1.4x | 1664 / 2250 | 1194 / 1482 |
| [`loma-r`](../models/matching.md#loma) | – | – | 2116 | – | 1542 | – | 1.4x | 1523 / 2420 | 1121 / 1396 |
| [`romav1`](../models/matching.md#romav1) | – | 2959 | – | – | 1563 | – | 1.9x | 1586 / 2006 | 1486 / 1786 |
| [`romav2`](../models/matching.md#romav2) | – | – | 4523 | – | – | 2296 | 2.0x | 1982 / 2696 | 1578 / 2352 |
| [`xfeat`](../models/matching.md#xfeat) | 69.3 | – | – | 44.5 | – | – | 1.6x | 121 / 148 | 98 / 148 |
| [`xfeat-lighterglue`](../models/matching.md#xfeat) | 163 | – | – | 103 | – | – | 1.6x | 425 / 480 | 113 / 146 |

## Tracking

### Tracking, synthetic, 480x854

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`alltracker`](../models/tracking.md#alltracker) | 2737 | 2007 | 1.4x | 846 / 1514 | 979 / 1506 |
| [`alltracker-tiny`](../models/tracking.md#alltracker) | 2346 | 810 | 2.9x | 782 / 896 | 718 / 756 |
| [`bootstapir`](../models/tracking.md#tapir) | 2153 | 1025 | 2.1x | 484 / 708 | 485 / 698 |
| [`cotracker3-offline`](../models/tracking.md#cotracker) | 1151 | 740 | 1.6x | 732 / 986 | 644 / 880 |
| [`cotracker3-online`](../models/tracking.md#cotracker) | 1312 | 858 | 1.5x | 732 / 990 | 643 / 880 |
| [`locotrack-b`](../models/tracking.md#locotrack) | 1480 | 423 | 3.5x | 515 / 698 | 389 / 638 |
| [`locotrack-s`](../models/tracking.md#locotrack) | 1173 | 271 | 4.3x | 503 / 684 | 370 / 628 |
| [`tapir`](../models/tracking.md#tapir) | 1767 | 849 | 2.1x | 434 / 590 | 434 / 578 |
| [`tapnext`](../models/tracking.md#tapnext) | 4005 | 2738 | 1.5x | 1055 / 1112 | 785 / 844 |
| [`tapnext-pp`](../models/tracking.md#tapnext) | 4005 | 2741 | 1.5x | 1055 / 1112 | 785 / 844 |
| [`track-on-r`](../models/tracking.md#track_on) | 8118 | 6387 | 1.3x | 1009 / 1398 | 884 / 1222 |
| [`track-on2`](../models/tracking.md#track_on) | 8208 | 6572 | 1.2x | 1009 / 1398 | 884 / 1222 |

## Interpolation

### Interpolation, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ema-vfi`](../models/interpolation.md#ema_vfi) | 1552 | 945 | 1.6x | 1653 / 3790 | 1711 / 2354 |
| [`ema-vfi-small`](../models/interpolation.md#ema_vfi) | 638 | 358 | 1.8x | 996 / 1878 | 1019 / 1344 |
| [`ema-vfi-small-t`](../models/interpolation.md#ema_vfi) | 638 | 358 | 1.8x | 996 / 1878 | 1019 / 1344 |
| [`ema-vfi-t`](../models/interpolation.md#ema_vfi) | 1551 | 946 | 1.6x | 1653 / 3278 | 1711 / 2354 |
| [`film`](../models/interpolation.md#film) | 2631 | 1572 | 1.7x | 2400 / 4094 | 1974 / 3454 |
| [`gimm-vfi-r`](../models/interpolation.md#gimm_vfi) | 34969 | 6507 | 5.4x | 3512 / 4108 | 3295 / 4480 |
| [`gimm-vfi-r-p`](../models/interpolation.md#gimm_vfi) | 34932 | 6467 | 5.4x | 3512 / 4108 | 3289 / 3804 |
| [`rife-4.25`](../models/interpolation.md#rife) | 164 | 48.9 | 3.4x | 589 / 676 | 416 / 436 |
| [`rife-4.25-lite`](../models/interpolation.md#rife) | 130 | 38.0 | 3.4x | 573 / 636 | 386 / 416 |
| [`rife-4.26`](../models/interpolation.md#rife) | 165 | 118 | 1.4x | 610 / 654 | 590 / 704 |

Note: measured with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; with the default allocator the kernels run is out of memory on this 8 GB board (usage.md).

## Restoration

### Restoration, synthetic, 512x512

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`big-lama`](../models/restoration.md#lama) | 234 | – | 98.7 | – | 2.4x | 219 / 314 | 286 / 364 |
| [`codeformer`](../models/restoration.md#codeformer) | 300 | – | 141 | – | 2.1x | 495 / 796 | 396 / 496 |
| [`dat-2-x4`](../models/restoration.md#dat) | 7041 | – | 5222 | – | 1.3x | 1165 / 2396 | 986 / 1204 |
| [`dat-light-x4`](../models/restoration.md#dat) | 1873 | – | 834 | – | 2.2x | 374 / 508 | 338 / 352 |
| [`dat-x4`](../models/restoration.md#dat) | 8044 | – | 6455 | – | 1.2x | 1262 / 2672 | 992 / 1282 |
| [`drct-l-x4`](../models/restoration.md#drct) | 10857 | – | 8785 | – | 1.2x | 1668 / 3598 | 1569 / 2878 |
| [`drct-x4`](../models/restoration.md#drct) | 5590 | – | 4538 | – | 1.2x | 1602 / 3536 | 1515 / 2824 |
| [`gfpgan-v1.4`](../models/restoration.md#gfpgan) | 158 | – | 87.0 | – | 1.8x | 409 / 536 | 345 / 404 |
| [`hat-s-x4`](../models/restoration.md#hat) | 6372 | – | 4619 | – | 1.4x | 1155 / 2560 | 804 / 1034 |
| [`hat-x4`](../models/restoration.md#hat) | 8729 | – | 6672 | – | 1.3x | 1357 / 3082 | 1033 / 1318 |
| [`nafnet-gopro`](../models/restoration.md#nafnet) | 569 | – | 277 (golden fail) | – | – | 439 / 506 | – |
| [`nafnet-sidd`](../models/restoration.md#nafnet) | 550 | – | 189 | – | 2.9x | 564 / 632 | 444 / 504 |
| [`real-hat-gan-x4`](../models/restoration.md#hat) | 8734 | – | 6676 | – | 1.3x | 1357 / 3082 | 1033 / 1318 |
| [`realesr-animevideov3`](../models/restoration.md#compact) | 111 | – | 57.4 | – | 1.9x | 79 / 122 | 76 / 82 |
| [`realesr-general-wdn-x4v3`](../models/restoration.md#compact) | 205 | – | 104 | – | 2.0x | 80 / 124 | 77 / 84 |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 204 | – | 97.5 | – | 2.1x | 80 / 160 | 77 / 136 |
| [`realesrgan-x2plus`](../models/restoration.md#realesrgan) | 818 | – | 394 | – | 2.1x | 184 / 270 | 227 / 418 |
| [`realesrgan-x4plus`](../models/restoration.md#realesrgan) | 3110 | – | 1535 | – | 2.0x | 293 / 502 | 293 / 428 |
| [`realesrgan-x4plus-anime-6b`](../models/restoration.md#realesrgan) | 1056 | – | 494 | – | 2.1x | 269 / 330 | 269 / 312 |
| [`realplksr-nomoswebphoto-x4`](../models/restoration.md#realplksr) | 2097 | – | 805 | – | 2.6x | 179 / 216 | 179 / 196 |
| [`restormer-deblur`](../models/restoration.md#restormer) | 1434 | – | 985 | – | 1.5x | 701 / 886 | 728 / 1328 |
| [`restormer-derain`](../models/restoration.md#restormer) | 1434 | – | 1003 | – | 1.4x | 701 / 886 | 728 / 1328 |
| [`restormer-sidd`](../models/restoration.md#restormer) | 1368 | – | 989 | – | 1.4x | 701 / 1008 | 728 / 1328 |
| [`seedvr2-3b`](../models/restoration.md#seedvr2) | – | failed | – | failed | – | – | – |
| [`span-x2`](../models/restoration.md#span) | 102 | – | 63.3 | – | 1.6x | 487 / 550 | 182 / 190 |
| [`span-x4`](../models/restoration.md#span) | 106 | – | 66.6 | – | 1.6x | 487 / 550 | 182 / 190 |
| [`swin2sr-x2`](../models/restoration.md#swin2sr) | 6664 | – | 3617 | – | 1.8x | 1441 / 1706 | 1157 / 1526 |
| [`swin2sr-x4`](../models/restoration.md#swin2sr) | 6836 | – | 3786 | – | 1.8x | 1442 / 2766 | 1450 / 2586 |
| [`swin2sr-x4-real`](../models/restoration.md#swin2sr) | 6941 | – | 3888 | – | 1.8x | 1441 / 1708 | 1157 / 1528 |
| [`swinir-l-x4-real`](../models/restoration.md#swinir) | 7681 | – | 5457 | – | 1.4x | 1579 / 1914 | 1264 / 1408 |
| [`swinir-m-x2`](../models/restoration.md#swinir) | 4650 | – | 3358 | – | 1.4x | 1168 / 1430 | 926 / 1228 |
| [`swinir-m-x4`](../models/restoration.md#swinir) | 4822 | – | 3539 | – | 1.4x | 1169 / 2490 | 926 / 1230 |
| [`swinir-m-x4-real`](../models/restoration.md#swinir) | 4930 | – | 3630 | – | 1.4x | 1168 / 1430 | 926 / 1228 |
| [`uvdoc`](../models/restoration.md#uvdoc) | 23.0 | – | 8.20 | – | 2.8x | 35 / 60 | 37 / 68 |

## Volume

### Volume, synthetic, 192x192

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`nnfoundation-vit`](../models/volume.md#nnfoundation) | 9749 | 6643 | 1.5x | 1472 / 1714 | 1424 / 1798 |

### Volume, synthetic, 200x200

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`nnfoundation-cnn`](../models/volume.md#nnfoundation) | 1316 | 881 | 1.5x | 2096 / 2816 | 2096 / 2814 |
| [`nninteractive`](../models/volume.md#nninteractive) | 1252 | 839 | 1.5x | 2428 / 2874 | 2428 / 2780 |
| [`totalsegmentator-total`](../models/volume.md#totalsegmentator) | 12072 | 7925 | 1.5x | 1848 / 2560 | 1190 / 1424 |
| [`totalsegmentator-total-3mm`](../models/volume.md#totalsegmentator) | 340 | 241 | 1.4x | 903 / 1376 | 900 / 1376 |
| [`totalsegmentator-total-6mm`](../models/volume.md#totalsegmentator) | 61.7 | 44.0 | 1.4x | 201 / 334 | 200 / 290 |
| [`totalsegmentator-v3-total`](../models/volume.md#totalsegmentator) | 12116 | 7855 | 1.5x | 1848 / 2558 | 1190 / 1558 |
| [`totalsegmentator-v3-total-3mm`](../models/volume.md#totalsegmentator) | 715 | 436 | 1.6x | 909 / 1280 | 914 / 1378 |
| [`totalsegmentator-v3-total-6mm`](../models/volume.md#totalsegmentator) | 376 | 243 | 1.5x | 508 / 610 | 217 / 308 |
| [`totalsegmentator-v3-total-single`](../models/volume.md#totalsegmentator) | 10453 | 5848 | 1.8x | 2691 / 3092 | 1771 / 2054 |
| [`totalsegmentator-v3-total-small`](../models/volume.md#totalsegmentator) | 29754 | 13042 | 2.3x | 1624 / 3174 | 1093 / 1872 |
| [`totalsegmentator-v3-total-small-3mm`](../models/volume.md#totalsegmentator) | 716 | 393 | 1.8x | 1061 / 1234 | 1065 / 1238 |

## TensorRT

TensorRT fp16 engines of 136 models, measured 2026-12-17 (`docs/data/speed-tensorrt/jetson-orin-nano-super-8gb.jsonl`): 65 ran, 71 did not. TensorRT is faster than `kernels` on 35 of the 44 models whose engine does the same work as the `kernels` row. Speed only: the task accuracy of these engines was not checked on this device. The `portable` and `kernels` columns are the rows above.

| model | input | portable | kernels | TensorRT fp16 | engine build |
|---|---|---|---|---|---|
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | 994x1482 | 534 ms | 187 ms | 260 ms | 406 s |
| [`hitnet-middlebury-d400`](../models/stereo.md#hitnet) | 994x1482 | 1370 ms | 397 ms | 1140 ms | 673 s |
| [`las2-m`](../models/stereo.md#las2) | 994x1482 | 285 ms | 136 ms | 284 ms | 352 s |
| [`zipdepth-base-npu`](../models/depth.md#zipdepth) | 994x1482 | 16.9 ms | 5.78 ms | 4.93 ms | 195 s |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | 224x224 | 25.0 ms | 3.17 ms | 2.45 ms | 68.7 s |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 224x224 | 25.8 ms | 3.10 ms | 2.44 ms | 47.1 s |
| [`efficientformerv2_s1.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 224x224 | 30.9 ms | 3.60 ms | 3.07 ms | 48.8 s |
| [`efficientformerv2_s2.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 224x224 | 45.9 ms | 5.11 ms | 4.71 ms | 52.9 s |
| [`fastvit_t12.apple_dist_in1k`](../models/classification.md#fastvit) | 256x256 | 14.7 ms | 3.43 ms | 2.98 ms | 53.8 s |
| [`fastvit_t8.apple_dist_in1k`](../models/classification.md#fastvit) | 256x256 | 13.5 ms | 2.97 ms | 2.32 ms | 33.0 s |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 224x224 | 17.7 ms | 2.75 ms | 1.49 ms | 72.2 s |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 224x224 | 23.2 ms | 3.44 ms | 2.08 ms | 79.6 s |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 224x224 | 14.9 ms | 2.19 ms | 1.25 ms | 41.1 s |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 224x224 | 8.91 ms | 2.02 ms | 0.950 ms | 33.5 s |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | 224x224 | 9.92 ms | 1.78 ms | 0.963 ms | 35.1 s |
| [`repvit_m0_9.dist_450e_in1k`](../models/classification.md#repvit) | 224x224 | 25.9 ms | 2.96 ms | 2.08 ms | 37.7 s |
| [`repvit_m1_0.dist_300e_in1k`](../models/classification.md#repvit) | 224x224 | 26.1 ms | 3.10 ms | 2.33 ms | 36.5 s |
| [`repvit_m1_0.dist_450e_in1k`](../models/classification.md#repvit) | 224x224 | 26.2 ms | 3.08 ms | 2.33 ms | 36.5 s |
| [`repvit_m1_1.dist_300e_in1k`](../models/classification.md#repvit) | 224x224 | 24.1 ms | 3.10 ms | 2.23 ms | 37.1 s |
| [`repvit_m1_1.dist_450e_in1k`](../models/classification.md#repvit) | 224x224 | 24.0 ms | 3.06 ms | 2.23 ms | 37.1 s |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 224x224 | 17.9 ms | 3.15 ms | 1.55 ms | 37.0 s |
| [`shvit_s2.in1k`](../models/classification.md#shvit) | 224x224 | 29.9 ms | 2.99 ms | 2.17 ms | 41.9 s |
| [`shvit_s3.in1k`](../models/classification.md#shvit) | 224x224 | 3.64 ms | 2.81 ms | 2.39 ms | 39.9 s |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 224x224 | 9.05 ms | 1.72 ms | 0.792 ms | 27.1 s |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 224x224 | 19.3 ms | 2.62 ms | 1.94 ms | 171 s |
| [`starnet_s2.in1k`](../models/classification.md#starnet) | 224x224 | 14.7 ms | 2.37 ms | 1.93 ms | 166 s |
| [`starnet_s3.in1k`](../models/classification.md#starnet) | 224x224 | 20.6 ms | 2.86 ms | 2.57 ms | 170 s |
| [`starnet_s4.in1k`](../models/classification.md#starnet) | 224x224 | 27.4 ms | 3.52 ms | 3.67 ms | 171 s |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 224x224 | 21.1 ms | 4.29 ms | 3.43 ms | 111 s |
| [`u2netp`](../models/matting.md#u2net) | 1080x1920 | 47.7 ms | 15.9 ms | 14.5 ms | 159 s |
| [`anyline`](../models/edges.md#anyline) | 1080x1920 | 269 ms | 76.9 ms | 238 ms (full line map only; memory estimated) | 194 s |
| [`lineart`](../models/edges.md#lineart) | 1080x1920 | 136 ms | 71.2 ms | 89.9 ms | 86.0 s |
| [`lineart-coarse`](../models/edges.md#lineart) | 1080x1920 | 136 ms | 71.0 ms | 90.0 ms | 86.1 s |
| [`mlsd`](../models/edges.md#mlsd) | 1080x1920 | 53.1 ms | 35.3 ms | 23.2 ms | 150 s |
| [`pidinet`](../models/edges.md#pidinet) | 1080x1920 | 96.5 ms | 66.2 ms | 60.8 ms | 304 s |
| [`teed`](../models/edges.md#teed) | 1080x1920 | 36.8 ms | 10.9 ms | 19.9 ms | 55.1 s |
| [`deim-n-coco`](../models/detection.md#dfine) | 800x1344 | 47.4 ms | 9.90 ms | 7.70 ms | 469 s |
| [`deim-s-coco`](../models/detection.md#dfine) | 800x1344 | 54.7 ms | 16.2 ms | 14.8 ms | 534 s |
| [`dfine-m-coco`](../models/detection.md#dfine) | 800x1344 | 68.1 ms | 24.9 ms | 21.7 ms | 508 s |
| [`dfine-n-coco`](../models/detection.md#dfine) | 800x1344 | 48.9 ms | 9.82 ms | 7.66 ms | 435 s |
| [`dfine-s-coco`](../models/detection.md#dfine) | 800x1344 | 54.4 ms | 16.3 ms | 14.7 ms | 471 s |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | 800x1344 | 55.6 ms | 16.2 ms | 15.2 ms | 517 s |
| [`rtmdet-nano-person`](../models/detection.md#rtmdet) | 800x1344 | 37.0 ms | 6.07 ms | 3.12 ms | 236 s |
| [`ppocrv5-mobile`](../models/ocr.md#ppocrv5) | 1080x1920 | 784 ms | 259 ms | 24.0 ms (text detection network only) | 107 s |
| [`ppocrv6-small`](../models/ocr.md#ppocrv6) | 1080x1920 | 710 ms | 259 ms | 39.3 ms (text detection network only) | 134 s |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | 1080x1920 | 347 ms | 109 ms | 24.2 ms (text detection network only) | 109 s |
| [`dwpose-s`](../models/pose.md#rtmpose) | 1080x1920 | 28.6 ms | 16.1 ms | 9.53 ms (network on person crops only) | 255 s |
| [`dwpose-t`](../models/pose.md#rtmpose) | 1080x1920 | 25.6 ms | 15.4 ms | 8.27 ms (network on person crops only) | 256 s |
| [`retinaface-mobilenet0.25`](../models/pose.md#retinaface) | 1080x1920 | 21.0 ms | 15.9 ms | 9.51 ms (network only) | 208 s |
| [`rtmpose-m`](../models/pose.md#rtmpose) | 1080x1920 | 41.6 ms | 22.2 ms | 17.2 ms (network on person crops only) | 265 s |
| [`rtmpose-m-384`](../models/pose.md#rtmpose) | 1080x1920 | 85.7 ms | 44.2 ms | 35.3 ms (network on person crops only) | 296 s |
| [`rtmpose-m-ap10k`](../models/pose.md#rtmpose) | 1080x1920 | 53.0 ms | 27.4 ms | 21.5 ms (network on person crops only) | 270 s |
| [`rtmpose-m-halpe26`](../models/pose.md#rtmpose) | 1080x1920 | 41.4 ms | 22.3 ms | 17.2 ms (network on person crops only) | 265 s |
| [`rtmpose-m-halpe26-384`](../models/pose.md#rtmpose) | 1080x1920 | 85.8 ms | 44.3 ms | 35.3 ms (network on person crops only) | 298 s |
| [`rtmpose-m-hand5`](../models/pose.md#rtmpose) | 1080x1920 | 53.0 ms | 27.5 ms | 21.6 ms (network on person crops only) | 268 s |
| [`rtmpose-s`](../models/pose.md#rtmpose) | 1080x1920 | 26.1 ms | 14.0 ms | 8.07 ms (network on person crops only) | 256 s |
| [`rtmpose-s-face6`](../models/pose.md#rtmpose) | 1080x1920 | 35.1 ms | 19.9 ms | 11.0 ms (network on person crops only) | 257 s |
| [`rtmpose-s-halpe26`](../models/pose.md#rtmpose) | 1080x1920 | 26.1 ms | 14.3 ms | 8.14 ms (network on person crops only) | 255 s |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 1080x1920 | 23.1 ms | 13.5 ms | 6.90 ms (network on person crops only) | 256 s |
| [`rtmpose-t-face6`](../models/pose.md#rtmpose) | 1080x1920 | 31.1 ms | 18.7 ms | 9.38 ms (network on person crops only) | 260 s |
| [`rtmpose-t-halpe26`](../models/pose.md#rtmpose) | 1080x1920 | 23.6 ms | 13.7 ms | 6.96 ms (network on person crops only) | 255 s |
| [`yunet-n`](../models/pose.md#yunet) | 1080x1920 | 27.9 ms | 14.6 ms | 8.36 ms (network only) | 27.8 s |
| [`yunet-s`](../models/pose.md#yunet) | 1080x1920 | 24.0 ms | 12.1 ms | 6.91 ms (network only) | 28.9 s |
| [`sea-raft-s-spring`](../models/flow.md#sea_raft) | 1080x1920 | 235 ms | 98.7 ms | 145 ms | 97.3 s |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 512x512 | 204 ms | 97.5 ms | 99.8 ms | 79.6 s |

Not running with TensorRT:

- this TensorRT version cannot parse ScatterND: aanet-plus-sceneflow, aanet-sceneflow, fast-acvnet-generalization, fast-acvnet-kitti12, fast-acvnet-kitti15, fast-acvnet-plus-generalization, fast-acvnet-plus-kitti12, fast-acvnet-plus-kitti15, fast-acvnet-plus-sceneflow, fast-acvnet-sceneflow, patchmatchnet, gmflow-scale1-mixdata, gmflow-scale1-things, gmflow-scale2-mixdata, gmflow-scale2-regrefine6-kitti, gmflow-scale2-regrefine6-mixdata, gmflow-scale2-regrefine6-sintelft, gmflow-scale2-regrefine6-things, gmflow-scale2-sintel, gmflow-scale2-things, loftr-indoor, loma-b64, rife-4.25-lite, rife-4.26, realesrgan-x4plus-anime-6b.
- export or engine build took over 15 min: great-igev-eth3d, great-igev-kitti, great-igev-middlebury, igev-plusplus-eth3d, igev-plusplus-kitti12, igev-plusplus-kitti15, igev-plusplus-middlebury, raft-stereo-eth3d, raft-stereo-sceneflow, flowformer-small-chairs, flowformer-small-sintel, flowformer-small-things, memflow-sintel, ema-vfi-small.
- ONNX export failed: las2-h, selective-igev-eth3d-finetune, selective-igev-eth3d-train, selective-igev-kitti12, selective-igev-kitti15, selective-igev-middlebury-finetune, selective-igev-middlebury-train, dat-light-x4, span-x2, span-x4.
- out of memory: segformer-b0-ade20k, segnext-mscan-s-ade20k, segnext-mscan-t-ade20k, memflow-kitti, raft-large-kitti, raft-large-things, raft-small, sea-raft-s, sea-raft-s-kitti.
- engine build failed: igev-stereo-eth3d, igev-stereo-kitti12, igev-stereo-kitti15, igev-stereo-middlebury, parseq-tiny, neuflow-v2-sintel, neuflow-v2-things, locotrack-s.
- no ONNX export: disk-lightglue, xfeat, xfeat-lighterglue, alltracker-tiny.
- wrong output (NaN): pe-spatial-t16-512.
<!-- device:end -->
