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
| measured | 2026-12-15 to 2027-01-02 |
| rows | 1324 in `docs/data/speed/jetson-orin-nano-super-8gb.jsonl` |

Speed survey: the models and dtypes measured here, as recorded. Cells are median ms; every column names its dtype. `unsupported` = the card does not offer that mode or dtype on this backend, `failed` = it ran and raised, `OOM` = out of memory, – = not tested; `(golden fail)` = it ran but its result failed the golden check on this device (never counted as fastest). Speed-up = kernels against the fastest original and the fastest `portable` row of the same model (any dtype); memory = the peak of that mode's fastest row, measured the way the column says (not comparable with another device's). One input per model, the task's standard one. Each model links to its model page; [benchmarks](../benchmarks.md) has the method and the reference device.

Protocol: first call, 15 warm-up, peak of all calls, median of 3 rounds x median of 5.
Protocol: first call, 3 warm-up, peak reset, median of 3 rounds x median of 5.

## Stereo

### Stereo, synthetic, 994x1482

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|
| [`aanet-plus-sceneflow`](../models/stereo.md#aanet) | 1337 | – | 342 | 3.9x | 1107 / 1196 | 578 / 720 |
| [`aanet-sceneflow`](../models/stereo.md#aanet) | 867 | – | 314 | 2.8x | 810 / 962 | 477 / 580 |
| [`bridgedepth-rvc-pretrain`](../models/stereo.md#bridgedepth) | 2896 | – | 1526 | 1.9x | 2310 / 2584 | 1394 / 1464 |
| [`bridgedepth-sf`](../models/stereo.md#bridgedepth) | 2772 | – | 1489 | 1.9x | 2258 / 2534 | 1369 / 1438 |
| [`c-fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 3003 | – | 905 | 3.3x | 2111 / 2502 | 1097 / 1218 |
| [`c-foundationstereo-s`](../models/stereo.md#c_foundationstereo) | 28049 | – | 9314 | 3.0x | 3223 / 3894 | 2180 / 2486 |
| [`cas-gwcnet-c-sceneflow`](../models/stereo.md#cas_gwcnet) | 2510 | – | 894 | 2.8x | 1672 / 1806 | 1171 / 1530 |
| [`cas-gwcnet-gc-sceneflow`](../models/stereo.md#cas_gwcnet) | 3234 | – | 1052 | 3.1x | 2087 / 2226 | 1260 / 1434 |
| [`cfnet-sceneflow`](../models/stereo.md#cfnet) | 3170 | – | 787 | 4.0x | 1819 / 2276 | 804 / 1016 |
| [`crestereo-eth3d`](../models/stereo.md#crestereo) | 4612 | – | 1593 | 2.9x | 778 / 906 | 608 / 690 |
| [`defom-stereo-vitl-sceneflow`](../models/stereo.md#defom_stereo) | – | 7594 | 4118 | 1.8x | 3121 / 3396 | 2293 / 2640 |
| [`dlnr-middlebury`](../models/stereo.md#dlnr) | 2570 | – | 1312 | 2.0x | 1486 / 2116 | 710 / 822 |
| [`dlnr-sceneflow`](../models/stereo.md#dlnr) | 2576 | – | 1312 | 2.0x | 1486 / 2116 | 710 / 822 |
| [`fast-acvnet-generalization`](../models/stereo.md#fast_acvnet) | 427 | – | 136 | 3.1x | 661 / 736 | 377 / 514 |
| [`fast-acvnet-kitti12`](../models/stereo.md#fast_acvnet) | 427 | – | 136 | 3.1x | 661 / 736 | 377 / 514 |
| [`fast-acvnet-kitti15`](../models/stereo.md#fast_acvnet) | 427 | – | 136 | 3.1x | 661 / 736 | 377 / 514 |
| [`fast-acvnet-plus-generalization`](../models/stereo.md#fast_acvnet) | 460 | – | 157 | 2.9x | 659 / 736 | 383 / 536 |
| [`fast-acvnet-plus-kitti12`](../models/stereo.md#fast_acvnet) | 459 | – | 157 | 2.9x | 659 / 736 | 383 / 536 |
| [`fast-acvnet-plus-kitti15`](../models/stereo.md#fast_acvnet) | 459 | – | 157 | 2.9x | 659 / 736 | 383 / 536 |
| [`fast-acvnet-plus-sceneflow`](../models/stereo.md#fast_acvnet) | 459 | – | 157 | 2.9x | 659 / 736 | 383 / 536 |
| [`fast-acvnet-sceneflow`](../models/stereo.md#fast_acvnet) | 427 | – | 136 | 3.1x | 661 / 736 | 377 / 514 |
| [`fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 3001 | – | 904 | 3.3x | 2111 / 2502 | 1097 / 1218 |
| [`foundationstereo-vit-l`](../models/stereo.md#foundationstereo) | 18661 | – | 10070 | 1.9x | 2422 / 2722 | 2325 / 2804 |
| [`foundationstereo-vit-s`](../models/stereo.md#foundationstereo) | 15825 | – | 8076 | 2.0x | 1826 / 2152 | 1723 / 1938 |
| [`great-igev-eth3d`](../models/stereo.md#great_igev) | 7641 | – | 2578 | 3.0x | 1368 / 1560 | 1106 / 1276 |
| [`great-igev-kitti`](../models/stereo.md#great_igev) | 7645 | – | 2578 | 3.0x | 1368 / 1560 | 1106 / 1276 |
| [`great-igev-middlebury`](../models/stereo.md#great_igev) | 14312 | – | 3564 | 4.0x | 1579 / 1718 | 1479 / 1642 |
| [`great-igev-sceneflow`](../models/stereo.md#great_igev) | 7640 | – | 2578 | 3.0x | 1368 / 1560 | 1106 / 1278 |
| [`gwcnet-g-sceneflow`](../models/stereo.md#gwcnet) | 2345 | – | 712 | 3.3x | 1588 / 1880 | 1016 / 1262 |
| [`gwcnet-gc-sceneflow`](../models/stereo.md#gwcnet) | 2423 | – | 759 | 3.2x | 1800 / 2102 | 1229 / 1502 |
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | 535 | – | 172 | 3.1x | 866 / 1088 | 623 / 750 |
| [`hitnet-middlebury-d400`](../models/stereo.md#hitnet) | 1370 | – | 343 | 4.0x | 1701 / 2132 | 1207 / 1494 |
| [`igev-plusplus-eth3d`](../models/stereo.md#igev_plusplus) | 7305 | – | 2636 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-plusplus-kitti12`](../models/stereo.md#igev_plusplus) | 7308 | – | 2637 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-plusplus-kitti15`](../models/stereo.md#igev_plusplus) | 7309 | – | 2636 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-plusplus-middlebury`](../models/stereo.md#igev_plusplus) | 7306 | – | 2634 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-plusplus-sceneflow`](../models/stereo.md#igev_plusplus) | 7305 | – | 2635 | 2.8x | 1559 / 1916 | 897 / 1072 |
| [`igev-stereo-eth3d`](../models/stereo.md#igev_stereo) | 4833 | – | 1965 | 2.5x | 1202 / 1412 | 797 / 1028 |
| [`igev-stereo-kitti12`](../models/stereo.md#igev_stereo) | 4834 | – | 1964 | 2.5x | 1202 / 1412 | 797 / 1028 |
| [`igev-stereo-kitti15`](../models/stereo.md#igev_stereo) | 4835 | – | 1963 | 2.5x | 1202 / 1412 | 797 / 1028 |
| [`igev-stereo-middlebury`](../models/stereo.md#igev_stereo) | 4834 | – | 1964 | 2.5x | 1202 / 1412 | 797 / 1028 |
| [`igev-stereo-sceneflow`](../models/stereo.md#igev_stereo) | 4833 | – | 1964 | 2.5x | 1202 / 1412 | 797 / 1028 |
| [`las2-h`](../models/stereo.md#las2) | 948 | – | 283 | 3.4x | 979 / 1026 | 484 / 540 |
| [`las2-l`](../models/stereo.md#las2) | 466 | – | 182 | 2.6x | 613 / 654 | 250 / 320 |
| [`las2-m`](../models/stereo.md#las2) | 285 | – | 100 | 2.8x | 550 / 582 | 184 / 254 |
| [`las2-s`](../models/stereo.md#las2) | 226 | – | 74.5 | 3.0x | 533 / 566 | 176 / 240 |
| [`mocha-v1-sceneflow`](../models/stereo.md#mocha_stereo) | 7739 | – | 3067 | 2.5x | 1597 / 1726 | 1358 / 1508 |
| [`mocha-v2-sceneflow`](../models/stereo.md#mocha_stereo) | 7647 | – | 3020 | 2.5x | 1597 / 1768 | 1357 / 1508 |
| [`monster-mix-all`](../models/stereo.md#monster) | 12117 | – | 4571 | 2.7x | 1903 / 2114 | 1778 / 2160 |
| [`monster-plusplus-mix-all`](../models/stereo.md#monster_plusplus) | 12673 | – | 4648 | 2.7x | 2149 / 2294 | 1778 / 2100 |
| [`monster-sceneflow`](../models/stereo.md#monster) | 12119 | – | 4566 | 2.7x | 1903 / 2114 | 1778 / 2160 |
| [`nmrf-sceneflow`](../models/stereo.md#nmrf) | 1561 | – | 615 | 2.5x | 973 / 1052 | 639 / 804 |
| [`psmnet-sceneflow`](../models/stereo.md#psmnet) | 3282 | – | 804 | 4.1x | 1889 / 2332 | 1744 / 1862 |
| [`raft-stereo-eth3d`](../models/stereo.md#raft_stereo) | 4269 | – | 2026 | 2.1x | 1380 / 1590 | 736 / 778 |
| [`raft-stereo-middlebury`](../models/stereo.md#raft_stereo) | 4269 | – | 2025 | 2.1x | 1380 / 1590 | 736 / 778 |
| [`raft-stereo-sceneflow`](../models/stereo.md#raft_stereo) | 4264 | – | 2025 | 2.1x | 1380 / 1590 | 736 / 778 |
| [`rt-monster-plusplus-mix-all`](../models/stereo.md#rt_monster_plusplus) | 759 | – | 255 | 3.0x | 1031 / 1120 | 628 / 678 |
| [`s2m2-l`](../models/stereo.md#s2m2) | 5681 | – | 2482 | 2.3x | 3564 / 3818 | 1073 / 1412 |
| [`s2m2-m`](../models/stereo.md#s2m2) | 3772 | – | 1571 | 2.4x | 2524 / 2748 | 851 / 1108 |
| [`s2m2-s`](../models/stereo.md#s2m2) | 2071 | – | 731 | 2.8x | 1660 / 1910 | 725 / 850 |
| [`s2m2-xl`](../models/stereo.md#s2m2) | OOM | – | 4831 | – | – | 1707 / 1804 |
| [`selective-igev-eth3d-finetune`](../models/stereo.md#selective_igev) | 6257 | – | 2265 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-eth3d-train`](../models/stereo.md#selective_igev) | 6256 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-kitti12`](../models/stereo.md#selective_igev) | 6255 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-kitti15`](../models/stereo.md#selective_igev) | 6254 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-middlebury-finetune`](../models/stereo.md#selective_igev) | 6258 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-middlebury-train`](../models/stereo.md#selective_igev) | 6259 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`selective-igev-sceneflow`](../models/stereo.md#selective_igev) | 6255 | – | 2264 | 2.8x | 1203 / 1428 | 798 / 1072 |
| [`waft-stereo-b`](../models/stereo.md#waft_stereo) | 7770 | – | 1760 | 4.4x | 2689 / 3054 | 1338 / 1594 |
| [`waft-stereo-s`](../models/stereo.md#waft_stereo) | 4624 | – | 1212 | 3.8x | 1432 / 1624 | 832 / 902 |

## Depth

### Depth, synthetic, 1024x768

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`sapiens2-normal-0.4b`](../models/depth.md#sapiens2_normal) | 1019 | 629 | 1.6x | 1469 / 1600 | 1366 / 1458 |
| [`sapiens2-normal-1b`](../models/depth.md#sapiens2_normal) | 2407 | 1514 | 1.6x | 3549 / 3728 | 3448 / 3526 |

### Depth, synthetic, 994x1482

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`any2full-b`](../models/depth.md#any2full) | 198 | – | 116 | – | 1.7x | 516 / 578 | 386 / 434 |
| [`any2full-l`](../models/depth.md#any2full) | 444 | – | 303 | – | 1.5x | 1155 / 1232 | 961 / 1008 |
| [`any2full-s`](../models/depth.md#any2full) | 96.5 | – | 50.8 | – | 1.9x | 252 / 294 | 185 / 236 |
| [`da3-base`](../models/depth.md#depth_anything_3) | 88.1 | – | 40.9 | – | 2.2x | 315 / 420 | 314 / 362 |
| [`da3-giant-1.1`](../models/depth.md#depth_anything_3) | 492 | – | 301 | – | 1.6x | 2467 / 2592 | 2444 / 2490 |
| [`da3-large-1.1`](../models/depth.md#depth_anything_3) | 201 | – | 112 | – | 1.8x | 812 / 868 | 801 / 830 |
| [`da3-small`](../models/depth.md#depth_anything_3) | 44.7 | – | 19.1 | – | 2.3x | 134 / 230 | 134 / 190 |
| [`da3metric-large`](../models/depth.md#depth_anything_3) | 163 | – | 104 | – | 1.6x | 761 / 810 | 753 / 788 |
| [`da3mono-large`](../models/depth.md#depth_anything_3) | 163 | – | 104 | – | 1.6x | 761 / 810 | 753 / 788 |
| [`da3nested-giant-large-1.1`](../models/depth.md#depth_anything_3) | 654 | – | 413 | – | 1.6x | 3105 / 3242 | 3089 / 3138 |
| [`depth-anything-v2-b`](../models/depth.md#depth_anything_v2) | 126 | – | 76.9 | – | 1.6x | 418 / 476 | 316 / 334 |
| [`depth-anything-v2-l`](../models/depth.md#depth_anything_v2) | 329 | – | 236 | – | 1.4x | 995 / 1074 | 839 / 870 |
| [`depth-anything-v2-metric-hypersim-b`](../models/depth.md#depth_anything_v2) | 126 | – | 77.1 | – | 1.6x | 418 / 476 | 316 / 334 |
| [`depth-anything-v2-metric-hypersim-l`](../models/depth.md#depth_anything_v2) | 326 | – | 238 | – | 1.4x | 995 / 1074 | 839 / 870 |
| [`depth-anything-v2-metric-hypersim-s`](../models/depth.md#depth_anything_v2) | 60.4 | – | 32.2 | – | 1.9x | 217 / 268 | 165 / 206 |
| [`depth-anything-v2-metric-vkitti-b`](../models/depth.md#depth_anything_v2) | 125 | – | 77.1 | – | 1.6x | 418 / 476 | 316 / 334 |
| [`depth-anything-v2-metric-vkitti-l`](../models/depth.md#depth_anything_v2) | 333 | – | 239 | – | 1.4x | 995 / 1074 | 839 / 870 |
| [`depth-anything-v2-metric-vkitti-s`](../models/depth.md#depth_anything_v2) | 59.9 | – | 32.2 | – | 1.9x | 217 / 268 | 165 / 206 |
| [`depth-anything-v2-s`](../models/depth.md#depth_anything_v2) | 60.2 | – | 31.6 | – | 1.9x | 217 / 268 | 165 / 206 |
| [`depth-pro`](../models/depth.md#depth_pro) | 2891 | – | 2239 | – | 1.3x | 3013 / 3058 | 2209 / 2280 |
| [`depthfm-v1`](../models/depth.md#depthfm) | 28593 | – | 17517 | – | 1.6x | 4848 / 4932 | 3645 / 4052 |
| [`distill-any-depth-b`](../models/depth.md#depth_anything_v2) | 126 | – | 77.0 | – | 1.6x | 418 / 476 | 316 / 334 |
| [`distill-any-depth-l`](../models/depth.md#depth_anything_v2) | 329 | – | 235 | – | 1.4x | 995 / 1074 | 839 / 870 |
| [`distill-any-depth-s`](../models/depth.md#depth_anything_v2) | 60.2 | – | 31.6 | – | 1.9x | 217 / 268 | 165 / 206 |
| [`lingbot-depth`](../models/depth.md#lingbot_depth) | 1621 | – | 1281 | – | 1.3x | 1480 / 1572 | 1109 / 1172 |
| [`lingbot-depth-dc`](../models/depth.md#lingbot_depth) | 1624 | – | 1279 | – | 1.3x | 1480 / 1572 | 1109 / 1172 |
| [`lotus-normal-d-v1-1`](../models/depth.md#lotus) | 1487 | – | 739 | – | 2.0x | 2609 / 2920 | 2324 / 2526 |
| [`lotus-normal-g-v1-1`](../models/depth.md#lotus) | 1483 | – | 735 | – | 2.0x | 2609 / 2920 | 2324 / 2508 |
| [`marigold-depth-v1-1`](../models/depth.md#marigold) | 2484 | – | 1213 | – | 2.0x | 2634 / 2962 | 2327 / 2660 |
| [`marigold-normals-lcm-v0-1`](../models/depth.md#marigold_normals) | 1536 | – | 777 | – | 2.0x | 2623 / 2920 | 2222 / 2386 |
| [`marigold-normals-v1-1`](../models/depth.md#marigold_normals) | 1537 | – | 762 | – | 2.0x | 2623 / 2920 | 2222 / 2386 |
| [`marigold-v2-depth`](../models/depth.md#marigold_v2) | – | failed | – | failed | – | – | – |
| [`metric3d-vit-large`](../models/depth.md#metric3d) | 1040 | – | 695 | – | 1.5x | 1112 / 1192 | 1104 / 1164 |
| [`midas-dpt-beit-large-512`](../models/depth.md#midas) | 455 | – | 224 | – | 2.0x | 928 / 1038 | 949 / 1000 |
| [`moge-2-vitb-normal`](../models/depth.md#moge) | 521 | – | 268 | – | 1.9x | 659 / 752 | 618 / 710 |
| [`moge-2-vitl-normal`](../models/depth.md#moge) | 881 | – | 550 | – | 1.6x | 1103 / 1232 | 1059 / 1170 |
| [`moge-2-vits-normal`](../models/depth.md#moge) | 409 | – | 188 (golden fail) | – | – | 507 / 572 | – |
| [`moge-3-vitl`](../models/depth.md#moge) | 2634 | – | 1120 | – | 2.4x | 1292 / 1384 | 1134 / 1242 |
| [`omni-dc`](../models/depth.md#omni_dc) | 2559 | – | 1217 | – | 2.1x | 2679 / 3082 | 2104 / 2326 |
| [`pointdit-b-512`](../models/depth.md#pointdit) | 209 | – | 113 | – | 1.9x | 422 / 464 | 431 / 550 |
| [`pointdit-l-512`](../models/depth.md#pointdit) | 663 | – | 364 | – | 1.8x | 1274 / 1348 | 1268 / 1450 |
| [`prompt-depth-anything-l`](../models/depth.md#prompt_depth_anything) | 662 | – | 482 | – | 1.4x | 1059 / 1128 | 977 / 1008 |
| [`prompt-depth-anything-s`](../models/depth.md#prompt_depth_anything) | 114 | – | 68.0 | – | 1.7x | 277 / 302 | 191 / 202 |
| [`stablenormal-turbo`](../models/depth.md#stablenormal) | 1537 | – | 775 | – | 2.0x | 3333 / 3592 | 2887 / 3070 |
| [`unidepth-v2-vitl14`](../models/depth.md#unidepth_v2) | 608 | – | 469 | – | 1.3x | 963 / 1052 | 1002 / 1092 |
| [`unik3d-vitl`](../models/depth.md#unik3d) | 672 | – | 470 | – | 1.4x | 1036 / 1090 | 958 / 1028 |
| [`video-depth-anything-metric-s`](../models/depth.md#video_depth_anything) | 1303 | – | 152 | – | 8.6x | 1054 / 1246 | 475 / 530 |
| [`video-depth-anything-s`](../models/depth.md#video_depth_anything) | 1303 | – | 152 | – | 8.5x | 1054 / 1246 | 475 / 530 |
| [`zipdepth-base`](../models/depth.md#zipdepth) | 18.6 | – | 7.50 | – | 2.5x | 69 / 92 | 80 / 136 |
| [`zipdepth-base-npu`](../models/depth.md#zipdepth) | 16.9 | – | 5.78 | – | 2.9x | 69 / 92 | 73 / 136 |
| [`zoedepth-nk`](../models/depth.md#zoedepth) | 805 | – | 255 | – | 3.2x | 1821 / 1924 | 1303 / 1462 |

## Classification

### Classification, synthetic, 224x224

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](../models/classification.md#alexnet) | 3.42 | 3.16 | 1.1x | 137 / 168 | 128 / 168 |
| [`coatnet_0_rw_224.sw_in1k`](../models/classification.md#coatnet) | 7.51 | 5.58 | 1.3x | 82 / 114 | 78 / 116 |
| [`coatnet_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 11.8 | 8.62 | 1.4x | 122 / 164 | 112 / 166 |
| [`coatnet_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 16.8 | 11.4 | 1.5x | 202 / 246 | 196 / 238 |
| [`coatnet_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 6.49 | 4.14 | 1.6x | 55 / 92 | 51 / 96 |
| [`coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 11.9 | 7.96 | 1.5x | 122 / 164 | 111 / 164 |
| [`coatnet_rmlp_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 11.5 | 8.31 | 1.4x | 118 / 166 | 112 / 162 |
| [`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 18.2 | 12.0 | 1.5x | 202 / 246 | 196 / 262 |
| [`coatnet_rmlp_2_rw_224.sw_in1k`](../models/classification.md#coatnet) | 17.4 | 10.5 | 1.7x | 202 / 246 | 184 / 246 |
| [`coatnet_rmlp_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 6.98 | 4.36 | 1.6x | 60 / 92 | 51 / 96 |
| [`convnext_base.fb_in1k`](../models/classification.md#convnext) | 14.6 | 9.28 | 1.6x | 198 / 222 | 189 / 216 |
| [`convnext_base.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 14.6 | 9.18 | 1.6x | 198 / 222 | 189 / 216 |
| [`convnext_base.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 33.2 | 20.1 | 1.7x | 217 / 278 | 206 / 234 |
| [`convnext_large.fb_in1k`](../models/classification.md#convnext) | 23.8 | 15.0 | 1.6x | 410 / 458 | 402 / 432 |
| [`convnext_large.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 23.7 | 15.0 | 1.6x | 410 / 458 | 402 / 432 |
| [`convnext_large.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 55.8 | 33.7 | 1.7x | 427 / 454 | 425 / 456 |
| [`convnext_small.fb_in1k`](../models/classification.md#convnext) | 11.0 | 7.08 | 1.6x | 122 / 158 | 113 / 152 |
| [`convnext_small.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 11.0 | 7.00 | 1.6x | 122 / 158 | 113 / 152 |
| [`convnext_small.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 26.2 | 13.5 | 1.9x | 137 / 176 | 126 / 152 |
| [`convnext_tiny.fb_in1k`](../models/classification.md#convnext) | 7.23 | 4.51 | 1.6x | 81 / 116 | 72 / 110 |
| [`convnext_tiny.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 7.27 | 4.68 | 1.6x | 81 / 116 | 72 / 110 |
| [`convnext_tiny.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 17.0 | 8.46 | 2.0x | 96 / 136 | 84 / 112 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](../models/classification.md#convnextv2) | 17.4 | 12.0 | 1.4x | 200 / 242 | 189 / 220 |
| [`davit_base.msft_in1k`](../models/classification.md#davit) | 13.3 | 11.0 | 1.2x | 199 / 230 | 186 / 228 |
| [`davit_small.msft_in1k`](../models/classification.md#davit) | 10.6 | 9.06 | 1.2x | 123 / 156 | 112 / 154 |
| [`davit_tiny.msft_in1k`](../models/classification.md#davit) | 7.06 | 5.44 | 1.3x | 82 / 102 | 71 / 100 |
| [`deit_base_patch16_224.fb_in1k`](../models/classification.md#deit) | 9.21 | 7.55 | 1.2x | 190 / 250 | 182 / 210 |
| [`densenet121.tv_in1k`](../models/classification.md#densenet) | 7.66 | 4.42 | 1.7x | 36 / 76 | 30 / 76 |
| [`dinov2_vitl14_lc`](../models/classification.md#dinov2_linear_cls) | 32.1 | 29.4 | 1.1x | 610 / 654 | 602 / 652 |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | 4.48 | 2.93 | 1.5x | 28 / 58 | 23 / 40 |
| [`efficientformer_l1.snap_dist_in1k`](../models/classification.md#efficientformer) | 4.12 | 2.84 | 1.5x | 44 / 88 | 35 / 88 |
| [`efficientformer_l3.snap_dist_in1k`](../models/classification.md#efficientformer) | 7.41 | 4.84 | 1.5x | 81 / 162 | 72 / 160 |
| [`efficientformer_l7.snap_dist_in1k`](../models/classification.md#efficientformer) | 13.9 | 8.55 | 1.6x | 178 / 348 | 171 / 346 |
| [`efficientformerv2_l.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 10.4 | 6.12 | 1.7x | 70 / 150 | 63 / 150 |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 4.11 | 2.69 | 1.5x | 27 / 70 | 19 / 52 |
| [`efficientformerv2_s1.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 4.83 | 3.15 | 1.5x | 32 / 70 | 24 / 52 |
| [`efficientformerv2_s2.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 7.20 | 4.37 | 1.6x | 45 / 84 | 37 / 66 |
| [`efficientnet_b0.tv_in1k`](../models/classification.md#efficientnet) | 4.38 | 2.98 | 1.5x | 30 / 60 | 25 / 60 |
| [`efficientnet_b4.tv_in1k`](../models/classification.md#efficientnet) | 17.8 | 10.0 | 1.8x | 63 / 98 | 62 / 82 |
| [`efficientnet_v2_s.tv_in1k`](../models/classification.md#efficientnetv2) | 13.5 | 8.37 | 1.6x | 64 / 94 | 58 / 94 |
| [`efficientvit_b2.r288_in1k`](../models/classification.md#efficientvit) | 9.94 | 5.10 | 1.9x | 71 / 150 | 62 / 148 |
| [`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`](../models/classification.md#eva02) | 54.0 | 34.8 | 1.6x | 213 / 248 | 214 / 248 |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](../models/classification.md#eva02) | 184 | 107 | 1.7x | 625 / 646 | 631 / 706 |
| [`falconsai-nsfw-vit`](../models/classification.md#nsfw_vit) | 9.09 | 7.83 | 1.2x | 188 / 230 | 180 / 210 |
| [`focalnet_base_lrf.ms_in1k`](../models/classification.md#focalnet) | 21.3 | 12.6 | 1.7x | 190 / 242 | 189 / 246 |
| [`focalnet_base_srf.ms_in1k`](../models/classification.md#focalnet) | 19.7 | 11.3 | 1.7x | 189 / 240 | 187 / 242 |
| [`focalnet_small_lrf.ms_in1k`](../models/classification.md#focalnet) | 15.7 | 9.88 | 1.6x | 116 / 158 | 113 / 164 |
| [`focalnet_small_srf.ms_in1k`](../models/classification.md#focalnet) | 14.3 | 8.84 | 1.6x | 116 / 158 | 111 / 164 |
| [`focalnet_tiny_lrf.ms_in1k`](../models/classification.md#focalnet) | 10.1 | 6.19 | 1.6x | 75 / 124 | 71 / 122 |
| [`focalnet_tiny_srf.ms_in1k`](../models/classification.md#focalnet) | 9.11 | 5.53 | 1.6x | 75 / 124 | 70 / 124 |
| [`freepik-nsfw-eva02-base`](../models/classification.md#eva02) | 54.1 | 34.7 | 1.6x | 212 / 248 | 213 / 248 |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 2.81 | 2.03 | 1.4x | 32 / 54 | 23 / 54 |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 3.31 | 2.28 | 1.5x | 32 / 56 | 25 / 54 |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 4.19 | 2.81 | 1.5x | 42 / 78 | 34 / 76 |
| [`hgnetv2_b3.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 4.63 | 3.07 | 1.5x | 51 / 102 | 44 / 100 |
| [`hgnetv2_b4.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 5.04 | 3.42 | 1.5x | 58 / 102 | 51 / 102 |
| [`hgnetv2_b5.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 7.91 | 5.30 | 1.5x | 96 / 136 | 90 / 136 |
| [`hgnetv2_b6.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 12.7 | 9.85 | 1.3x | 164 / 210 | 162 / 210 |
| [`inception_v3.tv_in1k`](../models/classification.md#inception_v3) | 8.65 | 4.78 | 1.8x | 67 / 100 | 61 / 98 |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 3.08 | 2.15 | 1.4x | 27 / 56 | 20 / 56 |
| [`mobilenet_v3_large.tv2_in1k`](../models/classification.md#mobilenetv3) | 2.81 | 2.30 | 1.2x | 31 / 76 | 23 / 76 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 2.57 | 1.91 | 1.3x | 28 / 58 | 21 / 54 |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](../models/classification.md#mobilenetv4) | 3.25 | 2.69 | 1.2x | 39 / 88 | 31 / 86 |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | 2.16 | 1.77 | 1.2x | 23 / 52 | 15 / 52 |
| [`regnety_160.tv2_in1k`](../models/classification.md#regnet) | 13.9 | 9.57 | 1.5x | 187 / 276 | 178 / 276 |
| [`repvit_m0_9.dist_300e_in1k`](../models/classification.md#repvit) | 3.65 | 2.79 | 1.3x | 30 / 58 | 21 / 40 |
| [`repvit_m0_9.dist_450e_in1k`](../models/classification.md#repvit) | 3.60 | 2.79 | 1.3x | 30 / 58 | 21 / 40 |
| [`repvit_m1_0.dist_300e_in1k`](../models/classification.md#repvit) | 3.85 | 2.91 | 1.3x | 33 / 62 | 25 / 40 |
| [`repvit_m1_0.dist_450e_in1k`](../models/classification.md#repvit) | 3.97 | 2.91 | 1.4x | 33 / 62 | 25 / 40 |
| [`repvit_m1_1.dist_300e_in1k`](../models/classification.md#repvit) | 4.01 | 2.81 | 1.4x | 36 / 66 | 28 / 46 |
| [`repvit_m1_1.dist_450e_in1k`](../models/classification.md#repvit) | 3.99 | 2.82 | 1.4x | 36 / 66 | 28 / 46 |
| [`repvit_m1_5.dist_300e_in1k`](../models/classification.md#repvit) | 5.96 | 4.01 | 1.5x | 47 / 76 | 39 / 56 |
| [`repvit_m1_5.dist_450e_in1k`](../models/classification.md#repvit) | 5.88 | 4.01 | 1.5x | 47 / 76 | 39 / 56 |
| [`repvit_m2_3.dist_300e_in1k`](../models/classification.md#repvit) | 9.14 | 5.90 | 1.5x | 64 / 108 | 56 / 106 |
| [`repvit_m2_3.dist_450e_in1k`](../models/classification.md#repvit) | 9.16 | 6.00 | 1.5x | 64 / 108 | 56 / 106 |
| [`resnet152.tv2_in1k`](../models/classification.md#resnet) | 11.7 | 6.91 | 1.7x | 135 / 188 | 129 / 188 |
| [`resnet18.tv_in1k`](../models/classification.md#resnet) | 3.03 | 2.39 | 1.3x | 43 / 72 | 35 / 72 |
| [`resnet50.tv2_in1k`](../models/classification.md#resnet) | 5.55 | 3.76 | 1.5x | 69 / 104 | 63 / 104 |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 2.30 | 1.79 | 1.3x | 25 / 52 | 15 / 30 |
| [`shvit_s1.in1k`](../models/classification.md#shvit) | 2.99 | 2.37 | 1.3x | 32 / 62 | 23 / 44 |
| [`shvit_s2.in1k`](../models/classification.md#shvit) | 6.28 | 2.86 | 2.2x | 42 / 70 | 33 / 70 |
| [`shvit_s3.in1k`](../models/classification.md#shvit) | 3.64 | 2.81 | 1.3x | 47 / 76 | 38 / 74 |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 2.29 | 1.83 | 1.3x | 8 / 32 | 7 / 12 |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 3.69 | 2.50 | 1.5x | 26 / 56 | 18 / 36 |
| [`starnet_s2.in1k`](../models/classification.md#starnet) | 3.43 | 2.27 | 1.5x | 27 / 60 | 20 / 42 |
| [`starnet_s3.in1k`](../models/classification.md#starnet) | 4.19 | 2.69 | 1.6x | 31 / 68 | 24 / 50 |
| [`starnet_s4.in1k`](../models/classification.md#starnet) | 5.42 | 3.27 | 1.7x | 35 / 72 | 27 / 54 |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](../models/classification.md#swin) | 13.8 | 10.9 | 1.3x | 198 / 240 | 203 / 238 |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 4.87 | 3.49 | 1.4x | 50 / 94 | 46 / 62 |
| [`tiny_vit_21m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 6.80 | 4.75 | 1.4x | 72 / 112 | 68 / 88 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 4.43 | 3.25 | 1.4x | 38 / 66 | 34 / 60 |
| [`vgg16.tv_in1k`](../models/classification.md#vgg) | 11.8 | 8.53 | 1.4x | 297 / 352 | 286 / 326 |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](../models/classification.md#vit) | 9.15 | 7.53 | 1.2x | 190 / 250 | 182 / 210 |
| [`vit_so400m_patch14_siglip_378.webli_ft_in1k`](../models/classification.md#siglip) | 99.2 | 89.3 | 1.1x | 854 / 864 | 857 / 864 |

### Classification, synthetic, 256x256

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`fastvit_sa24.apple_dist_in1k`](../models/classification.md#fastvit) | 10.0 | 4.73 | 2.1x | 62 / 118 | 55 / 116 |
| [`fastvit_t12.apple_dist_in1k`](../models/classification.md#fastvit) | 6.54 | 2.90 | 2.3x | 35 / 60 | 28 / 58 |
| [`fastvit_t8.apple_dist_in1k`](../models/classification.md#fastvit) | 4.85 | 2.57 | 1.9x | 29 / 58 | 20 / 58 |
| [`shvit_s4.in1k`](../models/classification.md#shvit) | 4.23 | 3.15 | 1.3x | 52 / 84 | 44 / 80 |

### Classification, synthetic, 384x384

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 47.3 | 31.1 | 1.5x | 420 / 484 | 345 / 448 |
| [`tiny_vit_21m_384.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 15.5 | 9.37 | 1.7x | 141 / 170 | 119 / 142 |

### Classification, synthetic, 448x448

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`wd-convnext-tagger-v3`](../models/classification.md#wd_tagger) | 42.8 | 24.8 | 1.7x | 248 / 298 | 235 / 278 |
| [`wd-eva02-large-tagger-v3`](../models/classification.md#wd_tagger) | 184 | 108 | 1.7x | 646 / 664 | 652 / 724 |
| [`wd-vit-large-tagger-v3`](../models/classification.md#wd_tagger) | 100 | 84.8 | 1.2x | 646 / 664 | 648 / 662 |
| [`wd-vit-tagger-v3`](../models/classification.md#wd_tagger) | 26.7 | 24.6 | 1.1x | 224 / 266 | 221 / 246 |

### Classification, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`tiny_vit_21m_512.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 28.2 | 16.2 | 1.7x | 296 / 366 | 243 / 280 |

## Segmentation

### Segmentation, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bisenet-face-parsing`](../models/segmentation.md#bisenet) | 15.4 | 9.71 | 1.6x | 51 / 72 | 61 / 116 |
| [`segformer-b2-clothes`](../models/segmentation.md#segformer) | 49.2 | 20.1 | 2.4x | 129 / 148 | 115 / 156 |
| [`segformer-b5-face-parsing`](../models/segmentation.md#segformer) | 106 | 44.2 | 2.4x | 252 / 272 | 253 / 292 |

### Segmentation, synthetic, 1024x768

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`sapiens2-seg-0.4b`](../models/segmentation.md#sapiens2) | 817 | 477 | 1.7x | 1092 / 1182 | 1093 / 1260 |
| [`sapiens2-seg-1b`](../models/segmentation.md#sapiens2) | 2172 | 1357 | 1.6x | 3131 / 3330 | 3125 / 3248 |

### Segmentation, synthetic, 1024x2048

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`deeplabv3-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 307 | 192 | 1.6x | 411 / 452 | 356 / 414 |
| [`deeplabv3plus-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 343 | 151 | 2.3x | 396 / 452 | 355 / 416 |
| [`dinov2-b-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 223 | 116 | 1.9x | 579 / 684 | 257 / 304 |
| [`dinov2-l-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 533 | 356 | 1.5x | 995 / 1064 | 691 / 764 |
| [`dinov2-s-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 131 | 43.3 | 3.0x | 456 / 496 | 107 / 138 |
| [`eomt-l-dinov2-ade20k`](../models/segmentation.md#eomt) | 307 | 243 | 1.3x | 1334 / 1484 | 938 / 1004 |
| [`eomt-l-dinov3-ade20k`](../models/segmentation.md#eomt) | 362 | 296 | 1.2x | 1332 / 1464 | 937 / 984 |
| [`fcn-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 271 | 150 | 1.8x | 327 / 392 | 288 / 374 |
| [`hrnet-w48-fcn-ade20k`](../models/segmentation.md#mmseg) | 214 | 75.1 | 2.8x | 333 / 370 | 268 / 406 |
| [`mask2former-swinl-ade20k`](../models/segmentation.md#mask2former) | 691 | 288 | 2.4x | 966 / 1014 | 788 / 810 |
| [`oneformer-swinl-ade20k`](../models/segmentation.md#oneformer) | 893 | 356 | 2.5x | 1707 / 1800 | 817 / 858 |
| [`pspnet-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 296 | 140 | 2.1x | 350 / 412 | 335 / 414 |
| [`sapiens-seg-0.3b-goliath`](../models/segmentation.md#sapiens) | 694 | 526 | 1.3x | 1266 / 1402 | 1555 / 1662 |
| [`sapiens-seg-1b-goliath`](../models/segmentation.md#sapiens) | 1375 | 1161 | 1.2x | 2866 / 2984 | 3158 / 3304 |
| [`segformer-b0-ade20k`](../models/segmentation.md#segformer) | 99.2 | 16.7 | 5.9x | 225 / 236 | 91 / 160 |
| [`segformer-b5-ade20k`](../models/segmentation.md#segformer) | 327 | 149 | 2.2x | 421 / 450 | 355 / 470 |
| [`segnext-mscan-b-ade20k`](../models/segmentation.md#segnext) | 274 | 60.9 | 4.5x | 261 / 304 | 176 / 248 |
| [`segnext-mscan-l-ade20k`](../models/segmentation.md#segnext) | 408 | 101 | 4.0x | 302 / 338 | 235 / 302 |
| [`segnext-mscan-s-ade20k`](../models/segmentation.md#segnext) | 178 | 35.1 | 5.1x | 235 / 282 | 150 / 206 |
| [`segnext-mscan-t-ade20k`](../models/segmentation.md#segnext) | 144 | 24.7 | 5.8x | 217 / 258 | 89 / 162 |

## Matting

### Matting, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ben2`](../models/matting.md#ben2) | 719 | 321 | 2.2x | 901 / 1016 | 663 / 894 |
| [`birefnet`](../models/matting.md#birefnet) | 904 | 383 | 2.4x | 989 / 1096 | 867 / 988 |
| [`birefnet-hr-matting`](../models/matting.md#birefnet) | 3442 | 1541 | 2.2x | 2560 / 2760 | 2027 / 2488 |
| [`birefnet-lite`](../models/matting.md#birefnet) | 407 | 179 | 2.3x | 557 / 596 | 439 / 494 |
| [`birefnet-matting`](../models/matting.md#birefnet) | 903 | 391 | 2.3x | 989 / 1096 | 867 / 988 |
| [`birefnet-portrait`](../models/matting.md#birefnet) | 903 | 393 | 2.3x | 989 / 1096 | 867 / 988 |
| [`inspyrenet`](../models/matting.md#inspyrenet) | 706 | 280 | 2.5x | 1145 / 1476 | 1018 / 1110 |
| [`inspyrenet-fast`](../models/matting.md#inspyrenet) | 104 | 46.8 | 2.2x | 350 / 438 | 338 / 418 |
| [`isnet`](../models/matting.md#isnet) | 129 | 54.8 | 2.4x | 496 / 522 | 219 / 258 |
| [`isnet-general-use`](../models/matting.md#isnet) | 129 | 54.7 | 2.4x | 496 / 522 | 225 / 300 |
| [`matanyone`](../models/matting.md#matanyone) | 5720 | 1751 | 3.3x | 2046 / 2350 | 1441 / 1584 |
| [`rmbg-2.0`](../models/matting.md#birefnet) | 904 | 385 | 2.3x | 989 / 1096 | 867 / 988 |
| [`u2net`](../models/matting.md#u2net) | 52.0 | 23.7 | 2.2x | 236 / 300 | 161 / 220 |
| [`u2net-human-seg`](../models/matting.md#u2net) | 52.0 | 24.2 | 2.2x | 236 / 300 | 161 / 222 |
| [`u2netp`](../models/matting.md#u2net) | 30.0 | 14.4 | 2.1x | 138 / 196 | 77 / 132 |
| [`vitmatte-b`](../models/matting.md#vitmatte) | 1057 | 509 | 2.1x | 716 / 796 | 685 / 752 |
| [`vitmatte-s`](../models/matting.md#vitmatte) | 628 | 269 | 2.3x | 569 / 650 | 553 / 606 |

## Edges

### Edges, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anyline`](../models/edges.md#anyline) | 268 | 72.2 | 3.7x | 648 / 702 | 232 / 282 |
| [`hed`](../models/edges.md#hed) | 66.2 | 37.8 | 1.8x | 192 / 224 | 169 / 224 |
| [`lineart`](../models/edges.md#lineart) | 136 | 55.4 | 2.5x | 222 / 264 | 138 / 184 |
| [`lineart-anime`](../models/edges.md#lineart_anime) | 57.3 | 25.7 | 2.2x | 218 / 244 | 217 / 246 |
| [`lineart-coarse`](../models/edges.md#lineart) | 136 | 55.5 | 2.5x | 222 / 264 | 138 / 184 |
| [`mlsd`](../models/edges.md#mlsd) | 53.3 | 24.9 | 2.1x | 132 / 190 | 124 / 192 |
| [`pidinet`](../models/edges.md#pidinet) | 96.6 | 57.5 | 1.7x | 330 / 392 | 258 / 290 |
| [`teed`](../models/edges.md#teed) | 37.0 | 10.9 | 3.4x | 122 / 146 | 68 / 128 |

## Promptable segmentation

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`clipseg`](../models/promptable_segmentation.md#clipseg) | 21.3 | 15.1 | 1.4x | 306 / 336 | 314 / 364 |
| [`edgetam`](../models/promptable_segmentation.md#edgetam) | 53.2 | 27.9 | 1.9x | 100 / 142 | 125 / 232 |
| [`efficientvit-sam-l0`](../models/promptable_segmentation.md#efficientvit_sam) | 49.2 (golden fail) | 22.3 | – | – | 134 / 238 |
| [`efficientvit-sam-l1`](../models/promptable_segmentation.md#efficientvit_sam) | 57.0 | 26.2 (golden fail) | – | 157 / 196 | – |
| [`efficientvit-sam-l2`](../models/promptable_segmentation.md#efficientvit_sam) | 66.9 | 31.3 | 2.1x | 183 / 220 | 185 / 288 |
| [`efficientvit-sam-xl0`](../models/promptable_segmentation.md#efficientvit_sam) | 113 | 68.8 | 1.6x | 398 / 486 | 354 / 450 |
| [`efficientvit-sam-xl1`](../models/promptable_segmentation.md#efficientvit_sam) | 177 | 105 | 1.7x | 563 / 656 | 519 / 642 |
| [`insid3-vitl16`](../models/promptable_segmentation.md#insid3) | 1491 | 1118 | 1.3x | 963 / 1068 | 963 / 1068 |
| [`mobile-sam`](../models/promptable_segmentation.md#mobile_sam) | 76.3 | 38.9 (golden fail) | – | 140 / 170 | – |
| [`sam-hq-vit-b`](../models/promptable_segmentation.md#sam_hq) | 299 | 201 | 1.5x | 340 / 382 | 348 / 488 |
| [`sam-hq-vit-h`](../models/promptable_segmentation.md#sam_hq) | 1249 | 836 | 1.5x | 1445 / 1486 | 1472 / 1652 |
| [`sam-hq-vit-l`](../models/promptable_segmentation.md#sam_hq) | 727 | 450 | 1.6x | 795 / 824 | 791 / 950 |
| [`sam-vit-b`](../models/promptable_segmentation.md#sam) | 282 | 181 | 1.6x | 330 / 360 | 326 / 404 |
| [`sam-vit-h`](../models/promptable_segmentation.md#sam) | 1232 | 821 | 1.5x | 1429 / 1486 | 1448 / 1568 |
| [`sam-vit-l`](../models/promptable_segmentation.md#sam) | 709 | 431 | 1.6x | 782 / 822 | 770 / 866 |
| [`sam2.1-hiera-base-plus`](../models/promptable_segmentation.md#sam2) | 229 | 133 | 1.7x | 377 / 404 | 366 / 432 |
| [`sam2.1-hiera-large`](../models/promptable_segmentation.md#sam2) | 455 | 292 | 1.6x | 707 / 750 | 686 / 758 |
| [`sam2.1-hiera-small`](../models/promptable_segmentation.md#sam2) | 131 | 77.0 (golden fail) | – | 283 / 308 | – |
| [`sam2.1-hiera-tiny`](../models/promptable_segmentation.md#sam2) | 116 | 67.3 | 1.7x | 269 / 302 | 263 / 330 |
| [`sam3`](../models/promptable_segmentation.md#sam3) | 982 | 735 | 1.3x | 1792 / 1826 | 1904 / 2028 |
| [`sam3.1`](../models/promptable_segmentation.md#sam3) | 985 | 764 | 1.3x | 1792 / 1826 | 1904 / 2028 |

## Detection

### Detection, synthetic, 383x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`cellpose-sam`](../models/detection.md#cellpose_sam) | 1021 | 647 | 1.6x | 777 / 836 | 712 / 780 |

### Detection, synthetic, 800x1344

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`deepforest-bird`](../models/detection.md#deepforest) | 136 | 62.4 | 2.2x | 222 / 256 | 191 / 218 |
| [`deepforest-tree`](../models/detection.md#deepforest) | 138 | 64.4 | 2.1x | 222 / 256 | 191 / 218 |
| [`deim-l-coco`](../models/detection.md#dfine) | 75.1 | 22.1 | 3.4x | 120 / 134 | 115 / 144 |
| [`deim-m-coco`](../models/detection.md#dfine) | 64.9 | 16.6 | 3.9x | 94 / 122 | 92 / 112 |
| [`deim-n-coco`](../models/detection.md#dfine) | 46.8 | 6.43 | 7.3x | 44 / 56 | 38 / 58 |
| [`deim-s-coco`](../models/detection.md#dfine) | 54.8 | 10.3 | 5.3x | 73 / 90 | 72 / 96 |
| [`deim-x-coco`](../models/detection.md#dfine) | 86.5 | 37.8 | 2.3x | 195 / 220 | 191 / 228 |
| [`detr-r101-coco`](../models/detection.md#detr) | 123 | 60.6 | 2.0x | 284 / 330 | 232 / 292 |
| [`detr-r50-coco`](../models/detection.md#detr) | 87.2 | 40.9 | 2.1x | 247 / 294 | 196 / 256 |
| [`dfine-l-coco`](../models/detection.md#dfine) | 78.3 | 22.2 | 3.5x | 120 / 134 | 115 / 144 |
| [`dfine-l-obj2coco`](../models/detection.md#dfine) | 78.3 | 21.9 | 3.6x | 120 / 134 | 115 / 144 |
| [`dfine-m-coco`](../models/detection.md#dfine) | 63.5 | 16.2 | 3.9x | 94 / 124 | 92 / 124 |
| [`dfine-m-obj2coco`](../models/detection.md#dfine) | 63.5 | 16.4 | 3.9x | 94 / 122 | 92 / 124 |
| [`dfine-n-coco`](../models/detection.md#dfine) | 46.1 | 6.50 | 7.1x | 44 / 56 | 38 / 58 |
| [`dfine-s-coco`](../models/detection.md#dfine) | 54.4 | 10.1 | 5.4x | 73 / 90 | 72 / 96 |
| [`dfine-s-obj2coco`](../models/detection.md#dfine) | 50.8 | 10.2 | 5.0x | 73 / 90 | 72 / 96 |
| [`dfine-x-coco`](../models/detection.md#dfine) | 88.2 | 36.6 | 2.4x | 195 / 220 | 191 / 228 |
| [`dfine-x-obj2coco`](../models/detection.md#dfine) | 87.3 | 37.8 | 2.3x | 195 / 220 | 191 / 228 |
| [`faster-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 157 | 83.4 | 1.9x | 309 / 342 | 291 / 322 |
| [`grounding-dino-base`](../models/detection.md#grounding_dino) | 857 | 243 | 3.5x | 698 / 822 | 659 / 706 |
| [`grounding-dino-tiny`](../models/detection.md#grounding_dino) | 691 | 183 | 3.8x | 583 / 690 | 549 / 624 |
| [`llmdet-base`](../models/detection.md#grounding_dino) | 858 | 245 | 3.5x | 699 / 822 | 660 / 708 |
| [`llmdet-large`](../models/detection.md#grounding_dino) | 3052 | 707 | 4.3x | 1585 / 1806 | 1113 / 1230 |
| [`llmdet-tiny`](../models/detection.md#grounding_dino) | 693 | 184 | 3.8x | 584 / 690 | 550 / 624 |
| [`lw-detr-large-coco`](../models/detection.md#lwdetr) | 48.4 | 29.4 | 1.6x | 145 / 160 | 147 / 212 |
| [`lw-detr-medium-coco`](../models/detection.md#lwdetr) | 35.5 | 20.1 | 1.8x | 87 / 112 | 91 / 162 |
| [`lw-detr-small-coco`](../models/detection.md#lwdetr) | 35.2 | 14.6 | 2.4x | 57 / 70 | 62 / 96 |
| [`lw-detr-tiny-coco`](../models/detection.md#lwdetr) | 30.6 | 11.7 | 2.6x | 52 / 66 | 57 / 92 |
| [`lw-detr-xlarge-coco`](../models/detection.md#lwdetr) | 81.2 | 53.1 | 1.5x | 285 / 310 | 293 / 376 |
| [`mask-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 165 | 89.8 | 1.8x | 319 / 364 | 296 / 344 |
| [`mm-grounding-dino-base`](../models/detection.md#grounding_dino) | 853 | 243 | 3.5x | 699 / 822 | 660 / 708 |
| [`mm-grounding-dino-large`](../models/detection.md#grounding_dino) | 3057 | 703 | 4.4x | 1585 / 1806 | 1113 / 1232 |
| [`mm-grounding-dino-tiny`](../models/detection.md#grounding_dino) | 684 | 183 | 3.7x | 584 / 690 | 550 / 626 |
| [`owlv2-b16`](../models/detection.md#owlv2) | 191 | 147 | 1.3x | 396 / 428 | 398 / 428 |
| [`owlv2-l14`](../models/detection.md#owlv2) | 832 | 669 | 1.2x | 996 / 1024 | 998 / 1044 |
| [`rf-detr-l-coco`](../models/detection.md#rfdetr) | 42.6 | 22.7 | 1.9x | 105 / 118 | 102 / 142 |
| [`rf-detr-m-coco`](../models/detection.md#rfdetr) | 41.9 | 16.8 | 2.5x | 97 / 122 | 94 / 124 |
| [`rf-detr-n-coco`](../models/detection.md#rfdetr) | 35.8 | 9.39 | 3.8x | 83 / 92 | 80 / 114 |
| [`rf-detr-s-coco`](../models/detection.md#rfdetr) | 38.2 | 13.7 | 2.8x | 91 / 116 | 88 / 122 |
| [`rf-detr-seg-2xl-coco`](../models/detection.md#rfdetr) | 173 | 68.8 | 2.5x | 169 / 206 | 176 / 230 |
| [`rf-detr-seg-l-coco`](../models/detection.md#rfdetr) | 75.0 | 27.3 | 2.7x | 120 / 142 | 119 / 146 |
| [`rf-detr-seg-m-coco`](../models/detection.md#rfdetr) | 64.7 | 21.8 | 3.0x | 111 / 126 | 110 / 150 |
| [`rf-detr-seg-n-coco`](../models/detection.md#rfdetr) | 48.2 | 13.2 | 3.6x | 96 / 120 | 94 / 144 |
| [`rf-detr-seg-s-coco`](../models/detection.md#rfdetr) | 53.8 | 16.5 | 3.3x | 103 / 122 | 101 / 148 |
| [`rf-detr-seg-xl-coco`](../models/detection.md#rfdetr) | 105 | 44.3 | 2.4x | 142 / 164 | 142 / 188 |
| [`rtdetrv2-l-coco`](../models/detection.md#rtdetrv2) | 60.6 | 24.9 | 2.4x | 136 / 162 | 144 / 190 |
| [`rtdetrv2-m-coco`](../models/detection.md#rtdetrv2) | 46.7 | 16.5 | 2.8x | 113 / 132 | 113 / 160 |
| [`rtdetrv2-ms-coco`](../models/detection.md#rtdetrv2) | 52.0 | 20.8 | 2.5x | 124 / 164 | 122 / 170 |
| [`rtdetrv2-s-coco`](../models/detection.md#rtdetrv2) | 36.5 | 12.4 | 2.9x | 92 / 108 | 87 / 114 |
| [`rtdetrv2-x-coco`](../models/detection.md#rtdetrv2) | 85.4 | 38.5 | 2.2x | 212 / 238 | 212 / 288 |
| [`rtdetrv4-l-coco`](../models/detection.md#dfine) | 76.7 | 22.7 | 3.4x | 120 / 134 | 115 / 144 |
| [`rtdetrv4-m-coco`](../models/detection.md#dfine) | 63.3 | 16.3 | 3.9x | 94 / 122 | 92 / 124 |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | 51.9 | 10.2 | 5.1x | 73 / 90 | 72 / 96 |
| [`rtdetrv4-x-coco`](../models/detection.md#dfine) | 88.5 | 38.5 | 2.3x | 195 / 220 | 191 / 228 |
| [`rtmdet-l-coco`](../models/detection.md#rtmdet) | 51.3 | 32.2 | 1.6x | 158 / 190 | 142 / 234 |
| [`rtmdet-m-coco`](../models/detection.md#rtmdet) | 37.9 | 22.2 | 1.7x | 92 / 112 | 81 / 214 |
| [`rtmdet-m-person`](../models/detection.md#rtmdet) | 35.6 | 20.0 | 1.8x | 92 / 112 | 81 / 214 |
| [`rtmdet-nano-person`](../models/detection.md#rtmdet) | 36.5 | 5.46 | 6.7x | 9 / 28 | 13 / 50 |
| [`rtmdet-s-coco`](../models/detection.md#rtmdet) | 29.1 | 12.2 | 2.4x | 49 / 82 | 43 / 102 |
| [`rtmdet-tiny-coco`](../models/detection.md#rtmdet) | 28.2 | 10.8 | 2.6x | 36 / 56 | 33 / 82 |
| [`rtmdet-x-coco`](../models/detection.md#rtmdet) | 85.6 | 56.6 | 1.5x | 253 / 298 | 233 / 342 |
| [`tatr-detection`](../models/detection.md#table_transformer) | 21.0 | 10.9 | 1.9x | 96 / 144 | 84 / 104 |
| [`tatr-structure`](../models/detection.md#table_transformer) | 28.2 | 16.0 | 1.8x | 112 / 166 | 94 / 124 |
| [`tatr-structure-v1.1`](../models/detection.md#table_transformer) | 28.3 | 16.1 | 1.8x | 112 / 166 | 94 / 124 |
| [`yolox-l`](../models/detection.md#yolox) | 43.8 | 29.2 | 1.5x | 151 / 170 | 151 / 234 |
| [`yolox-m`](../models/detection.md#yolox) | 31.0 | 18.7 | 1.7x | 87 / 112 | 90 / 194 |
| [`yolox-s`](../models/detection.md#yolox) | 25.3 | 10.3 | 2.5x | 46 / 60 | 52 / 104 |
| [`yolox-tiny`](../models/detection.md#yolox) | 25.8 | 6.32 | 4.1x | 22 / 36 | 27 / 80 |
| [`yolox-x`](../models/detection.md#yolox) | 71.6 | 50.9 | 1.4x | 246 / 280 | 238 / 318 |

## Ocr

### Ocr, synthetic, 32x128

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`parseq`](../models/ocr.md#parseq) | 8.23 | 8.30 | 1.0x | 69 / 126 | 68 / 126 |
| [`parseq-tiny`](../models/ocr.md#parseq) | 5.83 | 5.87 | 1.0x | 32 / 80 | 32 / 80 |

### Ocr, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ppocrv5-mobile`](../models/ocr.md#ppocrv5) | 780 | 195 | 4.0x | 280 / 354 | 213 / 400 |
| [`ppocrv5-server`](../models/ocr.md#ppocrv5) | 1725 | 634 | 2.7x | 531 / 614 | 470 / 634 |
| [`ppocrv6-medium`](../models/ocr.md#ppocrv6) | 1491 | 475 | 3.1x | 639 / 662 | 328 / 362 |
| [`ppocrv6-small`](../models/ocr.md#ppocrv6) | 705 | 201 | 3.5x | 271 / 316 | 149 / 176 |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | 344 | 91.5 | 3.8x | 238 / 288 | 118 / 190 |

## Vision language

### Vision language, synthetic, 480x640

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`florence-2-base`](../models/vision_language.md#florence2) | 219 | 134 | 1.6x | 646 / 688 | 569 / 652 |
| [`florence-2-base-ft`](../models/vision_language.md#florence2) | 215 (golden fail) | 137 | – | – | 569 / 652 |
| [`florence-2-large`](../models/vision_language.md#florence2) | 503 | 357 | 1.4x | 1877 / 1916 | 1714 / 1776 |
| [`florence-2-large-ft`](../models/vision_language.md#florence2) | 519 | 380 | 1.4x | 1865 / 1896 | 1702 / 1772 |

## Pose

### Pose, synthetic, 256x256

| model | time (ms): portable fp16 | kernels fp32 | peak memory (MiB, allocated / reserved, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-face-landmarker`](../models/pose.md#mediapipe_face) | 7.58 | unsupported | 7 / 54 |

Note: the card has no kernels mode.

### Pose, synthetic, 335x500

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`sapiens2-pose-0.4b`](../models/pose.md#sapiens2_pose) | 2527 | 1327 | 1.9x | 1382 / 1542 | 1383 / 1578 |
| [`sapiens2-pose-1b`](../models/pose.md#sapiens2_pose) | 6877 | 4314 | 1.6x | 3712 / 3950 | 3689 / 3948 |

### Pose, synthetic, 360x640

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`gem-x-body`](../models/pose.md#gemx) | 446 | 321 | 1.4x | 2030 / 2788 | 1892 / 1970 |
| [`nlf-l`](../models/pose.md#nlf) | 183 | 96.4 | 1.9x | 293 / 334 | 291 / 370 |

### Pose, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`gnm-head`](../models/pose.md#gnm_head) | 143 | 131 | 1.1x | 1009 / 1032 | 1003 / 1032 |
| [`gnm-landmarks-l`](../models/pose.md#gnm_landmarks) | 516 | 421 | 1.2x | 879 / 924 | 863 / 904 |
| [`gnm-landmarks-s`](../models/pose.md#gnm_landmarks) | 50.5 | 30.6 | 1.7x | 220 / 242 | 152 / 204 |
| [`sam-3d-body-dinov3-h`](../models/pose.md#sam3dbody) | 4845 | 2814 | 1.7x | 2431 / 3038 | 2352 / 3220 |

### Pose, synthetic, 640x960

| model | time (ms): portable fp16 | kernels fp32 | peak memory (MiB, allocated / reserved, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-hand-landmarker`](../models/pose.md#mediapipe_hand) | 5.06 | unsupported | 18 / 36 |

Note: the card has no kernels mode.

### Pose, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`dwpose-l`](../models/pose.md#rtmpose) | 59.6 | 34.2 | 1.7x | 184 / 244 | 168 / 240 |
| [`dwpose-l-384`](../models/pose.md#rtmpose) | 126 | 70.2 | 1.8x | 276 / 360 | 237 / 338 |
| [`dwpose-m`](../models/pose.md#rtmpose) | 44.4 | 24.6 | 1.8x | 138 / 202 | 129 / 198 |
| [`dwpose-s`](../models/pose.md#rtmpose) | 28.7 | 14.7 | 2.0x | 102 / 180 | 105 / 170 |
| [`dwpose-t`](../models/pose.md#rtmpose) | 24.6 | 13.2 | 1.9x | 85 / 138 | 99 / 150 |
| [`hrnet-w32`](../models/pose.md#hrnet) | 117 | 58.1 | 2.0x | 203 / 302 | 168 / 216 |
| [`hrnet-w32-384`](../models/pose.md#hrnet) | 254 | 121 | 2.1x | 360 / 500 | 259 / 332 |
| [`hrnet-w48`](../models/pose.md#hrnet) | 185 | 91.7 | 2.0x | 270 / 368 | 234 / 286 |
| [`hrnet-w48-384`](../models/pose.md#hrnet) | 402 | 194 | 2.1x | 427 / 564 | 326 / 400 |
| [`retinaface-mobilenet0.25`](../models/pose.md#retinaface) | 21.1 | 12.8 | 1.6x | 84 / 108 | 127 / 174 |
| [`retinaface-resnet50`](../models/pose.md#retinaface) | 139 | 74.6 | 1.9x | 301 / 384 | 274 / 364 |
| [`rf-detr-keypoint-preview`](../models/pose.md#rfdetr_keypoint) | 61.3 | 33.4 | 1.8x | 127 / 152 | 134 / 176 |
| [`rtmo-l`](../models/pose.md#rtmo) | 48.3 | 26.7 | 1.8x | 185 / 208 | 156 / 238 |
| [`rtmo-m`](../models/pose.md#rtmo) | 45.5 (golden fail) | 17.9 | – | – | 110 / 186 |
| [`rtmo-s`](../models/pose.md#rtmo) | 31.2 | 10.5 | 3.0x | 119 / 142 | 80 / 130 |
| [`rtmo-t`](../models/pose.md#rtmo) | 31.6 (golden fail) | 6.65 (golden fail) | – | – | – |
| [`rtmpose-l`](../models/pose.md#rtmpose) | 56.1 | 31.6 | 1.8x | 173 / 238 | 157 / 242 |
| [`rtmpose-l-384`](../models/pose.md#rtmpose) | 121 | 65.7 | 1.8x | 265 / 356 | 226 / 298 |
| [`rtmpose-l-halpe26`](../models/pose.md#rtmpose) | 56.7 | 31.7 | 1.8x | 174 / 238 | 158 / 242 |
| [`rtmpose-l-halpe26-384`](../models/pose.md#rtmpose) | 121 | 66.2 | 1.8x | 266 / 356 | 227 / 298 |
| [`rtmpose-m`](../models/pose.md#rtmpose) | 41.6 | 22.2 | 1.9x | 129 / 178 | 121 / 198 |
| [`rtmpose-m-384`](../models/pose.md#rtmpose) | 85.7 | 44.2 | 1.9x | 200 / 234 | 179 / 254 |
| [`rtmpose-m-ap10k`](../models/pose.md#rtmpose) | 53.0 | 27.4 | 1.9x | 150 / 220 | 142 / 198 |
| [`rtmpose-m-face6`](../models/pose.md#rtmpose) | 55.8 | 29.0 | 1.9x | 149 / 196 | 148 / 196 |
| [`rtmpose-m-halpe26`](../models/pose.md#rtmpose) | 41.4 | 22.3 | 1.9x | 130 / 178 | 121 / 196 |
| [`rtmpose-m-halpe26-384`](../models/pose.md#rtmpose) | 85.8 | 44.3 | 1.9x | 201 / 234 | 179 / 254 |
| [`rtmpose-m-hand5`](../models/pose.md#rtmpose) | 53.0 | 27.5 | 1.9x | 151 / 220 | 142 / 198 |
| [`rtmpose-s`](../models/pose.md#rtmpose) | 25.5 | 12.2 | 2.1x | 89 / 158 | 96 / 156 |
| [`rtmpose-s-face6`](../models/pose.md#rtmpose) | 34.9 (golden fail) | 16.5 | – | – | 118 / 180 |
| [`rtmpose-s-halpe26`](../models/pose.md#rtmpose) | 25.4 | 12.2 | 2.1x | 89 / 158 | 96 / 138 |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 22.6 | 10.8 | 2.1x | 81 / 134 | 89 / 134 |
| [`rtmpose-t-face6`](../models/pose.md#rtmpose) | 29.9 | 14.7 | 2.0x | 98 / 156 | 109 / 156 |
| [`rtmpose-t-halpe26`](../models/pose.md#rtmpose) | 22.5 | 11.0 | 2.1x | 81 / 136 | 89 / 134 |
| [`rtmpose-x-halpe26-384`](../models/pose.md#rtmpose) | 201 | 124 (golden fail) | – | 346 / 440 | – |
| [`rtmw-l`](../models/pose.md#rtmpose) | 110 | 49.8 | 2.2x | 221 / 288 | 204 / 266 |
| [`rtmw-l-384`](../models/pose.md#rtmpose) | 217 | 105 | 2.1x | 322 / 428 | 283 / 384 |
| [`rtmw-m`](../models/pose.md#rtmpose) | 77.7 (golden fail) | 36.7 | – | – | 158 / 246 |
| [`rtmw-x`](../models/pose.md#rtmpose) | 167 | 84.9 | 2.0x | 305 / 370 | 280 / 350 |
| [`rtmw-x-384`](../models/pose.md#rtmpose) | 336 | 184 | 1.8x | 426 / 532 | 370 / 468 |
| [`vitpose-base`](../models/pose.md#vitpose) | 106 | 79.8 | 1.3x | 276 / 304 | 296 / 324 |
| [`vitpose-base-simple`](../models/pose.md#vitpose) | 117 | 73.9 | 1.6x | 290 / 324 | 288 / 304 |
| [`vitpose-plus-base`](../models/pose.md#vitpose) | 107 | 79.3 | 1.4x | 276 / 304 | 296 / 324 |
| [`vitpose-plus-huge`](../models/pose.md#vitpose) | 533 | 445 | 1.2x | 1359 / 1404 | 1389 / 1424 |
| [`vitpose-plus-large`](../models/pose.md#vitpose) | 286 | 238 | 1.2x | 713 / 744 | 737 / 764 |
| [`vitpose-plus-small`](../models/pose.md#vitpose) | 49.9 | 36.0 | 1.4x | 141 / 178 | 150 / 220 |
| [`yunet-n`](../models/pose.md#yunet) | 28.0 | 12.6 | 2.2x | 96 / 126 | 103 / 150 |
| [`yunet-s`](../models/pose.md#yunet) | 24.2 | 11.1 | 2.2x | 96 / 126 | 103 / 148 |

## Features

### Features, synthetic, 224x224

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bioclip`](../models/features.md#bioclip) | 9.01 | 7.55 | 1.2x | 189 / 252 | 182 / 212 |
| [`bioclip-2`](../models/features.md#bioclip) | 32.9 | 29.3 | 1.1x | 608 / 652 | 601 / 632 |
| [`c-radio-v3-b`](../models/features.md#c_radio) | 9.22 | 7.32 | 1.3x | 214 / 246 | 216 / 246 |
| [`c-radio-v3-g`](../models/features.md#c_radio) | 76.0 | 68.8 | 1.1x | 2263 / 2310 | 2267 / 2290 |
| [`c-radio-v3-h`](../models/features.md#c_radio) | 43.3 | 41.2 | 1.1x | 1286 / 1350 | 1289 / 1308 |
| [`c-radio-v3-l`](../models/features.md#c_radio) | 25.5 | 19.5 | 1.3x | 645 / 688 | 647 / 688 |
| [`c-radio-v4-h`](../models/features.md#c_radio) | 43.7 | 39.2 | 1.1x | 1286 / 1348 | 1289 / 1310 |
| [`c-radio-v4-so400m`](../models/features.md#c_radio) | 33.5 | 30.9 | 1.1x | 861 / 888 | 864 / 888 |
| [`clip-b16-laion2b`](../models/features.md#clip) | 9.00 | 7.84 | 1.1x | 189 / 252 | 182 / 212 |
| [`clip-b16-openai`](../models/features.md#clip) | 9.62 | 7.97 | 1.2x | 190 / 252 | 181 / 212 |
| [`clip-h14-378-dfn5b`](../models/features.md#clip) | 68.9 | 60.2 | 1.1x | 1240 / 1274 | 1238 / 1272 |
| [`clip-h14-dfn5b`](../models/features.md#clip) | 68.9 | 60.0 | 1.1x | 1238 / 1274 | 1236 / 1274 |
| [`clip-h14-laion2b`](../models/features.md#clip) | 64.5 | 59.2 | 1.1x | 1236 / 1274 | 1236 / 1272 |
| [`clip-l14-336-openai`](../models/features.md#clip) | 35.2 | 29.3 | 1.2x | 611 / 632 | 600 / 632 |
| [`clip-l14-datacompxl`](../models/features.md#clip) | 32.5 | 29.2 | 1.1x | 608 / 632 | 601 / 632 |
| [`clip-l14-dfn2b`](../models/features.md#clip) | 35.2 | 29.3 | 1.2x | 610 / 632 | 600 / 632 |
| [`clip-l14-laion2b`](../models/features.md#clip) | 31.1 | 29.3 | 1.1x | 608 / 632 | 601 / 632 |
| [`clip-l14-openai`](../models/features.md#clip) | 35.2 | 29.7 | 1.2x | 610 / 632 | 600 / 632 |
| [`convnext_base.fb_in22k`](../models/features.md#convnext_features) | 27.6 | 9.56 | 2.9x | 186 / 194 | 185 / 218 |
| [`convnext_large.fb_in22k`](../models/features.md#convnext_features) | 28.0 | 14.9 | 1.9x | 397 / 412 | 396 / 430 |
| [`convnext_small.fb_in22k`](../models/features.md#convnext_features) | 27.5 | 7.36 | 3.7x | 111 / 130 | 110 / 152 |
| [`convnext_tiny.fb_in22k`](../models/features.md#convnext_features) | 15.5 | 4.76 | 3.2x | 70 / 90 | 69 / 110 |
| [`dinov2-vitb14`](../models/features.md#dinov2) | 15.0 | 9.91 | 1.5x | 191 / 228 | 194 / 230 |
| [`dinov2-vitb14-reg`](../models/features.md#dinov2) | 12.2 | 9.79 | 1.2x | 191 / 230 | 194 / 230 |
| [`dinov2-vitg14`](../models/features.md#dinov2) | 123 | 94.3 | 1.3x | 2192 / 2210 | 2195 / 2210 |
| [`dinov2-vitg14-reg`](../models/features.md#dinov2) | 116 | 94.3 | 1.2x | 2194 / 2208 | 2195 / 2210 |
| [`dinov2-vitl14`](../models/features.md#dinov2) | 38.1 | 28.7 | 1.3x | 609 / 630 | 612 / 650 |
| [`dinov2-vitl14-reg`](../models/features.md#dinov2) | 34.8 | 28.7 | 1.2x | 611 / 632 | 612 / 650 |
| [`dinov2-vits14`](../models/features.md#dinov2) | 7.25 | 4.61 | 1.6x | 65 / 84 | 48 / 62 |
| [`dinov2-vits14-reg`](../models/features.md#dinov2) | 6.10 | 4.77 | 1.3x | 65 / 84 | 49 / 62 |
| [`dinov3-convnext-base`](../models/features.md#dinov3_convnext) | 24.4 | 9.78 | 2.5x | 185 / 194 | 185 / 218 |
| [`dinov3-convnext-large`](../models/features.md#dinov3_convnext) | 25.7 | 15.0 | 1.7x | 396 / 410 | 396 / 434 |
| [`dinov3-convnext-small`](../models/features.md#dinov3_convnext) | 25.9 | 7.59 | 3.4x | 111 / 130 | 110 / 154 |
| [`dinov3-convnext-tiny`](../models/features.md#dinov3_convnext) | 14.3 | 4.73 | 3.0x | 69 / 90 | 69 / 112 |
| [`dinov3-vitb16`](../models/features.md#dinov3) | 10.8 | 7.21 | 1.5x | 187 / 212 | 167 / 210 |
| [`dinov3-vith16plus`](../models/features.md#dinov3) | 70.4 | 51.8 | 1.4x | 1633 / 1654 | 1609 / 1650 |
| [`dinov3-vitl16`](../models/features.md#dinov3) | 29.8 | 18.7 | 1.6x | 603 / 634 | 583 / 630 |
| [`dinov3-vits16`](../models/features.md#dinov3) | 5.30 | 3.94 | 1.3x | 63 / 84 | 44 / 62 |
| [`pe-core-b16-224`](../models/features.md#perception_encoder) | 11.6 | 7.95 | 1.5x | 205 / 252 | 197 / 230 |
| [`pe-core-g14-448`](../models/features.md#perception_encoder) | 162 | 124 | 1.3x | 3617 / 3632 | 3625 / 3654 |
| [`pe-core-l14-336`](../models/features.md#perception_encoder) | 40.8 | 30.8 | 1.3x | 635 / 672 | 627 / 654 |
| [`pe-core-s16-384`](../models/features.md#perception_encoder) | 5.49 | 4.62 | 1.2x | 69 / 88 | 60 / 86 |
| [`pe-core-t16-384`](../models/features.md#perception_encoder) | 4.00 | 3.21 | 1.2x | 34 / 60 | 24 / 40 |
| [`pe-spatial-b16-512`](../models/features.md#perception_encoder) | 11.5 | 8.08 | 1.4x | 191 / 252 | 183 / 210 |
| [`pe-spatial-g14-448`](../models/features.md#perception_encoder) | 163 | 123 | 1.3x | 3559 / 3572 | 3568 / 3636 |
| [`pe-spatial-l14-448`](../models/features.md#perception_encoder) | 40.2 | 30.1 | 1.3x | 610 / 634 | 602 / 634 |
| [`pe-spatial-s16-512`](../models/features.md#perception_encoder) | 5.29 | 4.31 | 1.2x | 65 / 88 | 56 / 80 |
| [`pe-spatial-t16-512`](../models/features.md#perception_encoder) | 3.73 | 2.69 | 1.4x | 33 / 60 | 23 / 36 |
| [`siglip2-b16-256`](../models/features.md#siglip2) | 9.30 | 7.89 | 1.2x | 202 / 250 | 195 / 232 |
| [`siglip2-b16-512`](../models/features.md#siglip2) | 9.34 | 7.83 | 1.2x | 203 / 250 | 196 / 232 |
| [`siglip2-g16-256`](../models/features.md#siglip2) | 75.0 | 68.5 | 1.1x | 2248 / 2274 | 2250 / 2276 |
| [`siglip2-g16-384`](../models/features.md#siglip2) | 75.1 | 69.2 | 1.1x | 2249 / 2274 | 2251 / 2274 |
| [`siglip2-l16-256`](../models/features.md#siglip2) | 25.1 | 20.7 | 1.2x | 629 / 652 | 622 / 652 |
| [`siglip2-l16-512`](../models/features.md#siglip2) | 25.0 | 20.7 | 1.2x | 631 / 652 | 624 / 652 |
| [`siglip2-so400m14-224`](../models/features.md#siglip2) | 34.4 | 32.6 | 1.1x | 845 / 874 | 838 / 872 |
| [`siglip2-so400m14-378`](../models/features.md#siglip2) | 34.2 | 33.2 | 1.0x | 846 / 874 | 839 / 872 |
| [`siglip2-so400m16-256`](../models/features.md#siglip2) | 33.3 | 30.5 | 1.1x | 843 / 872 | 837 / 874 |
| [`siglip2-so400m16-512`](../models/features.md#siglip2) | 33.3 | 30.6 | 1.1x | 845 / 872 | 838 / 874 |
| [`tipsv2-b14`](../models/features.md#tipsv2) | 11.2 | 9.61 | 1.2x | 190 / 228 | 192 / 230 |
| [`tipsv2-l14`](../models/features.md#tipsv2) | 33.6 | 28.7 | 1.2x | 607 / 630 | 609 / 632 |
| [`vjepa2-vitg-fpc64-256`](../models/features.md#vjepa2) | 76.6 | 64.0 | 1.2x | 1960 / 1972 | 1956 / 1970 |
| [`vjepa2-vitl-fpc64-256`](../models/features.md#vjepa2) | 28.3 | 19.6 | 1.4x | 607 / 632 | 603 / 630 |

## Retrieval

### Retrieval, synthetic, 480x640

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bioclip-2-text`](../models/retrieval.md#image_text) | 34.4 | 29.8 | 1.2x | 835 / 848 | 838 / 892 |
| [`bioclip-text`](../models/retrieval.md#image_text) | 17.7 | 8.52 | 2.1x | 305 / 310 | 307 / 336 |
| [`boq-dinov2`](../models/retrieval.md#boq) | 31.5 | 17.7 | 1.8x | 207 / 214 | 218 / 238 |
| [`clip-b16-openai-text`](../models/retrieval.md#image_text) | 18.8 | 8.30 | 2.3x | 305 / 310 | 307 / 336 |
| [`clip-b32-openai-text`](../models/retrieval.md#image_text) | 18.5 | 5.24 | 3.5x | 308 / 330 | 316 / 354 |
| [`clip-l14-openai-text`](../models/retrieval.md#image_text) | 36.3 | 30.0 | 1.2x | 837 / 848 | 837 / 892 |
| [`lvface-b`](../models/retrieval.md#lvface) | 28.9 | 8.93 | 3.2x | 232 / 258 | 232 / 260 |
| [`lvface-l`](../models/retrieval.md#lvface) | 30.3 | 13.9 | 2.2x | 503 / 528 | 504 / 530 |
| [`lvface-s`](../models/retrieval.md#lvface) | 15.6 | 5.58 | 2.8x | 159 / 172 | 160 / 194 |
| [`lvface-t`](../models/retrieval.md#lvface) | 15.4 | 3.10 | 5.0x | 50 / 62 | 50 / 84 |
| [`megaloc`](../models/retrieval.md#megaloc) | 32.8 | 20.1 | 1.6x | 460 / 470 | 473 / 494 |
| [`siglip2-b16-256-text`](../models/retrieval.md#image_text) | 20.7 | 8.42 | 2.5x | 360 / 366 | 363 / 412 |
| [`siglip2-l16-256-text`](../models/retrieval.md#image_text) | 36.2 | 22.1 | 1.6x | 1201 / 1208 | 1204 / 1252 |

## Calibration

### Calibration, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anycalib-pinhole`](../models/calibration.md#anycalib) | 220 | 53.2 | 4.1x | 678 / 704 | 691 / 752 |
| [`geocalib-pinhole`](../models/calibration.md#geocalib) | 332 | 67.4 | 4.9x | 275 / 340 | 200 / 274 |

## Multiview

### Multiview, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`triposr`](../models/multiview.md#triposr) | 1842 | 663 | 2.8x | 1581 / 1766 | 1003 / 1026 |

### Multiview, synthetic, 8x512x640

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|
| [`anysplat`](../models/multiview.md#anysplat) | 3996 | – | 2670 | 1.5x | 4348 / 4536 | 3946 / 4178 |
| [`da3-base-multiview`](../models/multiview.md#depth_anything_3_multiview) | 778 | – | 446 | 1.7x | 683 / 978 | 641 / 774 |
| [`da3-giant-1.1-multiview`](../models/multiview.md#depth_anything_3_multiview) | 5063 | – | 3447 | 1.5x | 3179 / 3454 | 2969 / 3292 |
| [`da3-large-1.1-multiview`](../models/multiview.md#depth_anything_3_multiview) | 2000 | – | 1216 | 1.6x | 1416 / 1674 | 1248 / 1508 |
| [`da3-small-multiview`](../models/multiview.md#depth_anything_3_multiview) | 375 | – | 201 | 1.9x | 372 / 404 | 381 / 444 |
| [`depthsplat-small-dl3dv`](../models/multiview.md#depthsplat) | OOM | – | 1847 | – | – | 3186 / 3888 |
| [`depthsplat-small-re10k`](../models/multiview.md#depthsplat) | 999 | – | 318 (golden fail) | – | 947 / 1048 | – |
| [`lingbot-map`](../models/multiview.md#lingbot_map) | 4958 | – | 3278 | 1.5x | 3904 / 3970 | 3471 / 3850 |
| [`loopmap`](../models/multiview.md#loopmap) | – | 15259 (golden fail) | 9550 | – | – | 2589 / 2692 |
| [`mapanything-apache`](../models/multiview.md#mapanything) | 4328 | – | 3478 | 1.2x | 3463 / 3910 | 3341 / 3870 |
| [`mvsanywhere`](../models/multiview.md#mvsanywhere) | 1120 | – | 763 | 1.5x | 741 / 884 | 608 / 702 |
| [`mvsplat-re10k`](../models/multiview.md#mvsplat) | 1096 | – | 470 | 2.3x | 1197 / 1412 | 806 / 890 |
| [`patchmatchnet`](../models/multiview.md#patchmatchnet) | 618 | – | 66.1 | 9.3x | 252 / 330 | 224 / 246 |
| [`pi3`](../models/multiview.md#pi3) | 5054 | – | 3474 | 1.5x | 2244 / 2480 | 2171 / 2236 |
| [`pi3x`](../models/multiview.md#pi3x) | – | 7337 (golden fail) | 4149 | – | – | 3297 / 3504 |
| [`resplat-base-re10k`](../models/multiview.md#resplat) | 22533 | – | 6008 | 3.8x | 3183 / 3874 | 2981 / 3444 |
| [`resplat-small-dl3dv`](../models/multiview.md#resplat) | 6889 | – | 1558 | 4.4x | 1173 / 1322 | 1040 / 1168 |
| [`vggt-1b`](../models/multiview.md#vggt) | 5335 | – | 3500 | 1.5x | 3696 / 3996 | 3531 / 3732 |
| [`vggt-omega-1b-512`](../models/multiview.md#vggt_omega) | 4441 | – | 2988 | 1.5x | 3071 / 3334 | 2626 / 2776 |

## Flow

### Flow, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`flowformer-small-chairs`](../models/flow.md#flowformer) | 19535 | – | 4052 | – | 4.8x | 693 / 900 | 324 / 408 |
| [`flowformer-small-sintel`](../models/flow.md#flowformer) | 19535 | – | 4055 | – | 4.8x | 693 / 900 | 324 / 408 |
| [`flowformer-small-things`](../models/flow.md#flowformer) | 19541 | – | 4046 | – | 4.8x | 693 / 900 | 324 / 408 |
| [`flowseek-t`](../models/flow.md#flowseek) | – | 2157 | – | 669 | 3.2x | 2094 / 2246 | 743 / 854 |
| [`flowseek-t-things`](../models/flow.md#flowseek) | – | 2153 | – | 671 | 3.2x | 2094 / 2246 | 743 / 854 |
| [`flowseek-t-things-notartan`](../models/flow.md#flowseek) | – | 2156 | – | 671 | 3.2x | 2094 / 2246 | 743 / 854 |
| [`gmflow-scale1-mixdata`](../models/flow.md#gmflow) | – | 2445 | – | 614 | 4.0x | 1933 / 2002 | 521 / 574 |
| [`gmflow-scale1-things`](../models/flow.md#gmflow) | – | 2446 | – | 614 | 4.0x | 1933 / 2002 | 521 / 574 |
| [`gmflow-scale2-mixdata`](../models/flow.md#gmflow) | – | 5476 | – | 1463 | 3.7x | 2859 / 3068 | 1107 / 1200 |
| [`gmflow-scale2-regrefine6-kitti`](../models/flow.md#gmflow) | – | 9765 | – | 1899 | 5.1x | 2997 / 3236 | 1112 / 1210 |
| [`gmflow-scale2-regrefine6-mixdata`](../models/flow.md#gmflow) | – | 9780 | – | 1901 | 5.1x | 2997 / 3236 | 1112 / 1208 |
| [`gmflow-scale2-regrefine6-sintelft`](../models/flow.md#gmflow) | – | 9780 | – | 1900 | 5.1x | 2997 / 3236 | 1112 / 1208 |
| [`gmflow-scale2-regrefine6-things`](../models/flow.md#gmflow) | – | 9783 | – | 1899 | 5.2x | 2997 / 3236 | 1112 / 1208 |
| [`gmflow-scale2-sintel`](../models/flow.md#gmflow) | – | 5478 | – | 1464 | 3.7x | 2859 / 3068 | 1107 / 1202 |
| [`gmflow-scale2-things`](../models/flow.md#gmflow) | – | 5478 | – | 1465 | 3.7x | 2859 / 3068 | 1107 / 1200 |
| [`megaflow`](../models/flow.md#megaflow) | – | 7342 | – | 2966 | 2.5x | 2724 / 2988 | 2757 / 2888 |
| [`memflow`](../models/flow.md#memflow) | – | 7811 | – | 1562 | 5.0x | 2026 / 2074 | 1341 / 1460 |
| [`memflow-kitti`](../models/flow.md#memflow) | – | 7810 | – | 1561 | 5.0x | 2026 / 2074 | 1341 / 1460 |
| [`memflow-sintel`](../models/flow.md#memflow) | – | 7812 | – | 1562 | 5.0x | 2026 / 2074 | 1341 / 1460 |
| [`memfof`](../models/flow.md#memfof) | – | 2219 | – | 1235 | 1.8x | 1441 / 1640 | 590 / 736 |
| [`memfof-kitti`](../models/flow.md#memfof) | – | OOM | – | 6068 | – | – | 3255 / 3538 |
| [`memfof-sintel`](../models/flow.md#memfof) | – | OOM | – | 6086 | – | – | 3255 / 3538 |
| [`memfof-spring`](../models/flow.md#memfof) | – | 2225 | – | 1235 | 1.8x | 1441 / 1640 | 590 / 736 |
| [`neuflow-v2`](../models/flow.md#neuflow_v2) | – | 397 | – | 185 | 2.2x | 2286 / 2336 | 278 / 318 |
| [`neuflow-v2-sintel`](../models/flow.md#neuflow_v2) | – | 398 | – | 179 | 2.2x | 2286 / 2336 | 278 / 318 |
| [`neuflow-v2-things`](../models/flow.md#neuflow_v2) | – | 398 | – | 180 | 2.2x | 2286 / 2336 | 278 / 318 |
| [`raft-large`](../models/flow.md#raft) | – | 2948 | – | 460 | 6.4x | 1935 / 2030 | 328 / 372 |
| [`raft-large-kitti`](../models/flow.md#raft) | – | 2948 | – | 459 | 6.4x | 1935 / 2030 | 328 / 372 |
| [`raft-large-things`](../models/flow.md#raft) | – | 2950 | – | 460 | 6.4x | 1935 / 2030 | 328 / 372 |
| [`raft-small`](../models/flow.md#raft) | – | 1338 | – | 207 | 6.5x | 1831 / 1914 | 208 / 224 |
| [`recover-cx`](../models/flow.md#recover) | – | 711 | – | 390 | 1.8x | 711 / 852 | 568 / 612 |
| [`recover-mn`](../models/flow.md#recover) | – | 337 | – | 160 | 2.1x | 522 / 556 | 291 / 336 |
| [`recover-rn`](../models/flow.md#recover) | – | 408 | – | 218 | 1.9x | 532 / 652 | 402 / 452 |
| [`sea-raft-m`](../models/flow.md#sea_raft) | – | 1553 | – | 463 | 3.4x | 2009 / 2190 | 355 / 374 |
| [`sea-raft-m-kitti`](../models/flow.md#sea_raft) | – | 1552 | – | 463 | 3.4x | 2009 / 2190 | 355 / 374 |
| [`sea-raft-m-spring`](../models/flow.md#sea_raft) | – | 288 | – | 126 | 2.3x | 525 / 558 | 153 / 174 |
| [`sea-raft-m-things`](../models/flow.md#sea_raft) | – | 1553 | – | 463 | 3.4x | 2009 / 2190 | 355 / 374 |
| [`sea-raft-s`](../models/flow.md#sea_raft) | – | 1300 | – | 301 | 4.3x | 1989 / 2168 | 335 / 352 |
| [`sea-raft-s-kitti`](../models/flow.md#sea_raft) | – | 1300 | – | 301 | 4.3x | 1989 / 2168 | 335 / 352 |
| [`sea-raft-s-spring`](../models/flow.md#sea_raft) | – | 225 | – | 84.4 | 2.7x | 505 / 536 | 132 / 152 |
| [`waft-a1`](../models/flow.md#waft) | – | 4127 | – | 2467 | 1.7x | 1857 / 2020 | 1150 / 1306 |
| [`waft-a1-kitti`](../models/flow.md#waft) | – | 4125 | – | 2468 | 1.7x | 1857 / 2020 | 1150 / 1304 |
| [`waft-a1-sintel`](../models/flow.md#waft) | – | 4126 | – | 2469 | 1.7x | 1857 / 2020 | 1150 / 1304 |

## Matching

### Matching, synthetic, 768x1024

| model | time (ms): portable fp32 | portable fp16 | portable bf16 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|---|
| [`aliked-flexglue`](../models/matching.md#flexglue) | – | 867 | – | 423 | – | 2.1x | 1398 / 1428 | 407 / 550 |
| [`aliked-lightglue`](../models/matching.md#lightglue) | 249 | – | – | 42.1 | – | 5.9x | 1277 / 1408 | 210 / 242 |
| [`dedode-v2-b`](../models/matching.md#dedode) | – | 1808 | – | 663 | – | 2.7x | 987 / 1154 | 507 / 568 |
| [`dedode-v2-g`](../models/matching.md#dedode) | – | 2638 | – | 1346 | – | 2.0x | 1588 / 1916 | 1098 / 1146 |
| [`disk-lightglue`](../models/matching.md#lightglue) | 536 | – | – | 212 | – | 2.5x | 1927 / 2382 | 519 / 578 |
| [`loftr-indoor`](../models/matching.md#loftr) | – | 722 | – | 324 | – | 2.2x | 716 / 804 | 583 / 746 |
| [`loftr-outdoor`](../models/matching.md#loftr) | – | 716 | – | 319 | – | 2.2x | 711 / 804 | 583 / 646 |
| [`loma-b`](../models/matching.md#loma) | – | – | 2099 | 1155 | – | 1.8x | 1519 / 1758 | 1018 / 1128 |
| [`loma-b128`](../models/matching.md#loma) | – | – | 1190 | 458 | – | 2.6x | 855 / 926 | 359 / 446 |
| [`loma-b64`](../models/matching.md#loma) | – | – | 1049 | 401 | – | 2.6x | 831 / 902 | 338 / 424 |
| [`loma-g`](../models/matching.md#loma) | – | – | 2376 | 1416 | – | 1.7x | 2196 / 2448 | 1356 / 1446 |
| [`loma-l`](../models/matching.md#loma) | – | – | 2167 | 1220 | – | 1.8x | 1655 / 1892 | 1086 / 1162 |
| [`loma-r`](../models/matching.md#loma) | – | – | 2090 | 1153 | – | 1.8x | 1519 / 1758 | 1018 / 1128 |
| [`romav1`](../models/matching.md#romav1) | – | 3000 | – | 963 | – | 3.1x | 1372 / 1480 | 1243 / 1320 |
| [`romav2`](../models/matching.md#romav2) | – | – | 4429 | – | 1397 | 3.2x | 1966 / 2176 | 1432 / 1578 |
| [`xfeat`](../models/matching.md#xfeat) | 69.5 | – | – | 31.5 | – | 2.2x | 120 / 134 | 83 / 116 |
| [`xfeat-lighterglue`](../models/matching.md#xfeat) | 163 | – | – | 83.7 | – | 1.9x | 154 / 198 | 138 / 184 |

## Tracking

### Tracking, synthetic, 480x854

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`alltracker`](../models/tracking.md#alltracker) | 2723 | 1004 | 2.7x | 812 / 936 | 755 / 796 |
| [`alltracker-tiny`](../models/tracking.md#alltracker) | 2346 | 810 | 2.9x | 782 / 896 | 718 / 756 |
| [`bootstapir`](../models/tracking.md#tapir) | 2147 | 525 | 4.1x | 476 / 558 | 410 / 480 |
| [`cotracker3-offline`](../models/tracking.md#cotracker) | 1148 | 543 | 2.1x | 732 / 844 | 555 / 604 |
| [`cotracker3-online`](../models/tracking.md#cotracker) | 1310 | 621 | 2.1x | 732 / 848 | 555 / 606 |
| [`locotrack-b`](../models/tracking.md#locotrack) | 1464 | 389 | 3.8x | 490 / 564 | 375 / 458 |
| [`locotrack-s`](../models/tracking.md#locotrack) | 1160 | 255 | 4.5x | 484 / 564 | 363 / 484 |
| [`tapir`](../models/tracking.md#tapir) | 1762 | 374 | 4.7x | 431 / 480 | 365 / 440 |
| [`tapnext`](../models/tracking.md#tapnext) | 3998 | 1881 | 2.1x | 1005 / 1052 | 750 / 776 |
| [`tapnext-pp`](../models/tracking.md#tapnext) | 4004 | 1898 | 2.1x | 1005 / 1052 | 750 / 776 |
| [`track-on-r`](../models/tracking.md#track_on) | 8100 | 2363 | 3.4x | 1000 / 1152 | 587 / 638 |
| [`track-on2`](../models/tracking.md#track_on) | 8199 | 2360 (golden fail) | – | 1000 / 1152 | – |

## Interpolation

### Interpolation, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ema-vfi`](../models/interpolation.md#ema_vfi) | 1552 | 635 | 2.4x | 1659 / 2264 | 1290 / 1542 |
| [`ema-vfi-small`](../models/interpolation.md#ema_vfi) | 639 | 227 | 2.8x | 995 / 1294 | 794 / 890 |
| [`ema-vfi-small-t`](../models/interpolation.md#ema_vfi) | 638 | 227 | 2.8x | 995 / 1294 | 794 / 890 |
| [`ema-vfi-t`](../models/interpolation.md#ema_vfi) | 1550 | 634 | 2.4x | 1659 / 2264 | 1290 / 1542 |
| [`film`](../models/interpolation.md#film) | 2607 | 1193 | 2.2x | 2397 / 2720 | 1899 / 2618 |
| [`gimm-vfi-r`](../models/interpolation.md#gimm_vfi) | 34746 | 5434 | 6.4x | 3428 / 3884 | 3171 / 3352 |
| [`gimm-vfi-r-p`](../models/interpolation.md#gimm_vfi) | 34737 | 5446 | 6.4x | 3428 / 3884 | 3171 / 3352 |
| [`rife-4.25`](../models/interpolation.md#rife) | 164 | 48.9 | 3.4x | 589 / 676 | 416 / 436 |
| [`rife-4.25-lite`](../models/interpolation.md#rife) | 130 | 38.0 | 3.4x | 573 / 636 | 386 / 416 |
| [`rife-4.26`](../models/interpolation.md#rife) | 164 | 48.9 | 3.3x | 589 / 676 | 416 / 436 |

## Restoration

### Restoration, synthetic, 512x512

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`big-lama`](../models/restoration.md#lama) | 233 | – | 99.3 | – | 2.3x | 219 / 262 | 229 / 266 |
| [`codeformer`](../models/restoration.md#codeformer) | 299 | – | 126 | – | 2.4x | 489 / 618 | 402 / 528 |
| [`dat-2-x4`](../models/restoration.md#dat) | 7047 | – | 3775 | – | 1.9x | 1174 / 1682 | 907 / 948 |
| [`dat-light-x4`](../models/restoration.md#dat) | 1871 | – | 611 | – | 3.1x | 374 / 392 | 310 / 332 |
| [`dat-x4`](../models/restoration.md#dat) | 8041 | – | 4655 | – | 1.7x | 1271 / 1690 | 913 / 954 |
| [`drct-l-x4`](../models/restoration.md#drct) | 10847 | – | 7220 | – | 1.5x | 1677 / 1974 | 608 / 732 |
| [`drct-x4`](../models/restoration.md#drct) | 5585 | – | 3684 | – | 1.5x | 1601 / 1870 | 559 / 682 |
| [`gfpgan-v1.4`](../models/restoration.md#gfpgan) | 157 | – | 63.0 | – | 2.5x | 406 / 448 | 342 / 392 |
| [`hat-s-x4`](../models/restoration.md#hat) | 6367 | – | 2597 | – | 2.5x | 1154 / 1250 | 727 / 754 |
| [`hat-x4`](../models/restoration.md#hat) | 8729 | – | 3624 | – | 2.4x | 1365 / 1656 | 947 / 1054 |
| [`nafnet-gopro`](../models/restoration.md#nafnet) | 569 | – | 131 | – | 4.4x | 439 / 452 | 289 / 352 |
| [`nafnet-sidd`](../models/restoration.md#nafnet) | 551 | – | 155 | – | 3.6x | 563 / 630 | 413 / 488 |
| [`real-hat-gan-x4`](../models/restoration.md#hat) | 8735 | – | 3648 | – | 2.4x | 1365 / 1656 | 947 / 1054 |
| [`realesr-animevideov3`](../models/restoration.md#compact) | 111 | – | 57.4 | – | 1.9x | 79 / 122 | 76 / 82 |
| [`realesr-general-wdn-x4v3`](../models/restoration.md#compact) | 205 | – | 104 | – | 2.0x | 80 / 124 | 77 / 84 |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 205 | – | 103 | – | 2.0x | 80 / 124 | 77 / 84 |
| [`realesrgan-x2plus`](../models/restoration.md#realesrgan) | 818 | – | 386 | – | 2.1x | 185 / 258 | 227 / 256 |
| [`realesrgan-x4plus`](../models/restoration.md#realesrgan) | 3097 | – | 1526 | – | 2.0x | 294 / 438 | 293 / 314 |
| [`realesrgan-x4plus-anime-6b`](../models/restoration.md#realesrgan) | 1056 | – | 494 | – | 2.1x | 269 / 330 | 269 / 312 |
| [`realplksr-nomoswebphoto-x4`](../models/restoration.md#realplksr) | 2097 | – | 805 | – | 2.6x | 179 / 216 | 179 / 196 |
| [`restormer-deblur`](../models/restoration.md#restormer) | 1434 | – | 741 | – | 1.9x | 700 / 720 | 551 / 620 |
| [`restormer-derain`](../models/restoration.md#restormer) | 1433 | – | 739 | – | 1.9x | 700 / 720 | 551 / 620 |
| [`restormer-sidd`](../models/restoration.md#restormer) | 1364 | – | 739 | – | 1.8x | 700 / 720 | 551 / 622 |
| [`seedvr2-3b`](../models/restoration.md#seedvr2) | – | failed | – | failed | – | – | – |
| [`span-x2`](../models/restoration.md#span) | 110 | – | 46.4 | – | 2.4x | 487 / 502 | 181 / 202 |
| [`span-x4`](../models/restoration.md#span) | 114 | – | 49.6 | – | 2.3x | 487 / 502 | 182 / 202 |
| [`swin2sr-x2`](../models/restoration.md#swin2sr) | 6641 | – | 2574 | – | 2.6x | 1436 / 1616 | 624 / 750 |
| [`swin2sr-x4`](../models/restoration.md#swin2sr) | 6817 | – | 2642 | – | 2.6x | 1436 / 1696 | 1281 / 1650 |
| [`swin2sr-x4-real`](../models/restoration.md#swin2sr) | 6919 | – | 2682 | – | 2.6x | 1436 / 1618 | 624 / 752 |
| [`swinir-l-x4-real`](../models/restoration.md#swinir) | 7674 | – | 4714 | – | 1.6x | 1577 / 1896 | 733 / 874 |
| [`swinir-m-x2`](../models/restoration.md#swinir) | 4643 | – | 2268 | – | 2.0x | 1168 / 1318 | 624 / 714 |
| [`swinir-m-x4`](../models/restoration.md#swinir) | 4815 | – | 2342 | – | 2.1x | 1168 / 1318 | 624 / 736 |
| [`swinir-m-x4-real`](../models/restoration.md#swinir) | 4920 | – | 2372 | – | 2.1x | 1168 / 1318 | 624 / 736 |
| [`uvdoc`](../models/restoration.md#uvdoc) | 23.0 | – | 8.20 | – | 2.8x | 35 / 60 | 37 / 68 |

## Volume

### Volume, synthetic, 192x192

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`nnfoundation-vit`](../models/volume.md#nnfoundation) | 9748 | 7388 | 1.3x | 1451 / 1504 | 1396 / 1444 |

### Volume, synthetic, 200x200

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`nnfoundation-cnn`](../models/volume.md#nnfoundation) | 1312 | 779 | 1.7x | 2092 / 2650 | 2092 / 2650 |
| [`nninteractive`](../models/volume.md#nninteractive) | 1247 | 712 | 1.8x | 2423 / 2772 | 1526 / 1594 |
| [`totalsegmentator-total`](../models/volume.md#totalsegmentator) | 12147 | 6181 | 2.0x | 1246 / 1284 | 1072 / 1244 |
| [`totalsegmentator-total-3mm`](../models/volume.md#totalsegmentator) | 302 | 157 | 1.9x | 612 / 670 | 504 / 590 |
| [`totalsegmentator-total-6mm`](../models/volume.md#totalsegmentator) | 57.4 | 33.1 | 1.7x | 165 / 192 | 148 / 232 |
| [`totalsegmentator-v3-total`](../models/volume.md#totalsegmentator) | 12140 | 6177 | 2.0x | 1246 / 1284 | 1072 / 1244 |
| [`totalsegmentator-v3-total-3mm`](../models/volume.md#totalsegmentator) | 672 | 179 | 3.7x | 676 / 708 | 507 / 590 |
| [`totalsegmentator-v3-total-6mm`](../models/volume.md#totalsegmentator) | 366 | 59.0 | 6.2x | 490 / 532 | 154 / 192 |
| [`totalsegmentator-v3-total-single`](../models/volume.md#totalsegmentator) | 10453 | 5848 | 1.8x | 2691 / 3092 | 1771 / 2054 |
| [`totalsegmentator-v3-total-small`](../models/volume.md#totalsegmentator) | 27181 | 4672 | 5.8x | 1357 / 1584 | 1095 / 1464 |
| [`totalsegmentator-v3-total-small-3mm`](../models/volume.md#totalsegmentator) | 646 | 110 | 5.9x | 608 / 628 | 377 / 390 |

## TensorRT

TensorRT fp16 engines of 136 models, measured 2026-12-17 (`docs/data/speed-tensorrt/jetson-orin-nano-super-8gb.jsonl`): 65 ran, 71 did not. TensorRT is faster than `kernels` on 26 of the 44 models whose engine does the same work as the `kernels` row. Speed only: the task accuracy of these engines was not checked on this device. The `portable` and `kernels` columns are the rows above.

| model | input | portable | kernels | TensorRT fp16 | engine build |
|---|---|---|---|---|---|
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | 994x1482 | 535 ms | 172 ms | 260 ms | 406 s |
| [`hitnet-middlebury-d400`](../models/stereo.md#hitnet) | 994x1482 | 1370 ms | 343 ms | 1140 ms | 673 s |
| [`las2-m`](../models/stereo.md#las2) | 994x1482 | 285 ms | 100 ms | 284 ms | 352 s |
| [`zipdepth-base-npu`](../models/depth.md#zipdepth) | 994x1482 | 16.9 ms | 5.78 ms | 4.93 ms | 195 s |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | 224x224 | 4.48 ms | 2.93 ms | 2.45 ms | 68.7 s |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 224x224 | 4.11 ms | 2.69 ms | 2.44 ms | 47.1 s |
| [`efficientformerv2_s1.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 224x224 | 4.83 ms | 3.15 ms | 3.07 ms | 48.8 s |
| [`efficientformerv2_s2.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 224x224 | 7.20 ms | 4.37 ms | 4.71 ms | 52.9 s |
| [`fastvit_t12.apple_dist_in1k`](../models/classification.md#fastvit) | 256x256 | 6.54 ms | 2.90 ms | 2.98 ms | 53.8 s |
| [`fastvit_t8.apple_dist_in1k`](../models/classification.md#fastvit) | 256x256 | 4.85 ms | 2.57 ms | 2.32 ms | 33.0 s |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 224x224 | 3.31 ms | 2.28 ms | 1.49 ms | 72.2 s |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 224x224 | 4.19 ms | 2.81 ms | 2.08 ms | 79.6 s |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 224x224 | 3.08 ms | 2.15 ms | 1.25 ms | 41.1 s |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 224x224 | 2.57 ms | 1.91 ms | 0.950 ms | 33.5 s |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | 224x224 | 2.16 ms | 1.77 ms | 0.963 ms | 35.1 s |
| [`repvit_m0_9.dist_450e_in1k`](../models/classification.md#repvit) | 224x224 | 3.60 ms | 2.79 ms | 2.08 ms | 37.7 s |
| [`repvit_m1_0.dist_300e_in1k`](../models/classification.md#repvit) | 224x224 | 3.85 ms | 2.91 ms | 2.33 ms | 36.5 s |
| [`repvit_m1_0.dist_450e_in1k`](../models/classification.md#repvit) | 224x224 | 3.97 ms | 2.91 ms | 2.33 ms | 36.5 s |
| [`repvit_m1_1.dist_300e_in1k`](../models/classification.md#repvit) | 224x224 | 4.01 ms | 2.81 ms | 2.23 ms | 37.1 s |
| [`repvit_m1_1.dist_450e_in1k`](../models/classification.md#repvit) | 224x224 | 3.99 ms | 2.82 ms | 2.23 ms | 37.1 s |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 224x224 | 2.30 ms | 1.79 ms | 1.55 ms | 37.0 s |
| [`shvit_s2.in1k`](../models/classification.md#shvit) | 224x224 | 6.28 ms | 2.86 ms | 2.17 ms | 41.9 s |
| [`shvit_s3.in1k`](../models/classification.md#shvit) | 224x224 | 3.64 ms | 2.81 ms | 2.39 ms | 39.9 s |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 224x224 | 2.29 ms | 1.83 ms | 0.792 ms | 27.1 s |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 224x224 | 3.69 ms | 2.50 ms | 1.94 ms | 171 s |
| [`starnet_s2.in1k`](../models/classification.md#starnet) | 224x224 | 3.43 ms | 2.27 ms | 1.93 ms | 166 s |
| [`starnet_s3.in1k`](../models/classification.md#starnet) | 224x224 | 4.19 ms | 2.69 ms | 2.57 ms | 170 s |
| [`starnet_s4.in1k`](../models/classification.md#starnet) | 224x224 | 5.42 ms | 3.27 ms | 3.67 ms | 171 s |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 224x224 | 4.87 ms | 3.49 ms | 3.43 ms | 111 s |
| [`u2netp`](../models/matting.md#u2net) | 1080x1920 | 30.0 ms | 14.4 ms | 14.5 ms | 159 s |
| [`anyline`](../models/edges.md#anyline) | 1080x1920 | 268 ms | 72.2 ms | 238 ms (full line map only; memory estimated) | 194 s |
| [`lineart`](../models/edges.md#lineart) | 1080x1920 | 136 ms | 55.4 ms | 89.9 ms | 86.0 s |
| [`lineart-coarse`](../models/edges.md#lineart) | 1080x1920 | 136 ms | 55.5 ms | 90.0 ms | 86.1 s |
| [`mlsd`](../models/edges.md#mlsd) | 1080x1920 | 53.3 ms | 24.9 ms | 23.2 ms | 150 s |
| [`pidinet`](../models/edges.md#pidinet) | 1080x1920 | 96.6 ms | 57.5 ms | 60.8 ms | 304 s |
| [`teed`](../models/edges.md#teed) | 1080x1920 | 37.0 ms | 10.9 ms | 19.9 ms | 55.1 s |
| [`deim-n-coco`](../models/detection.md#dfine) | 800x1344 | 46.8 ms | 6.43 ms | 7.70 ms | 469 s |
| [`deim-s-coco`](../models/detection.md#dfine) | 800x1344 | 54.8 ms | 10.3 ms | 14.8 ms | 534 s |
| [`dfine-m-coco`](../models/detection.md#dfine) | 800x1344 | 63.5 ms | 16.2 ms | 21.7 ms | 508 s |
| [`dfine-n-coco`](../models/detection.md#dfine) | 800x1344 | 46.1 ms | 6.50 ms | 7.66 ms | 435 s |
| [`dfine-s-coco`](../models/detection.md#dfine) | 800x1344 | 54.4 ms | 10.1 ms | 14.7 ms | 471 s |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | 800x1344 | 51.9 ms | 10.2 ms | 15.2 ms | 517 s |
| [`rtmdet-nano-person`](../models/detection.md#rtmdet) | 800x1344 | 36.5 ms | 5.46 ms | 3.12 ms | 236 s |
| [`ppocrv5-mobile`](../models/ocr.md#ppocrv5) | 1080x1920 | 780 ms | 195 ms | 24.0 ms (text detection network only) | 107 s |
| [`ppocrv6-small`](../models/ocr.md#ppocrv6) | 1080x1920 | 705 ms | 201 ms | 39.3 ms (text detection network only) | 134 s |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | 1080x1920 | 344 ms | 91.5 ms | 24.2 ms (text detection network only) | 109 s |
| [`dwpose-s`](../models/pose.md#rtmpose) | 1080x1920 | 28.7 ms | 14.7 ms | 9.53 ms (network on person crops only) | 255 s |
| [`dwpose-t`](../models/pose.md#rtmpose) | 1080x1920 | 24.6 ms | 13.2 ms | 8.27 ms (network on person crops only) | 256 s |
| [`retinaface-mobilenet0.25`](../models/pose.md#retinaface) | 1080x1920 | 21.1 ms | 12.8 ms | 9.51 ms (network only) | 208 s |
| [`rtmpose-m`](../models/pose.md#rtmpose) | 1080x1920 | 41.6 ms | 22.2 ms | 17.2 ms (network on person crops only) | 265 s |
| [`rtmpose-m-384`](../models/pose.md#rtmpose) | 1080x1920 | 85.7 ms | 44.2 ms | 35.3 ms (network on person crops only) | 296 s |
| [`rtmpose-m-ap10k`](../models/pose.md#rtmpose) | 1080x1920 | 53.0 ms | 27.4 ms | 21.5 ms (network on person crops only) | 270 s |
| [`rtmpose-m-halpe26`](../models/pose.md#rtmpose) | 1080x1920 | 41.4 ms | 22.3 ms | 17.2 ms (network on person crops only) | 265 s |
| [`rtmpose-m-halpe26-384`](../models/pose.md#rtmpose) | 1080x1920 | 85.8 ms | 44.3 ms | 35.3 ms (network on person crops only) | 298 s |
| [`rtmpose-m-hand5`](../models/pose.md#rtmpose) | 1080x1920 | 53.0 ms | 27.5 ms | 21.6 ms (network on person crops only) | 268 s |
| [`rtmpose-s`](../models/pose.md#rtmpose) | 1080x1920 | 25.5 ms | 12.2 ms | 8.07 ms (network on person crops only) | 256 s |
| [`rtmpose-s-face6`](../models/pose.md#rtmpose) | 1080x1920 | 34.9 ms | 16.5 ms | 11.0 ms (network on person crops only) | 257 s |
| [`rtmpose-s-halpe26`](../models/pose.md#rtmpose) | 1080x1920 | 25.4 ms | 12.2 ms | 8.14 ms (network on person crops only) | 255 s |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 1080x1920 | 22.6 ms | 10.8 ms | 6.90 ms (network on person crops only) | 256 s |
| [`rtmpose-t-face6`](../models/pose.md#rtmpose) | 1080x1920 | 29.9 ms | 14.7 ms | 9.38 ms (network on person crops only) | 260 s |
| [`rtmpose-t-halpe26`](../models/pose.md#rtmpose) | 1080x1920 | 22.5 ms | 11.0 ms | 6.96 ms (network on person crops only) | 255 s |
| [`yunet-n`](../models/pose.md#yunet) | 1080x1920 | 28.0 ms | 12.6 ms | 8.36 ms (network only) | 27.8 s |
| [`yunet-s`](../models/pose.md#yunet) | 1080x1920 | 24.2 ms | 11.1 ms | 6.91 ms (network only) | 28.9 s |
| [`sea-raft-s-spring`](../models/flow.md#sea_raft) | 1080x1920 | 225 ms | 84.4 ms | 145 ms | 97.3 s |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 512x512 | 205 ms | 103 ms | 99.8 ms | 79.6 s |

Not running with TensorRT:

- this TensorRT version cannot parse ScatterND: aanet-plus-sceneflow, aanet-sceneflow, fast-acvnet-generalization, fast-acvnet-kitti12, fast-acvnet-kitti15, fast-acvnet-plus-generalization, fast-acvnet-plus-kitti12, fast-acvnet-plus-kitti15, fast-acvnet-plus-sceneflow, fast-acvnet-sceneflow, patchmatchnet, gmflow-scale1-mixdata, gmflow-scale1-things, gmflow-scale2-mixdata, gmflow-scale2-regrefine6-kitti, gmflow-scale2-regrefine6-mixdata, gmflow-scale2-regrefine6-sintelft, gmflow-scale2-regrefine6-things, gmflow-scale2-sintel, gmflow-scale2-things, loftr-indoor, loma-b64, rife-4.25-lite, rife-4.26, realesrgan-x4plus-anime-6b.
- export or engine build took over 15 min: great-igev-eth3d, great-igev-kitti, great-igev-middlebury, igev-plusplus-eth3d, igev-plusplus-kitti12, igev-plusplus-kitti15, igev-plusplus-middlebury, raft-stereo-eth3d, raft-stereo-sceneflow, flowformer-small-chairs, flowformer-small-sintel, flowformer-small-things, memflow-sintel, ema-vfi-small.
- ONNX export failed: las2-h, selective-igev-eth3d-finetune, selective-igev-eth3d-train, selective-igev-kitti12, selective-igev-kitti15, selective-igev-middlebury-finetune, selective-igev-middlebury-train, dat-light-x4, span-x2, span-x4.
- out of memory: segformer-b0-ade20k, segnext-mscan-s-ade20k, segnext-mscan-t-ade20k, memflow-kitti, raft-large-kitti, raft-large-things, raft-small, sea-raft-s, sea-raft-s-kitti.
- engine build failed: igev-stereo-eth3d, igev-stereo-kitti12, igev-stereo-kitti15, igev-stereo-middlebury, parseq-tiny, neuflow-v2-sintel, neuflow-v2-things, locotrack-s.
- no ONNX export: disk-lightglue, xfeat, xfeat-lighterglue, alltracker-tiny.
- wrong output (NaN): pe-spatial-t16-512.
<!-- device:end -->
