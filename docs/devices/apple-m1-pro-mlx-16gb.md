# Apple M1 Pro 16 GB (MLX)

<!-- device:begin (tools/gen_docs.py, from docs/data/devices.toml and docs/data/speed/apple-m1-pro-mlx-16gb.jsonl) -->

| | |
|---|---|
| device | Apple M1 Pro 16 GB (MLX, fp16) |
| backend | mlx |
| memory | 16 GB unified |
| hardware | 16-core GPU; the families with an MLX port (device="mlx") |
| software | macOS 27, mlx 0.32.4, torch 2.14 |
| torch (rows) | 2.14.1, 2.15.0 |
| measured | 2026-11-19 to 2026-12-27 |
| rows | 2007 in `docs/data/speed/apple-m1-pro-mlx-16gb.jsonl` |

Speed survey: the models and dtypes measured here, as recorded. Cells are median ms; every column names its dtype. `unsupported` = the card does not offer that mode or dtype on this backend, `failed` = it ran and raised, `OOM` = out of memory, – = not tested; `(golden fail)` = it ran but its result failed the golden check on this device (never counted as fastest). Speed-up = kernels against the fastest original and the fastest `portable` row of the same model (any dtype); memory = the peak of that mode's fastest row, measured the way the column says (not comparable with another device's). One input per model, the task's standard one. Each model links to its model page; [benchmarks](../benchmarks.md) has the method and the reference device.

Protocol: first call, 4 warm-up, median of 5 synchronised calls (tools/speed_survey.py).

## Stereo

### Stereo, synthetic, 994x1482

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`aanet-plus-sceneflow`](../models/stereo.md#aanet) | 942 | 680 | – | – | – | 2124 | – |
| [`aanet-sceneflow`](../models/stereo.md#aanet) | 699 | 503 | – | – | – | 1315 | – |
| [`bridgedepth-rvc-pretrain`](../models/stereo.md#bridgedepth) | 4154 | 3022 | unsupported | – | – | 2441 | – |
| [`bridgedepth-sf`](../models/stereo.md#bridgedepth) | 4343 | 3088 | unsupported | – | – | 2489 | – |
| [`c-fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 3429 | 2486 | unsupported | – | – | 2210 | – |
| [`c-foundationstereo-s`](../models/stereo.md#c_foundationstereo) | 25447 | 16249 | – | – | – | 4115 | – |
| [`cas-gwcnet-c-sceneflow`](../models/stereo.md#cas_gwcnet) | 3989 | 2039 | unsupported | – | – | 5084 | – |
| [`cas-gwcnet-gc-sceneflow`](../models/stereo.md#cas_gwcnet) | 4649 | 2557 | unsupported | – | – | 5561 | – |
| [`cfnet-sceneflow`](../models/stereo.md#cfnet) | 2848 | 2085 | unsupported | – | – | 4228 | – |
| [`crestereo-eth3d`](../models/stereo.md#crestereo) | 5268 | 3864 | 4159 | 2843 | 1.4x | 1588 | 1922 |
| [`defom-stereo-vitl-sceneflow`](../models/stereo.md#defom_stereo) | 14552 | 7907 | unsupported | – | – | 3547 | – |
| [`dlnr-middlebury`](../models/stereo.md#dlnr) | 2270 | 1694 | unsupported | – | – | 2828 | – |
| [`dlnr-sceneflow`](../models/stereo.md#dlnr) | 2231 | 1692 | unsupported | – | – | 2816 | – |
| [`fast-acvnet-generalization`](../models/stereo.md#fast_acvnet) | 407 | 348 | unsupported | – | – | 1209 | – |
| [`fast-acvnet-kitti12`](../models/stereo.md#fast_acvnet) | 410 | 343 | unsupported | – | – | 1212 | – |
| [`fast-acvnet-kitti15`](../models/stereo.md#fast_acvnet) | 442 | 344 | unsupported | – | – | 1181 | – |
| [`fast-acvnet-plus-generalization`](../models/stereo.md#fast_acvnet) | 480 | 425 | unsupported | – | – | 1403 | – |
| [`fast-acvnet-plus-kitti12`](../models/stereo.md#fast_acvnet) | 487 | 422 | unsupported | – | – | 1410 | – |
| [`fast-acvnet-plus-kitti15`](../models/stereo.md#fast_acvnet) | 508 | 428 | unsupported | – | – | 1411 | – |
| [`fast-acvnet-plus-sceneflow`](../models/stereo.md#fast_acvnet) | 486 | 420 | unsupported | – | – | 1403 | – |
| [`fast-acvnet-sceneflow`](../models/stereo.md#fast_acvnet) | 422 | 379 | unsupported | – | – | 1211 | – |
| [`fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 3426 | 2472 | unsupported | – | – | 2204 | – |
| [`foundationstereo-vit-l`](../models/stereo.md#foundationstereo) | 28576 | 19337 | – | – | – | 5143 | – |
| [`foundationstereo-vit-s`](../models/stereo.md#foundationstereo) | 22741 | 14885 | – | 17814 | 0.8x | 4124 | 4613 |
| [`great-igev-eth3d`](../models/stereo.md#great_igev) | 6100 | 4749 | unsupported | – | – | 2857 | – |
| [`great-igev-kitti`](../models/stereo.md#great_igev) | 6125 | 4743 | unsupported | – | – | 2860 | – |
| [`great-igev-middlebury`](../models/stereo.md#great_igev) | 11120 | 8934 | – | – | – | 4740 | – |
| [`great-igev-sceneflow`](../models/stereo.md#great_igev) | 6201 | 4740 | – | – | – | 2872 | – |
| [`gwcnet-g-sceneflow`](../models/stereo.md#gwcnet) | 2518 | 1524 | – | – | – | 3378 | – |
| [`gwcnet-gc-sceneflow`](../models/stereo.md#gwcnet) | 2825 | 1773 | unsupported | – | – | 3528 | – |
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | 228 | 130 | unsupported | – | – | 1209 | – |
| [`hitnet-middlebury-d400`](../models/stereo.md#hitnet) | 746 | 436 | unsupported | – | – | 1934 | – |
| [`igev-plusplus-eth3d`](../models/stereo.md#igev_plusplus) | 9414 | 5446 | 9042 | 5505 | 1.0x | 2878 | 2877 |
| [`igev-plusplus-kitti12`](../models/stereo.md#igev_plusplus) | 9054 | 5475 | 9089 | 5555 | 1.0x | 2873 | 2869 |
| [`igev-plusplus-kitti15`](../models/stereo.md#igev_plusplus) | 9517 | 5692 | 9268 | 6092 | 0.9x | 2793 | 2767 |
| [`igev-plusplus-middlebury`](../models/stereo.md#igev_plusplus) | 9576 | 5641 | 9474 | 7750 | 0.7x | 2862 | 2769 |
| [`igev-plusplus-sceneflow`](../models/stereo.md#igev_plusplus) | 9095 | 5456 | 8999 | 5421 | 1.0x | 2878 | 2879 |
| [`igev-stereo-eth3d`](../models/stereo.md#igev_stereo) | 4482 | 3323 | unsupported | – | – | 2315 | – |
| [`igev-stereo-kitti12`](../models/stereo.md#igev_stereo) | 4448 | 3319 | unsupported | – | – | 2344 | – |
| [`igev-stereo-kitti15`](../models/stereo.md#igev_stereo) | 4466 | 3277 | unsupported | – | – | 2350 | – |
| [`igev-stereo-middlebury`](../models/stereo.md#igev_stereo) | 4568 | 3284 | unsupported | – | – | 2322 | – |
| [`igev-stereo-sceneflow`](../models/stereo.md#igev_stereo) | 4532 | 3328 | unsupported | – | – | 2304 | – |
| [`las2-h`](../models/stereo.md#las2) | 694 | 451 | unsupported | – | – | 1514 | – |
| [`las2-l`](../models/stereo.md#las2) | 348 | 277 | unsupported | – | – | 900 | – |
| [`las2-m`](../models/stereo.md#las2) | 195 | 160 | unsupported | – | – | 788 | – |
| [`las2-s`](../models/stereo.md#las2) | 149 | 119 | unsupported | – | – | 782 | – |
| [`mocha-v1-sceneflow`](../models/stereo.md#mocha_stereo) | 6942 | 5064 | – | – | – | 2329 | – |
| [`mocha-v2-sceneflow`](../models/stereo.md#mocha_stereo) | 7069 | 4964 | – | – | – | 2330 | – |
| [`monster-mix-all`](../models/stereo.md#monster) | 11343 | 8394 | unsupported | – | – | 3601 | – |
| [`monster-plusplus-mix-all`](../models/stereo.md#monster_plusplus) | 12068 | 8824 | unsupported | – | – | 3999 | – |
| [`monster-sceneflow`](../models/stereo.md#monster) | 11257 | 8390 | unsupported | – | – | 3605 | – |
| [`nmrf-sceneflow`](../models/stereo.md#nmrf) | 1534 | 1121 | unsupported | – | – | 1790 | – |
| [`psmnet-sceneflow`](../models/stereo.md#psmnet) | 2792 | 1799 | unsupported | – | – | 3751 | – |
| [`raft-stereo-eth3d`](../models/stereo.md#raft_stereo) | 5025 | 3305 | 4194 | 2361 | 1.4x | 2764 | 3875 |
| [`raft-stereo-middlebury`](../models/stereo.md#raft_stereo) | 5104 | 3306 | 4193 | 2370 | 1.4x | 2758 | 3898 |
| [`raft-stereo-sceneflow`](../models/stereo.md#raft_stereo) | 5044 | 3311 | 4162 | 2361 | 1.4x | 2760 | 3874 |
| [`rt-monster-plusplus-mix-all`](../models/stereo.md#rt_monster_plusplus) | 844 | 609 | 872 | 614 | 1.0x | 1573 | 1583 |
| [`s2m2-l`](../models/stereo.md#s2m2) | 5798 | 4392 | unsupported | – | – | 4714 | – |
| [`s2m2-m`](../models/stereo.md#s2m2) | 3709 | 2663 | unsupported | – | – | 3970 | – |
| [`s2m2-s`](../models/stereo.md#s2m2) | 1953 | 1441 | unsupported | – | – | 3014 | – |
| [`s2m2-xl`](../models/stereo.md#s2m2) | 11149 | 8179 | unsupported | – | – | 6242 | – |
| [`selective-igev-eth3d-finetune`](../models/stereo.md#selective_igev) | 5103 | 3771 | 5448 | 3751 | 1.0x | 2784 | 2767 |
| [`selective-igev-eth3d-train`](../models/stereo.md#selective_igev) | 5581 | 3876 | 5506 | 3876 | 1.0x | 2781 | 2786 |
| [`selective-igev-kitti12`](../models/stereo.md#selective_igev) | 5352 | 3769 | 5351 | 3768 | 1.0x | 2780 | 2770 |
| [`selective-igev-kitti15`](../models/stereo.md#selective_igev) | 5347 | 3783 | 5350 | 3775 | 1.0x | 2770 | 2771 |
| [`selective-igev-middlebury-finetune`](../models/stereo.md#selective_igev) | 5099 | 3778 | 5075 | 3961 | 1.0x | 2779 | 2923 |
| [`selective-igev-middlebury-train`](../models/stereo.md#selective_igev) | 5488 | 3935 | 5775 | 3930 | 1.0x | 2789 | 2786 |
| [`selective-igev-sceneflow`](../models/stereo.md#selective_igev) | 5498 | 3770 | 5325 | 3802 | 1.0x | 2776 | 2769 |
| [`waft-stereo-b`](../models/stereo.md#waft_stereo) | 4964 | 3552 | – | – | – | 2452 | – |
| [`waft-stereo-s`](../models/stereo.md#waft_stereo) | 3237 | 2403 | unsupported | – | – | 1330 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Depth

### Depth, synthetic, 1024x768

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`sapiens2-normal-0.4b`](../models/depth.md#sapiens2_normal) | 1633 | 1177 | unsupported | 2673 |
| [`sapiens2-normal-1b`](../models/depth.md#sapiens2_normal) | 4052 | 3058 | unsupported | 4674 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Depth, synthetic, 994x1482

| model | time (ms): portable fp32 | portable fp16 | portable bf16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|---|
| [`any2full-b`](../models/depth.md#any2full) | 374 | 274 | – | – | – | – | 1037 | – |
| [`any2full-l`](../models/depth.md#any2full) | 985 | 746 | – | unsupported | – | – | 1745 | – |
| [`any2full-s`](../models/depth.md#any2full) | 158 | 121 | – | unsupported | – | – | 674 | – |
| [`da3-base`](../models/depth.md#depth_anything_3) | 122 | 104 | – | – | – | – | 899 | – |
| [`da3-giant-1.1`](../models/depth.md#depth_anything_3) | 753 | 607 | – | unsupported | – | – | 3193 | – |
| [`da3-large-1.1`](../models/depth.md#depth_anything_3) | 288 | 261 | – | unsupported | – | – | 1577 | – |
| [`da3-small`](../models/depth.md#depth_anything_3) | 65.1 | 57.8 | – | – | – | – | 681 | – |
| [`da3metric-large`](../models/depth.md#depth_anything_3) | 289 | 243 | – | unsupported | – | – | 1532 | – |
| [`da3mono-large`](../models/depth.md#depth_anything_3) | 289 | 242 | – | unsupported | – | – | 1541 | – |
| [`da3nested-giant-large-1.1`](../models/depth.md#depth_anything_3) | 1125 | 884 | – | unsupported | – | – | 3884 | – |
| [`depth-anything-v2-b`](../models/depth.md#depth_anything_v2) | 245 | 200 | – | 214 | 169 | 1.2x | 1060 | 1026 |
| [`depth-anything-v2-l`](../models/depth.md#depth_anything_v2) | 697 | 545 | – | 630 | 498 | 1.1x | 1931 | 1759 |
| [`depth-anything-v2-metric-hypersim-b`](../models/depth.md#depth_anything_v2) | 238 | 189 | – | 216 | 170 | 1.1x | 1041 | 1027 |
| [`depth-anything-v2-metric-hypersim-l`](../models/depth.md#depth_anything_v2) | 707 | 546 | – | 641 | 581 | 0.9x | 1876 | 1737 |
| [`depth-anything-v2-metric-hypersim-s`](../models/depth.md#depth_anything_v2) | 94.9 | 75.2 | – | 106 | 68.5 | 1.1x | 737 | 710 |
| [`depth-anything-v2-metric-vkitti-b`](../models/depth.md#depth_anything_v2) | 239 | 189 | – | 232 | 198 | 1.0x | 1026 | 996 |
| [`depth-anything-v2-metric-vkitti-l`](../models/depth.md#depth_anything_v2) | 661 | 526 | – | 629 | 503 | 1.0x | 1926 | 1835 |
| [`depth-anything-v2-metric-vkitti-s`](../models/depth.md#depth_anything_v2) | 99.8 | 80.1 | – | 87.1 | 67.4 | 1.2x | 736 | 707 |
| [`depth-anything-v2-s`](../models/depth.md#depth_anything_v2) | 92.6 | 74.3 | – | 87.0 | 66.2 | 1.1x | 736 | 700 |
| [`depth-pro`](../models/depth.md#depth_pro) | 5849 | 4668 | – | unsupported | – | – | 5008 | – |
| [`depthfm-v1`](../models/depth.md#depthfm) | 56675 | 33916 | – | – | – | – | 5593 | – |
| [`distill-any-depth-b`](../models/depth.md#depth_anything_v2) | 243 | 188 | – | 216 | 170 | 1.1x | 1042 | 1020 |
| [`distill-any-depth-l`](../models/depth.md#depth_anything_v2) | 689 | 540 | – | 640 | 544 | 1.0x | 1931 | 1769 |
| [`distill-any-depth-s`](../models/depth.md#depth_anything_v2) | 95.7 | 74.2 | – | 85.2 | 66.9 | 1.1x | 737 | 698 |
| [`lingbot-depth`](../models/depth.md#lingbot_depth) | 3457 | 2751 | – | unsupported | – | – | 1802 | – |
| [`lingbot-depth-dc`](../models/depth.md#lingbot_depth) | 3469 | 2701 | – | – | – | – | 1782 | – |
| [`lotus-normal-d-v1-1`](../models/depth.md#lotus) | 2431 | 1287 | – | unsupported | – | – | 3891 | – |
| [`lotus-normal-g-v1-1`](../models/depth.md#lotus) | 2775 | 1375 | – | – | – | – | 5699 | – |
| [`marigold-depth-v1-1`](../models/depth.md#marigold) | 4247 | 2465 | – | unsupported | – | – | 3951 | – |
| [`marigold-normals-lcm-v0-1`](../models/depth.md#marigold_normals) | 2902 | 1450 | – | – | – | – | 3805 | – |
| [`marigold-normals-v1-1`](../models/depth.md#marigold_normals) | 2611 | 1341 | – | – | – | – | 3751 | – |
| [`marigold-v2-depth`](../models/depth.md#marigold_v2) | – | – | 54350 | – | – | – | 2161 | – |
| [`metric3d-vit-large`](../models/depth.md#metric3d) | 1842 | 1424 | – | unsupported | – | – | 1851 | – |
| [`midas-dpt-beit-large-512`](../models/depth.md#midas) | 677 | 503 | – | unsupported | – | – | 1659 | – |
| [`moge-2-vitb-normal`](../models/depth.md#moge) | 600 | 470 | – | unsupported | – | – | 1317 | – |
| [`moge-2-vitl-normal`](../models/depth.md#moge) | 1350 | 1086 | – | unsupported | – | – | 1728 | – |
| [`moge-2-vits-normal`](../models/depth.md#moge) | 364 | 276 | – | unsupported | – | – | 1218 | – |
| [`moge-3-vitl`](../models/depth.md#moge) | 2404 | 2099 | – | unsupported | – | – | 2300 | – |
| [`omni-dc`](../models/depth.md#omni_dc) | 2750 | 1994 | – | unsupported | – | – | 3570 | – |
| [`pointdit-b-512`](../models/depth.md#pointdit) | 295 | 241 | – | unsupported | – | – | 883 | – |
| [`pointdit-l-512`](../models/depth.md#pointdit) | 896 | 738 | – | unsupported | – | – | 1768 | – |
| [`prompt-depth-anything-l`](../models/depth.md#prompt_depth_anything) | 1436 | 1055 | – | unsupported | – | – | 2350 | – |
| [`prompt-depth-anything-s`](../models/depth.md#prompt_depth_anything) | 195 | 151 | – | unsupported | – | – | 860 | – |
| [`stablenormal-turbo`](../models/depth.md#stablenormal) | 2667 | 1454 | – | unsupported | – | – | 4448 | – |
| [`unidepth-v2-vitl14`](../models/depth.md#unidepth_v2) | 1214 | 931 | – | unsupported | – | – | 1674 | – |
| [`unik3d-vitl`](../models/depth.md#unik3d) | 1256 | 932 | – | unsupported | – | – | 1658 | – |
| [`video-depth-anything-metric-s`](../models/depth.md#video_depth_anything) | 589 | 447 | – | unsupported | – | – | 1426 | – |
| [`video-depth-anything-s`](../models/depth.md#video_depth_anything) | 521 | 414 | – | unsupported | – | – | 1421 | – |
| [`zipdepth-base`](../models/depth.md#zipdepth) | 13.5 | 12.4 | – | – | – | – | 421 | – |
| [`zipdepth-base-npu`](../models/depth.md#zipdepth) | 12.4 | 10.2 | – | unsupported | – | – | 399 | – |
| [`zoedepth-nk`](../models/depth.md#zoedepth) | 732 | 570 | – | unsupported | – | – | 2085 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Classification

### Classification, synthetic, 224x224

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](../models/classification.md#alexnet) | 4.25 | 3.33 | unsupported | – | – | 344 | – |
| [`coatnet_0_rw_224.sw_in1k`](../models/classification.md#coatnet) | 10.7 | 9.20 | 9.54 | 8.50 | 1.1x | 516 | 513 |
| [`coatnet_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 16.4 | 14.5 | 15.6 | 13.7 | 1.1x | 597 | 613 |
| [`coatnet_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 23.6 | 19.6 | 24.5 | 18.8 | 1.0x | 721 | 753 |
| [`coatnet_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 7.37 | 6.75 | 7.50 | 6.96 | 1.0x | 326 | 327 |
| [`coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 16.6 | 14.6 | 16.2 | 14.1 | 1.0x | 592 | 613 |
| [`coatnet_rmlp_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 16.3 | 14.4 | 16.7 | 13.5 | 1.1x | 589 | 612 |
| [`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 22.0 | 19.0 | 22.0 | 18.8 | 1.0x | 541 | 544 |
| [`coatnet_rmlp_2_rw_224.sw_in1k`](../models/classification.md#coatnet) | 22.0 | 18.8 | 22.0 | 18.9 | 1.0x | 548 | 548 |
| [`coatnet_rmlp_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 7.33 | 7.08 | 7.49 | 7.06 | 1.0x | 330 | 334 |
| [`convnext_base.fb_in1k`](../models/classification.md#convnext) | 19.1 | 15.8 | 19.7 | 16.6 | 1.0x | 466 | 464 |
| [`convnext_base.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 17.6 | 15.6 | 17.5 | 15.6 | 1.0x | 467 | 464 |
| [`convnext_base.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 40.2 | 33.6 | 45.0 | 37.5 | 0.9x | 977 | 750 |
| [`convnext_large.fb_in1k`](../models/classification.md#convnext) | 32.3 | 27.8 | 32.0 | 27.9 | 1.0x | 719 | 719 |
| [`convnext_large.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 32.1 | 27.9 | 32.1 | 27.8 | 1.0x | 721 | 719 |
| [`convnext_large.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 70.7 | 61.0 | 70.7 | 61.0 | 1.0x | 830 | 827 |
| [`convnext_small.fb_in1k`](../models/classification.md#convnext) | 12.5 | 11.0 | 12.4 | 11.0 | 1.0x | 371 | 368 |
| [`convnext_small.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 13.5 | 11.9 | 14.1 | 12.7 | 0.9x | 668 | 521 |
| [`convnext_small.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 25.0 | 22.2 | 24.9 | 21.9 | 1.0x | 428 | 430 |
| [`convnext_tiny.fb_in1k`](../models/classification.md#convnext) | 8.27 | 7.29 | 9.08 | 7.97 | 0.9x | 320 | 450 |
| [`convnext_tiny.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 8.56 | 6.71 | 9.44 | 8.11 | 0.8x | 321 | 446 |
| [`convnext_tiny.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 16.8 | 13.8 | 18.6 | 15.9 | 0.9x | 585 | 518 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](../models/classification.md#convnextv2) | 20.8 | 18.3 | 20.1 | 18.5 | 1.0x | 529 | 533 |
| [`davit_base.msft_in1k`](../models/classification.md#davit) | 22.3 | 19.3 | 21.8 | 19.4 | 1.0x | 480 | 476 |
| [`davit_small.msft_in1k`](../models/classification.md#davit) | 16.7 | 14.9 | 16.6 | 14.8 | 1.0x | 386 | 382 |
| [`davit_tiny.msft_in1k`](../models/classification.md#davit) | 9.80 | 8.87 | 9.78 | 8.87 | 1.0x | 342 | 338 |
| [`deit_base_patch16_224.fb_in1k`](../models/classification.md#deit) | 19.4 | 16.1 | unsupported | – | – | 412 | – |
| [`densenet121.tv_in1k`](../models/classification.md#densenet) | 10.5 | 8.79 | unsupported | – | – | 314 | – |
| [`dinov2_vitl14_lc`](../models/classification.md#dinov2_linear_cls) | 64.9 | 56.4 | unsupported | – | – | 843 | – |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | 3.60 | 3.77 | – | – | – | 286 | – |
| [`efficientformer_l1.snap_dist_in1k`](../models/classification.md#efficientformer) | 4.57 | 4.26 | 4.55 | 4.20 | 1.0x | 270 | 272 |
| [`efficientformer_l3.snap_dist_in1k`](../models/classification.md#efficientformer) | 7.90 | 8.54 | 7.88 | 7.01 | 1.1x | 416 | 327 |
| [`efficientformer_l7.snap_dist_in1k`](../models/classification.md#efficientformer) | 15.7 | 13.5 | 15.8 | 13.7 | 1.0x | 461 | 466 |
| [`efficientformerv2_l.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 10.3 | 9.62 | 10.2 | 9.45 | 1.0x | 327 | 327 |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 4.21 | 3.86 | 4.26 | 3.94 | 1.0x | 250 | 249 |
| [`efficientformerv2_s1.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 5.03 | 4.64 | 4.95 | 5.14 | 0.9x | 261 | 283 |
| [`efficientformerv2_s2.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 7.33 | 6.79 | 7.17 | 6.71 | 1.0x | 284 | 283 |
| [`efficientnet_b0.tv_in1k`](../models/classification.md#efficientnet) | 4.63 | 4.27 | 4.41 | 4.34 | 1.0x | 265 | 265 |
| [`efficientnet_b4.tv_in1k`](../models/classification.md#efficientnet) | 18.0 | 16.5 | 16.0 | 14.2 | 1.2x | 562 | 598 |
| [`efficientnet_v2_s.tv_in1k`](../models/classification.md#efficientnetv2) | 16.2 | 14.8 | 16.0 | 14.8 | 1.0x | 396 | 393 |
| [`efficientvit_b2.r288_in1k`](../models/classification.md#efficientvit) | 8.83 | 7.87 | 8.88 | 7.80 | 1.0x | 358 | 353 |
| [`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`](../models/classification.md#eva02) | 74.2 | 60.3 | – | – | – | 482 | – |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](../models/classification.md#eva02) | 235 | 190 | unsupported | – | – | 926 | – |
| [`falconsai-nsfw-vit`](../models/classification.md#nsfw_vit) | 16.2 | 14.1 | unsupported | – | – | 410 | – |
| [`focalnet_base_lrf.ms_in1k`](../models/classification.md#focalnet) | 21.5 | 19.1 | 21.3 | 19.3 | 1.0x | 468 | 468 |
| [`focalnet_base_srf.ms_in1k`](../models/classification.md#focalnet) | 20.3 | 18.3 | 20.4 | 18.1 | 1.0x | 462 | 462 |
| [`focalnet_small_lrf.ms_in1k`](../models/classification.md#focalnet) | 15.8 | 14.4 | 16.1 | 14.4 | 1.0x | 377 | 378 |
| [`focalnet_small_srf.ms_in1k`](../models/classification.md#focalnet) | 14.7 | 13.7 | 15.1 | 13.7 | 1.0x | 373 | 373 |
| [`focalnet_tiny_lrf.ms_in1k`](../models/classification.md#focalnet) | 9.15 | 8.35 | 9.32 | 8.52 | 1.0x | 331 | 331 |
| [`focalnet_tiny_srf.ms_in1k`](../models/classification.md#focalnet) | 9.66 | 8.54 | 9.21 | 9.55 | 0.9x | 329 | 761 |
| [`freepik-nsfw-eva02-base`](../models/classification.md#eva02) | 74.3 | 60.1 | – | – | – | 479 | – |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 3.32 | 3.38 | 2.98 | 2.53 | 1.3x | 263 | 416 |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 3.46 | 4.13 | 3.38 | 3.08 | 1.1x | 271 | 253 |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 4.71 | 4.00 | 4.37 | 3.99 | 1.0x | 262 | 262 |
| [`hgnetv2_b3.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 5.13 | 4.66 | 5.66 | 4.45 | 1.0x | 277 | 589 |
| [`hgnetv2_b4.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 8.81 | 5.93 | 6.73 | 5.96 | 1.0x | 290 | 287 |
| [`hgnetv2_b5.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 11.5 | 9.95 | 11.5 | 10.3 | 1.0x | 352 | 350 |
| [`hgnetv2_b6.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 24.6 | 21.1 | 27.0 | 21.3 | 1.0x | 804 | 1289 |
| [`inception_v3.tv_in1k`](../models/classification.md#inception_v3) | 9.61 | 8.84 | 9.27 | 8.41 | 1.1x | 317 | 489 |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 2.88 | 2.55 | 2.80 | 2.37 | 1.1x | 248 | 247 |
| [`mobilenet_v3_large.tv2_in1k`](../models/classification.md#mobilenetv3) | 3.09 | 2.82 | 2.85 | 2.53 | 1.1x | 252 | 250 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 3.33 | 3.38 | unsupported | – | – | 264 | – |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](../models/classification.md#mobilenetv4) | 4.12 | 4.00 | 3.89 | 3.58 | 1.1x | 268 | 389 |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | 2.36 | 2.97 | 2.45 | 2.84 | 1.0x | 248 | 238 |
| [`regnety_160.tv2_in1k`](../models/classification.md#regnet) | 19.5 | 18.5 | 19.8 | 18.2 | 1.0x | 454 | 763 |
| [`repvit_m0_9.dist_300e_in1k`](../models/classification.md#repvit) | 5.33 | 4.58 | unsupported | – | – | 251 | – |
| [`repvit_m0_9.dist_450e_in1k`](../models/classification.md#repvit) | 4.77 | 4.50 | unsupported | – | – | 249 | – |
| [`repvit_m1_0.dist_300e_in1k`](../models/classification.md#repvit) | 5.08 | 4.70 | unsupported | – | – | 255 | – |
| [`repvit_m1_0.dist_450e_in1k`](../models/classification.md#repvit) | 5.07 | 4.80 | unsupported | – | – | 255 | – |
| [`repvit_m1_1.dist_300e_in1k`](../models/classification.md#repvit) | 4.91 | 4.54 | unsupported | – | – | 258 | – |
| [`repvit_m1_1.dist_450e_in1k`](../models/classification.md#repvit) | 5.06 | 4.55 | unsupported | – | – | 258 | – |
| [`repvit_m1_5.dist_300e_in1k`](../models/classification.md#repvit) | 7.16 | 6.69 | unsupported | – | – | 277 | – |
| [`repvit_m1_5.dist_450e_in1k`](../models/classification.md#repvit) | 7.13 | 6.68 | unsupported | – | – | 276 | – |
| [`repvit_m2_3.dist_300e_in1k`](../models/classification.md#repvit) | 12.3 | 11.3 | unsupported | – | – | 515 | – |
| [`repvit_m2_3.dist_450e_in1k`](../models/classification.md#repvit) | 12.4 | 11.3 | unsupported | – | – | 516 | – |
| [`resnet152.tv2_in1k`](../models/classification.md#resnet) | 19.1 | 16.4 | 19.2 | 16.4 | 1.0x | 565 | 551 |
| [`resnet18.tv_in1k`](../models/classification.md#resnet) | 4.20 | 5.13 | 4.42 | 5.31 | 1.0x | 279 | 282 |
| [`resnet50.tv2_in1k`](../models/classification.md#resnet) | 7.80 | 6.51 | 7.38 | 6.51 | 1.0x | 303 | 303 |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 3.18 | 2.77 | unsupported | – | – | 241 | – |
| [`shvit_s1.in1k`](../models/classification.md#shvit) | 4.45 | 4.11 | 3.88 | 3.41 | 1.2x | 250 | 352 |
| [`shvit_s2.in1k`](../models/classification.md#shvit) | 5.16 | 4.97 | 4.18 | 3.94 | 1.3x | 258 | 367 |
| [`shvit_s3.in1k`](../models/classification.md#shvit) | 5.60 | 5.13 | 4.94 | 4.45 | 1.2x | 268 | 377 |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 2.21 | 3.54 | unsupported | – | – | 252 | – |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 4.07 | 3.07 | unsupported | – | – | 242 | – |
| [`starnet_s2.in1k`](../models/classification.md#starnet) | 2.98 | 2.83 | unsupported | – | – | 242 | – |
| [`starnet_s3.in1k`](../models/classification.md#starnet) | 3.63 | 3.34 | unsupported | – | – | 251 | – |
| [`starnet_s4.in1k`](../models/classification.md#starnet) | 4.52 | 4.04 | unsupported | – | – | 258 | – |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](../models/classification.md#swin) | 23.0 | 19.7 | 21.5 | 19.2 | 1.0x | 488 | 741 |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 5.82 | 5.44 | 5.78 | 5.36 | 1.0x | 285 | 287 |
| [`tiny_vit_21m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 8.52 | 7.47 | 8.31 | 7.46 | 1.0x | 326 | 322 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 5.50 | 4.83 | 5.72 | 4.87 | 1.0x | 267 | 266 |
| [`vgg16.tv_in1k`](../models/classification.md#vgg) | 12.2 | 9.19 | unsupported | – | – | 730 | – |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](../models/classification.md#vit) | 18.7 | 15.3 | unsupported | – | – | 413 | – |
| [`vit_so400m_patch14_siglip_378.webli_ft_in1k`](../models/classification.md#siglip) | 216 | 183 | unsupported | – | – | 1117 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Classification, synthetic, 256x256

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`fastvit_sa24.apple_dist_in1k`](../models/classification.md#fastvit) | 8.43 | 8.27 | 7.56 | 6.88 | 1.2x | 527 | 528 |
| [`fastvit_t12.apple_dist_in1k`](../models/classification.md#fastvit) | 4.74 | 4.34 | 5.03 | 5.39 | 0.9x | 263 | 299 |
| [`fastvit_t8.apple_dist_in1k`](../models/classification.md#fastvit) | 4.25 | 3.95 | 4.24 | 3.65 | 1.1x | 248 | 250 |
| [`shvit_s4.in1k`](../models/classification.md#shvit) | 6.64 | 6.10 | 6.66 | 6.11 | 1.0x | 283 | 278 |

### Classification, synthetic, 384x384

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 57.7 | 44.6 | 63.3 | 47.2 | 0.9x | 1081 | 1132 |
| [`tiny_vit_21m_384.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 20.8 | 15.0 | 18.9 | 15.9 | 0.9x | 686 | 697 |

### Classification, synthetic, 448x448

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`wd-convnext-tagger-v3`](../models/classification.md#wd_tagger) | 51.9 | 41.3 | unsupported | 682 |
| [`wd-eva02-large-tagger-v3`](../models/classification.md#wd_tagger) | 234 | 189 | unsupported | 945 |
| [`wd-vit-large-tagger-v3`](../models/classification.md#wd_tagger) | 211 | 189 | unsupported | 1984 |
| [`wd-vit-tagger-v3`](../models/classification.md#wd_tagger) | 53.8 | 44.4 | unsupported | 469 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Classification, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`tiny_vit_21m_512.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 35.7 | 26.4 | 36.1 | 25.5 | 1.0x | 654 | 660 |

## Segmentation

### Segmentation, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`bisenet-face-parsing`](../models/segmentation.md#bisenet) | 15.1 | 11.4 | unsupported | – | – | 384 | – |
| [`segformer-b2-clothes`](../models/segmentation.md#segformer) | 38.0 | 26.8 | 60.5 | 53.8 | 0.5x | 461 | 982 |
| [`segformer-b5-face-parsing`](../models/segmentation.md#segformer) | 80.6 | 63.6 | 108 | 94.1 | 0.7x | 892 | 1200 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Segmentation, synthetic, 1024x768

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`sapiens2-seg-0.4b`](../models/segmentation.md#sapiens2) | 1301 | 994 | – | 2695 |
| [`sapiens2-seg-1b`](../models/segmentation.md#sapiens2) | 3693 | 2837 | unsupported | 5050 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Segmentation, synthetic, 1024x2048

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`deeplabv3-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 701 | 451 | 601 | 444 | 1.0x | 1141 | 1542 |
| [`deeplabv3plus-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 459 | 337 | 478 | 359 | 0.9x | 1081 | 1552 |
| [`dinov2-b-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 309 | 255 | unsupported | – | – | 1029 | – |
| [`dinov2-l-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 930 | 758 | unsupported | – | – | 1489 | – |
| [`dinov2-s-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 129 | 107 | unsupported | – | – | 838 | – |
| [`eomt-l-dinov2-ade20k`](../models/segmentation.md#eomt) | 553 | 467 | – | – | – | 2366 | – |
| [`eomt-l-dinov3-ade20k`](../models/segmentation.md#eomt) | 547 | 459 | – | – | – | 2439 | – |
| [`fcn-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 497 | 367 | 499 | 370 | 1.0x | 1046 | 1047 |
| [`hrnet-w48-fcn-ade20k`](../models/segmentation.md#mmseg) | 196 | 161 | 186 | 130 | 1.2x | 746 | 935 |
| [`mask2former-swinl-ade20k`](../models/segmentation.md#mask2former) | 673 | 594 | unsupported | – | – | 2054 | – |
| [`oneformer-swinl-ade20k`](../models/segmentation.md#oneformer) | 878 | 780 | unsupported | – | – | 1898 | – |
| [`pspnet-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 378 | 379 | 498 | 376 | 1.0x | 1605 | 1553 |
| [`sapiens-seg-0.3b-goliath`](../models/segmentation.md#sapiens) | 1437 | 1180 | unsupported | – | – | 2956 | – |
| [`sapiens-seg-1b-goliath`](../models/segmentation.md#sapiens) | 3267 | 2675 | unsupported | – | – | 4562 | – |
| [`segformer-b0-ade20k`](../models/segmentation.md#segformer) | 36.6 | 26.3 | 76.9 | 69.6 | 0.4x | 530 | 917 |
| [`segformer-b5-ade20k`](../models/segmentation.md#segformer) | 281 | 221 | 396 | 348 | 0.6x | 838 | 2048 |
| [`segnext-mscan-b-ade20k`](../models/segmentation.md#segnext) | 91.6 | 72.9 | 90.9 | 73.8 | 1.0x | 702 | 703 |
| [`segnext-mscan-l-ade20k`](../models/segmentation.md#segnext) | 153 | 128 | 155 | 127 | 1.0x | 898 | 868 |
| [`segnext-mscan-s-ade20k`](../models/segmentation.md#segnext) | 59.1 | 44.3 | 58.0 | 44.6 | 1.0x | 672 | 688 |
| [`segnext-mscan-t-ade20k`](../models/segmentation.md#segnext) | 43.1 | 35.9 | 43.5 | 36.3 | 1.0x | 574 | 582 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Matting

### Matting, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`ben2`](../models/matting.md#ben2) | 1041 | 866 | unsupported | – | – | 2372 | – |
| [`birefnet`](../models/matting.md#birefnet) | 1066 | 911 | unsupported | – | – | 1543 | – |
| [`birefnet-hr-matting`](../models/matting.md#birefnet) | 3851 | 3215 | – | – | – | 2992 | – |
| [`birefnet-lite`](../models/matting.md#birefnet) | 396 | 287 | unsupported | – | – | 937 | – |
| [`birefnet-matting`](../models/matting.md#birefnet) | 1017 | 897 | – | – | – | 1528 | – |
| [`birefnet-portrait`](../models/matting.md#birefnet) | 1012 | 907 | – | – | – | 1528 | – |
| [`inspyrenet`](../models/matting.md#inspyrenet) | 779 | 622 | unsupported | – | – | 1158 | – |
| [`inspyrenet-fast`](../models/matting.md#inspyrenet) | 115 | 102 | unsupported | – | – | 835 | – |
| [`isnet`](../models/matting.md#isnet) | 149 | 118 | 149 | 89.4 | 1.3x | 988 | 1075 |
| [`isnet-general-use`](../models/matting.md#isnet) | 151 | 116 | 167 | 96.8 | 1.2x | 968 | 1168 |
| [`matanyone`](../models/matting.md#matanyone) | 3991 | 2889 | unsupported | – | – | 1773 | – |
| [`rmbg-2.0`](../models/matting.md#birefnet) | 1011 | 876 | unsupported | – | – | 1594 | – |
| [`u2net`](../models/matting.md#u2net) | 68.4 | 58.0 | unsupported | – | – | 967 | – |
| [`u2net-human-seg`](../models/matting.md#u2net) | 67.7 | 57.6 | unsupported | – | – | 962 | – |
| [`u2netp`](../models/matting.md#u2net) | 32.9 | 26.1 | unsupported | – | – | 504 | – |
| [`vitmatte-b`](../models/matting.md#vitmatte) | 1315 | 1077 | unsupported | – | – | 1391 | – |
| [`vitmatte-s`](../models/matting.md#vitmatte) | 720 | 543 | unsupported | – | – | 1155 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Edges

### Edges, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`anyline`](../models/edges.md#anyline) | 97.9 | 77.0 | 98.2 | 77.1 | 1.0x | 897 | 897 |
| [`hed`](../models/edges.md#hed) | 124 | 75.7 | unsupported | – | – | 880 | – |
| [`lineart`](../models/edges.md#lineart) | 140 | 83.4 | 137 | 84.9 | 1.0x | 978 | 978 |
| [`lineart-anime`](../models/edges.md#lineart_anime) | 83.3 | 61.1 | unsupported | – | – | 859 | – |
| [`lineart-coarse`](../models/edges.md#lineart) | 142 | 83.5 | 135 | 83.8 | 1.0x | 978 | 978 |
| [`mlsd`](../models/edges.md#mlsd) | 67.0 | 40.6 | unsupported | – | – | 869 | – |
| [`pidinet`](../models/edges.md#pidinet) | 126 | 89.2 | 125 | 88.9 | 1.0x | 741 | 734 |
| [`teed`](../models/edges.md#teed) | 17.0 | 14.0 | 18.3 | 14.1 | 1.0x | 535 | 546 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Promptable segmentation

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`clipseg`](../models/promptable_segmentation.md#clipseg) | 36.4 | 32.3 | – | 638 |
| [`edgetam`](../models/promptable_segmentation.md#edgetam) | 39.9 | 34.4 | unsupported | 726 |
| [`efficientvit-sam-l0`](../models/promptable_segmentation.md#efficientvit_sam) | 44.8 | – | unsupported | 792 |
| [`efficientvit-sam-l1`](../models/promptable_segmentation.md#efficientvit_sam) | 56.4 | – | unsupported | 875 |
| [`efficientvit-sam-l2`](../models/promptable_segmentation.md#efficientvit_sam) | 66.3 | – | unsupported | 985 |
| [`efficientvit-sam-xl0`](../models/promptable_segmentation.md#efficientvit_sam) | 109 | – | unsupported | 2114 |
| [`efficientvit-sam-xl1`](../models/promptable_segmentation.md#efficientvit_sam) | 207 | – | unsupported | 2796 |
| [`insid3-vitl16`](../models/promptable_segmentation.md#insid3) | 2917 | 2286 | – | 1667 |
| [`mobile-sam`](../models/promptable_segmentation.md#mobile_sam) | 69.5 | 56.7 | unsupported | 710 |
| [`sam-hq-vit-b`](../models/promptable_segmentation.md#sam_hq) | 442 | 351 | – | 958 |
| [`sam-hq-vit-h`](../models/promptable_segmentation.md#sam_hq) | 2042 | 1596 | unsupported | 2204 |
| [`sam-hq-vit-l`](../models/promptable_segmentation.md#sam_hq) | 1064 | 868 | – | 1485 |
| [`sam-vit-b`](../models/promptable_segmentation.md#sam) | 427 | 337 | unsupported | 869 |
| [`sam-vit-h`](../models/promptable_segmentation.md#sam) | 2032 | 1623 | unsupported | 1973 |
| [`sam-vit-l`](../models/promptable_segmentation.md#sam) | 1048 | 860 | – | 1426 |
| [`sam2.1-hiera-base-plus`](../models/promptable_segmentation.md#sam2) | 274 | 230 | unsupported | 899 |
| [`sam2.1-hiera-large`](../models/promptable_segmentation.md#sam2) | 591 | 516 | unsupported | 1457 |
| [`sam2.1-hiera-small`](../models/promptable_segmentation.md#sam2) | 162 | 133 | unsupported | 786 |
| [`sam2.1-hiera-tiny`](../models/promptable_segmentation.md#sam2) | 138 | 114 | unsupported | 754 |
| [`sam3`](../models/promptable_segmentation.md#sam3) | 1863 | 1572 | unsupported | 2571 |
| [`sam3.1`](../models/promptable_segmentation.md#sam3) | 1844 | 1539 | – | 2565 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Detection

### Detection, synthetic, 383x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`cellpose-sam`](../models/detection.md#cellpose_sam) | 1988 | 1487 | unsupported | 1220 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Detection, synthetic, 800x1344

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`deepforest-bird`](../models/detection.md#deepforest) | 159 | 136 | – | – | – | 1300 | – |
| [`deepforest-tree`](../models/detection.md#deepforest) | 166 | 142 | – | – | – | 1310 | – |
| [`deim-l-coco`](../models/detection.md#dfine) | 56.3 | 45.8 | – | – | – | 627 | – |
| [`deim-m-coco`](../models/detection.md#dfine) | 38.3 | 30.4 | – | – | – | 543 | – |
| [`deim-n-coco`](../models/detection.md#dfine) | 13.1 | 10.9 | unsupported | – | – | 389 | – |
| [`deim-s-coco`](../models/detection.md#dfine) | 23.3 | 18.0 | – | – | – | 464 | – |
| [`deim-x-coco`](../models/detection.md#dfine) | 98.5 | 80.8 | – | – | – | 787 | – |
| [`detr-r101-coco`](../models/detection.md#detr) | 152 | 119 | – | – | – | 1317 | – |
| [`detr-r50-coco`](../models/detection.md#detr) | 99.6 | 75.8 | unsupported | – | – | 1285 | – |
| [`dfine-l-coco`](../models/detection.md#dfine) | 53.1 | 41.3 | unsupported | – | – | 616 | – |
| [`dfine-l-obj2coco`](../models/detection.md#dfine) | 49.4 | 41.3 | – | – | – | 575 | – |
| [`dfine-m-coco`](../models/detection.md#dfine) | 33.4 | 31.1 | unsupported | – | – | 544 | – |
| [`dfine-m-obj2coco`](../models/detection.md#dfine) | 33.3 | 27.7 | – | – | – | 493 | – |
| [`dfine-n-coco`](../models/detection.md#dfine) | 12.5 | 10.0 | unsupported | – | – | 389 | – |
| [`dfine-s-coco`](../models/detection.md#dfine) | 20.4 | 17.0 | unsupported | – | – | 460 | – |
| [`dfine-s-obj2coco`](../models/detection.md#dfine) | 19.7 | 16.6 | – | – | – | 413 | – |
| [`dfine-x-coco`](../models/detection.md#dfine) | 84.2 | 71.3 | unsupported | – | – | 786 | – |
| [`dfine-x-obj2coco`](../models/detection.md#dfine) | 83.8 | 70.5 | – | – | – | 737 | – |
| [`faster-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 175 | 148 | unsupported | – | – | 1017 | – |
| [`grounding-dino-base`](../models/detection.md#grounding_dino) | 733 | 611 | unsupported | – | – | 2150 | – |
| [`grounding-dino-tiny`](../models/detection.md#grounding_dino) | 484 | 391 | unsupported | – | – | 1948 | – |
| [`llmdet-base`](../models/detection.md#grounding_dino) | 724 | 631 | unsupported | – | – | 2132 | – |
| [`llmdet-large`](../models/detection.md#grounding_dino) | 2020 | 1666 | unsupported | – | – | 3333 | – |
| [`llmdet-tiny`](../models/detection.md#grounding_dino) | 479 | 388 | unsupported | – | – | 1954 | – |
| [`lw-detr-large-coco`](../models/detection.md#lwdetr) | 66.8 | 60.4 | unsupported | – | – | 742 | – |
| [`lw-detr-medium-coco`](../models/detection.md#lwdetr) | 49.2 | 43.7 | unsupported | – | – | 553 | – |
| [`lw-detr-small-coco`](../models/detection.md#lwdetr) | 34.6 | 31.6 | unsupported | – | – | 514 | – |
| [`lw-detr-tiny-coco`](../models/detection.md#lwdetr) | 26.1 | 23.4 | unsupported | – | – | 433 | – |
| [`lw-detr-xlarge-coco`](../models/detection.md#lwdetr) | 116 | 105 | unsupported | – | – | 1167 | – |
| [`mask-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 182 | 157 | unsupported | – | – | 1053 | – |
| [`mm-grounding-dino-base`](../models/detection.md#grounding_dino) | 715 | 627 | – | – | – | 2128 | – |
| [`mm-grounding-dino-large`](../models/detection.md#grounding_dino) | 2045 | 1660 | unsupported | – | – | 3331 | – |
| [`mm-grounding-dino-tiny`](../models/detection.md#grounding_dino) | 467 | 384 | – | – | – | 1957 | – |
| [`owlv2-b16`](../models/detection.md#owlv2) | 369 | 287 | unsupported | – | – | 897 | – |
| [`owlv2-l14`](../models/detection.md#owlv2) | 1909 | 1472 | unsupported | – | – | 2337 | – |
| [`rf-detr-l-coco`](../models/detection.md#rfdetr) | 66.7 | 54.0 | unsupported | – | – | 520 | – |
| [`rf-detr-m-coco`](../models/detection.md#rfdetr) | 35.8 | 31.9 | unsupported | – | – | 507 | – |
| [`rf-detr-n-coco`](../models/detection.md#rfdetr) | 18.2 | 16.5 | unsupported | – | – | 425 | – |
| [`rf-detr-s-coco`](../models/detection.md#rfdetr) | 29.6 | 25.4 | unsupported | – | – | 470 | – |
| [`rf-detr-seg-2xl-coco`](../models/detection.md#rfdetr) | 178 | 135 | unsupported | – | – | 1025 | – |
| [`rf-detr-seg-l-coco`](../models/detection.md#rfdetr) | 64.7 | 52.9 | unsupported | – | – | 760 | – |
| [`rf-detr-seg-m-coco`](../models/detection.md#rfdetr) | 48.2 | 40.3 | unsupported | – | – | 747 | – |
| [`rf-detr-seg-n-coco`](../models/detection.md#rfdetr) | 28.4 | 23.6 | unsupported | – | – | 632 | – |
| [`rf-detr-seg-s-coco`](../models/detection.md#rfdetr) | 35.2 | 31.0 | unsupported | – | – | 682 | – |
| [`rf-detr-seg-xl-coco`](../models/detection.md#rfdetr) | 115 | 86.6 | unsupported | – | – | 850 | – |
| [`rtdetrv2-l-coco`](../models/detection.md#rtdetrv2) | 62.5 | 50.4 | unsupported | – | – | 650 | – |
| [`rtdetrv2-m-coco`](../models/detection.md#rtdetrv2) | 49.2 | 37.8 | unsupported | – | – | 548 | – |
| [`rtdetrv2-ms-coco`](../models/detection.md#rtdetrv2) | 49.5 | 41.3 | unsupported | – | – | 609 | – |
| [`rtdetrv2-s-coco`](../models/detection.md#rtdetrv2) | 32.7 | 26.6 | unsupported | – | – | 504 | – |
| [`rtdetrv2-x-coco`](../models/detection.md#rtdetrv2) | 102 | 92.2 | unsupported | – | – | 799 | – |
| [`rtdetrv4-l-coco`](../models/detection.md#dfine) | 53.2 | 50.6 | unsupported | – | – | 622 | – |
| [`rtdetrv4-m-coco`](../models/detection.md#dfine) | 38.4 | 29.6 | unsupported | – | – | 543 | – |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | 21.2 | 17.4 | unsupported | – | – | 459 | – |
| [`rtdetrv4-x-coco`](../models/detection.md#dfine) | 97.5 | 74.8 | unsupported | – | – | 788 | – |
| [`rtmdet-l-coco`](../models/detection.md#rtmdet) | 81.1 | 67.0 | unsupported | – | – | 726 | – |
| [`rtmdet-m-coco`](../models/detection.md#rtmdet) | 51.3 | 48.6 | unsupported | – | – | 571 | – |
| [`rtmdet-m-person`](../models/detection.md#rtmdet) | 50.1 | 43.7 | unsupported | – | – | 563 | – |
| [`rtmdet-nano-person`](../models/detection.md#rtmdet) | 6.29 | 8.29 | unsupported | – | – | 314 | – |
| [`rtmdet-s-coco`](../models/detection.md#rtmdet) | 28.6 | 25.1 | unsupported | – | – | 457 | – |
| [`rtmdet-tiny-coco`](../models/detection.md#rtmdet) | 26.2 | 23.1 | unsupported | – | – | 383 | – |
| [`rtmdet-x-coco`](../models/detection.md#rtmdet) | 138 | 118 | unsupported | – | – | 849 | – |
| [`tatr-detection`](../models/detection.md#table_transformer) | 31.3 | 28.9 | – | – | – | 460 | – |
| [`tatr-structure`](../models/detection.md#table_transformer) | 43.7 | 39.5 | – | – | – | 560 | – |
| [`tatr-structure-v1.1`](../models/detection.md#table_transformer) | 43.6 | 39.5 | – | – | – | 559 | – |
| [`yolox-l`](../models/detection.md#yolox) | 79.2 | 63.0 | 60.4 | 53.9 | 1.2x | 724 | 1104 |
| [`yolox-m`](../models/detection.md#yolox) | 45.1 | 41.0 | 42.9 | 34.4 | 1.2x | 554 | 670 |
| [`yolox-s`](../models/detection.md#yolox) | 26.1 | 21.7 | 19.7 | 16.1 | 1.3x | 426 | 543 |
| [`yolox-tiny`](../models/detection.md#yolox) | 12.8 | 12.5 | 9.93 | 9.10 | 1.4x | 342 | 427 |
| [`yolox-x`](../models/detection.md#yolox) | 128 | 117 | 101 | 93.9 | 1.2x | 835 | 1522 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Ocr

### Ocr, synthetic, 32x128

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`parseq`](../models/ocr.md#parseq) | 10.5 | 9.38 | unsupported | 314 |
| [`parseq-tiny`](../models/ocr.md#parseq) | 7.57 | 7.25 | unsupported | 264 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Ocr, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`ppocrv5-mobile`](../models/ocr.md#ppocrv5) | 288 | 229 | unsupported | 767 |
| [`ppocrv5-server`](../models/ocr.md#ppocrv5) | 1588 | 1234 | unsupported | 1435 |
| [`ppocrv6-medium`](../models/ocr.md#ppocrv6) | 1110 | 879 | unsupported | 1036 |
| [`ppocrv6-small`](../models/ocr.md#ppocrv6) | 338 | 273 | unsupported | 776 |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | 130 | 111 | unsupported | 624 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Vision language

### Vision language, synthetic, 480x640

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`florence-2-base`](../models/vision_language.md#florence2) | 282 | 236 | 1219 |
| [`florence-2-base-ft`](../models/vision_language.md#florence2) | 273 | 232 | 1211 |
| [`florence-2-large`](../models/vision_language.md#florence2) | 709 | 606 | 2408 |
| [`florence-2-large-ft`](../models/vision_language.md#florence2) | 735 | 631 | 2398 |

## Pose

### Pose, synthetic, 256x256

| model | time (ms): portable fp32 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-face-landmarker`](../models/pose.md#mediapipe_face) | 8.64 | unsupported | 276 |

Note: the card has no kernels mode.

### Pose, synthetic, 335x500

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`sapiens2-pose-0.4b`](../models/pose.md#sapiens2_pose) | 3664 | 2880 | – | 3159 |
| [`sapiens2-pose-1b`](../models/pose.md#sapiens2_pose) | 11074 | 8644 | unsupported | 6252 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Pose, synthetic, 360x640

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`gem-x-body`](../models/pose.md#gemx) | 693 | 570 | unsupported | 2348 |
| [`nlf-l`](../models/pose.md#nlf) | 174 | 147 | unsupported | 960 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Pose, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`gnm-head`](../models/pose.md#gnm_head) | 287 | 236 | – | 1413 |
| [`gnm-landmarks-l`](../models/pose.md#gnm_landmarks) | 1063 | 839 | – | 1380 |
| [`gnm-landmarks-s`](../models/pose.md#gnm_landmarks) | 52.9 | 35.1 | – | 686 |
| [`sam-3d-body-dinov3-h`](../models/pose.md#sam3dbody) | 7344 | 5961 | unsupported | 2919 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Pose, synthetic, 640x960

| model | time (ms): portable fp32 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-hand-landmarker`](../models/pose.md#mediapipe_hand) | 7.18 | unsupported | 314 |

Note: the card has no kernels mode.

### Pose, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`dwpose-l`](../models/pose.md#rtmpose) | 83.5 | 62.7 | – | 1173 |
| [`dwpose-l-384`](../models/pose.md#rtmpose) | 157 | 121 | – | 1286 |
| [`dwpose-m`](../models/pose.md#rtmpose) | 50.6 | 42.1 | unsupported | 953 |
| [`dwpose-s`](../models/pose.md#rtmpose) | 34.1 | 24.8 | unsupported | 636 |
| [`dwpose-t`](../models/pose.md#rtmpose) | 21.9 | 20.4 | – | 634 |
| [`hrnet-w32`](../models/pose.md#hrnet) | 115 | 94.0 | unsupported | 745 |
| [`hrnet-w32-384`](../models/pose.md#hrnet) | 248 | 188 | – | 1025 |
| [`hrnet-w48`](../models/pose.md#hrnet) | 246 | 170 | – | 1089 |
| [`hrnet-w48-384`](../models/pose.md#hrnet) | 477 | 345 | – | 1281 |
| [`retinaface-mobilenet0.25`](../models/pose.md#retinaface) | 26.0 | 13.4 | unsupported | 476 |
| [`retinaface-resnet50`](../models/pose.md#retinaface) | 169 | 131 | unsupported | 889 |
| [`rf-detr-keypoint-preview`](../models/pose.md#rfdetr_keypoint) | 73.7 | 62.4 | unsupported | 670 |
| [`rtmo-l`](../models/pose.md#rtmo) | 68.9 | 62.5 | unsupported | 1211 |
| [`rtmo-m`](../models/pose.md#rtmo) | 45.3 | 41.8 | unsupported | 935 |
| [`rtmo-s`](../models/pose.md#rtmo) | 27.6 | 26.4 | unsupported | 475 |
| [`rtmo-t`](../models/pose.md#rtmo) | 16.0 | 15.7 | unsupported | 405 |
| [`rtmpose-l`](../models/pose.md#rtmpose) | 73.9 | 56.3 | – | 698 |
| [`rtmpose-l-384`](../models/pose.md#rtmpose) | 139 | 103 | – | 1217 |
| [`rtmpose-l-halpe26`](../models/pose.md#rtmpose) | 74.2 | 54.1 | – | 1109 |
| [`rtmpose-l-halpe26-384`](../models/pose.md#rtmpose) | 139 | 103 | – | 1223 |
| [`rtmpose-m`](../models/pose.md#rtmpose) | 44.2 | 35.9 | unsupported | 902 |
| [`rtmpose-m-384`](../models/pose.md#rtmpose) | 88.7 | 67.7 | – | 1008 |
| [`rtmpose-m-ap10k`](../models/pose.md#rtmpose) | 53.3 | 43.1 | – | 908 |
| [`rtmpose-m-face6`](../models/pose.md#rtmpose) | 63.0 | 50.0 | unsupported | 962 |
| [`rtmpose-m-halpe26`](../models/pose.md#rtmpose) | 42.9 | 34.8 | – | 897 |
| [`rtmpose-m-halpe26-384`](../models/pose.md#rtmpose) | 89.3 | 67.9 | – | 1044 |
| [`rtmpose-m-hand5`](../models/pose.md#rtmpose) | 55.8 | 44.0 | unsupported | 919 |
| [`rtmpose-s`](../models/pose.md#rtmpose) | 28.7 | 18.5 | unsupported | 672 |
| [`rtmpose-s-face6`](../models/pose.md#rtmpose) | 33.0 | 27.3 | unsupported | 632 |
| [`rtmpose-s-halpe26`](../models/pose.md#rtmpose) | 28.8 | 19.0 | unsupported | 682 |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 18.8 | 16.1 | unsupported | 565 |
| [`rtmpose-t-face6`](../models/pose.md#rtmpose) | 22.9 | 20.4 | unsupported | 502 |
| [`rtmpose-t-halpe26`](../models/pose.md#rtmpose) | 17.9 | 16.1 | unsupported | 569 |
| [`rtmpose-x-halpe26-384`](../models/pose.md#rtmpose) | 213 | 165 | unsupported | 928 |
| [`rtmw-l`](../models/pose.md#rtmpose) | 135 | 108 | – | 1280 |
| [`rtmw-l-384`](../models/pose.md#rtmpose) | 275 | 228 | unsupported | 1397 |
| [`rtmw-m`](../models/pose.md#rtmpose) | 87.3 | 74.4 | – | 998 |
| [`rtmw-x`](../models/pose.md#rtmpose) | 200 | 181 | unsupported | 1623 |
| [`rtmw-x-384`](../models/pose.md#rtmpose) | 371 | 319 | – | 1166 |
| [`vitpose-base`](../models/pose.md#vitpose) | 167 | 151 | unsupported | 648 |
| [`vitpose-base-simple`](../models/pose.md#vitpose) | 166 | 151 | unsupported | 657 |
| [`vitpose-plus-base`](../models/pose.md#vitpose) | 168 | 151 | unsupported | 648 |
| [`vitpose-plus-huge`](../models/pose.md#vitpose) | 1027 | 899 | unsupported | 1741 |
| [`vitpose-plus-large`](../models/pose.md#vitpose) | 510 | 455 | unsupported | 1086 |
| [`vitpose-plus-small`](../models/pose.md#vitpose) | 73.4 | 64.9 | unsupported | 489 |
| [`yunet-n`](../models/pose.md#yunet) | 16.9 | 13.2 | unsupported | 577 |
| [`yunet-s`](../models/pose.md#yunet) | 16.6 | 11.8 | – | 544 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Features

### Features, synthetic, 224x224

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`bioclip`](../models/features.md#bioclip) | 16.5 | 14.3 | unsupported | – | – | 418 | – |
| [`bioclip-2`](../models/features.md#bioclip) | 64.1 | 55.1 | unsupported | – | – | 887 | – |
| [`c-radio-v3-b`](../models/features.md#c_radio) | 20.4 | 14.6 | unsupported | – | – | 516 | – |
| [`c-radio-v3-g`](../models/features.md#c_radio) | 191 | 160 | unsupported | – | – | 2636 | – |
| [`c-radio-v3-h`](../models/features.md#c_radio) | 103 | 88.0 | unsupported | – | – | 1632 | – |
| [`c-radio-v3-l`](../models/features.md#c_radio) | 56.3 | 48.9 | unsupported | – | – | 2186 | – |
| [`c-radio-v4-h`](../models/features.md#c_radio) | 104 | 88.1 | unsupported | – | – | 1635 | – |
| [`c-radio-v4-so400m`](../models/features.md#c_radio) | 71.3 | 61.8 | unsupported | – | – | 1192 | – |
| [`clip-b16-laion2b`](../models/features.md#clip) | 16.5 | 15.1 | unsupported | – | – | 412 | – |
| [`clip-b16-openai`](../models/features.md#clip) | 16.6 | 14.4 | unsupported | – | – | 411 | – |
| [`clip-h14-378-dfn5b`](../models/features.md#clip) | 131 | 110 | unsupported | – | – | 3505 | – |
| [`clip-h14-dfn5b`](../models/features.md#clip) | 127 | 107 | unsupported | – | – | 1525 | – |
| [`clip-h14-laion2b`](../models/features.md#clip) | 127 | 107 | unsupported | – | – | 1524 | – |
| [`clip-l14-336-openai`](../models/features.md#clip) | 66.6 | 56.8 | unsupported | – | – | 1973 | – |
| [`clip-l14-datacompxl`](../models/features.md#clip) | 64.1 | 55.2 | unsupported | – | – | 879 | – |
| [`clip-l14-dfn2b`](../models/features.md#clip) | 67.7 | 58.9 | unsupported | – | – | 1974 | – |
| [`clip-l14-laion2b`](../models/features.md#clip) | 64.8 | 57.2 | unsupported | – | – | 1974 | – |
| [`clip-l14-openai`](../models/features.md#clip) | 65.3 | 55.7 | unsupported | – | – | 1975 | – |
| [`convnext_base.fb_in22k`](../models/features.md#convnext_features) | 17.0 | 14.9 | 17.0 | 14.9 | 1.0x | 507 | 507 |
| [`convnext_large.fb_in22k`](../models/features.md#convnext_features) | 31.4 | 27.0 | 31.3 | 27.1 | 1.0x | 751 | 752 |
| [`convnext_small.fb_in22k`](../models/features.md#convnext_features) | 12.1 | 10.6 | 12.0 | 10.6 | 1.0x | 404 | 405 |
| [`convnext_tiny.fb_in22k`](../models/features.md#convnext_features) | 7.21 | 6.91 | 9.87 | 8.62 | 0.8x | 331 | 605 |
| [`dinov2-vitb14`](../models/features.md#dinov2) | 20.7 | 18.0 | unsupported | – | – | 430 | – |
| [`dinov2-vitb14-reg`](../models/features.md#dinov2) | 20.8 | 18.0 | unsupported | – | – | 434 | – |
| [`dinov2-vitg14`](../models/features.md#dinov2) | 231 | 197 | unsupported | – | – | 2470 | – |
| [`dinov2-vitg14-reg`](../models/features.md#dinov2) | 233 | 190 | unsupported | – | – | 2471 | – |
| [`dinov2-vitl14`](../models/features.md#dinov2) | 64.4 | 55.3 | unsupported | – | – | 848 | – |
| [`dinov2-vitl14-reg`](../models/features.md#dinov2) | 65.0 | 59.6 | unsupported | – | – | 2138 | – |
| [`dinov2-vits14`](../models/features.md#dinov2) | 7.73 | 8.29 | unsupported | – | – | 333 | – |
| [`dinov2-vits14-reg`](../models/features.md#dinov2) | 8.72 | 6.63 | unsupported | – | – | 290 | – |
| [`dinov3-convnext-base`](../models/features.md#dinov3_convnext) | 17.2 | 14.7 | 17.0 | 14.9 | 1.0x | 503 | 502 |
| [`dinov3-convnext-large`](../models/features.md#dinov3_convnext) | 31.9 | 27.6 | 31.8 | 27.3 | 1.0x | 752 | 753 |
| [`dinov3-convnext-small`](../models/features.md#dinov3_convnext) | 14.0 | 10.5 | 14.4 | 11.9 | 0.9x | 425 | 408 |
| [`dinov3-convnext-tiny`](../models/features.md#dinov3_convnext) | 6.58 | 5.85 | 6.75 | 5.94 | 1.0x | 331 | 329 |
| [`dinov3-vitb16`](../models/features.md#dinov3) | 16.1 | 13.8 | unsupported | – | – | 412 | – |
| [`dinov3-vith16plus`](../models/features.md#dinov3) | 134 | 114 | unsupported | – | – | 1874 | – |
| [`dinov3-vitl16`](../models/features.md#dinov3) | 52.0 | 48.7 | unsupported | – | – | 843 | – |
| [`dinov3-vits16`](../models/features.md#dinov3) | 6.51 | 5.72 | unsupported | – | – | 277 | – |
| [`pe-core-b16-224`](../models/features.md#perception_encoder) | 16.5 | 14.2 | unsupported | – | – | 483 | – |
| [`pe-core-g14-448`](../models/features.md#perception_encoder) | 315 | 251 | unsupported | – | – | 8976 | – |
| [`pe-core-l14-336`](../models/features.md#perception_encoder) | 64.1 | 54.9 | unsupported | – | – | 913 | – |
| [`pe-core-s16-384`](../models/features.md#perception_encoder) | 7.24 | 6.24 | unsupported | – | – | 324 | – |
| [`pe-core-t16-384`](../models/features.md#perception_encoder) | 3.46 | 3.22 | unsupported | – | – | 258 | – |
| [`pe-spatial-b16-512`](../models/features.md#perception_encoder) | 17.0 | 14.7 | unsupported | – | – | 494 | – |
| [`pe-spatial-g14-448`](../models/features.md#perception_encoder) | 293 | 250 | unsupported | – | – | 8842 | – |
| [`pe-spatial-l14-448`](../models/features.md#perception_encoder) | 63.3 | 54.2 | unsupported | – | – | 896 | – |
| [`pe-spatial-s16-512`](../models/features.md#perception_encoder) | 6.89 | 6.06 | unsupported | – | – | 321 | – |
| [`pe-spatial-t16-512`](../models/features.md#perception_encoder) | 3.72 | 3.84 | unsupported | – | – | 287 | – |
| [`siglip2-b16-256`](../models/features.md#siglip2) | 16.9 | 14.8 | unsupported | – | – | 426 | – |
| [`siglip2-b16-512`](../models/features.md#siglip2) | 17.0 | 14.7 | unsupported | – | – | 433 | – |
| [`siglip2-g16-256`](../models/features.md#siglip2) | 182 | 150 | unsupported | – | – | 2520 | – |
| [`siglip2-g16-384`](../models/features.md#siglip2) | 186 | 159 | unsupported | – | – | 5841 | – |
| [`siglip2-l16-256`](../models/features.md#siglip2) | 52.2 | 44.8 | unsupported | – | – | 909 | – |
| [`siglip2-l16-512`](../models/features.md#siglip2) | 52.5 | 44.3 | unsupported | – | – | 932 | – |
| [`siglip2-so400m14-224`](../models/features.md#siglip2) | 78.6 | 66.6 | unsupported | – | – | 2549 | – |
| [`siglip2-so400m14-378`](../models/features.md#siglip2) | 77.2 | 67.6 | unsupported | – | – | 2553 | – |
| [`siglip2-so400m16-256`](../models/features.md#siglip2) | 75.3 | 62.2 | unsupported | – | – | 1119 | – |
| [`siglip2-so400m16-512`](../models/features.md#siglip2) | 77.1 | 64.7 | unsupported | – | – | 1132 | – |
| [`tipsv2-b14`](../models/features.md#tipsv2) | 20.7 | 19.1 | unsupported | – | – | 426 | – |
| [`tipsv2-l14`](../models/features.md#tipsv2) | 73.6 | 57.8 | unsupported | – | – | 843 | – |
| [`vjepa2-vitg-fpc64-256`](../models/features.md#vjepa2) | 176 | 153 | unsupported | – | – | 2215 | – |
| [`vjepa2-vitl-fpc64-256`](../models/features.md#vjepa2) | 51.4 | 45.3 | unsupported | – | – | 837 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Retrieval

### Retrieval, synthetic, 480x640

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`bioclip-2-text`](../models/retrieval.md#image_text) | 64.9 | 55.2 | – | 1116 |
| [`bioclip-text`](../models/retrieval.md#image_text) | 16.7 | 15.0 | – | 573 |
| [`boq-dinov2`](../models/retrieval.md#boq) | 40.7 | 34.8 | unsupported | 498 |
| [`clip-b16-openai-text`](../models/retrieval.md#image_text) | 17.0 | 14.8 | unsupported | 574 |
| [`clip-b32-openai-text`](../models/retrieval.md#image_text) | 7.09 | 6.56 | unsupported | 564 |
| [`clip-l14-openai-text`](../models/retrieval.md#image_text) | 64.5 | 55.3 | unsupported | 1114 |
| [`lvface-b`](../models/retrieval.md#lvface) | 17.1 | 14.2 | – | 1340 |
| [`lvface-l`](../models/retrieval.md#lvface) | 29.9 | 23.9 | unsupported | 792 |
| [`lvface-s`](../models/retrieval.md#lvface) | 10.4 | 8.88 | – | 1260 |
| [`lvface-t`](../models/retrieval.md#lvface) | 6.33 | 5.89 | – | 528 |
| [`megaloc`](../models/retrieval.md#megaloc) | 41.4 | 34.4 | unsupported | 751 |
| [`siglip2-b16-256-text`](../models/retrieval.md#image_text) | 17.8 | 15.4 | – | 1134 |
| [`siglip2-l16-256-text`](../models/retrieval.md#image_text) | 54.2 | 46.8 | unsupported | 2107 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Calibration

### Calibration, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`anycalib-pinhole`](../models/calibration.md#anycalib) | 232 | 212 | unsupported | 1149 |
| [`geocalib-pinhole`](../models/calibration.md#geocalib) | 247 | 212 | unsupported | 672 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Multiview

### Multiview, synthetic, 256x256

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`resplat-base-re10k`](../models/multiview.md#resplat) | 14197 | 10533 | 6031 |

### Multiview, synthetic, 256x448

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`resplat-small-dl3dv`](../models/multiview.md#resplat) | 1914 | 1603 | 1412 |

### Multiview, synthetic, 336x518

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`anysplat`](../models/multiview.md#anysplat) | 5232 | 4198 | unsupported | – | – | 4416 | – |
| [`depthsplat-small-re10k`](../models/multiview.md#depthsplat) | 499 | 390 | – | – | – | 1121 | – |
| [`mapanything-apache`](../models/multiview.md#mapanything) | 7377 | 5979 | – | – | – | 3626 | – |
| [`mvsplat-re10k`](../models/multiview.md#mvsplat) | 783 | 507 | 1375 | 973 | 0.5x | 1324 | 2848 |
| [`pi3`](../models/multiview.md#pi3) | 9512 | 7301 | unsupported | – | – | 2853 | – |
| [`vggt-1b`](../models/multiview.md#vggt) | 6939 | 5465 | unsupported | – | – | 3899 | – |
| [`vggt-omega-1b-512`](../models/multiview.md#vggt_omega) | 7081 | 5638 | unsupported | – | – | 3464 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Multiview, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`triposr`](../models/multiview.md#triposr) | 1844 | 1464 | unsupported | 1653 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Multiview, synthetic, 448x672

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`mvsanywhere`](../models/multiview.md#mvsanywhere) | 497 | 410 | 1199 |

### Multiview, synthetic, 480x640

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`lingbot-map`](../models/multiview.md#lingbot_map) | 7969 | 6169 | unsupported | 3638 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Multiview, synthetic, 1536x1024

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`patchmatchnet`](../models/multiview.md#patchmatchnet) | 195 | 123 | 1228 |

### Multiview, synthetic, 8x512x640

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`da3-base-multiview`](../models/multiview.md#depth_anything_3_multiview) | 1378 | 1093 | 1871 |
| [`da3-giant-1.1-multiview`](../models/multiview.md#depth_anything_3_multiview) | 9558 | 6853 | 4875 |
| [`da3-large-1.1-multiview`](../models/multiview.md#depth_anything_3_multiview) | 3587 | 2643 | 3176 |
| [`da3-small-multiview`](../models/multiview.md#depth_anything_3_multiview) | 707 | 608 | 1471 |
| [`depthsplat-small-dl3dv`](../models/multiview.md#depthsplat) | 4273 | 2907 | 4883 |
| [`loopmap`](../models/multiview.md#loopmap) | 24634 | 18673 | 3696 |
| [`pi3x`](../models/multiview.md#pi3x) | 12640 | 9560 | 4657 |

## Flow

### Flow, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`flowformer-small-chairs`](../models/flow.md#flowformer) | 17389 | 11873 | unsupported | 1887 |
| [`flowformer-small-sintel`](../models/flow.md#flowformer) | 17788 | 13111 | unsupported | 1932 |
| [`flowformer-small-things`](../models/flow.md#flowformer) | 17391 | 12179 | unsupported | 1909 |
| [`flowseek-t`](../models/flow.md#flowseek) | 1534 | 1363 | unsupported | 3263 |
| [`flowseek-t-things`](../models/flow.md#flowseek) | 1711 | 1360 | unsupported | 3312 |
| [`flowseek-t-things-notartan`](../models/flow.md#flowseek) | 1558 | 1396 | unsupported | 3280 |
| [`gmflow-scale1-mixdata`](../models/flow.md#gmflow) | 2575 | 1792 | unsupported | 1200 |
| [`gmflow-scale1-things`](../models/flow.md#gmflow) | 2504 | 1799 | unsupported | 1196 |
| [`gmflow-scale2-mixdata`](../models/flow.md#gmflow) | 5349 | 3496 | unsupported | 2924 |
| [`gmflow-scale2-regrefine6-kitti`](../models/flow.md#gmflow) | 6835 | 4416 | unsupported | 2987 |
| [`gmflow-scale2-regrefine6-mixdata`](../models/flow.md#gmflow) | 6399 | 4521 | unsupported | 2926 |
| [`gmflow-scale2-regrefine6-sintelft`](../models/flow.md#gmflow) | 6750 | 4650 | unsupported | 2918 |
| [`gmflow-scale2-regrefine6-things`](../models/flow.md#gmflow) | 6595 | 4635 | unsupported | 2983 |
| [`gmflow-scale2-sintel`](../models/flow.md#gmflow) | 5082 | 3614 | unsupported | 2915 |
| [`gmflow-scale2-things`](../models/flow.md#gmflow) | 5247 | 3703 | unsupported | 2908 |
| [`megaflow`](../models/flow.md#megaflow) | 6796 | 5487 | unsupported | 3951 |
| [`memflow`](../models/flow.md#memflow) | 8300 | 5868 | unsupported | 3671 |
| [`memflow-kitti`](../models/flow.md#memflow) | 8283 | 5941 | unsupported | 3675 |
| [`memflow-sintel`](../models/flow.md#memflow) | 8264 | 5771 | unsupported | 3668 |
| [`memfof`](../models/flow.md#memfof) | 2705 | 2127 | unsupported | 2013 |
| [`memfof-kitti`](../models/flow.md#memfof) | 18336 | 14593 | unsupported | 3982 |
| [`memfof-sintel`](../models/flow.md#memfof) | 18591 | 14251 | unsupported | 3938 |
| [`memfof-spring`](../models/flow.md#memfof) | 2720 | 2140 | unsupported | 2015 |
| [`neuflow-v2`](../models/flow.md#neuflow_v2) | 509 | 472 | unsupported | 2047 |
| [`neuflow-v2-sintel`](../models/flow.md#neuflow_v2) | 500 | 427 | unsupported | 1967 |
| [`neuflow-v2-things`](../models/flow.md#neuflow_v2) | 481 | 454 | unsupported | 1947 |
| [`raft-large`](../models/flow.md#raft) | 1533 | 974 | unsupported | 1836 |
| [`raft-large-kitti`](../models/flow.md#raft) | 1431 | 933 | unsupported | 1836 |
| [`raft-large-things`](../models/flow.md#raft) | 1444 | 986 | unsupported | 1837 |
| [`raft-small`](../models/flow.md#raft) | 435 | 334 | unsupported | 1105 |
| [`recover-cx`](../models/flow.md#recover) | 1112 | 784 | unsupported | 1236 |
| [`recover-mn`](../models/flow.md#recover) | 362 | 269 | unsupported | 918 |
| [`recover-rn`](../models/flow.md#recover) | 584 | 370 | unsupported | 1063 |
| [`sea-raft-m`](../models/flow.md#sea_raft) | 1425 | 1084 | unsupported | 2032 |
| [`sea-raft-m-kitti`](../models/flow.md#sea_raft) | 1338 | 967 | unsupported | 2164 |
| [`sea-raft-m-spring`](../models/flow.md#sea_raft) | 364 | 312 | unsupported | 1145 |
| [`sea-raft-m-things`](../models/flow.md#sea_raft) | 1390 | 995 | unsupported | 2168 |
| [`sea-raft-s`](../models/flow.md#sea_raft) | 886 | 651 | unsupported | 2042 |
| [`sea-raft-s-kitti`](../models/flow.md#sea_raft) | 881 | 644 | unsupported | 2035 |
| [`sea-raft-s-spring`](../models/flow.md#sea_raft) | 244 | 201 | unsupported | 1079 |
| [`waft-a1`](../models/flow.md#waft) | 7750 | 5665 | unsupported | 2195 |
| [`waft-a1-kitti`](../models/flow.md#waft) | 7732 | 5620 | unsupported | 2193 |
| [`waft-a1-sintel`](../models/flow.md#waft) | 8271 | 5681 | unsupported | 2185 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Matching

### Matching, synthetic, 768x1024

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`aliked-flexglue`](../models/matching.md#flexglue) | 896 | 754 | unsupported | – | – | 1228 | – |
| [`aliked-lightglue`](../models/matching.md#lightglue) | 103 | 109 | unsupported | – | – | 1133 | – |
| [`dedode-v2-b`](../models/matching.md#dedode) | 1939 | 1255 | unsupported | – | – | 2124 | – |
| [`dedode-v2-g`](../models/matching.md#dedode) | 3725 | 2643 | unsupported | – | – | 2735 | – |
| [`disk-lightglue`](../models/matching.md#lightglue) | 302 | 302 | unsupported | – | – | 1099 | – |
| [`loftr-indoor`](../models/matching.md#loftr) | 691 | 481 | unsupported | – | – | 1679 | – |
| [`loftr-outdoor`](../models/matching.md#loftr) | 699 | 475 | unsupported | – | – | 1632 | – |
| [`loma-b`](../models/matching.md#loma) | 3444 | 2423 | unsupported | – | – | 1942 | – |
| [`loma-b128`](../models/matching.md#loma) | 1436 | 912 | unsupported | – | – | 1377 | – |
| [`loma-b64`](../models/matching.md#loma) | 1141 | 772 | unsupported | – | – | 1173 | – |
| [`loma-g`](../models/matching.md#loma) | 4047 | 2897 | unsupported | – | – | 2265 | – |
| [`loma-l`](../models/matching.md#loma) | 4216 | 2649 | unsupported | – | – | 2043 | – |
| [`loma-r`](../models/matching.md#loma) | 3381 | 2418 | unsupported | – | – | 1965 | – |
| [`romav1`](../models/matching.md#romav1) | 2157 | 1575 | – | – | – | 2047 | – |
| [`romav2`](../models/matching.md#romav2) | 5771 | 5600 | 3388 | 3368 | 1.7x | 2859 | 3128 |
| [`xfeat`](../models/matching.md#xfeat) | 30.0 | – | unsupported | – | – | 681 | – |
| [`xfeat-lighterglue`](../models/matching.md#xfeat) | 154 | – | unsupported | – | – | 893 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Tracking

### Tracking, synthetic, 480x854

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`alltracker`](../models/tracking.md#alltracker) | 1764 | 1545 | – | 2113 |
| [`alltracker-tiny`](../models/tracking.md#alltracker) | 1483 | 1335 | – | 2062 |
| [`bootstapir`](../models/tracking.md#tapir) | 1493 | 1180 | unsupported | 1175 |
| [`cotracker3-offline`](../models/tracking.md#cotracker) | 1589 | 1113 | – | 1060 |
| [`cotracker3-online`](../models/tracking.md#cotracker) | 1771 | 1216 | – | 973 |
| [`locotrack-b`](../models/tracking.md#locotrack) | 812 | 767 | – | 1186 |
| [`locotrack-s`](../models/tracking.md#locotrack) | 591 | 553 | – | 1155 |
| [`tapir`](../models/tracking.md#tapir) | 996 | 973 | unsupported | 1108 |
| [`tapnext`](../models/tracking.md#tapnext) | 3847 | 3588 | – | 1227 |
| [`tapnext-pp`](../models/tracking.md#tapnext) | 3848 | 3587 | – | 1226 |
| [`track-on-r`](../models/tracking.md#track_on) | 3149 | 2696 | unsupported | 1338 |
| [`track-on2`](../models/tracking.md#track_on) | 3160 | 2694 | unsupported | 1342 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Interpolation

### Interpolation, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`ema-vfi`](../models/interpolation.md#ema_vfi) | 1987 | 1472 | – | 3205 |
| [`ema-vfi-small`](../models/interpolation.md#ema_vfi) | 621 | 444 | unsupported | 1977 |
| [`ema-vfi-small-t`](../models/interpolation.md#ema_vfi) | 576 | 446 | – | 1976 |
| [`ema-vfi-t`](../models/interpolation.md#ema_vfi) | 2064 | 1370 | – | 3227 |
| [`film`](../models/interpolation.md#film) | 3987 | 2728 | – | 5421 |
| [`gimm-vfi-r`](../models/interpolation.md#gimm_vfi) | 15532 | 8653 | – | 3641 |
| [`gimm-vfi-r-p`](../models/interpolation.md#gimm_vfi) | 14966 | 8746 | unsupported | 3573 |
| [`rife-4.25`](../models/interpolation.md#rife) | 95.2 | 80.3 | – | 946 |
| [`rife-4.25-lite`](../models/interpolation.md#rife) | 75.5 | 72.5 | – | 971 |
| [`rife-4.26`](../models/interpolation.md#rife) | 102 | 83.5 | – | 951 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Restoration

### Restoration, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | portable bf16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, process footprint, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|---|
| [`big-lama`](../models/restoration.md#lama) | 247 | 202 | – | unsupported | – | – | 861 | – |
| [`codeformer`](../models/restoration.md#codeformer) | 315 | 230 | – | 333 | 185 | 1.2x | 1653 | 1663 |
| [`dat-2-x4`](../models/restoration.md#dat) | 8205 | 5104 | – | unsupported | – | – | 1985 | – |
| [`dat-light-x4`](../models/restoration.md#dat) | 1613 | 975 | – | unsupported | – | – | 1127 | – |
| [`dat-x4`](../models/restoration.md#dat) | 9624 | 5813 | – | unsupported | – | – | 2336 | – |
| [`drct-l-x4`](../models/restoration.md#drct) | 11782 | 8000 | – | unsupported | – | – | 1661 | – |
| [`drct-x4`](../models/restoration.md#drct) | 6121 | 4146 | – | unsupported | – | – | 1434 | – |
| [`gfpgan-v1.4`](../models/restoration.md#gfpgan) | 160 | 118 | – | unsupported | – | – | 1122 | – |
| [`hat-s-x4`](../models/restoration.md#hat) | 8128 | 6498 | – | unsupported | – | – | 2223 | – |
| [`hat-x4`](../models/restoration.md#hat) | 10603 | 7461 | – | unsupported | – | – | 2539 | – |
| [`nafnet-gopro`](../models/restoration.md#nafnet) | 300 | 206 | – | unsupported | – | – | 1222 | – |
| [`nafnet-sidd`](../models/restoration.md#nafnet) | 262 | 188 | – | unsupported | – | – | 1247 | – |
| [`real-hat-gan-x4`](../models/restoration.md#hat) | 10622 | 7476 | – | unsupported | – | – | 2520 | – |
| [`realesr-animevideov3`](../models/restoration.md#compact) | 133 | 111 | – | 102 | 61.4 | 1.8x | 525 | 974 |
| [`realesr-general-wdn-x4v3`](../models/restoration.md#compact) | 243 | 200 | – | 172 | 103 (golden fail) | 1.2x | 526 | 1469 |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 242 | 201 | – | 165 | 96.3 | 2.1x | 532 | 968 |
| [`realesrgan-x2plus`](../models/restoration.md#realesrgan) | 1460 | 1113 | – | 1494 | 482 | 2.3x | 590 | 902 |
| [`realesrgan-x4plus`](../models/restoration.md#realesrgan) | 5654 | 4196 | – | 5275 | 1691 | 2.5x | 1264 | 2380 |
| [`realesrgan-x4plus-anime-6b`](../models/restoration.md#realesrgan) | 1913 | 1406 | – | 1857 | 658 | 2.1x | 1202 | 1944 |
| [`realplksr-nomoswebphoto-x4`](../models/restoration.md#realplksr) | 2004 | 903 | – | 2150 | 904 | 1.0x | 1843 | 1849 |
| [`restormer-deblur`](../models/restoration.md#restormer) | 784 | 552 | – | unsupported | – | – | 2207 | – |
| [`restormer-derain`](../models/restoration.md#restormer) | 784 | 551 | – | unsupported | – | – | 2206 | – |
| [`restormer-sidd`](../models/restoration.md#restormer) | 780 | 547 | – | unsupported | – | – | 2213 | – |
| [`seedvr2-3b`](../models/restoration.md#seedvr2) | – | 14044 | 14820 | – | – | – | 5125 | – |
| [`seedvr2-7b`](../models/restoration.md#seedvr2) | – | 24123 | 24457 | unsupported | – | – | 6497 | – |
| [`span-x2`](../models/restoration.md#span) | 125 | 104 | – | 117 | 62.7 | 1.7x | 645 | 830 |
| [`span-x4`](../models/restoration.md#span) | 141 | 117 | – | 125 | 67.3 | 1.7x | 752 | 927 |
| [`swin2sr-x2`](../models/restoration.md#swin2sr) | 4581 | 3577 | – | unsupported | – | – | 1339 | – |
| [`swin2sr-x4`](../models/restoration.md#swin2sr) | 4985 | 3764 | – | unsupported | – | – | 1477 | – |
| [`swin2sr-x4-real`](../models/restoration.md#swin2sr) | 5012 | 3849 | – | unsupported | – | – | 1321 | – |
| [`swinir-l-x4-real`](../models/restoration.md#swinir) | 9360 | 6584 | – | unsupported | – | – | 1513 | – |
| [`swinir-m-x2`](../models/restoration.md#swinir) | 4306 | 3091 | – | unsupported | – | – | 1387 | – |
| [`swinir-m-x4`](../models/restoration.md#swinir) | 4604 | 3269 | – | unsupported | – | – | 1418 | – |
| [`swinir-m-x4-real`](../models/restoration.md#swinir) | 4730 | 3382 | – | unsupported | – | – | 1228 | – |
| [`uvdoc`](../models/restoration.md#uvdoc) | 21.8 | 20.1 | – | – | – | – | 309 | – |

Note: the MLX port has no kernels mode (card mlx_dtypes).

## Volume

### Volume, synthetic, 192x192

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`nnfoundation-vit`](../models/volume.md#nnfoundation) | 17509 | 13126 | unsupported | 2368 |

Note: the MLX port has no kernels mode (card mlx_dtypes).

### Volume, synthetic, 200x200

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`nnfoundation-cnn`](../models/volume.md#nnfoundation) | 2770 | 2214 | – | 4587 |
| [`nninteractive`](../models/volume.md#nninteractive) | 3530 | 1864 | – | 3546 |
| [`totalsegmentator-total`](../models/volume.md#totalsegmentator) | 25127 | 15212 | – | 4378 |
| [`totalsegmentator-total-3mm`](../models/volume.md#totalsegmentator) | 613 | 495 | unsupported | 1708 |
| [`totalsegmentator-total-6mm`](../models/volume.md#totalsegmentator) | 109 | 94.5 | unsupported | 1068 |
| [`totalsegmentator-v3-total`](../models/volume.md#totalsegmentator) | 23440 | 13473 | unsupported | 4425 |
| [`totalsegmentator-v3-total-3mm`](../models/volume.md#totalsegmentator) | 650 | 461 | unsupported | 1935 |
| [`totalsegmentator-v3-total-6mm`](../models/volume.md#totalsegmentator) | 110 | 76.9 | unsupported | 1395 |
| [`totalsegmentator-v3-total-single`](../models/volume.md#totalsegmentator) | 50353 | 14434 | unsupported | 12176 |
| [`totalsegmentator-v3-total-small`](../models/volume.md#totalsegmentator) | 32995 | 28079 | unsupported | 4780 |
| [`totalsegmentator-v3-total-small-3mm`](../models/volume.md#totalsegmentator) | 427 | 375 | unsupported | 2141 |

Note: the MLX port has no kernels mode (card mlx_dtypes).
<!-- device:end -->
