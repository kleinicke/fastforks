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
| measured | 2026-12-11 to 2026-12-13 |
| rows | 400 in `docs/data/speed/jetson-orin-nano-super-8gb.jsonl` |

Speed survey: the models and dtypes measured here, as recorded. Cells are median ms; every column names its dtype. `unsupported` = the card does not offer that mode or dtype on this backend, `failed` = it ran and raised, `OOM` = out of memory, – = not tested; `(golden fail)` = it ran but its result failed the golden check on this device (never counted as fastest). Speed-up = kernels against the fastest original and the fastest `portable` row of the same model (any dtype); memory = the peak of that mode's fastest row, measured the way the column says (not comparable with another device's). One input per model, the task's standard one. Each model links to its model page; [benchmarks](../benchmarks.md) has the method and the reference device.

Protocol: first call, 3 warm-up, peak reset, median of 3 rounds x median of 5.

## Stereo

### Stereo, synthetic, 994x1482

| model | time (ms): portable fp16 | portable bf16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|
| [`aanet-sceneflow`](../models/stereo.md#aanet) | 873 | – | 580 | 1.5x | 810 / 962 | 501 / 660 |
| [`bridgedepth-sf`](../models/stereo.md#bridgedepth) | 2776 | – | 2468 | 1.1x | 2265 / 2724 | 1440 / 1728 |
| [`c-foundationstereo-s`](../models/stereo.md#c_foundationstereo) | 28086 | – | 13334 | 2.1x | 3194 / 4062 | 2205 / 3902 |
| [`cas-gwcnet-gc-sceneflow`](../models/stereo.md#cas_gwcnet) | 3234 | – | 1420 | 2.3x | 2093 / 2768 | 1265 / 2250 |
| [`cfnet-sceneflow`](../models/stereo.md#cfnet) | 3170 | – | 1238 | 2.6x | 1823 / 2496 | 930 / 1310 |
| [`crestereo-eth3d`](../models/stereo.md#crestereo) | 4617 | – | 1813 | 2.5x | 778 / 906 | 608 / 668 |
| [`defom-stereo-vitl-sceneflow`](../models/stereo.md#defom_stereo) | – | 7617 | 4626 | 1.6x | 3095 / 3674 | 2390 / 2916 |
| [`dlnr-sceneflow`](../models/stereo.md#dlnr) | 2578 | – | 1748 | 1.5x | 1483 / 3350 | 836 / 1126 |
| [`fast-acvnet-generalization`](../models/stereo.md#fast_acvnet) | 450 | – | 358 | 1.3x | 661 / 736 | 512 / 596 |
| [`great-igev-sceneflow`](../models/stereo.md#great_igev) | 7688 | – | 3399 | 2.3x | 1368 / 1560 | 1111 / 1284 |
| [`gwcnet-gc-sceneflow`](../models/stereo.md#gwcnet) | 2424 | – | 1137 | 2.1x | 1800 / 2140 | 1518 / 1802 |
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | 538 | – | 222 | 2.4x | 866 / 1088 | 623 / 750 |
| [`igev-plusplus-sceneflow`](../models/stereo.md#igev_plusplus) | 7309 | – | 3175 | 2.3x | 1559 / 1916 | 934 / 1094 |
| [`igev-stereo-sceneflow`](../models/stereo.md#igev_stereo) | 4834 | – | 2338 | 2.1x | 1202 / 1412 | 801 / 932 |
| [`las2-s`](../models/stereo.md#las2) | 228 | – | 133 | 1.7x | 533 / 566 | 188 / 280 |
| [`mocha-v1-sceneflow`](../models/stereo.md#mocha_stereo) | 7744 | – | 3999 | 1.9x | 1603 / 1924 | 1375 / 1544 |
| [`nmrf-sceneflow`](../models/stereo.md#nmrf) | 1569 | – | 1310 | 1.2x | 1143 / 1212 | 714 / 806 |
| [`psmnet-sceneflow`](../models/stereo.md#psmnet) | 3350 | – | 1086 | 3.1x | 1889 / 2332 | 1743 / 1942 |
| [`raft-stereo-middlebury`](../models/stereo.md#raft_stereo) | 4265 | – | 2094 | 2.0x | 1353 / 1550 | 722 / 758 |
| [`rt-monster-plusplus-mix-all`](../models/stereo.md#rt_monster_plusplus) | 786 | – | 429 | 1.8x | 1038 / 1252 | 847 / 956 |
| [`s2m2-s`](../models/stereo.md#s2m2) | 2069 | – | 957 | 2.2x | 1662 / 1910 | 625 / 1098 |
| [`selective-igev-sceneflow`](../models/stereo.md#selective_igev) | 6259 | – | 2821 | 2.2x | 1203 / 1426 | 798 / 930 |
| [`waft-stereo-b`](../models/stereo.md#waft_stereo) | – | – | 2064 | – | – | 1307 / 1624 |
| [`waft-stereo-s`](../models/stereo.md#waft_stereo) | 4639 | – | 1473 | 3.1x | 1587 / 1890 | 844 / 1050 |

## Depth

### Depth, synthetic, 994x1482

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`any2full-s`](../models/depth.md#any2full) | 96.2 | 79.2 | 1.2x | 258 / 310 | 169 / 242 |
| [`da3mono-large`](../models/depth.md#depth_anything_3) | 163 | 113 | 1.4x | 767 / 842 | 755 / 878 |
| [`depth-anything-v2-s`](../models/depth.md#depth_anything_v2) | 60.2 | 40.3 | 1.5x | 221 / 264 | 139 / 192 |
| [`lingbot-depth`](../models/depth.md#lingbot_depth) | 1623 | 1332 | 1.2x | 1490 / 1738 | 1112 / 1180 |
| [`moge-2-vits-normal`](../models/depth.md#moge) | 417 | 278 | 1.5x | 512 / 804 | 475 / 614 |
| [`pointdit-b-512`](../models/depth.md#pointdit) | 240 | 165 | 1.5x | 435 / 488 | 423 / 508 |
| [`prompt-depth-anything-s`](../models/depth.md#prompt_depth_anything) | 115 | 97.8 | 1.2x | 282 / 400 | 223 / 366 |
| [`unidepth-v2-vitl14`](../models/depth.md#unidepth_v2) | 612 (golden fail) | 506 (golden fail) | – | – | – |
| [`unik3d-vitl`](../models/depth.md#unik3d) | 688 | 516 | 1.3x | 1042 / 1240 | 962 / 1246 |
| [`video-depth-anything-s`](../models/depth.md#video_depth_anything) | 1310 | 167 | 7.8x | 1060 / 1752 | 469 / 618 |
| [`zipdepth-base`](../models/depth.md#zipdepth) | 18.5 | 9.68 | 1.9x | 69 / 102 | 65 / 134 |
| [`zoedepth-nk`](../models/depth.md#zoedepth) | 801 | 332 | 2.4x | 1823 / 1972 | 2054 / 2366 |

## Classification

### Classification, synthetic, 224x224

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](../models/classification.md#alexnet) | 5.80 | 3.15 | 1.8x | 129 / 306 | 129 / 330 |
| [`coatnet_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 34.3 | 22.5 | 1.5x | 54 / 68 | 54 / 68 |
| [`convnext_tiny.fb_in1k`](../models/classification.md#convnext) | 17.1 | 5.61 | 3.0x | 77 / 130 | 74 / 116 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](../models/classification.md#convnextv2) | 52.4 | 43.5 | 1.2x | 190 / 272 | 193 / 274 |
| [`davit_tiny.msft_in1k`](../models/classification.md#davit) | 29.7 | 6.77 | 4.4x | 77 / 140 | 74 / 162 |
| [`deit_base_patch16_224.fb_in1k`](../models/classification.md#deit) | 15.0 | 15.3 | 1.0x | 191 / 348 | 187 / 206 |
| [`densenet121.tv_in1k`](../models/classification.md#densenet) | 49.9 | 5.16 | 9.7x | 30 / 50 | 28 / 84 |
| [`dinov2_vitl14_lc`](../models/classification.md#dinov2_linear_cls) | 31.4 | 31.5 | 1.0x | 602 / 704 | 603 / 646 |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | 25.0 | 3.17 | 7.9x | 23 / 44 | 20 / 50 |
| [`efficientformer_l1.snap_dist_in1k`](../models/classification.md#efficientformer) | 16.8 | 2.93 | 5.7x | 70 / 104 | 70 / 130 |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 28.1 | 3.08 | 9.1x | 21 / 54 | 21 / 64 |
| [`efficientnet_b0.tv_in1k`](../models/classification.md#efficientnet) | 27.6 | 3.13 | 8.8x | 25 / 36 | 23 / 64 |
| [`efficientnet_v2_s.tv_in1k`](../models/classification.md#efficientnetv2) | 52.4 | 9.45 | 5.5x | 59 / 72 | 59 / 98 |
| [`efficientvit_b2.r288_in1k`](../models/classification.md#efficientvit) | 40.5 | 5.74 | 7.1x | 64 / 86 | 62 / 110 |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](../models/classification.md#eva02) | 189 | 114 | 1.7x | 637 / 738 | 634 / 818 |
| [`falconsai-nsfw-vit`](../models/classification.md#nsfw_vit) | 15.5 | 15.1 | 1.0x | 190 / 346 | 186 / 208 |
| [`focalnet_tiny_srf.ms_in1k`](../models/classification.md#focalnet) | 37.5 | 28.3 | 1.3x | 74 / 100 | 71 / 102 |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 19.1 (golden fail) | 2.53 (golden fail) | – | – | – |
| [`inception_v3.tv_in1k`](../models/classification.md#inception_v3) | 26.9 | 5.70 | 4.7x | 99 / 128 | 96 / 132 |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 15.6 | 6.52 | 2.4x | 20 / 32 | 19 / 30 |
| [`mobilenet_v3_large.tv2_in1k`](../models/classification.md#mobilenetv3) | 19.7 | 2.37 | 8.3x | 23 / 52 | 23 / 78 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 9.48 | 1.97 | 4.8x | 21 / 30 | 20 / 54 |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](../models/classification.md#mobilenetv4) | 19.9 | 2.79 | 7.2x | 31 / 62 | 32 / 86 |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | 9.92 | 1.78 | 5.6x | 15 / 28 | 16 / 52 |
| [`regnety_160.tv2_in1k`](../models/classification.md#regnet) | 37.3 | 10.2 | 3.7x | 192 / 244 | 179 / 274 |
| [`repvit_m0_9.dist_300e_in1k`](../models/classification.md#repvit) | 27.6 | 2.96 | 9.3x | 22 / 36 | 22 / 40 |
| [`resnet18.tv_in1k`](../models/classification.md#resnet) | 7.62 | 2.44 | 3.1x | 36 / 48 | 35 / 98 |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 19.3 | 3.19 | 6.0x | 16 / 28 | 32 / 58 |
| [`shvit_s1.in1k`](../models/classification.md#shvit) | 32.0 (golden fail) | 2.47 | – | – | 24 / 46 |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 9.64 | 1.73 | 5.6x | 7 / 28 | 8 / 14 |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 20.8 | 2.60 | 8.0x | 18 / 34 | 18 / 42 |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](../models/classification.md#swin) | 51.4 | 33.1 | 1.6x | 196 / 292 | 201 / 218 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 23.3 | 4.02 | 5.8x | 29 / 42 | 26 / 62 |
| [`vgg16.tv_in1k`](../models/classification.md#vgg) | 14.8 | 13.7 | 1.1x | 289 / 656 | 287 / 656 |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](../models/classification.md#vit) | 15.3 | 15.2 | 1.0x | 191 / 348 | 187 / 206 |

### Classification, synthetic, 256x256

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`fastvit_sa24.apple_dist_in1k`](../models/classification.md#fastvit) | 29.4 | 5.67 | 5.2x | 63 / 86 | 61 / 110 |

### Classification, synthetic, 448x448

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`wd-vit-tagger-v3`](../models/classification.md#wd_tagger) | 27.8 | 30.8 | 0.9x | 227 / 342 | 220 / 238 |

## Segmentation

### Segmentation, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`bisenet-face-parsing`](../models/segmentation.md#bisenet) | 19.1 | 14.4 | 1.3x | 51 / 72 | 64 / 94 |

### Segmentation, synthetic, 1024x2048

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`dinov2-s-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 143 | 116 | 1.2x | 470 / 532 | 473 / 518 |
| [`eomt-l-dinov2-ade20k`](../models/segmentation.md#eomt) | 320 | 267 | 1.2x | 1335 / 1646 | 937 / 1290 |
| [`fcn-r101-d8-ade20k`](../models/segmentation.md#mmseg) | 273 | 168 | 1.6x | 330 / 568 | 292 / 362 |
| [`mask2former-swinl-ade20k`](../models/segmentation.md#mask2former) | 810 | 434 | 1.9x | 1047 / 1610 | 898 / 1228 |
| [`oneformer-swinl-ade20k`](../models/segmentation.md#oneformer) | 1061 | 596 | 1.8x | 1752 / 2338 | 1658 / 1938 |
| [`sapiens-seg-0.3b-goliath`](../models/segmentation.md#sapiens) | 693 | 604 | 1.1x | 1267 / 1540 | 1555 / 1804 |
| [`segformer-b0-ade20k`](../models/segmentation.md#segformer) | 102 | 20.4 | 5.0x | 225 / 236 | 84 / 158 |
| [`segnext-mscan-t-ade20k`](../models/segmentation.md#segnext) | 145 | 65.4 | 2.2x | 217 / 258 | 87 / 120 |

## Matting

### Matting, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ben2`](../models/matting.md#ben2) | 745 | 546 | 1.4x | 1154 / 2058 | 936 / 1140 |
| [`birefnet`](../models/matting.md#birefnet) | 917 | 692 | 1.3x | 987 / 1260 | 1054 / 1274 |
| [`inspyrenet`](../models/matting.md#inspyrenet) | 708 | 449 | 1.6x | 1138 / 1898 | 1055 / 1514 |
| [`isnet`](../models/matting.md#isnet) | – | 63.6 | – | – | 223 / 322 |
| [`isnet-general-use`](../models/matting.md#isnet) | 130 | 63.5 | 2.1x | 500 / 510 | 223 / 322 |
| [`matanyone`](../models/matting.md#matanyone) | 5796 | 3258 | 1.8x | 2062 / 2684 | 1405 / 1816 |
| [`u2net`](../models/matting.md#u2net) | 52.2 | 29.3 | 1.8x | 240 / 278 | 173 / 238 |
| [`vitmatte-s`](../models/matting.md#vitmatte) | 632 | 469 | 1.3x | 573 / 914 | 602 / 852 |

## Edges

### Edges, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anyline`](../models/edges.md#anyline) | 271 | 137 | 2.0x | 648 / 702 | 222 / 242 |
| [`hed`](../models/edges.md#hed) | 67.3 | 44.7 | 1.5x | 192 / 224 | 169 / 224 |
| [`lineart`](../models/edges.md#lineart) | 138 | 86.1 | 1.6x | 222 / 264 | 222 / 264 |
| [`lineart-anime`](../models/edges.md#lineart_anime) | 58.5 | 39.8 | 1.5x | 220 / 260 | 218 / 266 |
| [`mlsd`](../models/edges.md#mlsd) | 62.7 | 47.7 | 1.3x | 132 / 190 | 133 / 188 |
| [`pidinet`](../models/edges.md#pidinet) | 97.3 | 75.1 | 1.3x | 328 / 392 | 258 / 290 |
| [`teed`](../models/edges.md#teed) | 44.0 | 12.1 | 3.6x | 122 / 146 | 55 / 64 |

## Promptable segmentation

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`clipseg`](../models/promptable_segmentation.md#clipseg) | 23.2 | 20.4 | 1.1x | 310 / 344 | 309 / 372 |
| [`edgetam`](../models/promptable_segmentation.md#edgetam) | 53.5 | 39.6 | 1.4x | 100 / 136 | 99 / 138 |
| [`efficientvit-sam-l0`](../models/promptable_segmentation.md#efficientvit_sam) | 58.0 (golden fail) | 48.4 | – | – | 140 / 162 |
| [`insid3-vitl16`](../models/promptable_segmentation.md#insid3) | 1502 | 1153 | 1.3x | 963 / 1758 | 963 / 1758 |
| [`mobile-sam`](../models/promptable_segmentation.md#mobile_sam) | 78.3 | 68.3 (golden fail) | – | 148 / 172 | – |
| [`sam-hq-vit-b`](../models/promptable_segmentation.md#sam_hq) | 302 | 247 (golden fail) | – | 350 / 486 | – |
| [`sam-vit-b`](../models/promptable_segmentation.md#sam) | 283 | 229 | 1.2x | 341 / 472 | 321 / 346 |
| [`sam2.1-hiera-tiny`](../models/promptable_segmentation.md#sam2) | 119 (golden fail) | 94.4 (golden fail) | – | – | – |

## Detection

### Detection, synthetic, 383x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`cellpose-sam`](../models/detection.md#cellpose_sam) | 1053 | 821 | 1.3x | 778 / 900 | 712 / 770 |

### Detection, synthetic, 800x1344

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`detr-r101-coco`](../models/detection.md#detr) | – | 66.8 | – | – | 217 / 254 |
| [`detr-r50-coco`](../models/detection.md#detr) | 88.1 | 42.7 | 2.1x | 261 / 320 | 180 / 218 |
| [`dfine-m-coco`](../models/detection.md#dfine) | – | 24.3 | – | – | 100 / 142 |
| [`dfine-n-coco`](../models/detection.md#dfine) | 53.7 | 9.83 | 5.5x | 69 / 94 | 41 / 90 |
| [`dfine-s-coco`](../models/detection.md#dfine) | – | 15.8 | – | – | 82 / 122 |
| [`grounding-dino-tiny`](../models/detection.md#grounding_dino) | 792 | 527 | 1.5x | 844 / 1118 | 844 / 1118 |
| [`lw-detr-small-coco`](../models/detection.md#lwdetr) | – | 20.7 | – | – | 82 / 140 |
| [`lw-detr-tiny-coco`](../models/detection.md#lwdetr) | 35.8 (golden fail) | 16.0 | – | – | 77 / 114 |
| [`mask-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 173 | 143 | 1.2x | 334 / 430 | 335 / 414 |
| [`owlv2-b16`](../models/detection.md#owlv2) | 190 | 182 (golden fail) | – | 409 / 466 | – |
| [`rf-detr-m-coco`](../models/detection.md#rfdetr) | – | 22.5 | – | – | 115 / 160 |
| [`rf-detr-n-coco`](../models/detection.md#rfdetr) | 48.8 | 11.3 | 4.3x | 95 / 116 | 95 / 124 |
| [`rf-detr-s-coco`](../models/detection.md#rfdetr) | – | 17.1 | – | – | 107 / 134 |
| [`rf-detr-seg-n-coco`](../models/detection.md#rfdetr) | – | 16.2 | – | – | 102 / 148 |
| [`rf-detr-seg-s-coco`](../models/detection.md#rfdetr) | – | 21.3 | – | – | 109 / 162 |
| [`rtdetrv2-s-coco`](../models/detection.md#rtdetrv2) | 42.6 | 18.7 | 2.3x | 104 / 128 | 108 / 140 |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | – | 15.8 | – | – | 82 / 120 |
| [`rtmdet-s-coco`](../models/detection.md#rtmdet) | – | 15.8 | – | – | 40 / 114 |
| [`rtmdet-tiny-coco`](../models/detection.md#rtmdet) | 29.2 | 14.5 | 2.0x | 36 / 56 | 30 / 96 |
| [`yolox-s`](../models/detection.md#yolox) | – | 13.8 | – | – | 41 / 110 |
| [`yolox-tiny`](../models/detection.md#yolox) | 29.0 | 7.60 | 3.8x | 22 / 36 | 22 / 96 |

## Ocr

### Ocr, synthetic, 32x128

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`parseq`](../models/ocr.md#parseq) | 42.6 | 7.57 | 5.6x | 60 / 80 | 60 / 128 |

### Ocr, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ppocrv5-server`](../models/ocr.md#ppocrv5) | 1745 | 844 | 2.1x | 533 / 816 | 455 / 1160 |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | 347 | 109 | 3.2x | 239 / 328 | 105 / 162 |

## Pose

### Pose, synthetic, 256x256

| model | time (ms): portable fp16 | kernels fp32 | peak memory (MiB, allocated / reserved, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-face-landmarker`](../models/pose.md#mediapipe_face) | 12.0 | unsupported | 7 / 54 |

Note: the card has no kernels mode.

### Pose, synthetic, 360x640

| model | time (ms): portable fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`nlf-l`](../models/pose.md#nlf) | 268 | 128 | 2.1x | 580 / 688 | 286 / 400 |

### Pose, synthetic, 640x960

| model | time (ms): portable fp16 | kernels fp32 | peak memory (MiB, allocated / reserved, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-hand-landmarker`](../models/pose.md#mediapipe_hand) | 6.33 | unsupported | 17 / 36 |

Note: the card has no kernels mode.

### Pose, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`hrnet-w32`](../models/pose.md#hrnet) | 118 | 73.1 | 1.6x | 196 / 240 | 161 / 224 |
| [`retinaface-resnet50`](../models/pose.md#retinaface) | 154 | 99.1 (golden fail) | – | 411 / 456 | – |
| [`rf-detr-keypoint-preview`](../models/pose.md#rfdetr_keypoint) | 79.4 | 46.4 | 1.7x | 153 / 194 | 153 / 218 |
| [`rtmo-s`](../models/pose.md#rtmo) | – | 16.2 | – | – | 81 / 130 |
| [`rtmo-t`](../models/pose.md#rtmo) | 32.9 (golden fail) | 10.1 (golden fail) | – | – | – |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 35.1 | 16.4 (golden fail) | – | 76 / 110 | – |
| [`vitpose-base-simple`](../models/pose.md#vitpose) | 118 | 120 | 1.0x | 298 / 372 | 300 / 350 |
| [`yunet-n`](../models/pose.md#yunet) | 33.0 | 14.7 | 2.2x | 96 / 126 | 80 / 86 |

## Features

### Features, synthetic, 224x224

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`c-radio-v3-b`](../models/features.md#c_radio) | 15.9 | 8.64 | 1.8x | 223 / 396 | 220 / 256 |
| [`clip-b16-openai`](../models/features.md#clip) | 17.5 | 8.09 | 2.2x | 193 / 368 | 187 / 236 |
| [`convnext_tiny.fb_in22k`](../models/features.md#convnext_features) | 16.2 | 5.41 | 3.0x | 75 / 130 | 71 / 116 |
| [`dinov2-vits14`](../models/features.md#dinov2) | 15.1 | 4.68 | 3.2x | 56 / 60 | 58 / 84 |
| [`dinov3-convnext-tiny`](../models/features.md#dinov3_convnext) | 13.9 | 9.65 | 1.4x | 70 / 90 | 71 / 90 |
| [`dinov3-vits16`](../models/features.md#dinov3) | 16.6 | 12.4 | 1.3x | 54 / 68 | 44 / 46 |
| [`pe-core-t16-384`](../models/features.md#perception_encoder) | 23.4 | 2.98 | 7.8x | 24 / 36 | 24 / 42 |
| [`siglip2-b16-256`](../models/features.md#siglip2) | 15.5 | 8.40 | 1.8x | 205 / 368 | 200 / 232 |
| [`tipsv2-b14`](../models/features.md#tipsv2) | 13.9 | 10.8 | 1.3x | 187 / 206 | 190 / 232 |
| [`vjepa2-vitl-fpc64-256`](../models/features.md#vjepa2) | 41.9 | 32.1 | 1.3x | 599 / 628 | 595 / 628 |

## Retrieval

### Retrieval, synthetic, 480x640

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`boq-dinov2`](../models/retrieval.md#boq) | 32.9 | 22.2 (golden fail) | – | 215 / 234 | – |
| [`clip-b32-openai-text`](../models/retrieval.md#image_text) | 19.4 | 7.48 | 2.6x | 318 / 342 | 311 / 384 |
| [`lvface-t`](../models/retrieval.md#lvface) | 16.0 | 3.04 | 5.3x | 50 / 60 | 51 / 84 |
| [`megaloc`](../models/retrieval.md#megaloc) | 36.2 | 25.6 (golden fail) | – | 468 / 480 | – |

## Calibration

### Calibration, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`anycalib-pinhole`](../models/calibration.md#anycalib) | 227 | 128 | 1.8x | 685 / 726 | 688 / 776 |
| [`geocalib-pinhole`](../models/calibration.md#geocalib) | 325 | 379 | 0.9x | 298 / 386 | 259 / 328 |

## Multiview

### Multiview, synthetic, 256x448

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`resplat-small-dl3dv`](../models/multiview.md#resplat) | 10201 | 2007 | 5.1x | 877 / 1356 | 872 / 1224 |

### Multiview, synthetic, 336x518

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`depthsplat-small-re10k`](../models/multiview.md#depthsplat) | 933 | 592 | 1.6x | 747 / 1196 | 526 / 1154 |
| [`mvsplat-re10k`](../models/multiview.md#mvsplat) | 1589 | 1039 | 1.5x | 901 / 1096 | 881 / 1096 |

### Multiview, synthetic, 1536x1024

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`patchmatchnet`](../models/multiview.md#patchmatchnet) | 2129 | 361 | 5.9x | 1015 / 1212 | 624 / 752 |

## Flow

### Flow, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|
| [`flowformer-small-chairs`](../models/flow.md#flowformer) | 77083 | – | 10979 | – | 7.0x | 1679 / 4486 | 1187 / 1318 |
| [`flowseek-t`](../models/flow.md#flowseek) | – | 2306 | – | 1402 (golden fail) | – | 2132 / 2674 | – |
| [`gmflow-scale1-things`](../models/flow.md#gmflow) | – | 9160 | – | 1332 | 6.9x | 4245 / 4576 | 554 / 662 |
| [`memflow`](../models/flow.md#memflow) | – | 7974 | – | 4029 | 2.0x | 1982 / 2488 | 1823 / 1920 |
| [`memfof`](../models/flow.md#memfof) | – | 2235 | – | 1496 | 1.5x | 1546 / 1674 | 732 / 962 |
| [`neuflow-v2`](../models/flow.md#neuflow_v2) | – | 419 | – | 382 | 1.1x | 2304 / 2340 | 467 / 618 |
| [`raft-large`](../models/flow.md#raft) | – | 3062 | – | 486 | 6.3x | 1890 / 2260 | 326 / 352 |
| [`recover-cx`](../models/flow.md#recover) | – | 713 | – | 584 | 1.2x | 716 / 1000 | 567 / 738 |
| [`sea-raft-m`](../models/flow.md#sea_raft) | – | 1596 | – | 514 | 3.1x | 2004 / 2590 | 332 / 374 |
| [`waft-a1`](../models/flow.md#waft) | – | 4135 | – | 3027 | 1.4x | 1814 / 2944 | 1151 / 1830 |

## Matching

### Matching, synthetic, 768x1024

| model | time (ms): portable fp32 | portable fp16 | portable bf16 | kernels fp32 | kernels fp16 | kernels bf16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| [`aliked-flexglue`](../models/matching.md#flexglue) | – | 873 | – | – | 815 | – | 1.1x | 1404 / 1496 | 517 / 754 |
| [`aliked-lightglue`](../models/matching.md#lightglue) | 254 | – | – | – | 176 | – | 1.4x | 1277 / 1408 | 280 / 368 |
| [`dedode-v2-b`](../models/matching.md#dedode) | – | 1817 | – | – | 1261 (golden fail) | – | – | 1143 / 2208 | – |
| [`loftr-outdoor`](../models/matching.md#loftr) | – | 720 | – | – | 487 (golden fail) | – | – | 711 / 944 | – |
| [`loma-b`](../models/matching.md#loma) | – | – | 2078 | – | 1773 | – | 1.2x | 1523 / 2142 | 1115 / 1492 |
| [`romav2`](../models/matching.md#romav2) | – | – | 4507 | – | – | 2268 | 2.0x | 1982 / 2696 | 1578 / 2352 |
| [`xfeat`](../models/matching.md#xfeat) | 55.0 (golden fail) | – | – | 52.0 | – | – | – | – | 110 / 204 |

## Tracking

### Tracking, synthetic, 480x854

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`alltracker`](../models/tracking.md#alltracker) | 2733 | 2281 | 1.2x | 844 / 960 | 978 / 1362 |
| [`bootstapir`](../models/tracking.md#tapir) | 2141 | 1081 (golden fail) | – | 484 / 708 | – |
| [`cotracker3-offline`](../models/tracking.md#cotracker) | 1151 | 740 | 1.6x | 732 / 986 | 644 / 880 |
| [`cotracker3-online`](../models/tracking.md#cotracker) | 1312 | 858 | 1.5x | 732 / 990 | 643 / 880 |
| [`locotrack-b`](../models/tracking.md#locotrack) | 1480 | 546 | 2.7x | 512 / 576 | 387 / 516 |
| [`tapnext`](../models/tracking.md#tapnext) | 3999 | 3190 (golden fail) | – | 1055 / 1112 | – |
| [`track-on2`](../models/tracking.md#track_on) | failed | failed | – | – | – |

## Interpolation

### Interpolation, synthetic, 1080x1920

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`ema-vfi`](../models/interpolation.md#ema_vfi) | 1557 | 1019 | 1.5x | 1653 / 3790 | 1582 / 1940 |
| [`film`](../models/interpolation.md#film) | 2632 | 1804 | 1.5x | 2399 / 3242 | 1964 / 2750 |
| [`gimm-vfi-r`](../models/interpolation.md#gimm_vfi) | 34969 | 6507 | 5.4x | 3512 / 4108 | 3295 / 4480 |
| [`rife-4.25`](../models/interpolation.md#rife) | 166 | 166 | 1.0x | 610 / 654 | 844 / 968 |

## Restoration

### Restoration, synthetic, 512x512

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`big-lama`](../models/restoration.md#lama) | 234 | 228 | 1.0x | 219 / 314 | 219 / 314 |
| [`codeformer`](../models/restoration.md#codeformer) | 300 | 141 | 2.1x | 495 / 796 | 396 / 496 |
| [`dat-x4`](../models/restoration.md#dat) | 8043 | 6572 | 1.2x | 1262 / 2160 | 992 / 1096 |
| [`drct-x4`](../models/restoration.md#drct) | 5587 | 4556 | 1.2x | 1602 / 3536 | 1516 / 1938 |
| [`gfpgan-v1.4`](../models/restoration.md#gfpgan) | 158 | 86.8 | 1.8x | 409 / 536 | 345 / 404 |
| [`hat-x4`](../models/restoration.md#hat) | 8735 | 6869 | 1.3x | 1356 / 1632 | 1032 / 1066 |
| [`nafnet-gopro`](../models/restoration.md#nafnet) | 572 | 303 (golden fail) | – | 439 / 506 | – |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 207 | 113 | 1.8x | 80 / 124 | 77 / 84 |
| [`realesrgan-x4plus`](../models/restoration.md#realesrgan) | 3101 | 1693 | 1.8x | 292 / 354 | 293 / 314 |
| [`realplksr-nomoswebphoto-x4`](../models/restoration.md#realplksr) | 2207 | 1037 | 2.1x | 179 / 216 | 179 / 260 |
| [`restormer-deblur`](../models/restoration.md#restormer) | 1437 | 1016 | 1.4x | 701 / 886 | 695 / 944 |
| [`span-x4`](../models/restoration.md#span) | 108 | 75.2 | 1.4x | 487 / 522 | 173 / 182 |
| [`swin2sr-x4`](../models/restoration.md#swin2sr) | 6821 | 3909 | 1.7x | 1436 / 1696 | 1211 / 1706 |
| [`swinir-m-x4`](../models/restoration.md#swinir) | 4820 | 3665 | 1.3x | 1168 / 1318 | 924 / 948 |
| [`uvdoc`](../models/restoration.md#uvdoc) | 22.9 | 8.53 | 2.7x | 36 / 62 | 36 / 66 |

## Volume

### Volume, synthetic, 200x200

| model | time (ms): portable fp16 | kernels fp16 | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved, fastest dtype): portable | kernels |
|---|---|---|---|---|---|
| [`nnfoundation-cnn`](../models/volume.md#nnfoundation) | 1316 | 881 | 1.5x | 2096 / 2816 | 2096 / 2814 |
| [`nninteractive`](../models/volume.md#nninteractive) | 1252 | 839 | 1.5x | 2428 / 2874 | 2428 / 2780 |
| [`totalsegmentator-total`](../models/volume.md#totalsegmentator) | 12072 | 7925 | 1.5x | 1848 / 2560 | 1190 / 1424 |
<!-- device:end -->
