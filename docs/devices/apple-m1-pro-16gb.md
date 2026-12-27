# Apple M1 Pro 16 GB

The original code, `portable` and Metal `kernels` on Apple silicon (MPS), each model at its task's standard input
(the input of the [reference tables](../benchmarks.md); multiview models at their own), so a row compares with the
same model on the RTX 5060 Ti. The tables are generated from the data file named below; the text around them is
written by hand.

Memory is the process's peak footprint (Activity Monitor's "Memory": model and activations, which share the system
RAM on a Mac). It is not comparable with the CUDA tables' torch peak memory. Not run: DINOv3 ViT-S/16,
ViT-L/16, ViT-H+/16 and DINOv3-ConvNeXt Tiny / Base / Large (`failed`: their gated weights are not on this Mac; the
family's ViT-B/16 and ConvNeXt-Small rows pass the goldens on MPS) and D-FINE (no rows: weights not downloaded). Reproduce or extend:
`uv run python tools/speed_survey.py run --device apple-m1-pro-16gb` (docs/data/README.md, "Devices").

Accuracy against the CPU (float32, Middlebury ArtL for stereo): MPS float32 outputs match to 1e-3 px mean or better
(most families 1e-5), except MonSter++ (0.006 px) and NMRF (0.03 px on non-occluded pixels, about 0.7 px in
occlusions, where its local-maximum test flips on last-bit differences in flat cost curves; the error against ground
truth is unchanged). float16 moves stereo outputs by 0.003-0.07 px mean. Depth: float32 matches the CPU to 1e-4 of the
median depth, float16 moves it by 0.02-0.12 %.

Pose and Perception Encoder Metal `kernels` (added 2026-11-09, not yet in the tables below; median ms per call,
`kernels` vs `portable` in the same dtype): RTMPose-t / -m / DWPose-l fp32 with 16 boxes 29.7 / 59.3 / 102.9 ->
18.6 / 45.1 / 80.6 (keypoints unchanged); ViTPose-B / ViTPose+-S fp16 with 16 boxes 192 / 79 -> 161 / 58 (one box:
22.2 / 13.1 -> 16.1 / 8.6); PE-Core-B/16 fp16 batch 8 112 -> 84, PE-Spatial-B/16 at 512 fp16 batch 8 620 -> 467.

Optical flow Metal `kernels` (added 2026-11-11, `flow_metal`): RAFT and SEA-RAFT take their correlation windows on
the fly from the pooled fmap2 pyramid instead of building the all-pairs volume. At 1080 x 1920, fp16 `kernels` vs fp32
`portable` (the fastest validated MPS path before): RAFT-large 3992 -> 1348 ms with peak memory 11.6 -> 4.7 GB,
RAFT-small 4513 -> 386 ms, SEA-RAFT-M 1820 -> 1220 ms, SEA-RAFT-S 2115 -> 833 ms; goldens pass. RAFT's remaining time
is the update block (about 62 ms per iteration) and the encoders, SEA-RAFT's mostly its encoders (fp16 gains nothing
there on MPS). The spring variants are faster by design: they halve the input first.

<!-- device:begin (tools/gen_docs.py, from docs/data/devices.toml and docs/data/speed/apple-m1-pro-16gb.jsonl) -->

| | |
|---|---|
| device | Apple M1 Pro 16 GB |
| backend | mps |
| memory | 16 GB unified |
| hardware | 16-core GPU |
| software | macOS 27, torch 2.14 |
| torch (rows) | 2.14.1 |
| measured | 2026-11-06 to 2026-12-27 |
| rows | 2484 in `docs/data/speed/apple-m1-pro-16gb.jsonl` |

Speed survey: the models and dtypes measured here, as recorded. Cells are median ms; every column names its dtype. `unsupported` = the card does not offer that mode or dtype on this backend, `failed` = it ran and raised, `OOM` = out of memory, – = not tested; `(golden fail)` = it ran but its result failed the golden check on this device (never counted as fastest). Speed-up = kernels against the fastest original and the fastest `portable` row of the same model (any dtype); memory = the peak of that mode's fastest row, measured the way the column says (not comparable with another device's). One input per model, the task's standard one. Each model links to its model page; [benchmarks](../benchmarks.md) has the method and the reference device.

Protocol: first call, 4 warm-up, median of 5 synchronised calls (tools/speed_survey.py).

## Stereo

### Stereo, synthetic, 994x1482

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| [`aanet-plus-sceneflow`](../models/stereo.md#aanet) | 870 | 992 | 936 | 818 | 1.1x | 1.1x | 6805 | 3836 | 3754 |
| [`aanet-sceneflow`](../models/stereo.md#aanet) | 813 | 880 | 723 | 631 | 1.3x | 1.1x | 3710 | 2594 | 2606 |
| [`bridgedepth-rvc-pretrain`](../models/stereo.md#bridgedepth) | 4416 | 4375 | 4232 | 3756 | 1.2x | 1.1x | 7028 | 6115 | 5100 |
| [`bridgedepth-sf`](../models/stereo.md#bridgedepth) | 4279 | 4211 | 3667 | 3603 | 1.2x | 1.0x | 7464 | 6283 | 5211 |
| [`c-fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 7562 | 3326 | 2472 | unsupported | – | – | 13037 | 8460 | – |
| [`c-foundationstereo-s`](../models/stereo.md#c_foundationstereo) | OOM | OOM | 23526 | unsupported | – | – | – | 12489 | – |
| [`cas-gwcnet-c-sceneflow`](../models/stereo.md#cas_gwcnet) | 7909 | 2685 | 2232 | unsupported | – | – | 9174 | 5373 | – |
| [`cas-gwcnet-gc-sceneflow`](../models/stereo.md#cas_gwcnet) | OOM | 3361 | 2731 | unsupported | – | – | – | 8420 | – |
| [`cfnet-sceneflow`](../models/stereo.md#cfnet) | OOM | OOM | OOM | 2206 | – | – | – | – | 5416 |
| [`crestereo-eth3d`](../models/stereo.md#crestereo) | 15862 | 4728 | 3723 | 3330 | 4.8x | 1.1x | 4683 | 2780 | 2778 |
| [`defom-stereo-vitl-sceneflow`](../models/stereo.md#defom_stereo) | OOM | 11105 | – | 8224 | – | 1.4x | – | 13138 | 8328 |
| [`dlnr-middlebury`](../models/stereo.md#dlnr) | 3257 | 2693 | 2143 | unsupported | – | – | 7472 | 4149 | – |
| [`dlnr-sceneflow`](../models/stereo.md#dlnr) | 3258 | 2751 | 2195 | unsupported | – | – | 7469 | 4146 | – |
| [`fast-acvnet-generalization`](../models/stereo.md#fast_acvnet) | 1334 | 557 | 410 | unsupported | – | – | 4975 | 3819 | – |
| [`fast-acvnet-kitti12`](../models/stereo.md#fast_acvnet) | 1334 | 540 | 397 | unsupported | – | – | 4976 | 3817 | – |
| [`fast-acvnet-kitti15`](../models/stereo.md#fast_acvnet) | 1334 | 537 | 397 | unsupported | – | – | 4974 | 3822 | – |
| [`fast-acvnet-plus-generalization`](../models/stereo.md#fast_acvnet) | 1764 | 532 | 409 | unsupported | – | – | 4992 | 3845 | – |
| [`fast-acvnet-plus-kitti12`](../models/stereo.md#fast_acvnet) | 1761 | 521 | 405 | unsupported | – | – | 3963 | 3844 | – |
| [`fast-acvnet-plus-kitti15`](../models/stereo.md#fast_acvnet) | 1762 | 516 | 428 | unsupported | – | – | 4991 | 3844 | – |
| [`fast-acvnet-plus-sceneflow`](../models/stereo.md#fast_acvnet) | 1762 | 532 | 401 | unsupported | – | – | 3962 | 3842 | – |
| [`fast-acvnet-sceneflow`](../models/stereo.md#fast_acvnet) | 1333 | 537 | 396 | unsupported | – | – | 4980 | 3819 | – |
| [`fast-foundationstereo`](../models/stereo.md#c_foundationstereo) | 9528 | 3471 | 2477 | unsupported | – | – | 12528 | 8462 | – |
| [`foundationstereo-vit-l`](../models/stereo.md#foundationstereo) | OOM | 30919 | 25647 | 24480 | – | 1.0x | – | 13761 | 13277 |
| [`foundationstereo-vit-s`](../models/stereo.md#foundationstereo) | OOM | 22956 | 19059 | 19496 | – | 1.0x | – | 13094 | 12980 |
| [`great-igev-eth3d`](../models/stereo.md#great_igev) | OOM | 9113 | 11459 | 9636 | – | 0.9x | – | 11795 | 10133 |
| [`great-igev-kitti`](../models/stereo.md#great_igev) | OOM | 31916 | 11076 | 9634 | – | 1.1x | – | 10538 | 10130 |
| [`great-igev-middlebury`](../models/stereo.md#great_igev) | OOM | 15640 | 18185 | 25368 | – | 0.6x | – | 12460 | 12420 |
| [`great-igev-sceneflow`](../models/stereo.md#great_igev) | OOM | 10367 | 9090 | 9861 | – | 0.9x | – | 11106 | 10126 |
| [`gwcnet-g-sceneflow`](../models/stereo.md#gwcnet) | 6074 | 4340 | 2378 | unsupported | – | – | 10858 | 6522 | – |
| [`gwcnet-gc-sceneflow`](../models/stereo.md#gwcnet) | OOM | 3559 | 2759 | unsupported | – | – | – | 7601 | – |
| [`hitnet-eth3d`](../models/stereo.md#hitnet) | unsupported | 326 | 333 | 144 | – | 2.3x | – | 4527 | 2463 |
| [`hitnet-middlebury-d400`](../models/stereo.md#hitnet) | unsupported | 974 | 973 | 459 | – | 2.1x | – | 5623 | 4568 |
| [`igev-plusplus-eth3d`](../models/stereo.md#igev_plusplus) | 9851 | 10444 | 8613 | 6139 | 1.6x | 1.4x | 7730 | 6040 | 4971 |
| [`igev-plusplus-kitti12`](../models/stereo.md#igev_plusplus) | 9779 | 8901 | 8052 | 5582 | 1.8x | 1.4x | 7841 | 6124 | 5996 |
| [`igev-plusplus-kitti15`](../models/stereo.md#igev_plusplus) | 11619 | 10489 | 8597 | 6125 | 1.9x | 1.4x | 8295 | 6034 | 4967 |
| [`igev-plusplus-middlebury`](../models/stereo.md#igev_plusplus) | 9785 | 8771 | 8036 | 5571 | 1.8x | 1.4x | 8179 | 6137 | 4977 |
| [`igev-plusplus-sceneflow`](../models/stereo.md#igev_plusplus) | 10992 | 9676 | 8611 | 6135 | 1.8x | 1.4x | 7860 | 6104 | 4972 |
| [`igev-stereo-eth3d`](../models/stereo.md#igev_stereo) | 6627 | 5849 | 5217 | 3998 | 1.7x | 1.3x | 7008 | 3862 | 3789 |
| [`igev-stereo-kitti12`](../models/stereo.md#igev_stereo) | 6805 | 5859 | 5210 | 4006 | 1.7x | 1.3x | 7022 | 3862 | 3791 |
| [`igev-stereo-kitti15`](../models/stereo.md#igev_stereo) | 6841 | 5849 | 5221 | 4008 | 1.7x | 1.3x | 5985 | 3862 | 3791 |
| [`igev-stereo-middlebury`](../models/stereo.md#igev_stereo) | 5660 | 5848 | 5210 | 4007 | 1.4x | 1.3x | 7012 | 3861 | 3792 |
| [`igev-stereo-sceneflow`](../models/stereo.md#igev_stereo) | 5949 | 6375 | 5347 | 4001 | 1.5x | 1.3x | 5984 | 3867 | 3793 |
| [`las2-h`](../models/stereo.md#las2) | 1306 | 664 | 588 | 734 | 1.8x | 0.8x | 5643 | 3674 | 3771 |
| [`las2-l`](../models/stereo.md#las2) | 604 | 500 | 426 | 519 | 1.2x | 0.8x | 4740 | 2818 | 2818 |
| [`las2-m`](../models/stereo.md#las2) | 327 | 241 | 232 | 281 | 1.2x | 0.8x | 4615 | 2684 | 2666 |
| [`las2-s`](../models/stereo.md#las2) | 273 | 180 | 167 | 123 | 2.2x | 1.4x | 4556 | 2588 | 1553 |
| [`mocha-v1-sceneflow`](../models/stereo.md#mocha_stereo) | 8561 | 8362 | 7564 | 6693 | 1.3x | 1.1x | 8058 | 5829 | 5695 |
| [`mocha-v2-sceneflow`](../models/stereo.md#mocha_stereo) | 7685 | 8323 | 7560 | 6501 | 1.2x | 1.2x | 9037 | 5807 | 4643 |
| [`monster-mix-all`](../models/stereo.md#monster) | 20936 | 13423 | 11377 | 9646 | 2.2x | 1.2x | 12856 | 6320 | 6330 |
| [`monster-plusplus-mix-all`](../models/stereo.md#monster_plusplus) | 17464 | 15001 | 11361 | 10202 | 1.7x | 1.1x | 12920 | 7425 | 7347 |
| [`monster-sceneflow`](../models/stereo.md#monster) | 18672 | 12916 | 11133 | 9642 | 1.9x | 1.2x | 13435 | 6364 | 6299 |
| [`nmrf-sceneflow`](../models/stereo.md#nmrf) | 1736 | 1560 | 1386 | 1180 | 1.5x | 1.2x | 7232 | 4767 | 3780 |
| [`psmnet-sceneflow`](../models/stereo.md#psmnet) | 6066 | 2631 | 2022 | unsupported | – | – | 10870 | 5537 | – |
| [`raft-stereo-eth3d`](../models/stereo.md#raft_stereo) | 5162 | 4396 | 3937 | 3638 | 1.4x | 1.1x | 9712 | 5720 | 4721 |
| [`raft-stereo-middlebury`](../models/stereo.md#raft_stereo) | 5574 | 4395 | 3940 | 3634 | 1.5x | 1.1x | 9545 | 4695 | 4722 |
| [`raft-stereo-sceneflow`](../models/stereo.md#raft_stereo) | 5066 | 4396 | 3938 | 3637 | 1.4x | 1.1x | 9437 | 4695 | 4720 |
| [`rt-monster-plusplus-mix-all`](../models/stereo.md#rt_monster_plusplus) | 917 | 618 | 612 | unsupported | – | – | 6269 | 4076 | – |
| [`s2m2-l`](../models/stereo.md#s2m2) | unsupported | 8709 | 6590 | unsupported | – | – | – | 9213 | – |
| [`s2m2-m`](../models/stereo.md#s2m2) | unsupported | 4714 | 3620 | unsupported | – | – | – | 7941 | – |
| [`s2m2-s`](../models/stereo.md#s2m2) | unsupported | 1710 | 1606 | unsupported | – | – | – | 6017 | – |
| [`s2m2-xl`](../models/stereo.md#s2m2) | unsupported | 18956 | 13398 | unsupported | – | – | – | 12386 | – |
| [`selective-igev-eth3d-finetune`](../models/stereo.md#selective_igev) | 8184 | 9066 | 6991 | 5708 | 1.4x | 1.2x | 7003 | 3854 | 3904 |
| [`selective-igev-eth3d-train`](../models/stereo.md#selective_igev) | 8192 | 8434 | 6832 | 5579 | 1.5x | 1.2x | 7002 | 3924 | 3927 |
| [`selective-igev-kitti12`](../models/stereo.md#selective_igev) | 8197 | 8444 | 6841 | 5587 | 1.5x | 1.2x | 6999 | 3964 | 3928 |
| [`selective-igev-kitti15`](../models/stereo.md#selective_igev) | 8194 | 8436 | 6833 | 5567 | 1.5x | 1.2x | 7002 | 3961 | 3923 |
| [`selective-igev-middlebury-finetune`](../models/stereo.md#selective_igev) | 8198 | 8684 | 7313 | 5978 | 1.4x | 1.2x | 7003 | 3927 | 3931 |
| [`selective-igev-middlebury-train`](../models/stereo.md#selective_igev) | 8195 | 8673 | 7040 | 5567 | 1.5x | 1.3x | 7003 | 3933 | 3930 |
| [`selective-igev-sceneflow`](../models/stereo.md#selective_igev) | 8196 | 8433 | 6842 | 5578 | 1.5x | 1.2x | 7002 | 3932 | 3927 |
| [`waft-stereo-b`](../models/stereo.md#waft_stereo) | OOM | 11022 | OOM | unsupported | – | – | – | 12854 | – |
| [`waft-stereo-s`](../models/stereo.md#waft_stereo) | 4098 | 3236 | 3323 | unsupported | – | – | 10164 | 7454 | – |

Note: no Metal kernels for this family (card mps_kernels).
Note: the authors' original is a TensorFlow graph (google-research/hitnet, released SavedModel checkpoints), not PyTorch; there is no MPS execution path for it and no original-code adapter in the bench.
Note: the original's adaptive pooling needs input sizes divisible by the output size on MPS.

## Depth

### Depth, synthetic, 756x1008

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`prompt-depth-anything-s`](../models/depth.md#prompt_depth_anything) | 251 | 216 | 195 | unsupported | 2741 | 1588 |

Note: no Metal kernels for this family (card mps_kernels).

### Depth, synthetic, 1024x768

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`sapiens2-normal-0.4b`](../models/depth.md#sapiens2_normal) | 1785 | 1579 | – | 2815 |
| [`sapiens2-normal-1b`](../models/depth.md#sapiens2_normal) | OOM | 3875 | unsupported | 4677 |

Note: no Metal kernels for this family (card mps_kernels).

### Depth, synthetic, 994x1482

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels bf16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [`any2full-b`](../models/depth.md#any2full) | – | 292 | 268 | – | unsupported | – | – | – | – | 2198 | – |
| [`any2full-l`](../models/depth.md#any2full) | – | 851 | 752 | – | unsupported | – | – | – | – | 3970 | – |
| [`any2full-s`](../models/depth.md#any2full) | – | 130 | 118 | – | unsupported | – | – | – | – | 1641 | – |
| [`da3-base`](../models/depth.md#depth_anything_3) | – | 130 | 123 | – | – | – | – | – | – | 1818 | – |
| [`da3-giant-1.1`](../models/depth.md#depth_anything_3) | 898 | 833 | 759 | – | unsupported | – | – | – | 8269 | 7243 | – |
| [`da3-large-1.1`](../models/depth.md#depth_anything_3) | 412 | 336 | 318 | – | unsupported | – | – | – | 4019 | 2520 | – |
| [`da3-small`](../models/depth.md#depth_anything_3) | – | 69.8 | 64.5 | – | – | – | – | – | – | 1598 | – |
| [`da3metric-large`](../models/depth.md#depth_anything_3) | 271 | 274 | 266 | – | unsupported | – | – | – | 3393 | 2516 | – |
| [`da3mono-large`](../models/depth.md#depth_anything_3) | 271 | 274 | 265 | – | unsupported | – | – | – | 3393 | 2518 | – |
| [`da3nested-giant-large-1.1`](../models/depth.md#depth_anything_3) | 1174 | 1248 | 1184 | – | unsupported | – | – | – | 9549 | 8136 | – |
| [`depth-anything-v2-b`](../models/depth.md#depth_anything_v2) | 239 | 246 | 199 | – | unsupported | – | – | – | 2342 | 2061 | – |
| [`depth-anything-v2-l`](../models/depth.md#depth_anything_v2) | 697 | 722 | 579 | – | unsupported | – | – | – | 4218 | 3282 | – |
| [`depth-anything-v2-metric-hypersim-b`](../models/depth.md#depth_anything_v2) | 239 | 242 | 199 | – | unsupported | – | – | – | 2351 | 2062 | – |
| [`depth-anything-v2-metric-hypersim-l`](../models/depth.md#depth_anything_v2) | 700 | 714 | 579 | – | unsupported | – | – | – | 4227 | 3283 | – |
| [`depth-anything-v2-metric-hypersim-s`](../models/depth.md#depth_anything_v2) | 110 | 99.5 | 79.5 | – | unsupported | – | – | – | 1862 | 1572 | – |
| [`depth-anything-v2-metric-vkitti-b`](../models/depth.md#depth_anything_v2) | 239 | 242 | 199 | – | unsupported | – | – | – | 2349 | 2061 | – |
| [`depth-anything-v2-metric-vkitti-l`](../models/depth.md#depth_anything_v2) | 698 | 623 | 578 | – | unsupported | – | – | – | 4226 | 3294 | – |
| [`depth-anything-v2-metric-vkitti-s`](../models/depth.md#depth_anything_v2) | 110 | 99.7 | 79.5 | – | unsupported | – | – | – | 1856 | 1572 | – |
| [`depth-anything-v2-s`](../models/depth.md#depth_anything_v2) | 113 | 99.9 | 80.7 | – | unsupported | – | – | – | 1860 | 1575 | – |
| [`depth-pro`](../models/depth.md#depth_pro) | 5853 | 6115 | 5011 | – | unsupported | – | – | – | 13125 | 7169 | – |
| [`depthfm-v1`](../models/depth.md#depthfm) | – | OOM | OOM | – | unsupported | – | – | – | – | – | – |
| [`distill-any-depth-b`](../models/depth.md#depth_anything_v2) | 238 | 250 | 199 | – | unsupported | – | – | – | 2389 | 2061 | – |
| [`distill-any-depth-l`](../models/depth.md#depth_anything_v2) | 697 | 725 | 580 | – | unsupported | – | – | – | 4288 | 3281 | – |
| [`distill-any-depth-s`](../models/depth.md#depth_anything_v2) | 109 | 101 | 79.3 | – | unsupported | – | – | – | 1868 | 1570 | – |
| [`lingbot-depth`](../models/depth.md#lingbot_depth) | – | 3363 | 3376 | – | unsupported | – | – | – | – | 4011 | – |
| [`lingbot-depth-dc`](../models/depth.md#lingbot_depth) | – | 3363 | 3374 | – | unsupported | – | – | – | – | 4012 | – |
| [`lotus-normal-d-v1-1`](../models/depth.md#lotus) | 42030 | 1777 | 1634 | – | unsupported | – | – | – | 12351 | 5380 | – |
| [`lotus-normal-g-v1-1`](../models/depth.md#lotus) | 39522 | 1855 | 1461 | – | unsupported | – | – | – | 12354 | 5628 | – |
| [`marigold-depth-v1-1`](../models/depth.md#marigold) | 3237 | 2983 | 2492 | – | unsupported | – | – | – | 10462 | 5123 | – |
| [`marigold-normals-lcm-v0-1`](../models/depth.md#marigold_normals) | 2639 | 1798 | 1514 | – | unsupported | – | – | – | 10318 | 5602 | – |
| [`marigold-normals-v1-1`](../models/depth.md#marigold_normals) | – | 2004 | 1516 | – | – | – | – | – | – | 5052 | – |
| [`marigold-v2-depth`](../models/depth.md#marigold_v2) | – | unsupported | – | – | – | unsupported | – | – | – | – | – |
| [`metric3d-vit-large`](../models/depth.md#metric3d) | 1946 | 1818 | 1789 | – | unsupported | – | – | – | 4973 | 3683 | – |
| [`midas-dpt-beit-large-512`](../models/depth.md#midas) | 1107 | 679 | 635 | – | unsupported | – | – | – | 4976 | 2407 | – |
| [`moge-2-vitb-normal`](../models/depth.md#moge) | 915 | 585 | 494 | 586 | – | – | 1.6x | 0.8x | 3223 | 2263 | 3160 |
| [`moge-2-vitl-normal`](../models/depth.md#moge) | 1553 | 1343 | 1150 | 1342 | – | – | 1.2x | 0.9x | 4036 | 3277 | 3949 |
| [`moge-2-vits-normal`](../models/depth.md#moge) | 516 | 359 | 299 | 358 | – | – | 1.4x | 0.8x | 2849 | 1704 | 2676 |
| [`moge-3-vitl`](../models/depth.md#moge) | unsupported | 3476 | 3309 | 2399 | – | – | – | 1.4x | – | 6319 | 6088 |
| [`omni-dc`](../models/depth.md#omni_dc) | – | 2349 | 2408 | – | unsupported | – | – | – | – | 12317 | – |
| [`pointdit-b-512`](../models/depth.md#pointdit) | 468 | 367 | 337 | – | unsupported | – | – | – | 3167 | 1912 | – |
| [`pointdit-l-512`](../models/depth.md#pointdit) | 1356 | 1086 | 1013 | – | unsupported | – | – | – | 6994 | 4548 | – |
| [`prompt-depth-anything-l`](../models/depth.md#prompt_depth_anything) | – | 1278 | 1143 | – | unsupported | – | – | – | – | 3303 | – |
| [`stablenormal-turbo`](../models/depth.md#stablenormal) | 51987 | 1979 | 1652 | – | unsupported | – | – | – | 11428 | 6615 | – |
| [`unidepth-v2-vitl14`](../models/depth.md#unidepth_v2) | 1356 | 1248 | – | – | unsupported | – | – | – | 5260 | 6110 | – |
| [`unik3d-vitl`](../models/depth.md#unik3d) | 1333 | 1215 | 1122 | – | unsupported | – | – | – | 5316 | 4066 | – |
| [`video-depth-anything-metric-s`](../models/depth.md#video_depth_anything) | – | 836 | 780 | – | unsupported | – | – | – | – | 4581 | – |
| [`video-depth-anything-s`](../models/depth.md#video_depth_anything) | – | 839 | 780 | – | unsupported | – | – | – | – | 4604 | – |
| [`zipdepth-base`](../models/depth.md#zipdepth) | – | 15.2 | 17.4 | – | – | – | – | – | – | 1472 | – |
| [`zipdepth-base-npu`](../models/depth.md#zipdepth) | – | 15.8 | 17.7 | – | unsupported | – | – | – | – | 1468 | – |
| [`zoedepth-nk`](../models/depth.md#zoedepth) | 1268 | 778 | 785 | – | unsupported | – | – | – | 4223 | 3558 | – |

Note: no Metal kernels for this family (card mps_kernels).
Note: the family is not validated on MPS (card mps_dtypes).
Note: the original needs flex_gemm, a CUDA-only extension.

## Classification

### Classification, synthetic, 224x224

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](../models/classification.md#alexnet) | 9.48 | 6.28 | 5.93 | – | unsupported | 1819 | 1577 |
| [`coatnet_0_rw_224.sw_in1k`](../models/classification.md#coatnet) | 21.6 | 21.3 | 20.5 | unsupported | unsupported | 763 | 620 |
| [`coatnet_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 33.9 | 35.9 | 36.0 | unsupported | unsupported | 1933 | 1759 |
| [`coatnet_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 47.9 | 56.1 | 47.5 | unsupported | unsupported | 2091 | 1896 |
| [`coatnet_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 19.8 | 18.9 | 18.0 | unsupported | unsupported | 596 | 541 |
| [`coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 37.1 | 39.2 | 36.5 | unsupported | unsupported | 1920 | 772 |
| [`coatnet_rmlp_1_rw_224.sw_in1k`](../models/classification.md#coatnet) | 35.2 | 37.8 | 37.2 | unsupported | unsupported | 940 | 766 |
| [`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 52.5 | 44.2 | 39.4 | unsupported | unsupported | 2183 | 1927 |
| [`coatnet_rmlp_2_rw_224.sw_in1k`](../models/classification.md#coatnet) | 51.9 | 44.1 | 38.9 | unsupported | unsupported | 2140 | 1925 |
| [`coatnet_rmlp_nano_rw_224.sw_in1k`](../models/classification.md#coatnet) | 21.9 | 19.8 | 18.4 | unsupported | unsupported | 1627 | 544 |
| [`convnext_base.fb_in1k`](../models/classification.md#convnext) | 26.7 | 27.8 | 25.8 | – | unsupported | 2061 | 2001 |
| [`convnext_base.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 25.7 | 26.2 | 25.4 | – | unsupported | 2092 | 2003 |
| [`convnext_base.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 51.9 | 56.5 | 49.1 | – | unsupported | 2065 | 1975 |
| [`convnext_large.fb_in1k`](../models/classification.md#convnext) | 42.7 | 41.1 | 38.4 | – | unsupported | 2775 | 2752 |
| [`convnext_large.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 40.8 | 41.7 | 38.5 | – | unsupported | 2770 | 2753 |
| [`convnext_large.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 90.3 | 90.0 | 80.2 | – | unsupported | 2942 | 2754 |
| [`convnext_small.fb_in1k`](../models/classification.md#convnext) | 20.3 | 20.7 | 19.0 | – | unsupported | 881 | 851 |
| [`convnext_small.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 20.3 | 22.6 | 20.6 | – | unsupported | 825 | 823 |
| [`convnext_small.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 34.8 | 34.8 | 31.8 | – | unsupported | 1890 | 852 |
| [`convnext_tiny.fb_in1k`](../models/classification.md#convnext) | 12.0 | 13.3 | 12.6 | – | unsupported | 706 | 609 |
| [`convnext_tiny.fb_in22k_ft_in1k`](../models/classification.md#convnext) | 11.8 | 13.7 | 13.1 | – | unsupported | 697 | 609 |
| [`convnext_tiny.fb_in22k_ft_in1k_384`](../models/classification.md#convnext) | 20.7 | 23.2 | 20.2 | – | unsupported | 1736 | 612 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](../models/classification.md#convnextv2) | 41.0 | 35.4 | 35.0 | – | unsupported | 2066 | 2001 |
| [`davit_base.msft_in1k`](../models/classification.md#davit) | 34.5 | 34.4 | 31.2 | unsupported | unsupported | 2060 | 1991 |
| [`davit_small.msft_in1k`](../models/classification.md#davit) | 26.4 | 25.6 | 24.4 | unsupported | unsupported | 957 | 822 |
| [`davit_tiny.msft_in1k`](../models/classification.md#davit) | 15.0 | 14.8 | 14.0 | unsupported | unsupported | 738 | 651 |
| [`deit_base_patch16_224.fb_in1k`](../models/classification.md#deit) | 17.5 | 19.3 | 15.5 | – | unsupported | 1147 | 1187 |
| [`densenet121.tv_in1k`](../models/classification.md#densenet) | 31.5 | 28.7 | 27.7 | – | unsupported | 554 | 704 |
| [`dinov2_vitl14_lc`](../models/classification.md#dinov2_linear_cls) | 64.1 | 64.7 | 58.4 | – | unsupported | 3291 | 3288 |
| [`docling-figure-classifier-v2.5`](../models/classification.md#document_figure) | – | 12.9 | 13.6 | – | unsupported | – | 562 |
| [`efficientformer_l1.snap_dist_in1k`](../models/classification.md#efficientformer) | 12.5 | 8.33 | 8.00 | unsupported | unsupported | 550 | 610 |
| [`efficientformer_l3.snap_dist_in1k`](../models/classification.md#efficientformer) | 21.6 | 16.1 | 15.0 | unsupported | unsupported | 747 | 862 |
| [`efficientformer_l7.snap_dist_in1k`](../models/classification.md#efficientformer) | 34.9 | 27.2 | 25.2 | unsupported | unsupported | 1146 | 2268 |
| [`efficientformerv2_l.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 49.8 | 29.1 | 28.6 | unsupported | unsupported | 763 | 877 |
| [`efficientformerv2_s0.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 21.0 | 11.7 | 12.0 | unsupported | unsupported | 483 | 522 |
| [`efficientformerv2_s1.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 24.6 | 14.5 | 14.3 | unsupported | unsupported | 521 | 599 |
| [`efficientformerv2_s2.snap_dist_in1k`](../models/classification.md#efficientformerv2) | 36.4 | 21.6 | 21.8 | unsupported | unsupported | 575 | 639 |
| [`efficientnet_b0.tv_in1k`](../models/classification.md#efficientnet) | 17.9 | 13.1 | 12.5 | – | unsupported | 442 | 525 |
| [`efficientnet_b4.tv_in1k`](../models/classification.md#efficientnet) | 54.0 | 41.1 | 43.0 | – | unsupported | 1676 | 1673 |
| [`efficientnet_v2_s.tv_in1k`](../models/classification.md#efficientnetv2) | 45.9 | 34.1 | 34.2 | – | unsupported | 638 | 657 |
| [`efficientvit_b2.r288_in1k`](../models/classification.md#efficientvit) | 25.7 | 18.6 | 18.8 | – | unsupported | 1695 | 1647 |
| [`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`](../models/classification.md#eva02) | – | 88.3 | 77.0 | – | – | – | 1096 |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](../models/classification.md#eva02) | 267 | 273 | 246 | – | unsupported | 3515 | 2937 |
| [`falconsai-nsfw-vit`](../models/classification.md#nsfw_vit) | 18.8 | 17.0 | 15.3 | – | unsupported | 1121 | 1264 |
| [`focalnet_base_lrf.ms_in1k`](../models/classification.md#focalnet) | 44.7 | 44.3 | 42.6 | unsupported | unsupported | 2225 | 2035 |
| [`focalnet_base_srf.ms_in1k`](../models/classification.md#focalnet) | 41.8 | 41.1 | 39.4 | unsupported | unsupported | 2222 | 2031 |
| [`focalnet_small_lrf.ms_in1k`](../models/classification.md#focalnet) | 35.2 | 35.4 | 33.3 | unsupported | unsupported | 921 | 852 |
| [`focalnet_small_srf.ms_in1k`](../models/classification.md#focalnet) | 32.5 | 32.2 | 30.1 | unsupported | unsupported | 1003 | 844 |
| [`focalnet_tiny_lrf.ms_in1k`](../models/classification.md#focalnet) | 20.5 | 20.3 | 18.4 | unsupported | unsupported | 762 | 644 |
| [`focalnet_tiny_srf.ms_in1k`](../models/classification.md#focalnet) | 18.7 | 18.2 | 17.2 | unsupported | unsupported | 755 | 612 |
| [`freepik-nsfw-eva02-base`](../models/classification.md#eva02) | – | 88.1 | 76.7 | – | – | – | 1097 |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 11.6 | 6.50 | 6.12 | unsupported | unsupported | 480 | 483 |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 11.0 | 6.75 | 6.39 | unsupported | unsupported | 492 | 548 |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 16.4 | 9.85 | 9.32 | unsupported | unsupported | 571 | 586 |
| [`hgnetv2_b3.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 19.5 | 11.9 | 10.5 | unsupported | unsupported | 1617 | 1580 |
| [`hgnetv2_b4.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 20.3 | 12.0 | 11.2 | unsupported | unsupported | 1658 | 1639 |
| [`hgnetv2_b5.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 32.8 | 19.8 | 18.4 | unsupported | unsupported | 948 | 1898 |
| [`hgnetv2_b6.ssld_stage2_ft_in1k`](../models/classification.md#hgnetv2) | 52.5 | 34.4 | 30.8 | unsupported | unsupported | 2269 | 2040 |
| [`inception_v3.tv_in1k`](../models/classification.md#inception_v3) | 27.7 | 17.4 | 16.5 | – | unsupported | 730 | 780 |
| [`mobilenet_v2.tv2_in1k`](../models/classification.md#mobilenetv2) | 12.4 | 6.43 | 6.33 | – | unsupported | 396 | 467 |
| [`mobilenet_v3_large.tv2_in1k`](../models/classification.md#mobilenetv3) | 13.4 | 8.56 | 8.23 | – | unsupported | 440 | 514 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](../models/classification.md#mobilenetv1) | 8.11 | 5.28 | 4.16 | – | unsupported | 446 | 461 |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](../models/classification.md#mobilenetv4) | 18.1 | 13.8 | 9.82 | – | unsupported | 544 | 563 |
| [`pplcnet-doc-ori`](../models/classification.md#pplcnet) | – | 4.75 | 4.62 | – | unsupported | – | 471 |
| [`regnety_160.tv2_in1k`](../models/classification.md#regnet) | 46.1 | 41.2 | 34.0 | – | unsupported | 2209 | 2046 |
| [`repvit_m0_9.dist_300e_in1k`](../models/classification.md#repvit) | 24.5 | 13.0 | 12.5 | – | unsupported | 478 | 446 |
| [`repvit_m0_9.dist_450e_in1k`](../models/classification.md#repvit) | 25.0 | 12.4 | 12.7 | – | unsupported | 479 | 411 |
| [`repvit_m1_0.dist_300e_in1k`](../models/classification.md#repvit) | 25.1 | 12.6 | 12.4 | – | unsupported | 505 | 427 |
| [`repvit_m1_0.dist_450e_in1k`](../models/classification.md#repvit) | 24.9 | 13.9 | 12.7 | – | unsupported | 502 | 431 |
| [`repvit_m1_1.dist_300e_in1k`](../models/classification.md#repvit) | 24.5 | 12.8 | 12.2 | – | unsupported | 511 | 439 |
| [`repvit_m1_1.dist_450e_in1k`](../models/classification.md#repvit) | 26.1 | 12.0 | 12.7 | – | unsupported | 511 | 434 |
| [`repvit_m1_5.dist_300e_in1k`](../models/classification.md#repvit) | 40.1 | 19.9 | 21.8 | – | unsupported | 575 | 473 |
| [`repvit_m1_5.dist_450e_in1k`](../models/classification.md#repvit) | 39.8 | 21.4 | 19.6 | – | unsupported | 575 | 491 |
| [`repvit_m2_3.dist_300e_in1k`](../models/classification.md#repvit) | 54.1 | 28.7 | 28.1 | – | unsupported | 685 | 603 |
| [`repvit_m2_3.dist_450e_in1k`](../models/classification.md#repvit) | 53.9 | 28.0 | 27.7 | – | unsupported | 692 | 604 |
| [`resnet152.tv2_in1k`](../models/classification.md#resnet) | 41.1 | 26.2 | 24.1 | – | unsupported | 1007 | 1094 |
| [`resnet18.tv_in1k`](../models/classification.md#resnet) | 7.25 | 8.46 | 6.97 | – | unsupported | 466 | 499 |
| [`resnet50.tv2_in1k`](../models/classification.md#resnet) | 16.8 | 12.0 | 10.2 | – | unsupported | 669 | 690 |
| [`shufflenet_v2_x1_0.tv_in1k`](../models/classification.md#shufflenetv2) | 12.1 | 7.31 | 7.22 | – | unsupported | 364 | 420 |
| [`shvit_s1.in1k`](../models/classification.md#shvit) | 17.8 | 10.9 | 10.8 | unsupported | unsupported | 493 | 432 |
| [`shvit_s2.in1k`](../models/classification.md#shvit) | 18.7 | 12.1 | 13.5 | unsupported | unsupported | 536 | 481 |
| [`shvit_s3.in1k`](../models/classification.md#shvit) | 20.2 | 13.0 | 14.8 | unsupported | unsupported | 557 | 501 |
| [`squeezenet1_1.tv_in1k`](../models/classification.md#squeezenet) | 4.03 | 3.82 | 3.73 | – | unsupported | 347 | 339 |
| [`starnet_s1.in1k`](../models/classification.md#starnet) | 13.0 | 8.50 | 8.53 | – | unsupported | 436 | 443 |
| [`starnet_s2.in1k`](../models/classification.md#starnet) | 11.4 | 7.61 | 7.52 | – | unsupported | 440 | 444 |
| [`starnet_s3.in1k`](../models/classification.md#starnet) | 14.4 | 9.79 | 9.31 | – | unsupported | 464 | 470 |
| [`starnet_s4.in1k`](../models/classification.md#starnet) | 18.8 | 12.9 | 12.4 | – | unsupported | 486 | 487 |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](../models/classification.md#swin) | 37.5 | 28.3 | 25.3 | – | unsupported | 2062 | 1946 |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 13.2 | 9.45 | 9.77 | – | unsupported | 549 | 494 |
| [`tiny_vit_21m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 15.2 | 11.6 | 11.3 | – | unsupported | 679 | 569 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 12.8 | 9.88 | 9.68 | – | unsupported | 465 | 438 |
| [`vgg16.tv_in1k`](../models/classification.md#vgg) | 13.6 | 14.7 | 11.8 | – | unsupported | 2438 | 2463 |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](../models/classification.md#vit) | 17.4 | 17.1 | 16.2 | – | unsupported | 1258 | 1186 |
| [`vit_so400m_patch14_siglip_378.webli_ft_in1k`](../models/classification.md#siglip) | 215 | 214 | 196 | – | unsupported | 3973 | 3936 |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

### Classification, synthetic, 256x256

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|
| [`fastvit_sa24.apple_dist_in1k`](../models/classification.md#fastvit) | 24.8 | 17.2 | 16.3 | – | unsupported | 566 | 632 |
| [`fastvit_t12.apple_dist_in1k`](../models/classification.md#fastvit) | 12.1 | 9.12 | 9.31 | – | unsupported | 494 | 532 |
| [`fastvit_t8.apple_dist_in1k`](../models/classification.md#fastvit) | 9.94 | 7.42 | 6.82 | – | unsupported | 433 | 477 |
| [`shvit_s4.in1k`](../models/classification.md#shvit) | 26.6 | 14.5 | 14.4 | unsupported | unsupported | 627 | 540 |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

### Classification, synthetic, 384x384

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|
| [`coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k`](../models/classification.md#coatnet) | 127 | 130 | 107 | unsupported | unsupported | 2111 | 2013 |
| [`tiny_vit_21m_384.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 24.6 | 21.5 | 18.8 | – | unsupported | 1724 | 613 |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

### Classification, synthetic, 448x448

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`wd-convnext-tagger-v3`](../models/classification.md#wd_tagger) | 68.5 | 66.3 | 55.8 | unsupported | 2379 | 2041 |
| [`wd-eva02-large-tagger-v3`](../models/classification.md#wd_tagger) | 268 | 266 | 235 | unsupported | 3754 | 2976 |
| [`wd-vit-large-tagger-v3`](../models/classification.md#wd_tagger) | 222 | 221 | 201 | unsupported | 3318 | 3304 |
| [`wd-vit-tagger-v3`](../models/classification.md#wd_tagger) | 59.6 | 58.3 | 52.3 | unsupported | 2463 | 2095 |

Note: no Metal kernels for this family (card mps_kernels).

### Classification, synthetic, 512x512

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`tiny_vit_21m_512.dist_in22k_ft_in1k`](../models/classification.md#tinyvit) | 38.7 | 33.3 | 29.3 | unsupported | 1818 | 1701 |

Note: no Metal kernels for this family (card mps_kernels).

## Segmentation

### Segmentation, synthetic, 512x512

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|
| [`bisenet-face-parsing`](../models/segmentation.md#bisenet) | 23.7 | 15.8 | 13.6 | unsupported | – | 1466 | 440 |
| [`segformer-b2-clothes`](../models/segmentation.md#segformer) | unsupported | 59.5 | 49.9 | – | unsupported | – | 1643 |
| [`segformer-b5-face-parsing`](../models/segmentation.md#segformer) | unsupported | 135 | 111 | – | unsupported | – | 1899 |

Note: the card has no kernels mode.
Note: no local original adapter for this family in tools/_original.py (the authors' code was not run on this Mac).
Note: no Metal kernels for this family (card mps_kernels).

### Segmentation, synthetic, 1024x768

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`sapiens2-seg-0.4b`](../models/segmentation.md#sapiens2) | 1654 | 1460 | – | 2802 |
| [`sapiens2-seg-1b`](../models/segmentation.md#sapiens2) | OOM | 3693 | unsupported | 4610 |

Note: no Metal kernels for this family (card mps_kernels).

### Segmentation, synthetic, 1024x2048

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`deeplabv3-r101-d8-ade20k`](../models/segmentation.md#mmseg) | unsupported | 721 | 528 | unsupported | – | 2010 |
| [`deeplabv3plus-r101-d8-ade20k`](../models/segmentation.md#mmseg) | unsupported | 516 | 430 | unsupported | – | 1891 |
| [`dinov2-b-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 491 | 409 | 361 | unsupported | 3325 | 2174 |
| [`dinov2-l-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 1235 | 1032 | 927 | unsupported | 5570 | 3167 |
| [`dinov2-s-linear-ade20k`](../models/segmentation.md#dinov2_linear) | 264 | 224 | 195 | unsupported | 2830 | 1532 |
| [`eomt-l-dinov2-ade20k`](../models/segmentation.md#eomt) | 733 | 608 | 540 | unsupported | 7112 | 4262 |
| [`eomt-l-dinov3-ade20k`](../models/segmentation.md#eomt) | 782 | 648 | 575 | unsupported | 6918 | 4259 |
| [`fcn-r101-d8-ade20k`](../models/segmentation.md#mmseg) | unsupported | 469 | 405 | unsupported | – | 1905 |
| [`hrnet-w48-fcn-ade20k`](../models/segmentation.md#mmseg) | unsupported | 263 | 228 | unsupported | – | 2044 |
| [`mask2former-swinl-ade20k`](../models/segmentation.md#mask2former) | 933 | 909 | 964 | unsupported | 7342 | 6661 |
| [`oneformer-swinl-ade20k`](../models/segmentation.md#oneformer) | OOM | 1127 | 1161 | unsupported | – | 9492 |
| [`pspnet-r101-d8-ade20k`](../models/segmentation.md#mmseg) | unsupported | 486 | 411 | unsupported | – | 1945 |
| [`sapiens-seg-0.3b-goliath`](../models/segmentation.md#sapiens) | 4354 | 2988 | 1517 | unsupported | 4741 | 3748 |
| [`sapiens-seg-1b-goliath`](../models/segmentation.md#sapiens) | 6308 | 5099 | 3113 | unsupported | 7360 | 6340 |
| [`segformer-b0-ade20k`](../models/segmentation.md#segformer) | 147 | 106 | 113 | unsupported | 4085 | 1523 |
| [`segformer-b5-ade20k`](../models/segmentation.md#segformer) | 852 | 428 | 375 | unsupported | 5348 | 1974 |
| [`segnext-mscan-b-ade20k`](../models/segmentation.md#segnext) | unsupported | 211 | 189 | unsupported | – | 1691 |
| [`segnext-mscan-l-ade20k`](../models/segmentation.md#segnext) | unsupported | 307 | 276 | unsupported | – | 1835 |
| [`segnext-mscan-s-ade20k`](../models/segmentation.md#segnext) | unsupported | 154 | 139 | unsupported | – | 1588 |
| [`segnext-mscan-t-ade20k`](../models/segmentation.md#segnext) | unsupported | 133 | 120 | unsupported | – | 1478 |

Note: the original needs mmcv's compiled ops (mmcv._ext), which mmcv does not ship for macOS.
Note: no Metal kernels for this family (card mps_kernels).

## Matting

### Matting, synthetic, 1080x1920

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|
| [`ben2`](../models/matting.md#ben2) | 10380 | 1148 | – | – | unsupported | 6959 | 6252 |
| [`birefnet`](../models/matting.md#birefnet) | 2710 | 1333 | 1152 | – | unsupported | 9880 | 5433 |
| [`birefnet-hr-matting`](../models/matting.md#birefnet) | – | OOM | 6447 | – | – | – | 12059 |
| [`birefnet-lite`](../models/matting.md#birefnet) | 541 | 424 | 419 | – | unsupported | 6060 | 3831 |
| [`birefnet-matting`](../models/matting.md#birefnet) | – | 1263 | 1160 | – | – | – | 5486 |
| [`birefnet-portrait`](../models/matting.md#birefnet) | – | 1297 | 1150 | – | – | – | 5488 |
| [`inspyrenet`](../models/matting.md#inspyrenet) | 864 | 1108 | 702 | unsupported | – | 7535 | 4172 |
| [`inspyrenet-fast`](../models/matting.md#inspyrenet) | 225 | 177 | 154 | unsupported | unsupported | 2304 | 2090 |
| [`isnet`](../models/matting.md#isnet) | 156 | 153 | 127 | – | unsupported | 2032 | 1767 |
| [`isnet-general-use`](../models/matting.md#isnet) | 156 | 157 | 130 | – | unsupported | 2030 | 1746 |
| [`matanyone`](../models/matting.md#matanyone) | 6473 | 3435 | 3080 | unsupported | unsupported | 6365 | 3849 |
| [`rmbg-2.0`](../models/matting.md#birefnet) | – | 1096 | 1008 | – | unsupported | – | 5434 |
| [`u2net`](../models/matting.md#u2net) | 80.7 | 81.6 | 79.4 | – | unsupported | 1910 | 1885 |
| [`u2net-human-seg`](../models/matting.md#u2net) | 81.7 | 81.7 | 75.1 | – | unsupported | 1911 | 1884 |
| [`u2netp`](../models/matting.md#u2net) | 53.1 | 55.1 | 50.2 | – | unsupported | 1404 | 1402 |
| [`vitmatte-b`](../models/matting.md#vitmatte) | OOM | 4680 | 2740 | – | unsupported | – | 2966 |
| [`vitmatte-s`](../models/matting.md#vitmatte) | 3605 | 2195 | 1254 | – | unsupported | 9787 | 1530 |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

## Edges

### Edges, synthetic, 1080x1920

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`anyline`](../models/edges.md#anyline) | 172 | 149 | unsupported | 2446 |
| [`hed`](../models/edges.md#hed) | 86.1 | 78.7 | unsupported | 1449 |
| [`lineart`](../models/edges.md#lineart) | 123 | 96.8 | unsupported | 1430 |
| [`lineart-anime`](../models/edges.md#lineart_anime) | 98.8 | 79.2 | unsupported | 1761 |
| [`lineart-coarse`](../models/edges.md#lineart) | 123 | 96.9 | unsupported | 1430 |
| [`mlsd`](../models/edges.md#mlsd) | 65.0 | 57.6 | unsupported | 1459 |
| [`pidinet`](../models/edges.md#pidinet) | 118 | 104 | unsupported | 1419 |
| [`teed`](../models/edges.md#teed) | 27.3 | 23.0 | unsupported | 1374 |

Note: no Metal kernels for this family (card mps_kernels).

## Promptable segmentation

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`clipseg`](../models/promptable_segmentation.md#clipseg) | 67.6 | 44.7 | 37.7 | unsupported | 1606 | 1561 |
| [`edgetam`](../models/promptable_segmentation.md#edgetam) | – | 57.0 | 54.7 | unsupported | – | 1576 |
| [`efficientvit-sam-l0`](../models/promptable_segmentation.md#efficientvit_sam) | 70.5 | 51.4 | – | unsupported | 1959 | 1824 |
| [`efficientvit-sam-l1`](../models/promptable_segmentation.md#efficientvit_sam) | 85.4 | 75.2 | – | unsupported | 2075 | 1783 |
| [`efficientvit-sam-l2`](../models/promptable_segmentation.md#efficientvit_sam) | 102 | 91.2 | – | unsupported | 2144 | 2004 |
| [`efficientvit-sam-xl0`](../models/promptable_segmentation.md#efficientvit_sam) | 157 | 167 | – | unsupported | 3588 | 3032 |
| [`efficientvit-sam-xl1`](../models/promptable_segmentation.md#efficientvit_sam) | 245 | 259 | – | unsupported | 3671 | 3452 |
| [`insid3-vitl16`](../models/promptable_segmentation.md#insid3) | 3121 | 2953 | 2510 | unsupported | 3003 | 3414 |
| [`mobile-sam`](../models/promptable_segmentation.md#mobile_sam) | 121 | 80.8 | 69.9 | unsupported | 1768 | 1504 |
| [`sam-hq-vit-b`](../models/promptable_segmentation.md#sam_hq) | 745 | 645 | 683 | unsupported | 4909 | 4374 |
| [`sam-hq-vit-h`](../models/promptable_segmentation.md#sam_hq) | 2758 | 2633 | 2347 | unsupported | 8858 | 7860 |
| [`sam-hq-vit-l`](../models/promptable_segmentation.md#sam_hq) | 1582 | 1420 | 1292 | unsupported | 6401 | 6214 |
| [`sam-vit-b`](../models/promptable_segmentation.md#sam) | 841 | 631 | 600 | unsupported | 4783 | 3762 |
| [`sam-vit-h`](../models/promptable_segmentation.md#sam) | 3210 | 2518 | 2333 | unsupported | 8721 | 7784 |
| [`sam-vit-l`](../models/promptable_segmentation.md#sam) | 1844 | 1373 | 1279 | unsupported | 6292 | 5193 |
| [`sam2.1-hiera-base-plus`](../models/promptable_segmentation.md#sam2) | 543 | 704 | 394 | unsupported | 4874 | 3988 |
| [`sam2.1-hiera-large`](../models/promptable_segmentation.md#sam2) | 722 | 1038 | 544 | unsupported | 3860 | 2206 |
| [`sam2.1-hiera-small`](../models/promptable_segmentation.md#sam2) | 217 | 208 | 148 | unsupported | 3071 | 1550 |
| [`sam2.1-hiera-tiny`](../models/promptable_segmentation.md#sam2) | 193 | 241 | 129 | unsupported | 3044 | 1514 |
| [`sam3`](../models/promptable_segmentation.md#sam3) | 2203 | 3620 | 3688 | unsupported | 4842 | 5807 |
| [`sam3.1`](../models/promptable_segmentation.md#sam3) | – | 4351 | 3803 | – | – | 3538 |

Note: no Metal kernels for this family (card mps_kernels).

## Detection

### Detection, synthetic, 383x512

| model | time (ms): portable fp32 | portable fp16 | portable bf16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|---|
| [`cellpose-sam`](../models/detection.md#cellpose_sam) | 2144 | 1707 | 2593 | unsupported | 1959 |

Note: no Metal kernels for this family (card mps_kernels).

### Detection, synthetic, 800x1344

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|
| [`deepforest-bird`](../models/detection.md#deepforest) | – | 154 | – | – | – | – | 1839 |
| [`deepforest-tree`](../models/detection.md#deepforest) | – | 156 | – | – | – | – | 1830 |
| [`deim-l-coco`](../models/detection.md#dfine) | 106 | 130 | 71.0 | – | unsupported | 1834 | 1806 |
| [`deim-m-coco`](../models/detection.md#dfine) | 82.3 | 101 | 57.3 | – | unsupported | 1737 | 1689 |
| [`deim-n-coco`](../models/detection.md#dfine) | 42.3 | 40.7 | 22.9 | – | unsupported | 1556 | 1508 |
| [`deim-s-coco`](../models/detection.md#dfine) | 56.2 | 67.8 | 40.9 | – | unsupported | 1640 | 1542 |
| [`deim-x-coco`](../models/detection.md#dfine) | 159 | 186 | 97.7 | – | unsupported | 2254 | 2207 |
| [`detr-r101-coco`](../models/detection.md#detr) | 342 | 183 | 153 | – | unsupported | 2192 | 2051 |
| [`detr-r50-coco`](../models/detection.md#detr) | 237 | 125 | 105 | – | unsupported | 1954 | 1954 |
| [`dfine-l-coco`](../models/detection.md#dfine) | 136 | 132 | 71.0 | – | unsupported | 1758 | 1810 |
| [`dfine-l-obj2coco`](../models/detection.md#dfine) | – | 74.6 | 66.0 | – | – | – | 1749 |
| [`dfine-m-coco`](../models/detection.md#dfine) | 108 | 99.3 | 56.6 | – | unsupported | 1700 | 1694 |
| [`dfine-m-obj2coco`](../models/detection.md#dfine) | – | 57.6 | 52.3 | – | – | – | 1634 |
| [`dfine-n-coco`](../models/detection.md#dfine) | 45.4 | 40.9 | 25.2 | – | unsupported | 1663 | 1510 |
| [`dfine-s-coco`](../models/detection.md#dfine) | 74.1 | 66.5 | 41.0 | – | unsupported | 1674 | 1545 |
| [`dfine-s-obj2coco`](../models/detection.md#dfine) | – | 39.7 | 37.1 | – | – | – | 1501 |
| [`dfine-x-coco`](../models/detection.md#dfine) | 185 | 183 | 101 | – | unsupported | 1978 | 2211 |
| [`dfine-x-obj2coco`](../models/detection.md#dfine) | – | 104 | 92.3 | – | – | – | 2151 |
| [`faster-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 240 | 214 | 192 | – | unsupported | 1938 | 1932 |
| [`grounding-dino-base`](../models/detection.md#grounding_dino) | 1132 | 1075 | – | unsupported | unsupported | 5081 | 3952 |
| [`grounding-dino-tiny`](../models/detection.md#grounding_dino) | 912 | 846 | – | unsupported | – | 4899 | 4787 |
| [`llmdet-base`](../models/detection.md#grounding_dino) | – | 1088 | – | – | unsupported | – | 3998 |
| [`llmdet-large`](../models/detection.md#grounding_dino) | – | 4100 | – | – | unsupported | – | 9571 |
| [`llmdet-tiny`](../models/detection.md#grounding_dino) | – | 885 | – | – | unsupported | – | 3822 |
| [`lw-detr-large-coco`](../models/detection.md#lwdetr) | 88.2 | 88.5 | 72.7 | – | unsupported | 1765 | 1622 |
| [`lw-detr-medium-coco`](../models/detection.md#lwdetr) | 56.8 | 158 | 47.2 | – | unsupported | 1660 | 1525 |
| [`lw-detr-small-coco`](../models/detection.md#lwdetr) | 68.5 | 69.1 | 54.7 | – | unsupported | 1886 | 1781 |
| [`lw-detr-tiny-coco`](../models/detection.md#lwdetr) | 52.0 | 47.3 | 41.2 | – | unsupported | 1864 | 1742 |
| [`lw-detr-xlarge-coco`](../models/detection.md#lwdetr) | 157 | 168 | 130 | – | unsupported | 1964 | 1765 |
| [`mask-rcnn-r50-fpn-3x-coco`](../models/detection.md#rcnn) | 245 | 222 | 203 | – | unsupported | 1964 | 1931 |
| [`mm-grounding-dino-base`](../models/detection.md#grounding_dino) | 1084 | 1273 | – | unsupported | – | 5074 | 4952 |
| [`mm-grounding-dino-large`](../models/detection.md#grounding_dino) | – | 4110 | – | – | unsupported | – | 9573 |
| [`mm-grounding-dino-tiny`](../models/detection.md#grounding_dino) | 882 | 1104 | – | unsupported | – | 4903 | 4804 |
| [`owlv2-b16`](../models/detection.md#owlv2) | 468 | 394 | – | – | unsupported | 2079 | 1539 |
| [`owlv2-l14`](../models/detection.md#owlv2) | 2176 | 2047 | – | – | unsupported | 4155 | 3556 |
| [`rf-detr-l-coco`](../models/detection.md#rfdetr) | 98.3 | 84.7 | 75.5 | – | unsupported | 1938 | 1646 |
| [`rf-detr-m-coco`](../models/detection.md#rfdetr) | 71.8 | 63.2 | 55.5 | – | unsupported | 2160 | 1660 |
| [`rf-detr-n-coco`](../models/detection.md#rfdetr) | 39.6 | 31.8 | 30.3 | – | unsupported | 2117 | 1630 |
| [`rf-detr-s-coco`](../models/detection.md#rfdetr) | 59.2 | 50.8 | 44.9 | – | unsupported | 2129 | 1644 |
| [`rf-detr-seg-2xl-coco`](../models/detection.md#rfdetr) | 243 | 213 | 184 | – | unsupported | 2022 | 1698 |
| [`rf-detr-seg-l-coco`](../models/detection.md#rfdetr) | 103 | 89.2 | 79.1 (golden fail) | – | unsupported | 1966 | 1741 |
| [`rf-detr-seg-m-coco`](../models/detection.md#rfdetr) | 85.6 | 74.2 | 64.7 | – | unsupported | 1964 | 1668 |
| [`rf-detr-seg-n-coco`](../models/detection.md#rfdetr) | 54.3 | 44.8 | 41.8 | – | unsupported | 1958 | 1653 |
| [`rf-detr-seg-s-coco`](../models/detection.md#rfdetr) | 66.1 | 55.2 | 50.1 | – | unsupported | 1945 | 1651 |
| [`rf-detr-seg-xl-coco`](../models/detection.md#rfdetr) | 158 | 139 | 124 | – | unsupported | 1982 | 1669 |
| [`rtdetrv2-l-coco`](../models/detection.md#rtdetrv2) | 174 | 82.6 | 77.3 | – | unsupported | 2013 | 1823 |
| [`rtdetrv2-m-coco`](../models/detection.md#rtdetrv2) | 75.0 | 55.3 | 55.0 | – | unsupported | 1930 | 1747 |
| [`rtdetrv2-ms-coco`](../models/detection.md#rtdetrv2) | 122 | 67.9 | 62.7 | – | unsupported | 1996 | 1821 |
| [`rtdetrv2-s-coco`](../models/detection.md#rtdetrv2) | 65.2 | 44.0 | 44.4 | – | unsupported | 1768 | 1650 |
| [`rtdetrv2-x-coco`](../models/detection.md#rtdetrv2) | 238 | 114 | 109 | – | unsupported | 2356 | 2017 |
| [`rtdetrv4-l-coco`](../models/detection.md#dfine) | – | 77.5 | 71.0 | – | unsupported | – | 2110 |
| [`rtdetrv4-m-coco`](../models/detection.md#dfine) | – | 62.2 | 57.6 | – | unsupported | – | 1887 |
| [`rtdetrv4-s-coco`](../models/detection.md#dfine) | – | 42.6 | 40.9 | – | unsupported | – | 1638 |
| [`rtdetrv4-x-coco`](../models/detection.md#dfine) | – | 111 | 98.1 | – | unsupported | – | 2679 |
| [`rtmdet-l-coco`](../models/detection.md#rtmdet) | 109 | 85.1 | 75.8 | – | unsupported | 2230 | 1941 |
| [`rtmdet-m-coco`](../models/detection.md#rtmdet) | 71.9 | 56.0 | 51.4 | – | unsupported | 2155 | 1869 |
| [`rtmdet-m-person`](../models/detection.md#rtmdet) | 69.8 | 53.4 | 48.8 | – | unsupported | 2022 | 1753 |
| [`rtmdet-nano-person`](../models/detection.md#rtmdet) | 29.9 | 14.9 | 14.3 | – | unsupported | 1688 | 1446 |
| [`rtmdet-s-coco`](../models/detection.md#rtmdet) | 42.8 | 33.6 | 31.0 | – | unsupported | 1874 | 1636 |
| [`rtmdet-tiny-coco`](../models/detection.md#rtmdet) | 35.9 | 25.1 | 24.5 | – | unsupported | 1813 | 1576 |
| [`rtmdet-x-coco`](../models/detection.md#rtmdet) | 155 | 127 | 115 | – | unsupported | 2381 | 2141 |
| [`tatr-detection`](../models/detection.md#table_transformer) | – | 32.6 | 29.4 | – | – | – | 1681 |
| [`tatr-structure`](../models/detection.md#table_transformer) | – | 42.4 | 38.4 | – | – | – | 1681 |
| [`tatr-structure-v1.1`](../models/detection.md#table_transformer) | – | 42.1 | 38.3 | – | – | – | 1570 |
| [`yolox-l`](../models/detection.md#yolox) | 92.9 | 88.7 | 79.4 | – | unsupported | 1738 | 1861 |
| [`yolox-m`](../models/detection.md#yolox) | 59.9 | 44.7 | 45.5 | – | unsupported | 1673 | 1718 |
| [`yolox-s`](../models/detection.md#yolox) | 36.7 | 33.4 | 30.7 (golden fail) | – | unsupported | 1537 | 1556 |
| [`yolox-tiny`](../models/detection.md#yolox) | 24.7 | 20.1 | 20.1 | – | unsupported | 1501 | 1492 |
| [`yolox-x`](../models/detection.md#yolox) | 133 | 135 | 123 | – | unsupported | 1925 | 2036 |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

## Ocr

### Ocr, synthetic, 32x128

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|---|---|
| [`parseq`](../models/ocr.md#parseq) | unsupported | 21.4 | 20.8 | unsupported | unsupported | 423 |
| [`parseq-tiny`](../models/ocr.md#parseq) | unsupported | 17.8 | 17.9 | unsupported | unsupported | 330 |

Note: no local original adapter for this family in tools/_original.py (the authors' code was not run on this Mac).
Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

### Ocr, synthetic, 1080x1920

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|---|---|
| [`ppocrv5-mobile`](../models/ocr.md#ppocrv5) | unsupported | 761 | 550 | unsupported | unsupported | 3168 |
| [`ppocrv5-server`](../models/ocr.md#ppocrv5) | unsupported | 2067 | 1668 | unsupported | – | 5726 |
| [`ppocrv6-medium`](../models/ocr.md#ppocrv6) | – | OOM | 1385 | – | unsupported | 9535 |
| [`ppocrv6-small`](../models/ocr.md#ppocrv6) | – | 630 | 546 | – | unsupported | 6203 |
| [`ppocrv6-tiny`](../models/ocr.md#ppocrv6) | – | 303 | 288 | – | unsupported | 2957 |

Note: no local original adapter for this family in tools/_original.py (the authors' code was not run on this Mac).
Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

## Vision language

### Vision language, synthetic, 480x640

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`florence-2-base`](../models/vision_language.md#florence2) | 396 | 361 | 1759 |
| [`florence-2-base-ft`](../models/vision_language.md#florence2) | 344 | 303 | 1761 |
| [`florence-2-large`](../models/vision_language.md#florence2) | 862 | 736 | 3157 |
| [`florence-2-large-ft`](../models/vision_language.md#florence2) | 899 | 753 | 3127 |

## Pose

### Pose, synthetic, 256x256

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`mediapipe-face-landmarker`](../models/pose.md#mediapipe_face) | 25.4 | 25.0 | 380 |

### Pose, synthetic, 335x500

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`sapiens2-pose-0.4b`](../models/pose.md#sapiens2_pose) | 5755 | 4716 | – | 3871 |
| [`sapiens2-pose-1b`](../models/pose.md#sapiens2_pose) | OOM | 13761 | unsupported | 5820 |

Note: no Metal kernels for this family (card mps_kernels).

### Pose, synthetic, 360x640

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`gem-x-body`](../models/pose.md#gemx) | 739 | 675 | unsupported | 4668 |
| [`nlf-l`](../models/pose.md#nlf) | 348 | 341 | unsupported | 2070 |

Note: no Metal kernels for this family (card mps_kernels).

### Pose, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`gnm-head`](../models/pose.md#gnm_head) | 287 | – | – | 4085 |
| [`gnm-landmarks-l`](../models/pose.md#gnm_landmarks) | 1010 | – | – | 4356 |
| [`gnm-landmarks-s`](../models/pose.md#gnm_landmarks) | 46.6 | – | – | 1489 |
| [`sam-3d-body-dinov3-h`](../models/pose.md#sam3dbody) | 7648 | 6643 | unsupported | 4642 |

Note: no Metal kernels for this family (card mps_kernels).

### Pose, synthetic, 640x960

| model | time (ms): portable fp32 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|
| [`mediapipe-hand-landmarker`](../models/pose.md#mediapipe_hand) | 13.3 | 377 |

### Pose, synthetic, 1080x1920

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| [`dwpose-l`](../models/pose.md#rtmpose) | 225 | 84.4 | 76.3 | 80.0 | – | 2.8x | 1.0x | 2059 | 1875 | 1936 |
| [`dwpose-l-384`](../models/pose.md#rtmpose) | 319 | 167 | 157 | 155 | – | 2.1x | 1.0x | 2034 | 1878 | 1938 |
| [`dwpose-m`](../models/pose.md#rtmpose) | 192 | 55.2 | 51.2 | 49.8 | – | 3.9x | 1.0x | 1991 | 1710 | 1756 |
| [`dwpose-s`](../models/pose.md#rtmpose) | 164 | 36.4 | 33.3 | 34.5 | – | 4.8x | 1.0x | 1885 | 1556 | 1560 |
| [`dwpose-t`](../models/pose.md#rtmpose) | 158 | 29.2 | 28.0 | 23.2 | – | 6.8x | 1.2x | 1817 | 1482 | 1500 |
| [`hrnet-w32`](../models/pose.md#hrnet) | 304 | 141 | 122 | – | unsupported | – | – | 2014 | 1675 | – |
| [`hrnet-w32-384`](../models/pose.md#hrnet) | 438 | 256 | 217 | – | unsupported | – | – | 2019 | 1690 | – |
| [`hrnet-w48`](../models/pose.md#hrnet) | 386 | 215 | 198 | – | unsupported | – | – | 2380 | 2065 | – |
| [`hrnet-w48-384`](../models/pose.md#hrnet) | 617 | 426 | 369 | – | unsupported | – | – | 2432 | 2067 | – |
| [`retinaface-mobilenet0.25`](../models/pose.md#retinaface) | 91.0 | 16.6 | 14.3 | – | unsupported | – | – | 1522 | 1456 | – |
| [`retinaface-resnet50`](../models/pose.md#retinaface) | 256 | 210 | 150 | – | unsupported | – | – | 1871 | 1913 | – |
| [`rf-detr-keypoint-preview`](../models/pose.md#rfdetr_keypoint) | 148 | 148 | 135 (golden fail) | – | unsupported | – | – | 2074 | 1830 | – |
| [`rtmo-l`](../models/pose.md#rtmo) | 88.0 | 68.8 | 61.9 | – | unsupported | – | – | 2101 | 1829 | – |
| [`rtmo-m`](../models/pose.md#rtmo) | 60.4 | 47.6 | 43.9 | – | unsupported | – | – | 2043 | 1802 | – |
| [`rtmo-s`](../models/pose.md#rtmo) | 37.4 | 32.1 | 31.0 | – | unsupported | – | – | 1870 | 1560 | – |
| [`rtmo-t`](../models/pose.md#rtmo) | 25.4 | 21.0 | 19.9 | – | unsupported | – | – | 1836 | 1506 | – |
| [`rtmpose-l`](../models/pose.md#rtmpose) | 216 | 77.6 | 70.0 | 71.8 | – | 3.0x | 1.0x | 2018 | 1866 | 1916 |
| [`rtmpose-l-384`](../models/pose.md#rtmpose) | 303 | 154 | 136 | 143 | – | 2.1x | 1.0x | 2039 | 1869 | 1913 |
| [`rtmpose-l-halpe26`](../models/pose.md#rtmpose) | 219 | 97.9 | 83.7 | 88.2 | – | 2.5x | 0.9x | 2014 | 1866 | 1920 |
| [`rtmpose-l-halpe26-384`](../models/pose.md#rtmpose) | 305 | 185 | 160 | 172 | – | 1.8x | 0.9x | 2039 | 1871 | 1919 |
| [`rtmpose-m`](../models/pose.md#rtmpose) | 185 | 52.4 | 49.2 | 45.6 | – | 4.1x | 1.1x | 1920 | 1659 | 1703 |
| [`rtmpose-m-384`](../models/pose.md#rtmpose) | 237 | 95.5 | 87.8 | 83.9 | – | 2.8x | 1.0x | 1936 | 1649 | 1761 |
| [`rtmpose-m-ap10k`](../models/pose.md#rtmpose) | 193 | 72.6 | 65.8 | 71.9 | – | 2.7x | 0.9x | 1935 | 1653 | 1759 |
| [`rtmpose-m-face6`](../models/pose.md#rtmpose) | 200 | 67.8 | 62.2 | 58.3 | – | 3.4x | 1.1x | 1958 | 1701 | 1745 |
| [`rtmpose-m-halpe26`](../models/pose.md#rtmpose) | 186 | 60.6 | 55.8 | 54.4 | – | 3.4x | 1.0x | 1918 | 1658 | 1761 |
| [`rtmpose-m-halpe26-384`](../models/pose.md#rtmpose) | 236 | 118 | 104 | 100 | – | 2.4x | 1.0x | 1935 | 1651 | 1761 |
| [`rtmpose-m-hand5`](../models/pose.md#rtmpose) | 192 | 60.1 | 58.5 | 52.6 | – | 3.7x | 1.1x | 1936 | 1667 | 1706 |
| [`rtmpose-s`](../models/pose.md#rtmpose) | 158 | 31.6 | 30.1 | 27.2 | – | 5.8x | 1.1x | 1839 | 1523 | 1523 |
| [`rtmpose-s-face6`](../models/pose.md#rtmpose) | 170 | 40.3 | 38.3 | 32.8 | – | 5.2x | 1.2x | 1861 | 1548 | 1551 |
| [`rtmpose-s-halpe26`](../models/pose.md#rtmpose) | 160 | 33.3 | 29.7 | 26.9 | – | 6.0x | 1.1x | 1831 | 1527 | 1534 |
| [`rtmpose-t`](../models/pose.md#rtmpose) | 157 | 26.7 | 26.2 | 20.9 | – | 7.5x | 1.3x | 1804 | 1477 | 1487 |
| [`rtmpose-t-face6`](../models/pose.md#rtmpose) | 162 | 34.6 | 34.1 | 26.5 | – | 6.1x | 1.3x | 1820 | 1504 | 1506 |
| [`rtmpose-t-halpe26`](../models/pose.md#rtmpose) | 156 | 26.6 | 26.6 | 21.7 | – | 7.2x | 1.2x | 1816 | 1485 | 1486 |
| [`rtmpose-x-halpe26-384`](../models/pose.md#rtmpose) | 395 | 245 | 219 | 230 | – | 1.7x | 1.0x | 3244 | 2040 | 2121 |
| [`rtmw-l`](../models/pose.md#rtmpose) | 294 | 142 | 125 | 137 | – | 2.1x | 0.9x | 2064 | 2079 | 2097 |
| [`rtmw-l-384`](../models/pose.md#rtmpose) | 455 | 292 | 259 | 279 | – | 1.6x | 0.9x | 2071 | 2102 | 2095 |
| [`rtmw-m`](../models/pose.md#rtmpose) | 243 | 96.6 | 90.0 | 95.8 | – | 2.5x | 0.9x | 2018 | 1784 | 1897 |
| [`rtmw-x`](../models/pose.md#rtmpose) | 365 | 217 | 191 | 211 | – | 1.7x | 0.9x | 2505 | 2306 | 2351 |
| [`rtmw-x-384`](../models/pose.md#rtmpose) | 585 | 406 | 363 | 393 | – | 1.5x | 0.9x | 3581 | 2268 | 3322 |
| [`vitpose-base`](../models/pose.md#vitpose) | 288 | 228 | 212 | – | 172 | 1.7x | 1.2x | 2309 | 1929 | 1995 |
| [`vitpose-base-simple`](../models/pose.md#vitpose) | 254 | 196 | 186 | – | 160 | 1.6x | 1.2x | 2270 | 1910 | 1977 |
| [`vitpose-plus-base`](../models/pose.md#vitpose) | 358 | 229 | 212 | – | 174 | 2.1x | 1.2x | 2557 | 1939 | 2006 |
| [`vitpose-plus-huge`](../models/pose.md#vitpose) | 1543 | 1247 | 1158 | – | 1182 | 1.3x | 1.0x | 6040 | 4956 | 4957 |
| [`vitpose-plus-large`](../models/pose.md#vitpose) | 842 | 646 | 603 | – | 526 | 1.6x | 1.1x | 5237 | 2663 | 2741 |
| [`vitpose-plus-small`](../models/pose.md#vitpose) | 213 | 86.3 | 79.8 | – | 58.3 | 3.6x | 1.4x | 1865 | 1574 | 1596 |
| [`yunet-n`](../models/pose.md#yunet) | 34.1 | 24.9 | 21.6 | – | unsupported | – | – | 1453 | 1377 | – |
| [`yunet-s`](../models/pose.md#yunet) | 30.5 | 21.1 | 19.4 | – | unsupported | – | – | 1456 | 1380 | – |

Note: no Metal kernels for this family (card mps_kernels).

## Features

### Features, synthetic, 224x224

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| [`bioclip`](../models/features.md#bioclip) | – | 16.7 | 15.4 | unsupported | – | – | – | 1193 | – |
| [`bioclip-2`](../models/features.md#bioclip) | – | 60.4 | 56.1 | unsupported | – | – | – | 3291 | – |
| [`c-radio-v3-b`](../models/features.md#c_radio) | 21.7 | 19.9 | 18.5 | unsupported | – | – | 1841 | 1908 | – |
| [`c-radio-v3-g`](../models/features.md#c_radio) | 297 | 196 | 155 | unsupported | – | – | 5681 | 7659 | – |
| [`c-radio-v3-h`](../models/features.md#c_radio) | 121 | 102 | 85.2 | unsupported | – | – | 3596 | 4639 | – |
| [`c-radio-v3-l`](../models/features.md#c_radio) | 62.3 | 56.7 | 50.1 | unsupported | – | – | 2561 | 2477 | – |
| [`c-radio-v4-h`](../models/features.md#c_radio) | 98.2 | 96.7 | 86.2 | unsupported | – | – | 3587 | 4631 | – |
| [`c-radio-v4-so400m`](../models/features.md#c_radio) | 66.7 | 65.5 | 58.1 | unsupported | – | – | 2561 | 2826 | – |
| [`clip-b16-laion2b`](../models/features.md#clip) | 19.8 | 17.2 | 15.5 | unsupported | – | – | 1348 | 1185 | – |
| [`clip-b16-openai`](../models/features.md#clip) | 18.5 | 17.4 | 15.9 | unsupported | – | – | 1592 | 1183 | – |
| [`clip-h14-378-dfn5b`](../models/features.md#clip) | 232 | 137 | 111 | unsupported | – | – | 7408 | 5676 | – |
| [`clip-h14-dfn5b`](../models/features.md#clip) | 199 | 130 | 110 | unsupported | – | – | 7403 | 5680 | – |
| [`clip-h14-laion2b`](../models/features.md#clip) | 186 | 120 | 102 | unsupported | – | – | 7403 | 5701 | – |
| [`clip-l14-336-openai`](../models/features.md#clip) | 86.1 | 66.8 | 61.6 | unsupported | – | – | 4454 | 3267 | – |
| [`clip-l14-datacompxl`](../models/features.md#clip) | 66.7 | 60.3 | 56.0 | unsupported | – | – | 4450 | 3283 | – |
| [`clip-l14-dfn2b`](../models/features.md#clip) | 73.5 | 67.3 | 58.7 | unsupported | – | – | 4452 | 3262 | – |
| [`clip-l14-laion2b`](../models/features.md#clip) | 69.9 | 63.4 | 57.8 | unsupported | – | – | 4449 | 3263 | – |
| [`clip-l14-openai`](../models/features.md#clip) | 73.5 | 64.3 | 59.4 | unsupported | – | – | 4925 | 3263 | – |
| [`convnext_base.fb_in22k`](../models/features.md#convnext_features) | 33.0 | 25.9 | 25.0 | unsupported | – | – | 3215 | 2083 | – |
| [`convnext_large.fb_in22k`](../models/features.md#convnext_features) | 61.6 | 40.8 | 38.1 | unsupported | – | – | 5446 | 2842 | – |
| [`convnext_small.fb_in22k`](../models/features.md#convnext_features) | 25.2 | 20.6 | 18.7 | unsupported | – | – | 2497 | 912 | – |
| [`convnext_tiny.fb_in22k`](../models/features.md#convnext_features) | 14.6 | 12.3 | 12.1 | unsupported | – | – | 2148 | 671 | – |
| [`dinov2-vitb14`](../models/features.md#dinov2) | 28.5 | 24.0 | 21.9 | unsupported | – | – | 998 | 667 | – |
| [`dinov2-vitb14-reg`](../models/features.md#dinov2) | 51.0 | 48.2 | 46.4 | unsupported | – | – | 1013 | 779 | – |
| [`dinov2-vitg14`](../models/features.md#dinov2) | 271 | 251 | 218 | unsupported | – | – | 8904 | 4504 | – |
| [`dinov2-vitg14-reg`](../models/features.md#dinov2) | 294 | 299 | 261 | unsupported | – | – | 8897 | 4505 | – |
| [`dinov2-vitl14`](../models/features.md#dinov2) | 75.9 | 68.0 | 58.5 | unsupported | – | – | 3165 | 1427 | – |
| [`dinov2-vitl14-reg`](../models/features.md#dinov2) | 107 | 106 | 95.7 | unsupported | – | – | 3168 | 1566 | – |
| [`dinov2-vits14`](../models/features.md#dinov2) | 12.8 | 13.1 | 11.9 | unsupported | – | – | 476 | 400 | – |
| [`dinov2-vits14-reg`](../models/features.md#dinov2) | 24.8 | 25.0 | 23.7 | unsupported | – | – | 476 | 346 | – |
| [`dinov3-convnext-base`](../models/features.md#dinov3_convnext) | 32.2 | 25.4 | 22.9 | unsupported | – | – | 1749 | 617 | – |
| [`dinov3-convnext-large`](../models/features.md#dinov3_convnext) | 49.1 | 40.7 | 36.9 | unsupported | – | – | 2107 | 1958 | – |
| [`dinov3-convnext-small`](../models/features.md#dinov3_convnext) | 24.1 | 21.4 | 19.3 | unsupported | – | – | 675 | 453 | – |
| [`dinov3-convnext-tiny`](../models/features.md#dinov3_convnext) | 13.2 | 11.4 | 10.4 | unsupported | – | – | 579 | 376 | – |
| [`dinov3-vitb16`](../models/features.md#dinov3) | 24.9 | 19.6 | 18.6 | unsupported | – | – | 721 | 634 | – |
| [`dinov3-vith16plus`](../models/features.md#dinov3) | 174 | 167 | 143 | unsupported | – | – | 4593 | 3467 | – |
| [`dinov3-vitl16`](../models/features.md#dinov3) | 71.2 | 71.7 | 61.5 | unsupported | – | – | 2465 | 1473 | – |
| [`dinov3-vits16`](../models/features.md#dinov3) | 13.4 | 11.7 | 10.4 | unsupported | – | – | 446 | 342 | – |
| [`pe-core-b16-224`](../models/features.md#perception_encoder) | 25.2 | 20.4 | 20.4 | 17.0 | 1.5x | 1.2x | 1440 | 1245 | 1245 |
| [`pe-core-g14-448`](../models/features.md#perception_encoder) | 639 | 369 | 367 | 313 | 2.0x | 1.2x | 16765 | 10793 | 11495 |
| [`pe-core-l14-336`](../models/features.md#perception_encoder) | 102 | 69.3 | 69.4 | 58.5 | 1.7x | 1.2x | 4553 | 3314 | 3319 |
| [`pe-core-s16-384`](../models/features.md#perception_encoder) | 24.8 | 11.0 | 11.2 | 10.5 | 2.4x | 1.1x | 632 | 545 | 591 |
| [`pe-core-t16-384`](../models/features.md#perception_encoder) | 16.3 | 7.43 | 7.94 | 10.6 | 1.5x | 0.7x | 406 | 362 | 368 |
| [`pe-spatial-b16-512`](../models/features.md#perception_encoder) | 47.1 | 19.1 | 19.3 | 15.9 | 3.0x | 1.2x | 1353 | 1031 | 1188 |
| [`pe-spatial-g14-448`](../models/features.md#perception_encoder) | 645 | 376 | 1484 | 2966 | 0.2x | 0.1x | 16536 | 9688 | 11039 |
| [`pe-spatial-l14-448`](../models/features.md#perception_encoder) | 106 | 70.8 | 83.0 | 69.8 | 1.5x | 1.0x | 4453 | 3265 | 3273 |
| [`pe-spatial-s16-512`](../models/features.md#perception_encoder) | 24.2 | 9.92 | 10.5 | 8.31 | 2.9x | 1.2x | 608 | 530 | 540 |
| [`pe-spatial-t16-512`](../models/features.md#perception_encoder) | 16.4 | 6.89 | 7.45 | 5.91 | 2.8x | 1.2x | 402 | 388 | 396 |
| [`siglip2-b16-256`](../models/features.md#siglip2) | 34.1 | 20.1 | 15.9 | unsupported | – | – | 1432 | 1242 | – |
| [`siglip2-b16-512`](../models/features.md#siglip2) | 51.1 | 17.2 | 15.8 | unsupported | – | – | 1439 | 1248 | – |
| [`siglip2-g16-256`](../models/features.md#siglip2) | 227 | 180 | 143 | unsupported | – | – | 11991 | 9296 | – |
| [`siglip2-g16-384`](../models/features.md#siglip2) | 278 | 181 | 143 | unsupported | – | – | 11329 | 9238 | – |
| [`siglip2-l16-256`](../models/features.md#siglip2) | 90.5 | 50.1 | 45.8 | unsupported | – | – | 4541 | 3328 | – |
| [`siglip2-l16-512`](../models/features.md#siglip2) | 114 | 50.4 | 45.4 | unsupported | – | – | 4549 | 3334 | – |
| [`siglip2-so400m14-224`](../models/features.md#siglip2) | 92.5 | 75.8 | 70.2 | unsupported | – | – | 5572 | 3909 | – |
| [`siglip2-so400m14-378`](../models/features.md#siglip2) | 117 | 76.0 | 68.9 | unsupported | – | – | 5579 | 3915 | – |
| [`siglip2-so400m16-256`](../models/features.md#siglip2) | 89.3 | 68.4 | 59.8 | unsupported | – | – | 5574 | 3934 | – |
| [`siglip2-so400m16-512`](../models/features.md#siglip2) | 118 | 67.7 | 58.2 | unsupported | – | – | 5580 | 3941 | – |
| [`tipsv2-b14`](../models/features.md#tipsv2) | 31.7 | 25.9 | 24.0 | unsupported | – | – | 930 | 777 | – |
| [`tipsv2-l14`](../models/features.md#tipsv2) | 78.5 | 72.3 | 61.7 | unsupported | – | – | 3149 | 1574 | – |
| [`vjepa2-vitg-fpc64-256`](../models/features.md#vjepa2) | – | 175 | 148 | unsupported | – | – | – | 5127 | – |
| [`vjepa2-vitl-fpc64-256`](../models/features.md#vjepa2) | – | 57.3 | 49.1 | unsupported | – | – | – | 1778 | – |

Note: no Metal kernels for this family (card mps_kernels).

## Retrieval

### Retrieval, synthetic, 480x640

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`bioclip-2-text`](../models/retrieval.md#image_text) | – | 65.8 | 62.0 | – | – | 3096 |
| [`bioclip-text`](../models/retrieval.md#image_text) | – | 21.9 | 20.4 | – | – | 2036 |
| [`boq-dinov2`](../models/retrieval.md#boq) | 63.7 | 57.2 | 48.2 | unsupported | 1448 | 849 |
| [`clip-b16-openai-text`](../models/retrieval.md#image_text) | – | 24.0 | 22.1 | unsupported | – | 1523 |
| [`clip-b32-openai-text`](../models/retrieval.md#image_text) | – | 15.9 | 14.9 | unsupported | – | 1516 |
| [`clip-l14-openai-text`](../models/retrieval.md#image_text) | – | 70.8 | 66.8 | unsupported | – | 1538 |
| [`lvface-b`](../models/retrieval.md#lvface) | – | 19.9 | 18.4 | unsupported | – | 1882 |
| [`lvface-l`](../models/retrieval.md#lvface) | – | 30.7 | 28.3 | unsupported | – | 2503 |
| [`lvface-s`](../models/retrieval.md#lvface) | – | 11.1 | 10.1 | unsupported | – | 1717 |
| [`lvface-t`](../models/retrieval.md#lvface) | – | 6.81 | 7.24 | unsupported | – | 1366 |
| [`megaloc`](../models/retrieval.md#megaloc) | 58.5 | 53.8 | 45.2 | unsupported | 2092 | 2617 |
| [`siglip2-b16-256-text`](../models/retrieval.md#image_text) | – | 24.0 | 25.2 | – | – | 2136 |
| [`siglip2-l16-256-text`](../models/retrieval.md#image_text) | – | 66.2 | 56.0 | unsupported | – | 2892 |

Note: no Metal kernels for this family (card mps_kernels).

## Calibration

### Calibration, synthetic, 1080x1920

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`anycalib-pinhole`](../models/calibration.md#anycalib) | 340 | 266 | – | unsupported | 3236 | 3023 |
| [`geocalib-pinhole`](../models/calibration.md#geocalib) | 529 | 517 | 427 | unsupported | 1908 | 1644 |

Note: no Metal kernels for this family (card mps_kernels).

## Multiview

### Multiview, synthetic, 336x518

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| [`anysplat`](../models/multiview.md#anysplat) | unsupported | 5566 | 5164 | – | unsupported | – | – | – | 8809 | – |
| [`depthsplat-small-re10k`](../models/multiview.md#depthsplat) | unsupported | 697 | 749 | – | unsupported | – | – | – | 3779 | – |
| [`mapanything-apache`](../models/multiview.md#mapanything) | 8492 | 7357 | 6369 | – | unsupported | – | – | 11136 | 7218 | – |
| [`mvsplat-re10k`](../models/multiview.md#mvsplat) | unsupported | 1040 | 1110 | 896 | unsupported | – | 1.2x | – | 4532 | 4293 |
| [`pi3`](../models/multiview.md#pi3) | 10379 | 10298 | 8341 | – | unsupported | – | – | 6238 | 6510 | – |
| [`vggt-1b`](../models/multiview.md#vggt) | 7987 | 7210 | 6186 | 7095 | – | 1.1x | 0.9x | 10337 | 8258 | 11346 |
| [`vggt-omega-1b-512`](../models/multiview.md#vggt_omega) | 7828 | 7938 | 7242 | – | unsupported | – | – | 9079 | 8602 | – |

Note: the authors' code builds its DPT position embedding in float64 (src/model/encoder/vggt/heads/utils.py:48, torch.arange(dtype=torch.double)), which MPS does not support; its vendored VGGT predates VGGT's own MPS fix.
Note: no Metal kernels for this family (card mps_kernels).
Note: the authors' spherical-harmonic rotation (src/misc/sh_rotation.py) calls e3nn's wigner_D, which builds complex tensors on the device; MPS cannot concatenate complex tensors (cat_int32_t_float_float2).
Note: upstream's Gaussian rotation (e3nn Wigner D) builds complex tensors, which MPS cannot concatenate (cat_int32_t_float_float2).

### Multiview, synthetic, 512x512

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`triposr`](../models/multiview.md#triposr) | 2795 | 2525 | unsupported | 3126 |

Note: no Metal kernels for this family (card mps_kernels).

### Multiview, synthetic, 448x672

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|---|
| [`mvsanywhere`](../models/multiview.md#mvsanywhere) | unsupported | 1050 | 1034 | unsupported | 3805 |

Note: the original's compiled (TorchScript) functions fail with variable arguments under torch 2.14.
Note: no Metal kernels for this family (card mps_kernels).

### Multiview, synthetic, 480x640

| model | time (ms): portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|
| [`lingbot-map`](../models/multiview.md#lingbot_map) | 9234 | 7609 | unsupported | 5962 |
| [`resplat-base-re10k`](../models/multiview.md#resplat) | OOM | – | unsupported | – |
| [`resplat-small-dl3dv`](../models/multiview.md#resplat) | 14422 | – | unsupported | 12080 |

Note: no Metal kernels for this family (card mps_kernels).

### Multiview, synthetic, 1536x1024

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`patchmatchnet`](../models/multiview.md#patchmatchnet) | 875 | 1008 | 1019 | unsupported | 3724 | 3614 |

Note: no Metal kernels for this family (card mps_kernels).

### Multiview, synthetic, 8x512x640

| model | time (ms): portable fp32 | portable fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|
| [`da3-base-multiview`](../models/multiview.md#depth_anything_3_multiview) | 1243 | 1090 | 2807 |
| [`da3-giant-1.1-multiview`](../models/multiview.md#depth_anything_3_multiview) | 9843 | 8290 | 8322 |
| [`da3-large-1.1-multiview`](../models/multiview.md#depth_anything_3_multiview) | 3409 | 2973 | 4560 |
| [`da3-small-multiview`](../models/multiview.md#depth_anything_3_multiview) | 562 | 494 | 2593 |
| [`depthsplat-small-dl3dv`](../models/multiview.md#depthsplat) | – | 4922 | 12135 |
| [`loopmap`](../models/multiview.md#loopmap) | 41986 | – | 6686 |
| [`pi3x`](../models/multiview.md#pi3x) | 59777 | 19972 | 11781 |

## Flow

### Flow, synthetic, 1080x1920

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| [`flowformer-small-chairs`](../models/flow.md#flowformer) | OOM | 25589 | 17074 | unsupported | – | – | – | – | 4797 | – |
| [`flowformer-small-sintel`](../models/flow.md#flowformer) | OOM | 25282 | 17045 | unsupported | – | – | – | – | 5821 | – |
| [`flowformer-small-things`](../models/flow.md#flowformer) | OOM | 25313 | 17023 | unsupported | – | – | – | – | 5822 | – |
| [`flowseek-t`](../models/flow.md#flowseek) | OOM | 2787 | 2756 | unsupported | – | – | – | – | 8660 | – |
| [`flowseek-t-things`](../models/flow.md#flowseek) | OOM | 2703 | 2757 | unsupported | – | – | – | – | 10686 | – |
| [`flowseek-t-things-notartan`](../models/flow.md#flowseek) | OOM | 2694 | 2750 | unsupported | – | – | – | – | 10687 | – |
| [`gmflow-scale1-mixdata`](../models/flow.md#gmflow) | 4893 | 3845 | 2904 | unsupported | – | – | – | 12995 | 7113 | – |
| [`gmflow-scale1-things`](../models/flow.md#gmflow) | 5143 | 3780 | 2756 | unsupported | – | – | – | 13106 | 7112 | – |
| [`gmflow-scale2-mixdata`](../models/flow.md#gmflow) | OOM | 8494 | 6039 | unsupported | – | – | – | – | 9667 | – |
| [`gmflow-scale2-regrefine6-kitti`](../models/flow.md#gmflow) | OOM | 14645 | 10998 | unsupported | – | – | – | – | 9696 | – |
| [`gmflow-scale2-regrefine6-mixdata`](../models/flow.md#gmflow) | OOM | 14901 | 11156 | unsupported | – | – | – | – | 9694 | – |
| [`gmflow-scale2-regrefine6-sintelft`](../models/flow.md#gmflow) | OOM | 14622 | 10867 | unsupported | – | – | – | – | 9689 | – |
| [`gmflow-scale2-regrefine6-things`](../models/flow.md#gmflow) | OOM | 14869 | 11300 | unsupported | – | – | – | – | 9692 | – |
| [`gmflow-scale2-sintel`](../models/flow.md#gmflow) | OOM | 8697 | 5725 | unsupported | – | – | – | – | 9669 | – |
| [`gmflow-scale2-things`](../models/flow.md#gmflow) | OOM | 8489 | 5982 | unsupported | – | – | – | – | 9577 | – |
| [`megaflow`](../models/flow.md#megaflow) | OOM | 16278 | 11141 | – | unsupported | – | – | – | 8832 | – |
| [`memflow`](../models/flow.md#memflow) | OOM | 10016 | – | – | unsupported | – | – | – | 12659 | – |
| [`memflow-kitti`](../models/flow.md#memflow) | OOM | 9826 | – | – | unsupported | – | – | – | 12656 | – |
| [`memflow-sintel`](../models/flow.md#memflow) | OOM | 10075 | – | – | unsupported | – | – | – | 12787 | – |
| [`memfof`](../models/flow.md#memfof) | 3625 | 2795 | – | – | unsupported | – | – | 5212 | 5044 | – |
| [`memfof-kitti`](../models/flow.md#memfof) | – | 99026 | – | – | unsupported | – | – | – | 13211 | – |
| [`memfof-sintel`](../models/flow.md#memfof) | – | OOM | – | – | unsupported | – | – | – | – | – |
| [`memfof-spring`](../models/flow.md#memfof) | – | 2792 | – | – | unsupported | – | – | – | 5044 | – |
| [`neuflow-v2`](../models/flow.md#neuflow_v2) | OOM | 761 | 702 | – | unsupported | – | – | – | 11081 | – |
| [`neuflow-v2-sintel`](../models/flow.md#neuflow_v2) | OOM | 739 | 721 | – | unsupported | – | – | – | 11374 | – |
| [`neuflow-v2-things`](../models/flow.md#neuflow_v2) | OOM | 762 | 739 | – | unsupported | – | – | – | 11717 | – |
| [`raft-large`](../models/flow.md#raft) | OOM | 2522 | 2710 | – | 1351 | – | 1.9x | – | 12889 | 3647 |
| [`raft-large-kitti`](../models/flow.md#raft) | OOM | 10206 | 2270 | – | 1349 | – | 1.7x | – | 12391 | 4671 |
| [`raft-large-things`](../models/flow.md#raft) | OOM | 3992 | 1641 | – | 1348 | – | 1.2x | – | 9662 | 4670 |
| [`raft-small`](../models/flow.md#raft) | OOM | 4513 | 602 | – | 386 | – | 1.6x | – | 7468 | 2482 |
| [`recover-cx`](../models/flow.md#recover) | 1244 | 1107 | 853 | – | unsupported | – | – | 5112 | 2659 | – |
| [`recover-mn`](../models/flow.md#recover) | 626 | 463 | 347 | – | unsupported | – | – | 4972 | 2562 | – |
| [`recover-rn`](../models/flow.md#recover) | 667 | 477 | 382 | – | unsupported | – | – | 3891 | 1543 | – |
| [`sea-raft-m`](../models/flow.md#sea_raft) | 2637 | 1820 | 1635 | – | 1220 | 2.2x | 1.3x | 12444 | 9732 | 4752 |
| [`sea-raft-m-kitti`](../models/flow.md#sea_raft) | OOM | 1423 | 1507 | – | 1222 | – | 1.2x | – | 9778 | 4754 |
| [`sea-raft-m-spring`](../models/flow.md#sea_raft) | 354 | 390 | 350 | – | 340 | 1.0x | 1.0x | 2923 | 2632 | 1621 |
| [`sea-raft-m-things`](../models/flow.md#sea_raft) | 2005 | 1425 | 1491 | – | 1221 | 1.6x | 1.2x | 13022 | 9778 | 4753 |
| [`sea-raft-s`](../models/flow.md#sea_raft) | 1531 | 1049 | 1098 | – | 833 | 1.8x | 1.3x | 13174 | 9653 | 4667 |
| [`sea-raft-s-kitti`](../models/flow.md#sea_raft) | 1503 | 2000 | 1098 | – | 831 | 1.8x | 1.3x | 13130 | 9671 | 4664 |
| [`sea-raft-s-spring`](../models/flow.md#sea_raft) | 255 | 268 | 244 | – | 233 | 1.1x | 1.0x | 2757 | 2547 | 1527 |
| [`waft-a1`](../models/flow.md#waft) | 22117 | 8225 | 7168 | unsupported | unsupported | – | – | 12159 | 7185 | – |
| [`waft-a1-kitti`](../models/flow.md#waft) | OOM | 8502 | 7384 | unsupported | unsupported | – | – | – | 7187 | – |
| [`waft-a1-sintel`](../models/flow.md#waft) | OOM | 8835 | 7430 | unsupported | unsupported | – | – | – | 7187 | – |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.

## Matching

### Matching, synthetic, 768x1024

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels bf16 | kernels speed-up: vs original | vs portable | peak memory (MiB, process footprint, fastest dtype): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [`aliked-flexglue`](../models/matching.md#flexglue) | – | 1124 | 1069 | unsupported | – | – | – | – | – | 3088 | – |
| [`aliked-lightglue`](../models/matching.md#lightglue) | 214 | 206 | – | unsupported | unsupported | – | – | – | 2720 | 2586 | – |
| [`dedode-v2-b`](../models/matching.md#dedode) | 1711 | 1464 | – | unsupported | unsupported | – | – | – | 8024 | 8011 | – |
| [`dedode-v2-g`](../models/matching.md#dedode) | 4459 | 3367 | – | unsupported | unsupported | – | – | – | 9577 | 8684 | – |
| [`disk-lightglue`](../models/matching.md#lightglue) | 1780 | 1986 | – | unsupported | unsupported | – | – | – | 3679 | 3553 | – |
| [`loftr-indoor`](../models/matching.md#loftr) | 994 | 877 | 701 | unsupported | unsupported | – | – | – | 5973 | 3613 | – |
| [`loftr-outdoor`](../models/matching.md#loftr) | 997 | 875 | 723 | unsupported | unsupported | – | – | – | 6998 | 3614 | – |
| [`loma-b`](../models/matching.md#loma) | – | 3041 | – | unsupported | – | – | – | – | – | 8137 | – |
| [`loma-b128`](../models/matching.md#loma) | – | 1065 | – | – | unsupported | – | – | – | – | 4740 | – |
| [`loma-b64`](../models/matching.md#loma) | – | 917 | – | – | unsupported | – | – | – | – | 4674 | – |
| [`loma-g`](../models/matching.md#loma) | – | 3628 | – | – | unsupported | – | – | – | – | 8495 | – |
| [`loma-l`](../models/matching.md#loma) | – | 3178 | – | – | unsupported | – | – | – | – | 7941 | – |
| [`loma-r`](../models/matching.md#loma) | – | 3076 | – | – | unsupported | – | – | – | – | 8124 | – |
| [`romav1`](../models/matching.md#romav1) | 12208 | 3050 | – | – | unsupported | – | – | – | 12492 | 7979 | – |
| [`romav2`](../models/matching.md#romav2) | 57296 | 5130 | – | 3981 | – | unsupported | 14.4x | 1.3x | 18998 | 7278 | 6725 |
| [`xfeat`](../models/matching.md#xfeat) | 45.2 | 41.7 | – | unsupported | – | – | – | – | 1549 | 1471 | – |
| [`xfeat-lighterglue`](../models/matching.md#xfeat) | 192 | 179 | – | unsupported | – | – | – | – | 1570 | 1499 | – |

Note: the card has no kernels mode.
Note: no Metal kernels for this family (card mps_kernels).

## Tracking

### Tracking, synthetic, 480x854

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`alltracker`](../models/tracking.md#alltracker) | 3628 | 3218 | 3067 | unsupported | 6081 | 3782 |
| [`alltracker-tiny`](../models/tracking.md#alltracker) | 3057 | 3144 | 2743 | unsupported | 5785 | 3640 |
| [`bootstapir`](../models/tracking.md#tapir) | 1930 | 1704 | 1719 | unsupported | 2931 | 1743 |
| [`cotracker3-offline`](../models/tracking.md#cotracker) | – | 1528 | 1658 | unsupported | – | 2737 |
| [`cotracker3-online`](../models/tracking.md#cotracker) | – | 1829 | 1913 | unsupported | – | 2734 |
| [`locotrack-b`](../models/tracking.md#locotrack) | 1973 | 1786 | 2084 | unsupported | 2491 | 1470 |
| [`locotrack-s`](../models/tracking.md#locotrack) | 1821 | 1781 | 1951 | unsupported | 2433 | 2427 |
| [`tapir`](../models/tracking.md#tapir) | 1548 | 1356 | 1393 | unsupported | 2759 | 1604 |
| [`tapnext`](../models/tracking.md#tapnext) | 6104 | 5855 | 5998 | unsupported | 3210 | 3754 |
| [`tapnext-pp`](../models/tracking.md#tapnext) | – | 5610 | 5654 | unsupported | – | 3657 |
| [`track-on-r`](../models/tracking.md#track_on) | 11219 | 8274 | – | unsupported | 3052 | 6102 |
| [`track-on2`](../models/tracking.md#track_on) | 11323 | 8370 | – | unsupported | 3052 | 3823 |

Note: no Metal kernels for this family (card mps_kernels).

## Interpolation

### Interpolation, synthetic, 1080x1920

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|
| [`ema-vfi`](../models/interpolation.md#ema_vfi) | 36849 | 19632 | 1981 | unsupported | 10614 | 6883 |
| [`ema-vfi-small`](../models/interpolation.md#ema_vfi) | 1070 | 736 | 556 | unsupported | 5821 | 3587 |
| [`ema-vfi-small-t`](../models/interpolation.md#ema_vfi) | 1058 | 792 | 513 | unsupported | 5814 | 3583 |
| [`ema-vfi-t`](../models/interpolation.md#ema_vfi) | 5764 | 28800 | 2272 | unsupported | 11039 | 6882 |
| [`film`](../models/interpolation.md#film) | 10448 | 6339 | 4477 | unsupported | 12794 | 9219 |
| [`gimm-vfi-r`](../models/interpolation.md#gimm_vfi) | unsupported | OOM | 17906 | unsupported | – | 11886 |
| [`gimm-vfi-r-p`](../models/interpolation.md#gimm_vfi) | unsupported | OOM | 18002 | unsupported | – | 11881 |
| [`rife-4.25`](../models/interpolation.md#rife) | 169 | 119 | 106 | unsupported | 3588 | 2482 |
| [`rife-4.25-lite`](../models/interpolation.md#rife) | 145 | 91.0 | 80.0 | unsupported | 3576 | 2447 |
| [`rife-4.26`](../models/interpolation.md#rife) | 170 | 118 | 103 | unsupported | 3586 | 2479 |

Note: no Metal kernels for this family (card mps_kernels).
Note: original needs cupy (CUDA softsplat kernels), no CUDA on the Mac.

## Restoration

### Restoration, synthetic, 512x512

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp32 | kernels fp16 | kernels bf16 | peak memory (MiB, process footprint, fastest dtype): original | portable |
|---|---|---|---|---|---|---|---|---|
| [`big-lama`](../models/restoration.md#lama) | 334 | 241 | 214 | – | unsupported | – | 2096 | 1679 |
| [`codeformer`](../models/restoration.md#codeformer) | 274 | 259 | 195 | unsupported | unsupported | – | 3182 | 1886 |
| [`dat-2-x4`](../models/restoration.md#dat) | 89592 | 11525 | 9404 | – | unsupported | – | 13698 | 10600 |
| [`dat-light-x4`](../models/restoration.md#dat) | 3668 | 2992 | 2562 | – | unsupported | – | 6317 | 6851 |
| [`dat-x4`](../models/restoration.md#dat) | 18351 | 21047 | 10512 | – | unsupported | – | 13512 | 10620 |
| [`drct-l-x4`](../models/restoration.md#drct) | OOM | 16574 | 12431 | – | unsupported | – | – | 5367 |
| [`drct-x4`](../models/restoration.md#drct) | OOM | 8592 | 6277 | – | unsupported | – | – | 5688 |
| [`gfpgan-v1.4`](../models/restoration.md#gfpgan) | 172 | 152 | 137 | – | unsupported | – | 2871 | 1990 |
| [`hat-s-x4`](../models/restoration.md#hat) | OOM | 15070 | 13687 | – | unsupported | – | – | 13390 |
| [`hat-x4`](../models/restoration.md#hat) | OOM | 11505 | 8044 | – | unsupported | – | – | 6650 |
| [`nafnet-gopro`](../models/restoration.md#nafnet) | 645 | 409 | 368 | – | unsupported | – | 3634 | 1715 |
| [`nafnet-sidd`](../models/restoration.md#nafnet) | 802 | 423 | 442 | – | unsupported | – | 3427 | 3242 |
| [`real-hat-gan-x4`](../models/restoration.md#hat) | OOM | 11533 | 8199 | – | unsupported | – | – | 6177 |
| [`realesr-animevideov3`](../models/restoration.md#compact) | – | 94.9 | 70.5 | – | – | – | – | 1308 |
| [`realesr-general-wdn-x4v3`](../models/restoration.md#compact) | – | 178 | 132 | – | – | – | – | 1311 |
| [`realesr-general-x4v3`](../models/restoration.md#compact) | 176 | 178 | 132 | – | unsupported | – | 1302 | 1289 |
| [`realesrgan-x2plus`](../models/restoration.md#realesrgan) | 675 | 710 | 557 | – | unsupported | – | 1696 | 1464 |
| [`realesrgan-x4plus`](../models/restoration.md#realesrgan) | 2991 | 3022 | 2066 | – | unsupported | – | 4713 | 2466 |
| [`realesrgan-x4plus-anime-6b`](../models/restoration.md#realesrgan) | 938 | 987 | 690 | – | unsupported | – | 4517 | 2372 |
| [`realplksr-nomoswebphoto-x4`](../models/restoration.md#realplksr) | 1555 | 1527 | 1092 | – | unsupported | – | 1407 | 1368 |
| [`restormer-deblur`](../models/restoration.md#restormer) | 2395 | 989 | 990 | – | unsupported | – | 6858 | 4726 |
| [`restormer-derain`](../models/restoration.md#restormer) | 2382 | 995 | 988 | – | unsupported | – | 5863 | 3653 |
| [`restormer-sidd`](../models/restoration.md#restormer) | 2183 | 1112 | 1132 | – | unsupported | – | 5863 | 5777 |
| [`seedvr2-3b`](../models/restoration.md#seedvr2) | unsupported | unsupported | – | – | – | unsupported | – | – |
| [`seedvr2-7b`](../models/restoration.md#seedvr2) | unsupported | unsupported | – | – | – | unsupported | – | – |
| [`span-x2`](../models/restoration.md#span) | 115 | 100 | 74.0 | – | unsupported | – | 2391 | 1296 |
| [`span-x4`](../models/restoration.md#span) | 117 | 103 | 89.0 | – | unsupported | – | 2388 | 1296 |
| [`swin2sr-x2`](../models/restoration.md#swin2sr) | 14608 | 5731 | 4607 | – | unsupported | – | 5529 | 3495 |
| [`swin2sr-x4`](../models/restoration.md#swin2sr) | 12965 | 5793 | 4690 | – | unsupported | – | 7727 | 4581 |
| [`swin2sr-x4-real`](../models/restoration.md#swin2sr) | 13527 | 5894 | 4751 | – | unsupported | – | 7724 | 4576 |
| [`swinir-l-x4-real`](../models/restoration.md#swinir) | 16883 | 10185 | 7252 | – | unsupported | – | 10504 | 5594 |
| [`swinir-m-x2`](../models/restoration.md#swinir) | 8690 | 4760 | 3674 | – | unsupported | – | 5520 | 3492 |
| [`swinir-m-x4`](../models/restoration.md#swinir) | 8782 | 4808 | 3748 | – | unsupported | – | 7699 | 5086 |
| [`swinir-m-x4-real`](../models/restoration.md#swinir) | 8901 | 5045 | 3829 | – | unsupported | – | 7694 | 5059 |
| [`uvdoc`](../models/restoration.md#uvdoc) | – | 30.9 | 28.9 | – | unsupported | – | – | 374 |

Note: no Metal kernels for this family (card mps_kernels).
Note: the card has no kernels mode.
Note: no local original adapter for this family in tools/_original.py (the authors' code was not run on this Mac).
Note: the family is not validated on MPS (card mps_dtypes).

## Volume

### Volume, synthetic, 192x192

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|---|
| [`nnfoundation-vit`](../models/volume.md#nnfoundation) | unsupported | 21342 | 17636 | unsupported | 3817 |

Note: no local original adapter for this family in tools/_original.py (the authors' code was not run on this Mac).
Note: no Metal kernels for this family (card mps_kernels).

### Volume, synthetic, 200x200

| model | time (ms): original fp32 | portable fp32 | portable fp16 | kernels fp16 | peak memory (MiB, process footprint, fastest dtype): portable |
|---|---|---|---|---|---|
| [`nnfoundation-cnn`](../models/volume.md#nnfoundation) | unsupported | 3736 | 3302 | unsupported | 9195 |
| [`nninteractive`](../models/volume.md#nninteractive) | – | 3525 | – | unsupported | 11439 |
| [`totalsegmentator-total`](../models/volume.md#totalsegmentator) | unsupported | 27804 | 23070 | unsupported | 6058 |
| [`totalsegmentator-total-3mm`](../models/volume.md#totalsegmentator) | unsupported | 597 | 537 | unsupported | 3631 |
| [`totalsegmentator-total-6mm`](../models/volume.md#totalsegmentator) | – | 118 | 110 | unsupported | 1562 |
| [`totalsegmentator-v3-total`](../models/volume.md#totalsegmentator) | – | 40771 | 38295 | – | 7984 |
| [`totalsegmentator-v3-total-3mm`](../models/volume.md#totalsegmentator) | – | 1185 | 1130 | unsupported | 3756 |
| [`totalsegmentator-v3-total-6mm`](../models/volume.md#totalsegmentator) | – | 573 | 560 | unsupported | 1587 |
| [`totalsegmentator-v3-total-single`](../models/volume.md#totalsegmentator) | – | OOM | OOM | unsupported | – |
| [`totalsegmentator-v3-total-small`](../models/volume.md#totalsegmentator) | – | 42321 | 34866 | – | 8425 |
| [`totalsegmentator-v3-total-small-3mm`](../models/volume.md#totalsegmentator) | – | 869 | 866 | unsupported | 2700 |

Note: no local original adapter for this family in tools/_original.py (the authors' code was not run on this Mac).
Note: no Metal kernels for this family (card mps_kernels).
Note: no upstream adapter in tools/_original.py; original needs the nnU-Net/TotalSegmentator package (not in the Mac venv) and its 3D inference does not fit 16 GB here.
<!-- device:end -->

## Notes on `kernels`

These notes come from an earlier comparison at 384x1248 (not in the tables): `kernels` (float16; Metal ConvGRUs,
correlation / geometry lookups, cost volumes, warp costs, deformable sampling, window attention) against the fastest
validated `portable` dtype, each run in its own process (median of 5, peak footprint).

Most of the IGEV family's gain is the lookup (the portable one gathers from each pyramid level separately); the fused
ConvGRUs add about 5 % (Selective-IGEV and MoCha get the lookup only: a selective GRU and an LSTM). IGEV-Stereo
`portable` is validated in float32 only on MPS, hence its larger factor (as DEFOM-Stereo's: fused lookup and ConvGRUs
in float16). CFNet's gain is the warped volumes of its refinement stages built by one kernel (and 2.5 GB less memory);
HITNet's is the warp costs of its tile hypotheses, which `portable` builds from many small ops. FoundationStereo's
Metal geometry lookup gains little: its hourglass and transformer dominate. NMRF and BridgeDepth get their window
attention with relative-position embeddings as one kernel (2.5-4x faster than the float16 module); BridgeDepth's time is
mostly its ViT and alignment layers.

RAFT-Stereo `kernels` (Metal ConvGRU and correlation lookup, float16) against float16 `portable`, interleaved runs in
separate processes: 1.08x at 480x640, 1.12x at 992x1440, about 30 MiB less. Its convolutions already run near the M1
Pro's peak, so fusing the elementwise steps gains little.

Both modes, in every dtype, replace the transposed convolutions MPS runs slowly: a stride-2 one as one convolution per
output parity (four `conv2d` or eight `conv3d` calls; MPS has no float16 3-D kernel at all), a 2-D one whose kernel
equals its stride (ViT necks, DPT heads) as a 1 x 1 convolution and `pixel_shuffle`. End to end at 384x1248 that makes
CAS-GwcNet float16 2.3x, GwcNet 1.3x and PSMNet 1.15x faster, and Sapiens 1.9x at 1024x768.
