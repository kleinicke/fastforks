# fvm_conv tile rule (2026-12-04, RTX 5060 Ti 36 SMs, torch 2.14.1+cu130, eager kernels mode)

`conv_ops.tile_cfg` now picks the `conv_fused` tile config in Python (the C++ `pick` stays the fallback for C == 8 and padded K).
Every config it chooses tiles K by 32, so the summation order is unchanged and the outputs are bit-identical
(sweep: 567 shapes, all configs compared against each other; A/B: every output tensor `torch.equal`).

When K fits 128-wide tiles:
- cfg 8 (128x128, 3 stages) is used from 12 waves of 128x128 tiles on (the old rule used it from 1 wave);
- below that, cfg 7 (64x128) is used from 1.25 waves for 1x1 convs and 1.5 waves for larger kernels;
- otherwise cfg 2 (64x64, 5 stages).

## Sweep (sweep.py, sweep.log, shapes.jsonl; commit 8771fe26c)
Each unique conv call of 17 CNNs (refs.txt) was timed with every tile config.

| | sum of per-conv µs |
|---|---|
| old rule | 44387 |
| new rule | 42765 |
| per-shape oracle | 42266 |

A rule tuned only on the sweep (1.5 waves for all convs, `ab_v1.log`) regressed densenet121 by 1.9 % and resnet50 by 0.5 to 0.8 % end to end. The cause was 1x1 convs with long C running on cfg 2, so the 1x1 threshold became 1.25 waves.

## End-to-end A/B (ab.py over refs_ab.txt, ab.log; commit 27a168ef5 + this change)
- Method: base = `tile_cfg` patched to -1 (the library rule), new = this rule. Order base/new/base/new.
- GPU ms is the sum of kernel times in one torch.profiler call (min of 2 passes).
- Eager ms is wall time, the median of 7x5 calls in pass 2 (host-bound for most of these refs).

Command: `systemd-run --user --wait -p MemoryMax=12G scratch/kgap/q35.sh`, which runs `gpulock-low timeout 175 .venv/bin/python results/kgap_trt/fvm_tiles/ab.py REF H W B` per line.

| ref | input | GPU ms base | GPU ms new | change | eager ms base / new (pass 2) | peak alloc / reserved MB | outputs |
|---|---|---|---|---|---|---|---|
| rtdetrv2-l-coco | 1x800x1344 | 4.949 | 4.697 | -5.1 % | 11.40 / 11.47 | 185 / 224 -> 185 / 224 | equal |
| rtdetrv2-s-coco | 1x800x1344 | 2.677 | 2.570 | -4.0 % | 7.94 / 8.01 | 128 / 168 -> 128 / 168 | equal |
| rtdetrv2-x-coco | 1x800x1344 | 7.575 | 6.956 | -8.2 % | 12.99 / 13.20 | 250 / 292 -> 250 / 292 | equal |
| detr-r50-coco | 1x800x1344 | 5.772 | 5.781 | +0.2 % | 8.63 / 8.66 | 213 / 290 -> 213 / 290 | equal |
| faster-rcnn-r50-fpn-3x-coco | 1x800x1344 | 11.905 | 11.913 | +0.1 % | 13.67 / 13.68 | 346 / 426 -> 346 / 426 | equal |
| resnet50.tv2_in1k | 1x224x224 | 0.630 | 0.618 | -1.9 % | 2.03 / 2.08 | 87 / 102 -> 87 / 102 | equal |
| resnet18.tv_in1k | 1x224x224 | 0.267 | 0.266 | -0.4 % | 1.08 / 1.09 | 59 / 88 -> 59 / 88 | equal |
| regnety_160.tv2_in1k | 1x224x224 | 1.678 | 1.628 | -3.0 % | 4.39 / 4.45 | 206 / 318 -> 206 / 318 | equal |
| efficientnet_b0.tv_in1k | 1x224x224 | 0.563 | 0.564 | +0.2 % | 3.95 / 4.03 | 48 / 72 -> 48 / 72 | equal |
| vgg16.tv_in1k | 1x224x224 | 1.313 | 1.236 | -5.9 % | 1.38 / 1.31 | 310 / 636 -> 310 / 636 | equal |
| densenet121.tv_in1k | 1x224x224 | 1.079 | 1.080 | +0.1 % | 6.00 / 6.19 | 53 / 86 -> 53 / 86 | equal |
| inception_v3.tv_in1k | 1x299x299 | 1.074 | 1.072 | -0.2 % | 3.67 / 3.73 | 120 / 160 -> 120 / 160 | equal |
| hrnet-w32 | 1x256x192 | 2.454 | 2.445 | -0.4 % | 11.04 / 11.21 | 61 / 108 -> 61 / 108 | equal |
| rtmpose-m | 1x256x192 | 0.687 | 0.686 | -0.1 % | 4.04 / 4.08 | 62 / 110 -> 62 / 110 | equal |
| rtmdet-l-coco | 1x640x640 | 4.323 | 4.172 | -3.5 % | 6.71 / 6.83 | 158 / 306 -> 158 / 306 | equal |
| yolox-l | 1x640x640 | 3.927 | 3.744 | -4.7 % | 5.89 / 6.04 | 149 / 262 -> 143 / 262 | equal |
| rtmo-l | 1x640x640 | 6.299 | 6.178 | -1.9 % | 9.89 / 9.96 | 165 / 194 -> 165 / 194 | equal |
| resnet50.tv2_in1k | 8x224x224 | 0.632 | 0.619 | -2.1 % | 2.04 / 2.08 | 87 / 102 -> 87 / 102 | equal |
| detr-r101-coco | 1x800x1344 | 8.550 | 8.484 | -0.8 % | 9.78 / 9.87 | 250 / 326 -> 250 / 326 | equal |
| mask-rcnn-r50-fpn-3x-coco | 1x800x1344 | 12.741 | 12.723 | -0.1 % | 15.34 / 15.33 | 357 / 446 -> 361 / 446 | equal |
| rtdetrv2-m-coco | 1x800x1344 | 3.447 | 3.277 | -4.9 % | 9.38 / 9.46 | 154 / 196 -> 154 / 196 | equal |
| dfine-l-coco | 1x800x1344 | 5.490 | 5.487 | -0.1 % | 19.02 / 19.01 | 157 / 186 -> 157 / 186 | equal |

## Tests (tests.log)
- The fuzz test `tests/test_kernel_fuzz.py -k fvm_conv` passes (13 tests), including the new `test_fvm_conv_tile_rule_is_bit_exact`.
- 13 GPU goldens with `kernels@1` pass without re-recording: rtdetrv2-l/s/x, detr-r50, faster-rcnn, rtmdet-l, yolox-l, hrnet-w32, rtmo-l, vgg16, regnety_160, resnet50 and densenet121.
