# Benchmarks

`kernels` (our CUDA kernels) against `portable` (plain PyTorch, each model's tested precision) and the original authors'
code. One RTX 5060 Ti 16 GB, torch 2.14.1+cu130, CUDA 12.8 kernels (13.0 for four stereo families), cuDNN 9.24. Stereo and depth rows use real images
(KITTI 2015 `000000_10`, Middlebury `Motorcycle`) as uint8 CUDA tensors with default options; other tasks use a synthetic
input at the task's default size. Speeds are medians of warm runs (5 for most rows; each row's protocol is in `docs/data/speed.jsonl`); peak memory is torch's peak allocated / reserved GPU MiB (CUDA, weights included) over the first and the timed calls,
with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. With PyTorch's default setting a process reserves more, up to 1.8x for some models; the driver takes another 170 MB or so per process. `fastforks bench MODEL --size HxW` measures your GPU (it uses 10 runs).

Sizes are written height x width everywhere (`375x1242`, as in `fastforks bench --size`).

To choose a model, use the [overview](overview.md): one standard size per task, generated from the same data. The tables
below give one table per task and scene (each model at the standard size, or its own input where it has no other;
the model pages list every measured size), the startup times and, at the end, the same models at fixed sizes up to 12 MP.

Accuracy matches the original code. On ETH3D and Middlebury (the "Measured" tables on the model pages) both modes
stay within 0.15 bad-% / 0.025 EPE of the original with the same checkpoint for AANet, AANet+, IGEV,
Selective-IGEV, LiteAnyStereo V2 M/H, DEFOM, FoundationStereo-L and CREStereo. S2M2 is better (up to 1 bad-% lower)
because our port uses the cost-volume lookup convention the released weights were trained with.

The accuracy columns on the model pages check parity (original code vs portable vs kernels) on public images; they are not a
ranking. Variants trained or fine-tuned on ETH3D / Middlebury are marked `†` in those columns (`?` where the training data
is not stated); to rank models use the official Middlebury and ETH3D test-set leaderboards.

## Modes, states and devices

These terms apply to every device:

- Modes: `original` = the authors' code with the same checkpoint (fp32 and the authors' own fp16 option, else
  `torch.autocast`), `portable` = fastforks in plain PyTorch, `kernels` = fastforks with its own kernels (CUDA, or Metal on
  Apple silicon). Every time column names its dtype or its original precision.
- Timing: median of warm, synchronised calls after warm-up, one model at a time. Startup (load, first call) is
  listed separately.
- Memory is recorded as one of two kinds, never compared with each other: peak torch memory (allocated / reserved,
  CUDA and ROCm) or the peak process footprint (Apple silicon, where weights and activations share the system memory). A TensorRT engine allocates outside torch: its peak (allocated / reserved) is the engine's device
  memory plus torch's own peak (allocated / reserved) of the same run.
- Speed-ups name their baseline (`vs original`, `vs portable`, `vs fastest portable`). When a baseline is missing the
  cell stays empty; another baseline is not used in its place.
- States: `unsupported` = the card does not offer that mode or dtype on this backend, `failed` = it ran and raised,
  `OOM` = out of memory, `–` = not tested.
- The reference device is the RTX 5060 Ti below: its rows are the regression floor (`tests/test_speed_floor.py`).
  Every other device is a survey with its own page; no floor is kept for it. Adding a device:
  "Devices" in `docs/data/README.md`.

<!-- devices:begin (tools/gen_docs.py, from docs/data/devices.toml and docs/data/speed*) -->

## Other devices

- [Apple M1 Pro 16 GB](devices/apple-m1-pro-16gb.md) (mps): 663 models, 2484 rows, measured 2026-11-06 to 2026-12-27.
- [Apple M1 Pro 16 GB (MLX, fp16)](devices/apple-m1-pro-mlx-16gb.md) (mlx): 663 models, 2007 rows, measured 2026-11-19 to 2026-12-27.
- [NVIDIA L4](devices/l4-22gb.md) (cuda): 577 models, 1154 rows, measured 2026-11-07 to 2026-11-29.
- [NVIDIA L40S](devices/l40s-44gb.md) (cuda): 577 models, 1154 rows, measured 2026-11-07 to 2026-11-30.
- [NVIDIA A10](devices/a10-22gb.md) (cuda): 577 models, 1154 rows, measured 2026-11-07 to 2026-11-30.
- [NVIDIA A100-SXM4-40GB](devices/a100-sxm4-40gb.md) (cuda): 116 models, 232 rows, measured 2026-11-07 to 2026-11-08.
- [NVIDIA RTX PRO 6000](devices/rtx-pro-6000-96gb.md) (cuda): 173 models, 346 rows, measured 2026-11-08 to 2026-11-08.
- [Jetson Orin Nano Super 8 GB](devices/jetson-orin-nano-super-8gb.md) (cuda): 662 models, 1324 rows, measured 2026-12-15 to 2027-01-01.

### Across devices

Each task at its standard input (the overview's). A cell is the fastest validated fastforks mode on that device (`portable` or `kernels`, time and dtype), or why there is none; a row needs a survey device measured at that input. Cells compare only rows of the same input and protocol (`warm-median`: median of warm, synchronised calls after warm-up (at least 5; 2 for calls over 2 s on surveys)); no speed-up is derived across devices, as the modes and dtypes differ. – = not measured at this input.

#### Stereo, 994x1482

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`aanet-plus-sceneflow`](models/stereo.md#aanet) | – | 818 ms · kernels fp16 | 680 ms · portable fp16 | 111 ms · kernels fp16 | 46.0 ms · kernels fp16 | 97.6 ms · kernels fp16 | 50.8 ms · kernels fp16 | 22.1 ms · kernels fp16 | 342 ms · kernels fp16 |
| [`aanet-sceneflow`](models/stereo.md#aanet) | – | 631 ms · kernels fp16 | 503 ms · portable fp16 | 140 ms · kernels fp16 | 44.7 ms · kernels fp16 | 105 ms · kernels fp16 | 49.6 ms · kernels fp16 | 20.9 ms · kernels fp16 | 314 ms · kernels fp16 |
| [`bridgedepth-rvc-pretrain`](models/stereo.md#bridgedepth) | – | 3756 ms · kernels fp16 | 3022 ms · portable fp16 | 449 ms · kernels fp16 | 120 ms · kernels fp16 | 336 ms · kernels fp16 | 143 ms · kernels fp16 | 68.8 ms · kernels fp16 | 1526 ms · kernels fp16 |
| [`bridgedepth-sf`](models/stereo.md#bridgedepth) | – | 3603 ms · kernels fp16 | 3088 ms · portable fp16 | 430 ms · kernels fp16 | 122 ms · kernels fp16 | 333 ms · kernels fp16 | 141 ms · kernels fp16 | 68.8 ms · kernels fp16 | 1489 ms · kernels fp16 |
| [`c-fast-foundationstereo`](models/stereo.md#c_foundationstereo) | 135 ms · kernels fp16 | 2472 ms · portable fp16 | 2486 ms · portable fp16 | 208 ms · kernels fp16 | 72.2 ms · kernels fp16 | 169 ms · kernels fp16 | 85.1 ms · kernels fp16 | 37.3 ms · kernels fp16 | 905 ms · kernels fp16 |
| [`c-foundationstereo-s`](models/stereo.md#c_foundationstereo) | – | 23526 ms · portable fp16 | 16249 ms · portable fp16 | 1908 ms · kernels fp16 | 551 ms · kernels fp16 | 1537 ms · kernels fp16 | 668 ms · kernels fp16 | 319 ms · kernels fp16 | 9314 ms · kernels fp16 |
| [`cas-gwcnet-c-sceneflow`](models/stereo.md#cas_gwcnet) | – | 2232 ms · portable fp16 | 2039 ms · portable fp16 | 273 ms · kernels fp16 | 74.5 ms · kernels fp16 | 193 ms · kernels fp16 | 87.9 ms · kernels fp16 | 46.7 ms · kernels fp16 | 894 ms · kernels fp16 |
| [`cas-gwcnet-gc-sceneflow`](models/stereo.md#cas_gwcnet) | 358 ms · kernels fp16 | 2731 ms · portable fp16 | 2557 ms · portable fp16 | 500 ms · kernels fp16 | 159 ms · kernels fp16 | 345 ms · kernels fp16 | 136 ms · kernels fp16 | 78.8 ms · kernels fp16 | 1052 ms · kernels fp16 |
| [`cfnet-sceneflow`](models/stereo.md#cfnet) | – | 2206 ms · kernels fp16 | 2085 ms · portable fp16 | 484 ms · kernels fp16 | 152 ms · kernels fp16 | 432 ms · kernels fp16 | 145 ms · kernels fp16 | 76.4 ms · kernels fp16 | 787 ms · kernels fp16 |
| [`crestereo-eth3d`](models/stereo.md#crestereo) | – | 3330 ms · kernels fp16 | 2843 ms · kernels fp16 | 318 ms · kernels fp16 | 102 ms · kernels fp16 | 255 ms · kernels fp16 | 108 ms · kernels fp16 | 60.9 ms · kernels fp16 | 1593 ms · kernels fp16 |
| [`defom-stereo-vitl-sceneflow`](models/stereo.md#defom_stereo) | 659 ms · kernels fp16 | 8224 ms · kernels fp16 | 7907 ms · portable fp16 | 921 ms · kernels fp16 | 271 ms · kernels fp16 | 689 ms · kernels fp16 | 248 ms · kernels fp16 | 146 ms · kernels fp16 | 4118 ms · kernels fp16 |
| [`dlnr-middlebury`](models/stereo.md#dlnr) | 398 ms · portable fp16 | 2143 ms · portable fp16 | 1694 ms · portable fp16 | 317 ms · kernels fp16 | 95.0 ms · kernels fp16 | 223 ms · kernels fp16 | – | 48.6 ms · kernels fp16 | 1312 ms · kernels fp16 |
| [`dlnr-sceneflow`](models/stereo.md#dlnr) | – | 2195 ms · portable fp16 | 1692 ms · portable fp16 | 293 ms · kernels fp16 | 94.6 ms · kernels fp16 | 224 ms · kernels fp16 | 95.4 ms · kernels fp16 | 48.6 ms · kernels fp16 | 1312 ms · kernels fp16 |
| [`fast-acvnet-generalization`](models/stereo.md#fast_acvnet) | – | 410 ms · portable fp16 | 348 ms · portable fp16 | 51.7 ms · kernels fp16 | 19.2 ms · kernels fp16 | 43.6 ms · kernels fp16 | 21.5 ms · kernels fp16 | 9.33 ms · kernels fp16 | 136 ms · kernels fp16 |
| [`fast-acvnet-kitti12`](models/stereo.md#fast_acvnet) | – | 397 ms · portable fp16 | 343 ms · portable fp16 | 50.9 ms · kernels fp16 | 17.5 ms · kernels fp16 | 42.3 ms · kernels fp16 | – | 9.58 ms · kernels fp16 | 136 ms · kernels fp16 |
| [`fast-acvnet-kitti15`](models/stereo.md#fast_acvnet) | – | 397 ms · portable fp16 | 344 ms · portable fp16 | 51.1 ms · kernels fp16 | 18.2 ms · kernels fp16 | 42.2 ms · kernels fp16 | – | 9.34 ms · kernels fp16 | 136 ms · kernels fp16 |
| [`fast-acvnet-plus-generalization`](models/stereo.md#fast_acvnet) | – | 409 ms · portable fp16 | 425 ms · portable fp16 | 61.2 ms · kernels fp16 | 19.2 ms · kernels fp16 | 49.1 ms · kernels fp16 | – | 11.7 ms · kernels fp16 | 157 ms · kernels fp16 |
| [`fast-acvnet-plus-kitti12`](models/stereo.md#fast_acvnet) | – | 405 ms · portable fp16 | 422 ms · portable fp16 | 61.3 ms · kernels fp16 | 19.9 ms · kernels fp16 | 49.4 ms · kernels fp16 | – | 11.5 ms · kernels fp16 | 157 ms · kernels fp16 |
| [`fast-acvnet-plus-kitti15`](models/stereo.md#fast_acvnet) | – | 428 ms · portable fp16 | 428 ms · portable fp16 | 61.8 ms · kernels fp16 | 19.3 ms · kernels fp16 | 49.5 ms · kernels fp16 | – | 11.6 ms · kernels fp16 | 157 ms · kernels fp16 |
| [`fast-acvnet-plus-sceneflow`](models/stereo.md#fast_acvnet) | – | 401 ms · portable fp16 | 420 ms · portable fp16 | 62.8 ms · kernels fp16 | 20.3 ms · kernels fp16 | 51.2 ms · kernels fp16 | 28.7 ms · kernels fp16 | 11.8 ms · kernels fp16 | 157 ms · kernels fp16 |
| [`fast-acvnet-sceneflow`](models/stereo.md#fast_acvnet) | – | 396 ms · portable fp16 | 379 ms · portable fp16 | 51.6 ms · kernels fp16 | 17.5 ms · kernels fp16 | 42.1 ms · kernels fp16 | – | 9.55 ms · kernels fp16 | 136 ms · kernels fp16 |
| [`fast-foundationstereo`](models/stereo.md#c_foundationstereo) | 135 ms · kernels fp16 | 2477 ms · portable fp16 | 2472 ms · portable fp16 | 201 ms · kernels fp16 | 70.2 ms · kernels fp16 | 170 ms · kernels fp16 | 85.3 ms · kernels fp16 | 36.8 ms · kernels fp16 | 904 ms · kernels fp16 |
| [`foundationstereo-vit-l`](models/stereo.md#foundationstereo) | – | 24480 ms · kernels fp16 | 19337 ms · portable fp16 | 2035 ms · kernels fp16 | 605 ms · kernels fp16 | 1674 ms · kernels fp16 | 680 ms · kernels fp16 | 337 ms · kernels fp16 | 10070 ms · kernels fp16 |
| [`foundationstereo-vit-s`](models/stereo.md#foundationstereo) | – | 19059 ms · portable fp16 | 14885 ms · portable fp16 | 1713 ms · kernels fp16 | 487 ms · kernels fp16 | 1369 ms · kernels fp16 | 561 ms · kernels fp16 | 270 ms · kernels fp16 | 8076 ms · kernels fp16 |
| [`great-igev-eth3d`](models/stereo.md#great_igev) | 393 ms · kernels fp16 | 9113 ms · portable fp32 | 4749 ms · portable fp16 | 591 ms · kernels fp16 | 177 ms · kernels fp16 | 474 ms · kernels fp16 | – | 97.2 ms · kernels fp16 | 2578 ms · kernels fp16 |
| [`great-igev-kitti`](models/stereo.md#great_igev) | 393 ms · kernels fp16 | 9634 ms · kernels fp16 | 4743 ms · portable fp16 | 600 ms · kernels fp16 | 177 ms · kernels fp16 | 473 ms · kernels fp16 | – | 97.4 ms · kernels fp16 | 2578 ms · kernels fp16 |
| [`great-igev-middlebury`](models/stereo.md#great_igev) | 1785 ms · portable fp16 | 15640 ms · portable fp32 | 8934 ms · portable fp16 | 852 ms · kernels fp16 | 247 ms · kernels fp16 | 716 ms · kernels fp16 | – | 143 ms · kernels fp16 | 3564 ms · kernels fp16 |
| [`great-igev-sceneflow`](models/stereo.md#great_igev) | 393 ms · kernels fp16 | 9090 ms · portable fp16 | 4740 ms · portable fp16 | 579 ms · kernels fp16 | 176 ms · kernels fp16 | 477 ms · kernels fp16 | 196 ms · kernels fp16 | 98.3 ms · kernels fp16 | 2578 ms · kernels fp16 |
| [`gwcnet-g-sceneflow`](models/stereo.md#gwcnet) | – | 2378 ms · portable fp16 | 1524 ms · portable fp16 | 296 ms · kernels fp16 | 88.5 ms · kernels fp16 | 199 ms · kernels fp16 | – | 50.5 ms · kernels fp16 | 712 ms · kernels fp16 |
| [`gwcnet-gc-sceneflow`](models/stereo.md#gwcnet) | 257 ms · kernels fp16 | 2759 ms · portable fp16 | 1773 ms · portable fp16 | 342 ms · kernels fp16 | 109 ms · kernels fp16 | 244 ms · kernels fp16 | 97.7 ms · kernels fp16 | 56.7 ms · kernels fp16 | 759 ms · kernels fp16 |
| [`hitnet-eth3d`](models/stereo.md#hitnet) | – | 144 ms · kernels fp16 | 130 ms · portable fp16 | 31.4 ms · kernels fp16 | 11.0 ms · kernels fp16 | 28.3 ms · kernels fp16 | 16.9 ms · kernels fp16 | 6.22 ms · kernels fp16 | 172 ms · kernels fp16 |
| [`hitnet-middlebury-d400`](models/stereo.md#hitnet) | – | 459 ms · kernels fp16 | 436 ms · portable fp16 | 260 ms · portable fp16 | 85.7 ms · portable fp16 | 162 ms · portable fp16 | – | 14.3 ms · kernels fp16 | 343 ms · kernels fp16 |
| [`igev-plusplus-eth3d`](models/stereo.md#igev_plusplus) | – | 6139 ms · kernels fp16 | 5446 ms · portable fp16 | 559 ms · kernels fp16 | 173 ms · kernels fp16 | 457 ms · kernels fp16 | – | 104 ms · kernels fp16 | 2636 ms · kernels fp16 |
| [`igev-plusplus-kitti12`](models/stereo.md#igev_plusplus) | – | 5582 ms · kernels fp16 | 5475 ms · portable fp16 | 569 ms · kernels fp16 | 175 ms · kernels fp16 | 460 ms · kernels fp16 | – | 104 ms · kernels fp16 | 2637 ms · kernels fp16 |
| [`igev-plusplus-kitti15`](models/stereo.md#igev_plusplus) | – | 6125 ms · kernels fp16 | 5692 ms · portable fp16 | 569 ms · kernels fp16 | 178 ms · kernels fp16 | 462 ms · kernels fp16 | – | 104 ms · kernels fp16 | 2636 ms · kernels fp16 |
| [`igev-plusplus-middlebury`](models/stereo.md#igev_plusplus) | – | 5571 ms · kernels fp16 | 5641 ms · portable fp16 | 565 ms · kernels fp16 | 174 ms · kernels fp16 | 461 ms · kernels fp16 | – | 104 ms · kernels fp16 | 2634 ms · kernels fp16 |
| [`igev-plusplus-sceneflow`](models/stereo.md#igev_plusplus) | – | 6135 ms · kernels fp16 | 5421 ms · kernels fp16 | 547 ms · kernels fp16 | 177 ms · kernels fp16 | 463 ms · kernels fp16 | 186 ms · kernels fp16 | 104 ms · kernels fp16 | 2635 ms · kernels fp16 |
| [`igev-stereo-eth3d`](models/stereo.md#igev_stereo) | – | 3998 ms · kernels fp16 | 3323 ms · portable fp16 | 439 ms · kernels fp16 | 130 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.6 ms · kernels fp16 | 1965 ms · kernels fp16 |
| [`igev-stereo-kitti12`](models/stereo.md#igev_stereo) | – | 4006 ms · kernels fp16 | 3319 ms · portable fp16 | 438 ms · kernels fp16 | 129 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.2 ms · kernels fp16 | 1964 ms · kernels fp16 |
| [`igev-stereo-kitti15`](models/stereo.md#igev_stereo) | – | 4008 ms · kernels fp16 | 3277 ms · portable fp16 | 444 ms · kernels fp16 | 130 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.3 ms · kernels fp16 | 1963 ms · kernels fp16 |
| [`igev-stereo-middlebury`](models/stereo.md#igev_stereo) | – | 4007 ms · kernels fp16 | 3284 ms · portable fp16 | 435 ms · kernels fp16 | 130 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.6 ms · kernels fp16 | 1964 ms · kernels fp16 |
| [`igev-stereo-sceneflow`](models/stereo.md#igev_stereo) | – | 4001 ms · kernels fp16 | 3328 ms · portable fp16 | 430 ms · kernels fp16 | 134 ms · kernels fp16 | 349 ms · kernels fp16 | 137 ms · kernels fp16 | 72.6 ms · kernels fp16 | 1964 ms · kernels fp16 |
| [`las2-h`](models/stereo.md#las2) | – | 588 ms · portable fp16 | 451 ms · portable fp16 | 77.0 ms · kernels fp16 | 36.3 ms · kernels fp16 | 65.1 ms · kernels fp16 | 38.3 ms · kernels fp16 | 15.5 ms · kernels fp16 | 283 ms · kernels fp16 |
| [`las2-l`](models/stereo.md#las2) | 29.9 ms · kernels fp16 | 426 ms · portable fp16 | 277 ms · portable fp16 | 39.2 ms · kernels fp16 | 10.7 ms · kernels fp16 | 35.0 ms · kernels fp16 | – | 8.96 ms · kernels fp16 | 182 ms · kernels fp16 |
| [`las2-m`](models/stereo.md#las2) | 18.3 ms · kernels fp16 | 232 ms · portable fp16 | 160 ms · portable fp16 | 20.5 ms · kernels fp16 | 6.26 ms · kernels fp16 | 20.4 ms · kernels fp16 | – | 6.91 ms · kernels fp16 | 100 ms · kernels fp16 |
| [`las2-s`](models/stereo.md#las2) | – | 123 ms · kernels fp16 | 119 ms · portable fp16 | 23.0 ms · kernels fp16 | 15.3 ms · kernels fp16 | 16.9 ms · kernels fp16 | 15.7 ms · kernels fp16 | 4.99 ms · kernels fp16 | 74.5 ms · kernels fp16 |
| [`mocha-v1-sceneflow`](models/stereo.md#mocha_stereo) | – | 6693 ms · kernels fp16 | 5064 ms · portable fp16 | 631 ms · kernels fp16 | 224 ms · kernels fp16 | 527 ms · kernels fp16 | 227 ms · kernels fp16 | 116 ms · kernels fp16 | 3067 ms · kernels fp16 |
| [`mocha-v2-sceneflow`](models/stereo.md#mocha_stereo) | – | 6501 ms · kernels fp16 | 4964 ms · portable fp16 | 655 ms · kernels fp16 | 233 ms · kernels fp16 | 516 ms · kernels fp16 | – | 115 ms · kernels fp16 | 3020 ms · kernels fp16 |
| [`monster-mix-all`](models/stereo.md#monster) | – | 9646 ms · kernels fp16 | 8394 ms · portable fp16 | 947 ms · kernels fp16 | 285 ms · kernels fp16 | 758 ms · kernels fp16 | – | 164 ms · kernels fp16 | 4571 ms · kernels fp16 |
| [`monster-plusplus-mix-all`](models/stereo.md#monster_plusplus) | – | 10202 ms · kernels fp16 | 8824 ms · portable fp16 | 949 ms · kernels fp16 | 288 ms · kernels fp16 | 792 ms · kernels fp16 | 289 ms · kernels fp16 | 167 ms · kernels fp16 | 4648 ms · kernels fp16 |
| [`monster-sceneflow`](models/stereo.md#monster) | – | 9642 ms · kernels fp16 | 8390 ms · portable fp16 | 951 ms · kernels fp16 | 287 ms · kernels fp16 | 783 ms · kernels fp16 | 286 ms · kernels fp16 | 164 ms · kernels fp16 | 4566 ms · kernels fp16 |
| [`nmrf-sceneflow`](models/stereo.md#nmrf) | – | 1180 ms · kernels fp16 | 1121 ms · portable fp16 | 239 ms · kernels fp16 | 64.6 ms · kernels fp16 | 173 ms · kernels fp16 | 84.4 ms · kernels fp16 | 37.7 ms · kernels fp16 | 615 ms · kernels fp16 |
| [`psmnet-sceneflow`](models/stereo.md#psmnet) | – | 2022 ms · portable fp16 | 1799 ms · portable fp16 | 290 ms · kernels fp16 | 90.6 ms · kernels fp16 | 218 ms · kernels fp16 | 91.3 ms · kernels fp16 | 48.9 ms · kernels fp16 | 804 ms · kernels fp16 |
| [`raft-stereo-eth3d`](models/stereo.md#raft_stereo) | 273 ms · kernels fp16 | 3638 ms · kernels fp16 | 2361 ms · kernels fp16 | 444 ms · kernels fp16 | 121 ms · kernels fp16 | 634 ms · portable fp16 | – | 63.6 ms · kernels fp16 | 2026 ms · kernels fp16 |
| [`raft-stereo-middlebury`](models/stereo.md#raft_stereo) | 273 ms · kernels fp16 | 3634 ms · kernels fp16 | 2370 ms · kernels fp16 | 416 ms · kernels fp16 | 121 ms · kernels fp16 | 313 ms · kernels fp16 | 110 ms · kernels fp16 | 63.6 ms · kernels fp16 | 2025 ms · kernels fp16 |
| [`raft-stereo-sceneflow`](models/stereo.md#raft_stereo) | 273 ms · kernels fp16 | 3637 ms · kernels fp16 | 2361 ms · kernels fp16 | 444 ms · kernels fp16 | 122 ms · kernels fp16 | 314 ms · kernels fp16 | – | 63.6 ms · kernels fp16 | 2025 ms · kernels fp16 |
| [`rt-monster-plusplus-mix-all`](models/stereo.md#rt_monster_plusplus) | – | 612 ms · portable fp16 | 609 ms · portable fp16 | 125 ms · kernels fp16 | 48.3 ms · portable fp16 | 105 ms · kernels fp16 | 49.4 ms · portable fp16 | 23.6 ms · kernels fp16 | 255 ms · kernels fp16 |
| [`s2m2-l`](models/stereo.md#s2m2) | – | 6590 ms · portable fp16 | 4392 ms · portable fp16 | 579 ms · kernels fp16 | 371 ms · portable fp16 | 806 ms · portable fp16 | – | 91.7 ms · kernels fp16 | 2482 ms · kernels fp16 |
| [`s2m2-m`](models/stereo.md#s2m2) | – | 3620 ms · portable fp16 | 2663 ms · portable fp16 | 379 ms · kernels fp16 | 103 ms · kernels fp16 | 275 ms · kernels fp16 | – | 61.1 ms · kernels fp16 | 1571 ms · kernels fp16 |
| [`s2m2-s`](models/stereo.md#s2m2) | – | 1606 ms · portable fp16 | 1441 ms · portable fp16 | 163 ms · kernels fp16 | 56.8 ms · kernels fp16 | 137 ms · kernels fp16 | 62.4 ms · kernels fp16 | 29.0 ms · kernels fp16 | 731 ms · kernels fp16 |
| [`s2m2-xl`](models/stereo.md#s2m2) | – | 13398 ms · portable fp16 | 8179 ms · portable fp16 | 1152 ms · kernels fp16 | 310 ms · kernels fp16 | 822 ms · kernels fp16 | 312 ms · kernels fp16 | 168 ms · kernels fp16 | 4831 ms · kernels fp16 |
| [`selective-igev-eth3d-finetune`](models/stereo.md#selective_igev) | – | 5708 ms · kernels fp16 | 3751 ms · kernels fp16 | 533 ms · kernels fp16 | 159 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.3 ms · kernels fp16 | 2265 ms · kernels fp16 |
| [`selective-igev-eth3d-train`](models/stereo.md#selective_igev) | – | 5579 ms · kernels fp16 | 3876 ms · portable fp16 | 526 ms · kernels fp16 | 161 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.3 ms · kernels fp16 | 2264 ms · kernels fp16 |
| [`selective-igev-kitti12`](models/stereo.md#selective_igev) | – | 5587 ms · kernels fp16 | 3768 ms · kernels fp16 | 529 ms · kernels fp16 | 161 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.2 ms · kernels fp16 | 2264 ms · kernels fp16 |
| [`selective-igev-kitti15`](models/stereo.md#selective_igev) | – | 5567 ms · kernels fp16 | 3775 ms · kernels fp16 | 528 ms · kernels fp16 | 161 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.1 ms · kernels fp16 | 2264 ms · kernels fp16 |
| [`selective-igev-middlebury-finetune`](models/stereo.md#selective_igev) | – | 5978 ms · kernels fp16 | 3778 ms · portable fp16 | 527 ms · kernels fp16 | 164 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.4 ms · kernels fp16 | 2264 ms · kernels fp16 |
| [`selective-igev-middlebury-train`](models/stereo.md#selective_igev) | – | 5567 ms · kernels fp16 | 3930 ms · kernels fp16 | 530 ms · kernels fp16 | 166 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.2 ms · kernels fp16 | 2264 ms · kernels fp16 |
| [`selective-igev-sceneflow`](models/stereo.md#selective_igev) | – | 5578 ms · kernels fp16 | 3770 ms · portable fp16 | 515 ms · kernels fp16 | 163 ms · kernels fp16 | 410 ms · kernels fp16 | 168 ms · kernels fp16 | 89.2 ms · kernels fp16 | 2264 ms · kernels fp16 |
| [`waft-stereo-b`](models/stereo.md#waft_stereo) | 1137 ms · portable fp16 | 11022 ms · portable fp32 | 3552 ms · portable fp16 | 574 ms · kernels fp16 | 146 ms · kernels fp16 | 422 ms · kernels fp16 | 173 ms · kernels fp16 | 85.7 ms · kernels fp16 | 1760 ms · kernels fp16 |
| [`waft-stereo-s`](models/stereo.md#waft_stereo) | – | 3236 ms · portable fp32 | 2403 ms · portable fp16 | 358 ms · kernels fp16 | 100 ms · kernels fp16 | 283 ms · kernels fp16 | 125 ms · kernels fp16 | 60.1 ms · kernels fp16 | 1212 ms · kernels fp16 |

#### Depth, 994x1482

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`any2full-b`](models/depth.md#any2full) | – | 268 ms · portable fp16 | 274 ms · portable fp16 | 24.9 ms · kernels fp16 | 8.07 ms · kernels fp16 | 21.3 ms · kernels fp16 | – | – | 116 ms · kernels fp16 |
| [`any2full-l`](models/depth.md#any2full) | – | 752 ms · portable fp16 | 746 ms · portable fp16 | 60.4 ms · kernels fp16 | 18.5 ms · kernels fp16 | 51.2 ms · kernels fp16 | – | – | 303 ms · kernels fp16 |
| [`any2full-s`](models/depth.md#any2full) | – | 118 ms · portable fp16 | 121 ms · portable fp16 | 10.4 ms · kernels fp16 | 4.39 ms · kernels fp16 | 9.61 ms · kernels fp16 | – | – | 50.8 ms · kernels fp16 |
| [`da3-base`](models/depth.md#depth_anything_3) | – | 123 ms · portable fp16 | 104 ms · portable fp16 | – | – | – | – | – | 40.9 ms · kernels fp16 |
| [`da3-giant-1.1`](models/depth.md#depth_anything_3) | 44.2 ms · kernels fp16 | 759 ms · portable fp16 | 607 ms · portable fp16 | 63.2 ms · kernels fp16 | 22.5 ms · kernels fp16 | 60.1 ms · kernels fp16 | 25.0 ms · kernels fp16 | 14.2 ms · kernels fp16 | 301 ms · kernels fp16 |
| [`da3-large-1.1`](models/depth.md#depth_anything_3) | 17.1 ms · kernels fp16 | 318 ms · portable fp16 | 261 ms · portable fp16 | 22.4 ms · kernels fp16 | 8.49 ms · kernels fp16 | 21.1 ms · kernels fp16 | – | 6.59 ms · kernels fp16 | 112 ms · kernels fp16 |
| [`da3-small`](models/depth.md#depth_anything_3) | – | 64.5 ms · portable fp16 | 57.8 ms · portable fp16 | – | – | – | – | – | 19.1 ms · kernels fp16 |
| [`da3metric-large`](models/depth.md#depth_anything_3) | 14.7 ms · kernels fp16 | 266 ms · portable fp16 | 243 ms · portable fp16 | 19.5 ms · kernels fp16 | 7.78 ms · kernels fp16 | 18.6 ms · kernels fp16 | – | 6.04 ms · kernels fp16 | 104 ms · kernels fp16 |
| [`da3mono-large`](models/depth.md#depth_anything_3) | 14.6 ms · kernels fp16 | 265 ms · portable fp16 | 242 ms · portable fp16 | 19.2 ms · kernels fp16 | 7.66 ms · kernels fp16 | 18.5 ms · kernels fp16 | 12.8 ms · kernels fp16 | 5.81 ms · kernels fp16 | 104 ms · kernels fp16 |
| [`da3nested-giant-large-1.1`](models/depth.md#depth_anything_3) | 58.2 ms · kernels fp16 | 1184 ms · portable fp16 | 884 ms · portable fp16 | 81.9 ms · kernels fp16 | 30.0 ms · kernels fp16 | 78.1 ms · kernels fp16 | – | 19.7 ms · kernels fp16 | 413 ms · kernels fp16 |
| [`depth-anything-v2-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 169 ms · kernels fp16 | 14.6 ms · kernels fp16 | 4.67 ms · kernels fp16 | 13.7 ms · kernels fp16 | – | 4.00 ms · kernels fp16 | 76.9 ms · kernels fp16 |
| [`depth-anything-v2-l`](models/depth.md#depth_anything_v2) | – | 579 ms · portable fp16 | 498 ms · kernels fp16 | 42.7 ms · kernels fp16 | 13.6 ms · kernels fp16 | 40.1 ms · kernels fp16 | 16.1 ms · kernels fp16 | 8.61 ms · kernels fp16 | 236 ms · kernels fp16 |
| [`depth-anything-v2-metric-hypersim-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 170 ms · kernels fp16 | 18.5 ms · portable fp16 | 6.98 ms · portable fp16 | 16.1 ms · portable fp16 | – | – | 77.1 ms · kernels fp16 |
| [`depth-anything-v2-metric-hypersim-l`](models/depth.md#depth_anything_v2) | – | 579 ms · portable fp16 | 546 ms · portable fp16 | 45.2 ms · kernels fp16 | 14.0 ms · kernels fp16 | 39.3 ms · kernels fp16 | – | – | 238 ms · kernels fp16 |
| [`depth-anything-v2-metric-hypersim-s`](models/depth.md#depth_anything_v2) | – | 79.5 ms · portable fp16 | 68.5 ms · kernels fp16 | 10.9 ms · portable fp16 | 6.61 ms · portable fp16 | 7.91 ms · portable fp16 | – | – | 32.2 ms · kernels fp16 |
| [`depth-anything-v2-metric-vkitti-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 189 ms · portable fp16 | 18.6 ms · portable fp16 | 7.04 ms · portable fp16 | 16.0 ms · portable fp16 | – | – | 77.1 ms · kernels fp16 |
| [`depth-anything-v2-metric-vkitti-l`](models/depth.md#depth_anything_v2) | – | 578 ms · portable fp16 | 503 ms · kernels fp16 | 45.2 ms · kernels fp16 | 14.0 ms · kernels fp16 | 39.2 ms · kernels fp16 | – | – | 239 ms · kernels fp16 |
| [`depth-anything-v2-metric-vkitti-s`](models/depth.md#depth_anything_v2) | – | 79.5 ms · portable fp16 | 67.4 ms · kernels fp16 | 5.96 ms · kernels fp16 | 2.34 ms · kernels fp16 | 5.44 ms · kernels fp16 | – | – | 32.2 ms · kernels fp16 |
| [`depth-anything-v2-s`](models/depth.md#depth_anything_v2) | – | 80.7 ms · portable fp16 | 66.2 ms · kernels fp16 | 5.92 ms · kernels fp16 | 2.24 ms · kernels fp16 | 5.43 ms · kernels fp16 | 4.63 ms · kernels fp16 | 2.02 ms · kernels fp16 | 31.6 ms · kernels fp16 |
| [`depth-pro`](models/depth.md#depth_pro) | – | 5011 ms · portable fp16 | 4668 ms · portable fp16 | 472 ms · kernels fp16 | 133 ms · kernels fp16 | 359 ms · kernels fp16 | 119 ms · kernels fp16 | 68.9 ms · kernels fp16 | 2239 ms · kernels fp16 |
| [`depthfm-v1`](models/depth.md#depthfm) | – | OOM | 33916 ms · portable fp16 | 4921 ms · portable fp16 | 1166 ms · kernels fp16 | 3680 ms · portable fp16 | – | – | 17517 ms · kernels fp16 |
| [`distill-any-depth-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 170 ms · kernels fp16 | 15.5 ms · kernels fp16 | 4.65 ms · kernels fp16 | 13.2 ms · kernels fp16 | – | – | 77.0 ms · kernels fp16 |
| [`distill-any-depth-l`](models/depth.md#depth_anything_v2) | – | 580 ms · portable fp16 | 540 ms · portable fp16 | 45.1 ms · kernels fp16 | 13.9 ms · kernels fp16 | 38.9 ms · kernels fp16 | – | – | 235 ms · kernels fp16 |
| [`distill-any-depth-s`](models/depth.md#depth_anything_v2) | – | 79.3 ms · portable fp16 | 66.9 ms · kernels fp16 | 9.70 ms · portable fp16 | 6.57 ms · portable fp16 | 7.89 ms · portable fp16 | – | – | 31.6 ms · kernels fp16 |
| [`lingbot-depth`](models/depth.md#lingbot_depth) | – | 3363 ms · portable fp32 | 2751 ms · portable fp16 | 233 ms · kernels fp16 | 66.7 ms · kernels fp16 | 189 ms · kernels fp16 | – | – | 1281 ms · kernels fp16 |
| [`lingbot-depth-dc`](models/depth.md#lingbot_depth) | – | 3363 ms · portable fp32 | 2701 ms · portable fp16 | 232 ms · kernels fp16 | 65.6 ms · kernels fp16 | 190 ms · kernels fp16 | – | – | 1279 ms · kernels fp16 |
| [`lotus-normal-d-v1-1`](models/depth.md#lotus) | – | 1634 ms · portable fp16 | 1287 ms · portable fp16 | 215 ms · kernels fp16 | 61.2 ms · kernels fp16 | 153 ms · kernels fp16 | – | – | 739 ms · kernels fp16 |
| [`lotus-normal-g-v1-1`](models/depth.md#lotus) | – | 1461 ms · portable fp16 | 1375 ms · portable fp16 | 214 ms · kernels fp16 | 61.7 ms · kernels fp16 | 153 ms · kernels fp16 | – | – | 735 ms · kernels fp16 |
| [`marigold-depth-v1-1`](models/depth.md#marigold) | – | 2492 ms · portable fp16 | 2465 ms · portable fp16 | 346 ms · kernels fp16 | 128 ms · kernels fp16 | 260 ms · kernels fp16 | 177 ms · portable fp16 | 74.8 ms · kernels fp16 | 1213 ms · kernels fp16 |
| [`marigold-normals-lcm-v0-1`](models/depth.md#marigold_normals) | – | 1514 ms · portable fp16 | 1450 ms · portable fp16 | 218 ms · kernels fp16 | 62.8 ms · kernels fp16 | 158 ms · kernels fp16 | – | – | 777 ms · kernels fp16 |
| [`marigold-normals-v1-1`](models/depth.md#marigold_normals) | – | 1516 ms · portable fp16 | 1341 ms · portable fp16 | – | – | – | – | – | 762 ms · kernels fp16 |
| [`marigold-v2-depth`](models/depth.md#marigold_v2) | – | unsupported | 54350 ms · portable bf16 | 3675 ms · kernels bf16 | – | 2798 ms · kernels bf16 | – | – | failed |
| [`metric3d-vit-large`](models/depth.md#metric3d) | – | 1789 ms · portable fp16 | 1424 ms · portable fp16 | 193 ms · kernels fp16 | 56.9 ms · kernels fp16 | 166 ms · kernels fp16 | 61.5 ms · kernels fp16 | 38.9 ms · kernels fp16 | 695 ms · kernels fp16 |
| [`midas-dpt-beit-large-512`](models/depth.md#midas) | – | 635 ms · portable fp16 | 503 ms · portable fp16 | 91.5 ms · kernels fp16 | 26.8 ms · kernels fp16 | 73.1 ms · portable fp16 | 28.5 ms · kernels fp16 | 17.8 ms · portable fp16 | 224 ms · kernels fp16 |
| [`moge-2-vitb-normal`](models/depth.md#moge) | – | 494 ms · portable fp16 | 470 ms · portable fp16 | 81.2 ms · portable fp16 | 24.8 ms · portable fp16 | 112 ms · portable fp16 | – | – | 268 ms · kernels fp16 |
| [`moge-2-vitl-normal`](models/depth.md#moge) | – | 1150 ms · portable fp16 | 1086 ms · portable fp16 | 103 ms · kernels fp16 | 35.2 ms · kernels fp16 | 95.2 ms · kernels fp16 | – | 24.1 ms · kernels fp16 | 550 ms · kernels fp16 |
| [`moge-2-vits-normal`](models/depth.md#moge) | – | 299 ms · portable fp16 | 276 ms · portable fp16 | 44.0 ms · kernels fp16 | 18.0 ms · kernels fp16 | 35.6 ms · kernels fp16 | 22.1 ms · kernels fp16 | 11.0 ms · kernels fp16 | 409 ms · portable fp16 |
| [`moge-3-vitl`](models/depth.md#moge) | – | 2399 ms · kernels fp32 | 2099 ms · portable fp16 | 284 ms · kernels fp16 | 93.5 ms · kernels fp16 | 276 ms · kernels fp16 | 114 ms · kernels fp16 | 61.5 ms · kernels fp16 | 1120 ms · kernels fp16 |
| [`omni-dc`](models/depth.md#omni_dc) | – | 2349 ms · portable fp32 | 1994 ms · portable fp16 | 640 ms · kernels fp16 | 198 ms · kernels fp16 | 450 ms · kernels fp16 | – | – | 1217 ms · kernels fp16 |
| [`pointdit-b-512`](models/depth.md#pointdit) | – | 337 ms · portable fp16 | 241 ms · portable fp16 | 24.5 ms · kernels fp16 | 9.40 ms · kernels fp16 | 23.0 ms · kernels fp16 | – | – | 113 ms · kernels fp16 |
| [`pointdit-l-512`](models/depth.md#pointdit) | – | 1013 ms · portable fp16 | 738 ms · portable fp16 | 77.2 ms · kernels fp16 | 27.3 ms · kernels fp16 | 69.3 ms · kernels fp16 | – | – | 364 ms · kernels fp16 |
| [`prompt-depth-anything-l`](models/depth.md#prompt_depth_anything) | – | 1143 ms · portable fp16 | 1055 ms · portable fp16 | 88.2 ms · kernels fp16 | 28.5 ms · kernels fp16 | 76.3 ms · kernels fp16 | – | – | 482 ms · kernels fp16 |
| [`prompt-depth-anything-s`](models/depth.md#prompt_depth_anything) | – | – | 151 ms · portable fp16 | 13.8 ms · kernels fp16 | 6.06 ms · kernels fp16 | 11.9 ms · kernels fp16 | – | – | 68.0 ms · kernels fp16 |
| [`stablenormal-turbo`](models/depth.md#stablenormal) | – | 1652 ms · portable fp16 | 1454 ms · portable fp16 | 229 ms · kernels fp16 | 69.0 ms · kernels fp16 | 170 ms · kernels fp16 | – | – | 775 ms · kernels fp16 |
| [`unidepth-v2-vitl14`](models/depth.md#unidepth_v2) | 66.4 ms · kernels fp16 | 1248 ms · portable fp32 | 931 ms · portable fp16 | 85.8 ms · kernels fp16 | 25.4 ms · kernels fp16 | 77.0 ms · kernels fp16 | 26.6 ms · kernels fp16 | 18.4 ms · portable fp16 | 469 ms · kernels fp16 |
| [`unik3d-vitl`](models/depth.md#unik3d) | – | 1122 ms · portable fp16 | 932 ms · portable fp16 | 88.9 ms · kernels fp16 | 27.7 ms · kernels fp16 | 78.4 ms · kernels fp16 | 29.8 ms · kernels fp16 | 19.1 ms · kernels fp16 | 470 ms · kernels fp16 |
| [`video-depth-anything-metric-s`](models/depth.md#video_depth_anything) | – | 780 ms · portable fp16 | 447 ms · portable fp16 | 76.2 ms · kernels fp16 | 22.1 ms · kernels fp16 | 54.0 ms · kernels fp16 | – | – | 152 ms · kernels fp16 |
| [`video-depth-anything-s`](models/depth.md#video_depth_anything) | – | 780 ms · portable fp16 | 414 ms · portable fp16 | 75.5 ms · kernels fp16 | 21.9 ms · kernels fp16 | 54.4 ms · kernels fp16 | – | – | 152 ms · kernels fp16 |
| [`zipdepth-base`](models/depth.md#zipdepth) | – | 15.2 ms · portable fp32 | 12.4 ms · portable fp16 | – | – | – | – | – | 7.50 ms · kernels fp16 |
| [`zipdepth-base-npu`](models/depth.md#zipdepth) | – | 15.8 ms · portable fp32 | 10.2 ms · portable fp16 | – | – | – | – | – | 5.78 ms · kernels fp16 |
| [`zoedepth-nk`](models/depth.md#zoedepth) | 124 ms · portable fp16 | 778 ms · portable fp32 | 570 ms · portable fp16 | 116 ms · kernels fp16 | 32.1 ms · kernels fp16 | 92.9 ms · kernels fp16 | 41.2 ms · kernels fp16 | 19.2 ms · kernels fp16 | 255 ms · kernels fp16 |

#### Classification, 224x224

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](models/classification.md#alexnet) | 5.93 ms · portable fp16 | 3.33 ms · portable fp16 | 1.03 ms · kernels fp16 | 0.544 ms · kernels fp16 | 0.616 ms · kernels fp16 | 0.591 ms · kernels fp16 | 0.240 ms · kernels fp16 | 3.16 ms · kernels fp16 |
| [`coatnet_0_rw_224.sw_in1k`](models/classification.md#coatnet) | 20.5 ms · portable fp16 | 8.50 ms · kernels fp16 | 1.98 ms · kernels fp16 | 1.28 ms · kernels fp16 | 1.71 ms · kernels fp16 | – | – | 5.58 ms · kernels fp16 |
| [`coatnet_1_rw_224.sw_in1k`](models/classification.md#coatnet) | 35.9 ms · portable fp32 | 13.7 ms · kernels fp16 | 2.97 ms · kernels fp16 | 2.00 ms · kernels fp16 | 2.73 ms · kernels fp16 | – | – | 8.62 ms · kernels fp16 |
| [`coatnet_2_rw_224.sw_in12k_ft_in1k`](models/classification.md#coatnet) | 47.5 ms · portable fp16 | 18.8 ms · kernels fp16 | 4.14 ms · kernels fp16 | 2.47 ms · kernels fp16 | 3.51 ms · kernels fp16 | – | – | 11.4 ms · kernels fp16 |
| [`coatnet_nano_rw_224.sw_in1k`](models/classification.md#coatnet) | 18.0 ms · portable fp16 | 6.75 ms · portable fp16 | 1.80 ms · kernels fp16 | 1.36 ms · kernels fp16 | 1.74 ms · kernels fp16 | – | – | 4.14 ms · kernels fp16 |
| [`coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`](models/classification.md#coatnet) | 36.5 ms · portable fp16 | 14.1 ms · kernels fp16 | 3.16 ms · kernels fp16 | 2.17 ms · kernels fp16 | 2.92 ms · kernels fp16 | – | – | 7.96 ms · kernels fp16 |
| [`coatnet_rmlp_1_rw_224.sw_in1k`](models/classification.md#coatnet) | 37.2 ms · portable fp16 | 13.5 ms · kernels fp16 | 3.20 ms · kernels fp16 | 2.18 ms · kernels fp16 | 2.97 ms · kernels fp16 | – | – | 8.31 ms · kernels fp16 |
| [`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`](models/classification.md#coatnet) | 39.4 ms · portable fp16 | 18.8 ms · kernels fp16 | 4.34 ms · kernels fp16 | 2.74 ms · kernels fp16 | 3.81 ms · kernels fp16 | – | – | 12.0 ms · kernels fp16 |
| [`coatnet_rmlp_2_rw_224.sw_in1k`](models/classification.md#coatnet) | 38.9 ms · portable fp16 | 18.8 ms · portable fp16 | 4.35 ms · kernels fp16 | 2.70 ms · kernels fp16 | 3.81 ms · kernels fp16 | – | – | 10.5 ms · kernels fp16 |
| [`coatnet_rmlp_nano_rw_224.sw_in1k`](models/classification.md#coatnet) | 18.4 ms · portable fp16 | 7.06 ms · kernels fp16 | 1.99 ms · kernels fp16 | 1.43 ms · kernels fp16 | 1.90 ms · kernels fp16 | – | – | 4.36 ms · kernels fp16 |
| [`convnext_base.fb_in1k`](models/classification.md#convnext) | 25.8 ms · portable fp16 | 15.8 ms · portable fp16 | 2.73 ms · kernels fp16 | 1.67 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 9.28 ms · kernels fp16 |
| [`convnext_base.fb_in22k_ft_in1k`](models/classification.md#convnext) | 25.4 ms · portable fp16 | 15.6 ms · portable fp16 | 2.70 ms · kernels fp16 | 1.68 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 9.18 ms · kernels fp16 |
| [`convnext_base.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | 49.1 ms · portable fp16 | 33.6 ms · portable fp16 | 4.00 ms · kernels fp16 | 2.17 ms · kernels fp16 | 3.68 ms · kernels fp16 | – | – | 20.1 ms · kernels fp16 |
| [`convnext_large.fb_in1k`](models/classification.md#convnext) | 38.4 ms · portable fp16 | 27.8 ms · portable fp16 | 4.15 ms · kernels fp16 | 2.32 ms · kernels fp16 | 3.46 ms · kernels fp16 | – | – | 15.0 ms · kernels fp16 |
| [`convnext_large.fb_in22k_ft_in1k`](models/classification.md#convnext) | 38.5 ms · portable fp16 | 27.8 ms · kernels fp16 | 4.14 ms · kernels fp16 | 2.33 ms · kernels fp16 | 3.46 ms · kernels fp16 | – | – | 15.0 ms · kernels fp16 |
| [`convnext_large.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | 80.2 ms · portable fp16 | 61.0 ms · kernels fp16 | 7.32 ms · kernels fp16 | 3.15 ms · kernels fp16 | 6.32 ms · kernels fp16 | – | – | 33.7 ms · kernels fp16 |
| [`convnext_small.fb_in1k`](models/classification.md#convnext) | 19.0 ms · portable fp16 | 11.0 ms · portable fp16 | 2.27 ms · kernels fp16 | 1.48 ms · kernels fp16 | 2.01 ms · kernels fp16 | – | – | 7.08 ms · kernels fp16 |
| [`convnext_small.fb_in22k_ft_in1k`](models/classification.md#convnext) | 20.6 ms · portable fp16 | 11.9 ms · portable fp16 | 2.27 ms · kernels fp16 | 1.50 ms · kernels fp16 | 2.01 ms · kernels fp16 | – | – | 7.00 ms · kernels fp16 |
| [`convnext_small.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | 31.8 ms · portable fp16 | 21.9 ms · kernels fp16 | 2.99 ms · kernels fp16 | 1.86 ms · kernels fp16 | 2.92 ms · kernels fp16 | – | – | 13.5 ms · kernels fp16 |
| [`convnext_tiny.fb_in1k`](models/classification.md#convnext) | 12.6 ms · portable fp16 | 7.29 ms · portable fp16 | 1.54 ms · kernels fp16 | 0.972 ms · kernels fp16 | 1.27 ms · kernels fp16 | – | – | 4.51 ms · kernels fp16 |
| [`convnext_tiny.fb_in22k_ft_in1k`](models/classification.md#convnext) | 13.1 ms · portable fp16 | 6.71 ms · portable fp16 | 1.52 ms · kernels fp16 | 0.950 ms · kernels fp16 | 1.26 ms · kernels fp16 | – | – | 4.68 ms · kernels fp16 |
| [`convnext_tiny.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | 20.2 ms · portable fp16 | 13.8 ms · portable fp16 | 1.98 ms · kernels fp16 | 1.16 ms · kernels fp16 | 1.78 ms · kernels fp16 | – | – | 8.46 ms · kernels fp16 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](models/classification.md#convnextv2) | 35.0 ms · portable fp16 | 18.3 ms · portable fp16 | 3.68 ms · kernels fp16 | 2.64 ms · kernels fp16 | 3.79 ms · kernels fp16 | 5.03 ms · kernels fp16 | 2.83 ms · kernels fp16 | 12.0 ms · kernels fp16 |
| [`davit_base.msft_in1k`](models/classification.md#davit) | 31.2 ms · portable fp16 | 19.3 ms · portable fp16 | 2.80 ms · kernels fp16 | 1.75 ms · kernels fp16 | 2.47 ms · kernels fp16 | – | – | 11.0 ms · kernels fp16 |
| [`davit_small.msft_in1k`](models/classification.md#davit) | 24.4 ms · portable fp16 | 14.8 ms · kernels fp16 | 2.33 ms · kernels fp16 | 1.59 ms · kernels fp16 | 2.18 ms · kernels fp16 | – | – | 9.06 ms · kernels fp16 |
| [`davit_tiny.msft_in1k`](models/classification.md#davit) | 14.0 ms · portable fp16 | 8.87 ms · kernels fp16 | 1.57 ms · kernels fp16 | 1.01 ms · kernels fp16 | 1.36 ms · kernels fp16 | – | – | 5.44 ms · kernels fp16 |
| [`deit_base_patch16_224.fb_in1k`](models/classification.md#deit) | 15.5 ms · portable fp16 | 16.1 ms · portable fp16 | 1.90 ms · kernels fp16 | 1.22 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.21 ms · kernels fp16 | 1.02 ms · kernels fp16 | 7.55 ms · kernels fp16 |
| [`densenet121.tv_in1k`](models/classification.md#densenet) | 27.7 ms · portable fp16 | 8.79 ms · portable fp16 | 1.80 ms · kernels fp16 | 1.40 ms · kernels fp16 | 1.91 ms · kernels fp16 | 2.69 ms · kernels fp16 | 1.31 ms · kernels fp16 | 4.42 ms · kernels fp16 |
| [`dinov2_vitl14_lc`](models/classification.md#dinov2_linear_cls) | 58.4 ms · portable fp16 | 56.4 ms · portable fp16 | 6.65 ms · kernels fp16 | 2.76 ms · kernels fp16 | 5.94 ms · portable fp16 | 4.71 ms · kernels fp16 | 2.22 ms · portable fp16 | 29.4 ms · kernels fp16 |
| [`docling-figure-classifier-v2.5`](models/classification.md#document_figure) | 12.9 ms · portable fp32 | 3.60 ms · portable fp32 | – | – | – | – | – | 2.93 ms · kernels fp16 |
| [`efficientformer_l1.snap_dist_in1k`](models/classification.md#efficientformer) | 8.00 ms · portable fp16 | 4.20 ms · kernels fp16 | 1.11 ms · kernels fp16 | 0.839 ms · kernels fp16 | 0.971 ms · kernels fp16 | – | – | 2.84 ms · kernels fp16 |
| [`efficientformer_l3.snap_dist_in1k`](models/classification.md#efficientformer) | 15.0 ms · portable fp16 | 7.01 ms · kernels fp16 | 1.74 ms · kernels fp16 | 1.21 ms · kernels fp16 | 1.53 ms · kernels fp16 | – | – | 4.84 ms · kernels fp16 |
| [`efficientformer_l7.snap_dist_in1k`](models/classification.md#efficientformer) | 25.2 ms · portable fp16 | 13.5 ms · portable fp16 | 2.71 ms · kernels fp16 | 1.86 ms · kernels fp16 | 2.42 ms · kernels fp16 | – | – | 8.55 ms · kernels fp16 |
| [`efficientformerv2_l.snap_dist_in1k`](models/classification.md#efficientformerv2) | 28.6 ms · portable fp16 | 9.45 ms · kernels fp16 | 4.02 ms · kernels fp16 | 3.10 ms · kernels fp16 | 4.11 ms · kernels fp16 | – | – | 6.12 ms · kernels fp16 |
| [`efficientformerv2_s0.snap_dist_in1k`](models/classification.md#efficientformerv2) | 11.7 ms · portable fp32 | 3.86 ms · portable fp16 | 1.72 ms · kernels fp16 | 1.34 ms · kernels fp16 | 1.67 ms · kernels fp16 | – | – | 2.69 ms · kernels fp16 |
| [`efficientformerv2_s1.snap_dist_in1k`](models/classification.md#efficientformerv2) | 14.3 ms · portable fp16 | 4.64 ms · portable fp16 | 2.01 ms · kernels fp16 | 1.57 ms · kernels fp16 | 1.99 ms · kernels fp16 | – | – | 3.15 ms · kernels fp16 |
| [`efficientformerv2_s2.snap_dist_in1k`](models/classification.md#efficientformerv2) | 21.6 ms · portable fp32 | 6.71 ms · kernels fp16 | 2.86 ms · kernels fp16 | 2.30 ms · kernels fp16 | 2.98 ms · kernels fp16 | – | – | 4.37 ms · kernels fp16 |
| [`efficientnet_b0.tv_in1k`](models/classification.md#efficientnet) | 12.5 ms · portable fp16 | 4.27 ms · portable fp16 | 1.14 ms · kernels fp16 | 0.844 ms · kernels fp16 | 1.09 ms · kernels fp16 | 1.51 ms · kernels fp16 | 0.736 ms · kernels fp16 | 2.98 ms · kernels fp16 |
| [`efficientnet_b4.tv_in1k`](models/classification.md#efficientnet) | 41.1 ms · portable fp32 | 14.2 ms · kernels fp16 | 2.45 ms · kernels fp16 | 1.70 ms · kernels fp16 | 2.55 ms · kernels fp16 | 3.30 ms · kernels fp16 | 1.61 ms · kernels fp16 | 10.0 ms · kernels fp16 |
| [`efficientnet_v2_s.tv_in1k`](models/classification.md#efficientnetv2) | 34.1 ms · portable fp32 | 14.8 ms · portable fp16 | 2.43 ms · kernels fp16 | 1.74 ms · kernels fp16 | 2.47 ms · kernels fp16 | 3.29 ms · kernels fp16 | 1.62 ms · kernels fp16 | 8.37 ms · kernels fp16 |
| [`efficientvit_b2.r288_in1k`](models/classification.md#efficientvit) | 18.6 ms · portable fp32 | 7.80 ms · kernels fp16 | 1.55 ms · kernels fp16 | 1.01 ms · kernels fp16 | 1.40 ms · kernels fp16 | 1.89 ms · kernels fp16 | 0.926 ms · kernels fp16 | 5.10 ms · kernels fp16 |
| [`eva02_base_patch14_448.mim_in22k_ft_in22k_in1k`](models/classification.md#eva02) | 77.0 ms · portable fp16 | 60.3 ms · portable fp16 | – | – | – | – | – | 34.8 ms · kernels fp16 |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](models/classification.md#eva02) | 246 ms · portable fp16 | 190 ms · portable fp16 | 19.6 ms · kernels fp16 | 6.82 ms · kernels fp16 | 16.9 ms · kernels fp16 | 10.3 ms · kernels fp16 | 5.46 ms · kernels fp16 | 107 ms · kernels fp16 |
| [`falconsai-nsfw-vit`](models/classification.md#nsfw_vit) | 15.3 ms · portable fp16 | 14.1 ms · portable fp16 | 1.95 ms · kernels fp16 | 1.25 ms · kernels fp16 | 1.77 ms · kernels fp16 | – | – | 7.83 ms · kernels fp16 |
| [`fastvit_sa24.apple_dist_in1k`](models/classification.md#fastvit) | – | – | 1.76 ms · kernels fp16 | 1.27 ms · kernels fp16 | 1.73 ms · kernels fp16 | 2.49 ms · kernels fp16 | 1.31 ms · kernels fp16 | – |
| [`focalnet_base_lrf.ms_in1k`](models/classification.md#focalnet) | 42.6 ms · portable fp16 | 19.1 ms · portable fp16 | 4.72 ms · kernels fp16 | 3.26 ms · kernels fp16 | 4.13 ms · kernels fp16 | – | – | 12.6 ms · kernels fp16 |
| [`focalnet_base_srf.ms_in1k`](models/classification.md#focalnet) | 39.4 ms · portable fp16 | 18.1 ms · kernels fp16 | 4.28 ms · kernels fp16 | 2.88 ms · kernels fp16 | 3.86 ms · kernels fp16 | – | – | 11.3 ms · kernels fp16 |
| [`focalnet_small_lrf.ms_in1k`](models/classification.md#focalnet) | 33.3 ms · portable fp16 | 14.4 ms · portable fp16 | 3.97 ms · kernels fp16 | 3.05 ms · kernels fp16 | 3.77 ms · kernels fp16 | – | – | 9.88 ms · kernels fp16 |
| [`focalnet_small_srf.ms_in1k`](models/classification.md#focalnet) | 30.1 ms · portable fp16 | 13.7 ms · kernels fp16 | 3.52 ms · kernels fp16 | 2.65 ms · kernels fp16 | 3.32 ms · kernels fp16 | – | – | 8.84 ms · kernels fp16 |
| [`focalnet_tiny_lrf.ms_in1k`](models/classification.md#focalnet) | 18.4 ms · portable fp16 | 8.35 ms · portable fp16 | 2.38 ms · kernels fp16 | 1.70 ms · kernels fp16 | 2.16 ms · kernels fp16 | – | – | 6.19 ms · kernels fp16 |
| [`focalnet_tiny_srf.ms_in1k`](models/classification.md#focalnet) | 17.2 ms · portable fp16 | 8.54 ms · portable fp16 | 2.18 ms · kernels fp16 | 1.50 ms · kernels fp16 | 1.91 ms · kernels fp16 | – | – | 5.53 ms · kernels fp16 |
| [`freepik-nsfw-eva02-base`](models/classification.md#eva02) | 76.7 ms · portable fp16 | 60.1 ms · portable fp16 | – | – | – | – | – | 34.7 ms · kernels fp16 |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 6.12 ms · portable fp16 | 2.53 ms · kernels fp16 | 0.920 ms · kernels fp16 | 0.686 ms · kernels fp16 | 0.774 ms · kernels fp16 | – | – | 2.03 ms · kernels fp16 |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 6.39 ms · portable fp16 | 3.08 ms · kernels fp16 | 0.957 ms · kernels fp16 | 0.732 ms · kernels fp16 | 0.829 ms · kernels fp16 | – | – | 2.28 ms · kernels fp16 |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 9.32 ms · portable fp16 | 3.99 ms · kernels fp16 | 1.19 ms · kernels fp16 | 0.909 ms · kernels fp16 | 1.06 ms · kernels fp16 | – | – | 2.81 ms · kernels fp16 |
| [`hgnetv2_b3.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 10.5 ms · portable fp16 | 4.45 ms · kernels fp16 | 1.30 ms · kernels fp16 | 0.995 ms · kernels fp16 | 1.19 ms · kernels fp16 | – | – | 3.07 ms · kernels fp16 |
| [`hgnetv2_b4.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 11.2 ms · portable fp16 | 5.93 ms · portable fp16 | 1.23 ms · kernels fp16 | 0.891 ms · kernels fp16 | 1.09 ms · kernels fp16 | – | – | 3.42 ms · kernels fp16 |
| [`hgnetv2_b5.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 18.4 ms · portable fp16 | 9.95 ms · portable fp16 | 1.89 ms · kernels fp16 | 1.32 ms · kernels fp16 | 1.69 ms · kernels fp16 | – | – | 5.30 ms · kernels fp16 |
| [`hgnetv2_b6.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | 30.8 ms · portable fp16 | 21.1 ms · portable fp16 | 2.74 ms · kernels fp16 | 1.95 ms · kernels fp16 | 2.61 ms · kernels fp16 | – | – | 9.85 ms · kernels fp16 |
| [`inception_v3.tv_in1k`](models/classification.md#inception_v3) | 16.5 ms · portable fp16 | 8.41 ms · kernels fp16 | 1.76 ms · kernels fp16 | 1.31 ms · kernels fp16 | 1.74 ms · kernels fp16 | 2.40 ms · kernels fp16 | 1.26 ms · kernels fp16 | 4.78 ms · kernels fp16 |
| [`mobilenet_v2.tv2_in1k`](models/classification.md#mobilenetv2) | 6.33 ms · portable fp16 | 2.37 ms · kernels fp16 | 0.695 ms · kernels fp16 | 0.506 ms · kernels fp16 | 0.580 ms · kernels fp16 | 0.768 ms · kernels fp16 | 0.346 ms · kernels fp16 | 2.15 ms · kernels fp16 |
| [`mobilenet_v3_large.tv2_in1k`](models/classification.md#mobilenetv3) | 8.23 ms · portable fp16 | 2.53 ms · kernels fp16 | 0.853 ms · kernels fp16 | 0.632 ms · kernels fp16 | 0.777 ms · kernels fp16 | 1.05 ms · kernels fp16 | 0.489 ms · kernels fp16 | 2.30 ms · kernels fp16 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](models/classification.md#mobilenetv1) | 4.16 ms · portable fp16 | 3.33 ms · portable fp32 | 0.593 ms · kernels fp16 | 0.413 ms · kernels fp16 | 0.448 ms · kernels fp16 | 0.574 ms · kernels fp16 | 0.253 ms · kernels fp16 | 1.91 ms · kernels fp16 |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](models/classification.md#mobilenetv4) | 9.82 ms · portable fp16 | 3.58 ms · kernels fp16 | 0.955 ms · kernels fp16 | 0.722 ms · kernels fp16 | 0.900 ms · kernels fp16 | 1.19 ms · kernels fp16 | 0.592 ms · kernels fp16 | 2.69 ms · kernels fp16 |
| [`pplcnet-doc-ori`](models/classification.md#pplcnet) | 4.62 ms · portable fp16 | 2.36 ms · portable fp32 | – | – | – | – | – | 1.77 ms · kernels fp16 |
| [`regnety_160.tv2_in1k`](models/classification.md#regnet) | 34.0 ms · portable fp16 | 18.2 ms · kernels fp16 | 2.37 ms · kernels fp16 | 1.58 ms · kernels fp16 | 2.27 ms · kernels fp16 | 2.70 ms · kernels fp16 | 1.46 ms · kernels fp16 | 9.57 ms · kernels fp16 |
| [`repvit_m0_9.dist_300e_in1k`](models/classification.md#repvit) | 12.5 ms · portable fp16 | 4.58 ms · portable fp16 | 1.27 ms · kernels fp16 | 0.951 ms · kernels fp16 | 1.17 ms · kernels fp16 | – | – | 2.79 ms · kernels fp16 |
| [`repvit_m0_9.dist_450e_in1k`](models/classification.md#repvit) | 12.4 ms · portable fp32 | 4.50 ms · portable fp16 | 1.26 ms · kernels fp16 | 0.989 ms · kernels fp16 | 1.17 ms · kernels fp16 | – | – | 2.79 ms · kernels fp16 |
| [`repvit_m1_0.dist_300e_in1k`](models/classification.md#repvit) | 12.4 ms · portable fp16 | 4.70 ms · portable fp16 | 1.27 ms · kernels fp16 | 0.989 ms · kernels fp16 | 1.19 ms · kernels fp16 | – | – | 2.91 ms · kernels fp16 |
| [`repvit_m1_0.dist_450e_in1k`](models/classification.md#repvit) | 12.7 ms · portable fp16 | 4.80 ms · portable fp16 | 1.28 ms · kernels fp16 | 0.980 ms · kernels fp16 | 1.19 ms · kernels fp16 | – | – | 2.91 ms · kernels fp16 |
| [`repvit_m1_1.dist_300e_in1k`](models/classification.md#repvit) | 12.2 ms · portable fp16 | 4.54 ms · portable fp16 | 1.25 ms · kernels fp16 | 0.955 ms · kernels fp16 | 1.14 ms · kernels fp16 | – | – | 2.81 ms · kernels fp16 |
| [`repvit_m1_1.dist_450e_in1k`](models/classification.md#repvit) | 12.0 ms · portable fp32 | 4.55 ms · portable fp16 | 1.23 ms · kernels fp16 | 0.965 ms · kernels fp16 | 1.15 ms · kernels fp16 | – | – | 2.82 ms · kernels fp16 |
| [`repvit_m1_5.dist_300e_in1k`](models/classification.md#repvit) | 19.9 ms · portable fp32 | 6.69 ms · portable fp16 | 1.76 ms · kernels fp16 | 1.39 ms · kernels fp16 | 1.79 ms · kernels fp16 | – | – | 4.01 ms · kernels fp16 |
| [`repvit_m1_5.dist_450e_in1k`](models/classification.md#repvit) | 19.6 ms · portable fp16 | 6.68 ms · portable fp16 | 1.78 ms · kernels fp16 | 1.39 ms · kernels fp16 | 1.81 ms · kernels fp16 | – | – | 4.01 ms · kernels fp16 |
| [`repvit_m2_3.dist_300e_in1k`](models/classification.md#repvit) | 28.1 ms · portable fp16 | 11.3 ms · portable fp16 | 2.28 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 5.90 ms · kernels fp16 |
| [`repvit_m2_3.dist_450e_in1k`](models/classification.md#repvit) | 27.7 ms · portable fp16 | 11.3 ms · portable fp16 | 2.30 ms · kernels fp16 | 1.76 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 6.00 ms · kernels fp16 |
| [`resnet152.tv2_in1k`](models/classification.md#resnet) | 24.1 ms · portable fp16 | 16.4 ms · portable fp16 | 2.32 ms · kernels fp16 | 1.84 ms · kernels fp16 | 2.48 ms · kernels fp16 | 3.42 ms · kernels fp16 | 1.82 ms · kernels fp16 | 6.91 ms · kernels fp16 |
| [`resnet18.tv_in1k`](models/classification.md#resnet) | 6.97 ms · portable fp16 | 4.20 ms · portable fp32 | 0.718 ms · kernels fp16 | 0.519 ms · kernels fp16 | 0.609 ms · kernels fp16 | 0.797 ms · kernels fp16 | 0.370 ms · kernels fp16 | 2.39 ms · kernels fp16 |
| [`resnet50.tv2_in1k`](models/classification.md#resnet) | 10.2 ms · portable fp16 | 6.51 ms · portable fp16 | 1.27 ms · kernels fp16 | 0.865 ms · kernels fp16 | 1.07 ms · kernels fp16 | – | 0.666 ms · kernels fp16 | 3.76 ms · kernels fp16 |
| [`shufflenet_v2_x1_0.tv_in1k`](models/classification.md#shufflenetv2) | 7.22 ms · portable fp16 | 2.77 ms · portable fp16 | 1.13 ms · kernels fp16 | 0.874 ms · kernels fp16 | 1.22 ms · kernels fp16 | 1.63 ms · kernels fp16 | 0.811 ms · kernels fp16 | 1.79 ms · kernels fp16 |
| [`shvit_s1.in1k`](models/classification.md#shvit) | 10.8 ms · portable fp16 | 3.41 ms · kernels fp16 | 1.19 ms · kernels fp16 | 0.929 ms · kernels fp16 | 1.12 ms · kernels fp16 | – | – | 2.37 ms · kernels fp16 |
| [`shvit_s2.in1k`](models/classification.md#shvit) | 12.1 ms · portable fp32 | 3.94 ms · kernels fp16 | 1.26 ms · kernels fp16 | 0.958 ms · kernels fp16 | 1.18 ms · kernels fp16 | – | – | 2.86 ms · kernels fp16 |
| [`shvit_s3.in1k`](models/classification.md#shvit) | 13.0 ms · portable fp32 | 4.45 ms · kernels fp16 | 1.34 ms · kernels fp16 | 1.04 ms · kernels fp16 | 1.23 ms · kernels fp16 | – | – | 2.81 ms · kernels fp16 |
| [`squeezenet1_1.tv_in1k`](models/classification.md#squeezenet) | 3.73 ms · portable fp16 | 2.21 ms · portable fp32 | 0.590 ms · kernels fp16 | 0.437 ms · kernels fp16 | 0.461 ms · kernels fp16 | 0.592 ms · kernels fp16 | 0.269 ms · kernels fp16 | 1.83 ms · kernels fp16 |
| [`starnet_s1.in1k`](models/classification.md#starnet) | 8.50 ms · portable fp32 | 3.07 ms · portable fp16 | 1.10 ms · kernels fp16 | 0.851 ms · kernels fp16 | 0.989 ms · kernels fp16 | – | – | 2.50 ms · kernels fp16 |
| [`starnet_s2.in1k`](models/classification.md#starnet) | 7.52 ms · portable fp16 | 2.83 ms · portable fp16 | 1.01 ms · kernels fp16 | 0.744 ms · kernels fp16 | 0.840 ms · kernels fp16 | – | – | 2.27 ms · kernels fp16 |
| [`starnet_s3.in1k`](models/classification.md#starnet) | 9.31 ms · portable fp16 | 3.34 ms · portable fp16 | 1.22 ms · kernels fp16 | 0.888 ms · kernels fp16 | 1.07 ms · kernels fp16 | – | – | 2.69 ms · kernels fp16 |
| [`starnet_s4.in1k`](models/classification.md#starnet) | 12.4 ms · portable fp16 | 4.04 ms · portable fp16 | 1.43 ms · kernels fp16 | 1.11 ms · kernels fp16 | 1.39 ms · kernels fp16 | – | – | 3.27 ms · kernels fp16 |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](models/classification.md#swin) | 25.3 ms · portable fp16 | 19.2 ms · kernels fp16 | 2.92 ms · kernels fp16 | 2.02 ms · kernels fp16 | 2.80 ms · kernels fp16 | 3.79 ms · kernels fp16 | 1.91 ms · kernels fp16 | 10.9 ms · kernels fp16 |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](models/classification.md#tinyvit) | 9.45 ms · portable fp32 | 5.36 ms · kernels fp16 | 1.28 ms · kernels fp16 | 0.937 ms · kernels fp16 | 1.18 ms · kernels fp16 | – | – | 3.49 ms · kernels fp16 |
| [`tiny_vit_21m_224.dist_in22k_ft_in1k`](models/classification.md#tinyvit) | 11.3 ms · portable fp16 | 7.46 ms · kernels fp16 | 1.59 ms · kernels fp16 | 1.00 ms · kernels fp16 | 1.36 ms · kernels fp16 | – | – | 4.75 ms · kernels fp16 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](models/classification.md#tinyvit) | 9.68 ms · portable fp16 | 4.83 ms · portable fp16 | 1.24 ms · kernels fp16 | 0.907 ms · kernels fp16 | 1.13 ms · kernels fp16 | – | – | 3.25 ms · kernels fp16 |
| [`vgg16.tv_in1k`](models/classification.md#vgg) | 11.8 ms · portable fp16 | 9.19 ms · portable fp16 | 2.10 ms · kernels fp16 | 1.03 ms · kernels fp16 | 1.47 ms · kernels fp16 | 1.15 ms · kernels fp16 | 0.622 ms · kernels fp16 | 8.53 ms · kernels fp16 |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](models/classification.md#vit) | 16.2 ms · portable fp16 | 15.3 ms · portable fp16 | 1.92 ms · kernels fp16 | 1.22 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.21 ms · kernels fp16 | 1.02 ms · kernels fp16 | 7.53 ms · kernels fp16 |
| [`vit_so400m_patch14_siglip_378.webli_ft_in1k`](models/classification.md#siglip) | 196 ms · portable fp16 | 183 ms · portable fp16 | 15.8 ms · kernels fp16 | 6.99 ms · kernels fp16 | 16.0 ms · kernels fp16 | 7.96 ms · portable fp16 | 4.80 ms · portable fp16 | 89.3 ms · kernels fp16 |

#### Segmentation, 1024x2048

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|
| [`deeplabv3-r101-d8-ade20k`](models/segmentation.md#mmseg) | 528 ms · portable fp16 | 444 ms · kernels fp16 | 27.9 ms · kernels fp16 | 8.19 ms · kernels fp16 | 23.2 ms · kernels fp16 | – | 6.03 ms · kernels fp16 | 192 ms · kernels fp16 |
| [`deeplabv3plus-r101-d8-ade20k`](models/segmentation.md#mmseg) | 430 ms · portable fp16 | 337 ms · portable fp16 | 24.9 ms · kernels fp16 | 7.55 ms · kernels fp16 | 20.8 ms · kernels fp16 | 13.0 ms · kernels fp16 | 5.21 ms · kernels fp16 | 151 ms · kernels fp16 |
| [`dinov2-b-linear-ade20k`](models/segmentation.md#dinov2_linear) | 361 ms · portable fp16 | 255 ms · portable fp16 | 29.0 ms · kernels fp16 | 9.43 ms · kernels fp16 | 22.8 ms · kernels fp16 | – | 6.86 ms · kernels fp16 | 116 ms · kernels fp16 |
| [`dinov2-l-linear-ade20k`](models/segmentation.md#dinov2_linear) | 927 ms · portable fp16 | 758 ms · portable fp16 | 81.8 ms · kernels fp16 | 22.8 ms · kernels fp16 | 67.1 ms · kernels fp16 | 22.3 ms · kernels fp16 | 13.8 ms · kernels fp16 | 356 ms · kernels fp16 |
| [`dinov2-s-linear-ade20k`](models/segmentation.md#dinov2_linear) | 195 ms · portable fp16 | 107 ms · portable fp16 | 16.6 ms · kernels fp16 | 6.60 ms · kernels fp16 | 13.1 ms · kernels fp16 | 7.64 ms · kernels fp16 | 3.90 ms · kernels fp16 | 43.3 ms · kernels fp16 |
| [`eomt-l-dinov2-ade20k`](models/segmentation.md#eomt) | 540 ms · portable fp16 | 467 ms · portable fp16 | 47.3 ms · kernels fp16 | 13.9 ms · kernels fp16 | 38.3 ms · kernels fp16 | 15.0 ms · kernels fp16 | 8.51 ms · kernels fp16 | 243 ms · kernels fp16 |
| [`eomt-l-dinov3-ade20k`](models/segmentation.md#eomt) | 575 ms · portable fp16 | 459 ms · portable fp16 | 54.3 ms · kernels fp16 | 15.4 ms · kernels fp16 | 44.6 ms · kernels fp16 | 17.8 ms · kernels fp16 | 9.54 ms · kernels fp16 | 296 ms · kernels fp16 |
| [`fcn-r101-d8-ade20k`](models/segmentation.md#mmseg) | 405 ms · portable fp16 | 367 ms · portable fp16 | 21.8 ms · kernels fp16 | 6.92 ms · kernels fp16 | 19.5 ms · kernels fp16 | 11.8 ms · kernels fp16 | 5.21 ms · kernels fp16 | 150 ms · kernels fp16 |
| [`hrnet-w48-fcn-ade20k`](models/segmentation.md#mmseg) | 228 ms · portable fp16 | 130 ms · kernels fp16 | 18.1 ms · kernels fp16 | 12.3 ms · kernels fp16 | 13.5 ms · kernels fp16 | – | 4.64 ms · kernels fp16 | 75.1 ms · kernels fp16 |
| [`mask2former-swinl-ade20k`](models/segmentation.md#mask2former) | 909 ms · portable fp32 | 594 ms · portable fp16 | 77.8 ms · kernels fp16 | 32.8 ms · kernels fp16 | 67.4 ms · kernels fp16 | 35.3 ms · kernels fp16 | 16.9 ms · kernels fp16 | 288 ms · kernels fp16 |
| [`oneformer-swinl-ade20k`](models/segmentation.md#oneformer) | 1127 ms · portable fp32 | 780 ms · portable fp16 | 134 ms · kernels fp16 | 47.2 ms · kernels fp16 | 109 ms · kernels fp16 | 58.9 ms · kernels fp16 | 31.4 ms · kernels fp16 | 356 ms · kernels fp16 |
| [`pspnet-r101-d8-ade20k`](models/segmentation.md#mmseg) | 411 ms · portable fp16 | 376 ms · kernels fp16 | 28.1 ms · kernels fp16 | 11.3 ms · kernels fp16 | 28.8 ms · kernels fp16 | – | 10.3 ms · kernels fp16 | 140 ms · kernels fp16 |
| [`sapiens-seg-0.3b-goliath`](models/segmentation.md#sapiens) | 1517 ms · portable fp16 | 1180 ms · portable fp16 | 135 ms · kernels fp16 | 39.7 ms · kernels fp16 | 97.7 ms · kernels fp16 | 34.4 ms · kernels fp16 | 24.4 ms · portable fp16 | 526 ms · kernels fp16 |
| [`sapiens-seg-1b-goliath`](models/segmentation.md#sapiens) | 3113 ms · portable fp16 | 2675 ms · portable fp16 | 305 ms · kernels fp16 | 81.4 ms · kernels fp16 | 200 ms · kernels fp16 | 67.8 ms · kernels fp16 | 45.5 ms · portable fp16 | 1161 ms · kernels fp16 |
| [`segformer-b0-ade20k`](models/segmentation.md#segformer) | 106 ms · portable fp32 | 26.3 ms · portable fp16 | 3.91 ms · kernels fp16 | 1.76 ms · kernels fp16 | 3.79 ms · kernels fp16 | 3.43 ms · kernels fp16 | 1.24 ms · kernels fp16 | 16.7 ms · kernels fp16 |
| [`segformer-b5-ade20k`](models/segmentation.md#segformer) | 375 ms · portable fp16 | 221 ms · portable fp16 | 34.5 ms · kernels fp16 | 9.82 ms · kernels fp16 | 28.5 ms · kernels fp16 | 18.3 ms · kernels fp16 | 8.22 ms · kernels fp16 | 149 ms · kernels fp16 |
| [`segnext-mscan-b-ade20k`](models/segmentation.md#segnext) | 189 ms · portable fp16 | 72.9 ms · portable fp16 | 14.2 ms · kernels fp16 | 5.14 ms · kernels fp16 | 13.4 ms · kernels fp16 | – | – | 60.9 ms · kernels fp16 |
| [`segnext-mscan-l-ade20k`](models/segmentation.md#segnext) | 276 ms · portable fp16 | 127 ms · kernels fp16 | 22.7 ms · kernels fp16 | 8.13 ms · kernels fp16 | 21.8 ms · kernels fp16 | – | – | 101 ms · kernels fp16 |
| [`segnext-mscan-s-ade20k`](models/segmentation.md#segnext) | 139 ms · portable fp16 | 44.3 ms · portable fp16 | 8.78 ms · kernels fp16 | 3.23 ms · kernels fp16 | 8.14 ms · kernels fp16 | – | – | 35.1 ms · kernels fp16 |
| [`segnext-mscan-t-ade20k`](models/segmentation.md#segnext) | 120 ms · portable fp16 | 35.9 ms · portable fp16 | 6.79 ms · kernels fp16 | 2.92 ms · kernels fp16 | 6.53 ms · kernels fp16 | – | – | 24.7 ms · kernels fp16 |

#### Matting, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`ben2`](models/matting.md#ben2) | 1148 ms · portable fp32 | 866 ms · portable fp16 | 107 ms · kernels fp16 | 38.5 ms · kernels fp16 | 82.6 ms · kernels fp16 | 321 ms · kernels fp16 |
| [`birefnet`](models/matting.md#birefnet) | 1152 ms · portable fp16 | 911 ms · portable fp16 | 123 ms · kernels fp16 | 35.4 ms · kernels fp16 | 94.6 ms · kernels fp16 | 383 ms · kernels fp16 |
| [`birefnet-hr-matting`](models/matting.md#birefnet) | 6447 ms · portable fp16 | 3215 ms · portable fp16 | – | – | – | 1541 ms · kernels fp16 |
| [`birefnet-lite`](models/matting.md#birefnet) | 419 ms · portable fp16 | 287 ms · portable fp16 | 48.4 ms · kernels fp16 | 24.0 ms · kernels fp16 | 40.3 ms · kernels fp16 | 179 ms · kernels fp16 |
| [`birefnet-matting`](models/matting.md#birefnet) | 1160 ms · portable fp16 | 897 ms · portable fp16 | – | – | – | 391 ms · kernels fp16 |
| [`birefnet-portrait`](models/matting.md#birefnet) | 1150 ms · portable fp16 | 907 ms · portable fp16 | – | – | – | 393 ms · kernels fp16 |
| [`inspyrenet`](models/matting.md#inspyrenet) | 702 ms · portable fp16 | 622 ms · portable fp16 | 99.5 ms · kernels fp16 | 29.7 ms · kernels fp16 | 75.5 ms · kernels fp16 | 280 ms · kernels fp16 |
| [`inspyrenet-fast`](models/matting.md#inspyrenet) | 154 ms · portable fp16 | 102 ms · portable fp16 | 12.7 ms · kernels fp16 | 5.53 ms · kernels fp16 | 11.8 ms · kernels fp16 | 46.8 ms · kernels fp16 |
| [`isnet`](models/matting.md#isnet) | 127 ms · portable fp16 | 89.4 ms · kernels fp16 | 16.2 ms · kernels fp16 | 12.5 ms · kernels fp16 | 13.1 ms · kernels fp16 | 54.8 ms · kernels fp16 |
| [`isnet-general-use`](models/matting.md#isnet) | 130 ms · portable fp16 | 96.8 ms · kernels fp16 | 16.8 ms · kernels fp16 | 12.3 ms · kernels fp16 | 13.0 ms · kernels fp16 | 54.7 ms · kernels fp16 |
| [`matanyone`](models/matting.md#matanyone) | 3080 ms · portable fp16 | 2889 ms · portable fp16 | 819 ms · kernels fp16 | 258 ms · kernels fp16 | 590 ms · kernels fp16 | 1751 ms · kernels fp16 |
| [`rmbg-2.0`](models/matting.md#birefnet) | 1008 ms · portable fp16 | 876 ms · portable fp16 | 124 ms · kernels fp16 | 34.6 ms · kernels fp16 | 95.1 ms · kernels fp16 | 385 ms · kernels fp16 |
| [`u2net`](models/matting.md#u2net) | 79.4 ms · portable fp16 | 58.0 ms · portable fp16 | 5.70 ms · kernels fp16 | 2.99 ms · kernels fp16 | 5.74 ms · kernels fp16 | 23.7 ms · kernels fp16 |
| [`u2net-human-seg`](models/matting.md#u2net) | 75.1 ms · portable fp16 | 57.6 ms · portable fp16 | 5.59 ms · kernels fp16 | 3.02 ms · kernels fp16 | 5.83 ms · kernels fp16 | 24.2 ms · kernels fp16 |
| [`u2netp`](models/matting.md#u2net) | 50.2 ms · portable fp16 | 26.1 ms · portable fp16 | 3.32 ms · kernels fp16 | 1.99 ms · kernels fp16 | 3.40 ms · kernels fp16 | 14.4 ms · kernels fp16 |
| [`vitmatte-b`](models/matting.md#vitmatte) | 2740 ms · portable fp16 | 1077 ms · portable fp16 | 150 ms · kernels fp16 | 40.7 ms · kernels fp16 | 121 ms · kernels fp16 | 509 ms · kernels fp16 |
| [`vitmatte-s`](models/matting.md#vitmatte) | 1254 ms · portable fp16 | 543 ms · portable fp16 | 79.9 ms · kernels fp16 | 23.3 ms · kernels fp16 | 69.1 ms · kernels fp16 | 269 ms · kernels fp16 |

#### Edges, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | Jetson Orin Nano Super 8 GB |
|---|---|---|---|
| [`anyline`](models/edges.md#anyline) | 149 ms · portable fp16 | 77.0 ms · portable fp16 | 72.2 ms · kernels fp16 |
| [`hed`](models/edges.md#hed) | 78.7 ms · portable fp16 | 75.7 ms · portable fp16 | 37.8 ms · kernels fp16 |
| [`lineart`](models/edges.md#lineart) | 96.8 ms · portable fp16 | 83.4 ms · portable fp16 | 55.4 ms · kernels fp16 |
| [`lineart-anime`](models/edges.md#lineart_anime) | 79.2 ms · portable fp16 | 61.1 ms · portable fp16 | 25.7 ms · kernels fp16 |
| [`lineart-coarse`](models/edges.md#lineart) | 96.9 ms · portable fp16 | 83.5 ms · portable fp16 | 55.5 ms · kernels fp16 |
| [`mlsd`](models/edges.md#mlsd) | 57.6 ms · portable fp16 | 40.6 ms · portable fp16 | 24.9 ms · kernels fp16 |
| [`pidinet`](models/edges.md#pidinet) | 104 ms · portable fp16 | 88.9 ms · kernels fp16 | 57.5 ms · kernels fp16 |
| [`teed`](models/edges.md#teed) | 23.0 ms · portable fp16 | 14.0 ms · portable fp16 | 10.9 ms · kernels fp16 |

#### Promptable segmentation, 1024x1024

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|
| [`clipseg`](models/promptable_segmentation.md#clipseg) | 37.7 ms · portable fp16 | 32.3 ms · portable fp16 | 3.37 ms · kernels fp16 | 1.95 ms · kernels fp16 | 3.00 ms · kernels fp16 | – | – | 15.1 ms · kernels fp16 |
| [`edgetam`](models/promptable_segmentation.md#edgetam) | 54.7 ms · portable fp16 | 34.4 ms · portable fp16 | – | – | – | – | – | 27.9 ms · kernels fp16 |
| [`efficientvit-sam-l0`](models/promptable_segmentation.md#efficientvit_sam) | 51.4 ms · portable fp32 | 44.8 ms · portable fp32 | 19.0 ms · portable fp16 | 2.81 ms · kernels fp16 | 5.46 ms · kernels fp16 | – | – | 22.3 ms · kernels fp16 |
| [`efficientvit-sam-l1`](models/promptable_segmentation.md#efficientvit_sam) | 75.2 ms · portable fp32 | 56.4 ms · portable fp32 | 6.73 ms · kernels fp16 | 3.16 ms · kernels fp16 | 6.27 ms · kernels fp16 | – | – | 57.0 ms · portable fp16 |
| [`efficientvit-sam-l2`](models/promptable_segmentation.md#efficientvit_sam) | 91.2 ms · portable fp32 | 66.3 ms · portable fp32 | 8.00 ms · kernels fp16 | 20.6 ms · portable fp16 | 7.45 ms · kernels fp16 | – | – | 31.3 ms · kernels fp16 |
| [`efficientvit-sam-xl0`](models/promptable_segmentation.md#efficientvit_sam) | 167 ms · portable fp32 | 109 ms · portable fp32 | 12.9 ms · kernels fp16 | 5.71 ms · kernels fp16 | 15.6 ms · portable fp16 | – | – | 68.8 ms · kernels fp16 |
| [`efficientvit-sam-xl1`](models/promptable_segmentation.md#efficientvit_sam) | 259 ms · portable fp32 | 207 ms · portable fp32 | 20.1 ms · kernels fp16 | 8.41 ms · kernels fp16 | 17.7 ms · kernels fp16 | – | – | 105 ms · kernels fp16 |
| [`insid3-vitl16`](models/promptable_segmentation.md#insid3) | 2510 ms · portable fp16 | 2286 ms · portable fp16 | 211 ms · kernels fp16 | 60.4 ms · kernels fp16 | 173 ms · kernels fp16 | – | – | 1118 ms · kernels fp16 |
| [`mobile-sam`](models/promptable_segmentation.md#mobile_sam) | 69.9 ms · portable fp16 | 56.7 ms · portable fp16 | – | 11.4 ms · portable fp16 | 10.2 ms · portable fp16 | – | – | 76.3 ms · portable fp16 |
| [`sam-hq-vit-b`](models/promptable_segmentation.md#sam_hq) | 645 ms · portable fp32 | 351 ms · portable fp16 | 38.3 ms · kernels fp16 | 13.1 ms · kernels fp16 | 35.6 ms · kernels fp16 | – | – | 201 ms · kernels fp16 |
| [`sam-hq-vit-h`](models/promptable_segmentation.md#sam_hq) | 2347 ms · portable fp16 | 1596 ms · portable fp16 | 199 ms · kernels fp16 | 56.7 ms · kernels fp16 | 169 ms · kernels fp16 | – | – | 836 ms · kernels fp16 |
| [`sam-hq-vit-l`](models/promptable_segmentation.md#sam_hq) | 1292 ms · portable fp16 | 868 ms · portable fp16 | 123 ms · portable fp16 | 34.7 ms · portable fp16 | 97.4 ms · portable fp16 | – | – | 450 ms · kernels fp16 |
| [`sam-vit-b`](models/promptable_segmentation.md#sam) | 600 ms · portable fp16 | 337 ms · portable fp16 | 40.7 ms · kernels fp16 | 15.7 ms · kernels fp16 | 35.1 ms · kernels fp16 | 19.2 ms · kernels fp16 | 10.3 ms · kernels fp16 | 181 ms · kernels fp16 |
| [`sam-vit-h`](models/promptable_segmentation.md#sam) | 2333 ms · portable fp16 | 1623 ms · portable fp16 | 189 ms · kernels fp16 | 59.1 ms · kernels fp16 | 168 ms · kernels fp16 | 61.3 ms · kernels fp16 | 35.1 ms · kernels fp16 | 821 ms · kernels fp16 |
| [`sam-vit-l`](models/promptable_segmentation.md#sam) | 1279 ms · portable fp16 | 860 ms · portable fp16 | 102 ms · kernels fp16 | 32.5 ms · kernels fp16 | 91.4 ms · kernels fp16 | 37.5 ms · kernels fp16 | 19.6 ms · kernels fp16 | 431 ms · kernels fp16 |
| [`sam2.1-hiera-base-plus`](models/promptable_segmentation.md#sam2) | 394 ms · portable fp16 | 230 ms · portable fp16 | 31.7 ms · kernels fp16 | 10.3 ms · kernels fp16 | 29.1 ms · kernels fp16 | 15.8 ms · portable fp16 | 7.78 ms · portable fp16 | 133 ms · kernels fp16 |
| [`sam2.1-hiera-large`](models/promptable_segmentation.md#sam2) | 544 ms · portable fp16 | 516 ms · portable fp16 | 65.8 ms · kernels fp16 | 21.4 ms · kernels fp16 | 59.3 ms · kernels fp16 | 27.1 ms · portable fp16 | 13.8 ms · portable fp16 | 292 ms · kernels fp16 |
| [`sam2.1-hiera-small`](models/promptable_segmentation.md#sam2) | 148 ms · portable fp16 | 133 ms · portable fp16 | 19.7 ms · kernels fp16 | 8.64 ms · kernels fp16 | 17.5 ms · kernels fp16 | – | 5.43 ms · portable fp16 | 131 ms · portable fp16 |
| [`sam2.1-hiera-tiny`](models/promptable_segmentation.md#sam2) | 129 ms · portable fp16 | 114 ms · portable fp16 | 17.6 ms · kernels fp16 | 8.14 ms · kernels fp16 | 15.6 ms · kernels fp16 | 12.0 ms · portable fp16 | 5.11 ms · kernels fp16 | 67.3 ms · kernels fp16 |
| [`sam3`](models/promptable_segmentation.md#sam3) | 3620 ms · portable fp32 | 1572 ms · portable fp16 | 161 ms · kernels fp16 | 48.6 ms · kernels fp16 | 136 ms · kernels fp16 | 50.8 ms · kernels fp16 | 29.5 ms · kernels fp16 | 735 ms · kernels fp16 |
| [`sam3.1`](models/promptable_segmentation.md#sam3) | 3803 ms · portable fp16 | 1539 ms · portable fp16 | – | – | – | – | – | 764 ms · kernels fp16 |

#### Detection, 800x1344

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|
| [`deepforest-bird`](models/detection.md#deepforest) | 154 ms · portable fp32 | 136 ms · portable fp16 | – | – | – | – | – | 62.4 ms · kernels fp16 |
| [`deepforest-tree`](models/detection.md#deepforest) | 156 ms · portable fp32 | 142 ms · portable fp16 | – | – | – | – | – | 64.4 ms · kernels fp16 |
| [`deim-l-coco`](models/detection.md#dfine) | 71.0 ms · portable fp16 | 45.8 ms · portable fp16 | 7.65 ms · kernels fp16 | 4.31 ms · kernels fp16 | 7.52 ms · kernels fp16 | – | – | 22.1 ms · kernels fp16 |
| [`deim-m-coco`](models/detection.md#dfine) | 57.3 ms · portable fp16 | 30.4 ms · portable fp16 | 5.97 ms · kernels fp16 | 3.50 ms · kernels fp16 | 6.12 ms · kernels fp16 | – | – | 16.6 ms · kernels fp16 |
| [`deim-n-coco`](models/detection.md#dfine) | 22.9 ms · portable fp16 | 10.9 ms · portable fp16 | 3.19 ms · kernels fp16 | 2.29 ms · kernels fp16 | 3.41 ms · kernels fp16 | – | – | 6.43 ms · kernels fp16 |
| [`deim-s-coco`](models/detection.md#dfine) | 40.9 ms · portable fp16 | 18.0 ms · portable fp16 | 4.41 ms · kernels fp16 | 2.90 ms · kernels fp16 | 4.74 ms · kernels fp16 | – | – | 10.3 ms · kernels fp16 |
| [`deim-x-coco`](models/detection.md#dfine) | 97.7 ms · portable fp16 | 80.8 ms · portable fp16 | 11.4 ms · kernels fp16 | 5.47 ms · kernels fp16 | 10.7 ms · kernels fp16 | – | – | 37.8 ms · kernels fp16 |
| [`detr-r101-coco`](models/detection.md#detr) | 153 ms · portable fp16 | 119 ms · portable fp16 | 12.8 ms · kernels fp16 | 9.91 ms · kernels fp16 | 11.6 ms · kernels fp16 | 10.6 ms · kernels fp16 | 3.52 ms · kernels fp16 | 60.6 ms · kernels fp16 |
| [`detr-r50-coco`](models/detection.md#detr) | 105 ms · portable fp16 | 75.8 ms · portable fp16 | 11.8 ms · kernels fp16 | 8.21 ms · kernels fp16 | 8.64 ms · kernels fp16 | 8.82 ms · kernels fp16 | 3.14 ms · kernels fp16 | 40.9 ms · kernels fp16 |
| [`dfine-l-coco`](models/detection.md#dfine) | 71.0 ms · portable fp16 | 41.3 ms · portable fp16 | 9.47 ms · kernels fp16 | 5.16 ms · kernels fp16 | 9.48 ms · kernels fp16 | 9.36 ms · kernels fp16 | 4.23 ms · kernels fp16 | 22.2 ms · kernels fp16 |
| [`dfine-l-obj2coco`](models/detection.md#dfine) | 66.0 ms · portable fp16 | 41.3 ms · portable fp16 | – | – | – | – | – | 21.9 ms · kernels fp16 |
| [`dfine-m-coco`](models/detection.md#dfine) | 56.6 ms · portable fp16 | 31.1 ms · portable fp16 | 6.01 ms · kernels fp16 | 3.50 ms · kernels fp16 | 6.19 ms · kernels fp16 | – | 3.30 ms · kernels fp16 | 16.2 ms · kernels fp16 |
| [`dfine-m-obj2coco`](models/detection.md#dfine) | 52.3 ms · portable fp16 | 27.7 ms · portable fp16 | – | – | – | – | – | 16.4 ms · kernels fp16 |
| [`dfine-n-coco`](models/detection.md#dfine) | 25.2 ms · portable fp16 | 10.0 ms · portable fp16 | 3.45 ms · kernels fp16 | 2.41 ms · kernels fp16 | 3.68 ms · kernels fp16 | 4.06 ms · kernels fp16 | 1.89 ms · kernels fp16 | 6.50 ms · kernels fp16 |
| [`dfine-s-coco`](models/detection.md#dfine) | 41.0 ms · portable fp16 | 17.0 ms · portable fp16 | 4.53 ms · kernels fp16 | 2.91 ms · kernels fp16 | 4.72 ms · kernels fp16 | – | 2.37 ms · kernels fp16 | 10.1 ms · kernels fp16 |
| [`dfine-s-obj2coco`](models/detection.md#dfine) | 37.1 ms · portable fp16 | 16.6 ms · portable fp16 | – | – | – | – | – | 10.2 ms · kernels fp16 |
| [`dfine-x-coco`](models/detection.md#dfine) | 101 ms · portable fp16 | 71.3 ms · portable fp16 | 14.8 ms · kernels fp16 | 6.81 ms · kernels fp16 | 14.4 ms · kernels fp16 | 13.1 ms · kernels fp16 | 6.05 ms · kernels fp16 | 36.6 ms · kernels fp16 |
| [`dfine-x-obj2coco`](models/detection.md#dfine) | 92.3 ms · portable fp16 | 70.5 ms · portable fp16 | – | – | – | – | – | 37.8 ms · kernels fp16 |
| [`faster-rcnn-r50-fpn-3x-coco`](models/detection.md#rcnn) | 192 ms · portable fp16 | 148 ms · portable fp16 | 19.6 ms · kernels fp16 | 10.6 ms · kernels fp16 | 18.1 ms · kernels fp16 | 13.0 ms · kernels fp16 | 5.86 ms · kernels fp16 | 83.4 ms · kernels fp16 |
| [`grounding-dino-base`](models/detection.md#grounding_dino) | 1075 ms · portable fp32 | 611 ms · portable fp16 | 130 ms · kernels fp16 | 48.5 ms · kernels fp16 | 105 ms · kernels fp16 | – | – | 243 ms · kernels fp16 |
| [`grounding-dino-tiny`](models/detection.md#grounding_dino) | 846 ms · portable fp32 | 391 ms · portable fp16 | 104 ms · kernels fp16 | 40.2 ms · kernels fp16 | 84.2 ms · kernels fp16 | – | – | 183 ms · kernels fp16 |
| [`llmdet-base`](models/detection.md#grounding_dino) | 1088 ms · portable fp32 | 631 ms · portable fp16 | – | – | – | – | – | 245 ms · kernels fp16 |
| [`llmdet-large`](models/detection.md#grounding_dino) | 4100 ms · portable fp32 | 1666 ms · portable fp16 | – | – | – | – | – | 707 ms · kernels fp16 |
| [`llmdet-tiny`](models/detection.md#grounding_dino) | 885 ms · portable fp32 | 388 ms · portable fp16 | – | – | – | – | – | 184 ms · kernels fp16 |
| [`lw-detr-large-coco`](models/detection.md#lwdetr) | 72.7 ms · portable fp16 | 60.4 ms · portable fp16 | 6.25 ms · kernels fp16 | 2.98 ms · kernels fp16 | 6.31 ms · kernels fp16 | – | – | 29.4 ms · kernels fp16 |
| [`lw-detr-medium-coco`](models/detection.md#lwdetr) | 47.2 ms · portable fp16 | 43.7 ms · portable fp16 | 3.98 ms · kernels fp16 | 2.18 ms · kernels fp16 | 4.14 ms · kernels fp16 | – | – | 20.1 ms · kernels fp16 |
| [`lw-detr-small-coco`](models/detection.md#lwdetr) | 54.7 ms · portable fp16 | 31.6 ms · portable fp16 | 2.79 ms · kernels fp16 | 1.81 ms · kernels fp16 | 2.99 ms · kernels fp16 | – | – | 14.6 ms · kernels fp16 |
| [`lw-detr-tiny-coco`](models/detection.md#lwdetr) | 41.2 ms · portable fp16 | 23.4 ms · portable fp16 | 12.4 ms · portable fp16 | 1.52 ms · kernels fp16 | 7.75 ms · portable fp16 | – | – | 11.7 ms · kernels fp16 |
| [`lw-detr-xlarge-coco`](models/detection.md#lwdetr) | 130 ms · portable fp16 | 105 ms · portable fp16 | 12.0 ms · kernels fp16 | 12.6 ms · portable fp16 | 11.5 ms · kernels fp16 | – | – | 53.1 ms · kernels fp16 |
| [`mask-rcnn-r50-fpn-3x-coco`](models/detection.md#rcnn) | 203 ms · portable fp16 | 157 ms · portable fp16 | 22.1 ms · kernels fp16 | 11.8 ms · kernels fp16 | 20.1 ms · kernels fp16 | 14.7 ms · kernels fp16 | 6.55 ms · kernels fp16 | 89.8 ms · kernels fp16 |
| [`mm-grounding-dino-base`](models/detection.md#grounding_dino) | 1273 ms · portable fp32 | 627 ms · portable fp16 | 131 ms · kernels fp16 | 51.1 ms · kernels fp16 | 106 ms · kernels fp16 | – | – | 243 ms · kernels fp16 |
| [`mm-grounding-dino-large`](models/detection.md#grounding_dino) | 4110 ms · portable fp32 | 1660 ms · portable fp16 | – | – | – | – | – | 703 ms · kernels fp16 |
| [`mm-grounding-dino-tiny`](models/detection.md#grounding_dino) | 1104 ms · portable fp32 | 384 ms · portable fp16 | 104 ms · kernels fp16 | 42.7 ms · kernels fp16 | 84.4 ms · kernels fp16 | – | – | 183 ms · kernels fp16 |
| [`owlv2-b16`](models/detection.md#owlv2) | 394 ms · portable fp32 | 287 ms · portable fp16 | 30.2 ms · portable fp16 | 8.97 ms · portable fp16 | 27.0 ms · portable fp16 | – | – | 147 ms · kernels fp16 |
| [`owlv2-l14`](models/detection.md#owlv2) | 2047 ms · portable fp32 | 1472 ms · portable fp16 | 150 ms · portable fp16 | 45.6 ms · portable fp16 | 119 ms · portable fp16 | – | – | 669 ms · kernels fp16 |
| [`rf-detr-l-coco`](models/detection.md#rfdetr) | 75.5 ms · portable fp16 | 54.0 ms · portable fp16 | 5.20 ms · kernels fp16 | 2.79 ms · kernels fp16 | 4.97 ms · kernels fp16 | – | – | 22.7 ms · kernels fp16 |
| [`rf-detr-m-coco`](models/detection.md#rfdetr) | 55.5 ms · portable fp16 | 31.9 ms · portable fp16 | 4.12 ms · kernels fp16 | 2.28 ms · kernels fp16 | 3.56 ms · kernels fp16 | – | – | 16.8 ms · kernels fp16 |
| [`rf-detr-n-coco`](models/detection.md#rfdetr) | 30.3 ms · portable fp16 | 16.5 ms · portable fp16 | 2.51 ms · kernels fp16 | 1.68 ms · kernels fp16 | 2.31 ms · kernels fp16 | – | – | 9.39 ms · kernels fp16 |
| [`rf-detr-s-coco`](models/detection.md#rfdetr) | 44.9 ms · portable fp16 | 25.4 ms · portable fp16 | 3.23 ms · kernels fp16 | 2.03 ms · kernels fp16 | 3.14 ms · kernels fp16 | – | – | 13.7 ms · kernels fp16 |
| [`rf-detr-seg-2xl-coco`](models/detection.md#rfdetr) | 184 ms · portable fp16 | 135 ms · portable fp16 | 30.3 ms · portable fp16 | 5.62 ms · kernels fp16 | 15.6 ms · kernels fp16 | – | – | 68.8 ms · kernels fp16 |
| [`rf-detr-seg-l-coco`](models/detection.md#rfdetr) | 89.2 ms · portable fp32 | 52.9 ms · portable fp16 | 6.78 ms · kernels fp16 | 3.14 ms · kernels fp16 | 6.60 ms · kernels fp16 | – | – | 27.3 ms · kernels fp16 |
| [`rf-detr-seg-m-coco`](models/detection.md#rfdetr) | 64.7 ms · portable fp16 | 40.3 ms · portable fp16 | 5.52 ms · kernels fp16 | 2.80 ms · kernels fp16 | 5.10 ms · kernels fp16 | – | – | 21.8 ms · kernels fp16 |
| [`rf-detr-seg-n-coco`](models/detection.md#rfdetr) | 41.8 ms · portable fp16 | 23.6 ms · portable fp16 | 3.42 ms · kernels fp16 | 2.17 ms · kernels fp16 | 3.16 ms · kernels fp16 | – | – | 13.2 ms · kernels fp16 |
| [`rf-detr-seg-s-coco`](models/detection.md#rfdetr) | 50.1 ms · portable fp16 | 31.0 ms · portable fp16 | 4.11 ms · kernels fp16 | 2.42 ms · kernels fp16 | 3.83 ms · kernels fp16 | – | – | 16.5 ms · kernels fp16 |
| [`rf-detr-seg-xl-coco`](models/detection.md#rfdetr) | 124 ms · portable fp16 | 86.6 ms · portable fp16 | 11.2 ms · kernels fp16 | 4.17 ms · kernels fp16 | 10.1 ms · kernels fp16 | – | – | 44.3 ms · kernels fp16 |
| [`rtdetrv2-l-coco`](models/detection.md#rtdetrv2) | 77.3 ms · portable fp16 | 50.4 ms · portable fp16 | 7.20 ms · kernels fp16 | 3.82 ms · kernels fp16 | 7.63 ms · kernels fp16 | 6.65 ms · kernels fp16 | 3.31 ms · kernels fp16 | 24.9 ms · kernels fp16 |
| [`rtdetrv2-m-coco`](models/detection.md#rtdetrv2) | 55.0 ms · portable fp16 | 37.8 ms · portable fp16 | 5.87 ms · kernels fp16 | 3.11 ms · kernels fp16 | 5.63 ms · kernels fp16 | – | 2.68 ms · kernels fp16 | 16.5 ms · kernels fp16 |
| [`rtdetrv2-ms-coco`](models/detection.md#rtdetrv2) | 62.7 ms · portable fp16 | 41.3 ms · portable fp16 | 5.72 ms · kernels fp16 | 3.06 ms · kernels fp16 | 6.07 ms · kernels fp16 | – | 2.57 ms · kernels fp16 | 20.8 ms · kernels fp16 |
| [`rtdetrv2-s-coco`](models/detection.md#rtdetrv2) | 44.0 ms · portable fp32 | 26.6 ms · portable fp16 | 4.56 ms · kernels fp16 | 2.76 ms · kernels fp16 | 4.88 ms · kernels fp16 | 4.74 ms · kernels fp16 | 2.21 ms · kernels fp16 | 12.4 ms · kernels fp16 |
| [`rtdetrv2-x-coco`](models/detection.md#rtdetrv2) | 109 ms · portable fp16 | 92.2 ms · portable fp16 | 10.1 ms · kernels fp16 | 4.89 ms · kernels fp16 | 10.4 ms · kernels fp16 | 8.11 ms · kernels fp16 | 4.07 ms · kernels fp16 | 38.5 ms · kernels fp16 |
| [`rtdetrv4-l-coco`](models/detection.md#dfine) | 71.0 ms · portable fp16 | 50.6 ms · portable fp16 | – | – | – | – | – | 22.7 ms · kernels fp16 |
| [`rtdetrv4-m-coco`](models/detection.md#dfine) | 57.6 ms · portable fp16 | 29.6 ms · portable fp16 | – | – | – | – | – | 16.3 ms · kernels fp16 |
| [`rtdetrv4-s-coco`](models/detection.md#dfine) | 40.9 ms · portable fp16 | 17.4 ms · portable fp16 | – | – | – | – | – | 10.2 ms · kernels fp16 |
| [`rtdetrv4-x-coco`](models/detection.md#dfine) | 98.1 ms · portable fp16 | 74.8 ms · portable fp16 | – | – | – | – | – | 38.5 ms · kernels fp16 |
| [`rtmdet-l-coco`](models/detection.md#rtmdet) | 75.8 ms · portable fp16 | 67.0 ms · portable fp16 | 6.82 ms · kernels fp16 | 3.64 ms · kernels fp16 | 6.46 ms · kernels fp16 | – | – | 32.2 ms · kernels fp16 |
| [`rtmdet-m-coco`](models/detection.md#rtmdet) | 51.4 ms · portable fp16 | 48.6 ms · portable fp16 | 5.02 ms · kernels fp16 | 3.01 ms · kernels fp16 | 4.77 ms · kernels fp16 | – | – | 22.2 ms · kernels fp16 |
| [`rtmdet-m-person`](models/detection.md#rtmdet) | 48.8 ms · portable fp16 | 43.7 ms · portable fp16 | 4.49 ms · kernels fp16 | 2.56 ms · kernels fp16 | 4.37 ms · kernels fp16 | – | – | 20.0 ms · kernels fp16 |
| [`rtmdet-nano-person`](models/detection.md#rtmdet) | 14.3 ms · portable fp16 | 6.29 ms · portable fp32 | 2.37 ms · kernels fp16 | 1.79 ms · kernels fp16 | 2.11 ms · kernels fp16 | – | – | 5.46 ms · kernels fp16 |
| [`rtmdet-s-coco`](models/detection.md#rtmdet) | 31.0 ms · portable fp16 | 25.1 ms · portable fp16 | 3.24 ms · kernels fp16 | 2.25 ms · kernels fp16 | 3.08 ms · kernels fp16 | – | – | 12.2 ms · kernels fp16 |
| [`rtmdet-tiny-coco`](models/detection.md#rtmdet) | 24.5 ms · portable fp16 | 23.1 ms · portable fp16 | 9.93 ms · portable fp16 | 7.08 ms · portable fp16 | 5.71 ms · portable fp16 | – | – | 10.8 ms · kernels fp16 |
| [`rtmdet-x-coco`](models/detection.md#rtmdet) | 115 ms · portable fp16 | 118 ms · portable fp16 | 12.1 ms · kernels fp16 | 5.04 ms · kernels fp16 | 10.4 ms · kernels fp16 | – | – | 56.6 ms · kernels fp16 |
| [`tatr-detection`](models/detection.md#table_transformer) | 29.4 ms · portable fp16 | 28.9 ms · portable fp16 | – | – | – | – | – | 10.9 ms · kernels fp16 |
| [`tatr-structure`](models/detection.md#table_transformer) | 38.4 ms · portable fp16 | 39.5 ms · portable fp16 | – | – | – | – | – | 16.0 ms · kernels fp16 |
| [`tatr-structure-v1.1`](models/detection.md#table_transformer) | 38.3 ms · portable fp16 | 39.5 ms · portable fp16 | – | – | – | – | – | 16.1 ms · kernels fp16 |
| [`yolox-l`](models/detection.md#yolox) | 79.4 ms · portable fp16 | 53.9 ms · kernels fp16 | 5.80 ms · kernels fp16 | 3.25 ms · kernels fp16 | 5.96 ms · kernels fp16 | – | – | 29.2 ms · kernels fp16 |
| [`yolox-m`](models/detection.md#yolox) | 44.7 ms · portable fp32 | 34.4 ms · kernels fp16 | 7.74 ms · portable fp16 | 7.97 ms · portable fp16 | 5.76 ms · portable fp16 | – | – | 18.7 ms · kernels fp16 |
| [`yolox-s`](models/detection.md#yolox) | 33.4 ms · portable fp32 | 16.1 ms · kernels fp16 | 2.56 ms · kernels fp16 | 1.98 ms · kernels fp16 | 2.81 ms · kernels fp16 | – | – | 10.3 ms · kernels fp16 |
| [`yolox-tiny`](models/detection.md#yolox) | 20.1 ms · portable fp16 | 9.10 ms · kernels fp16 | 8.79 ms · portable fp16 | 6.70 ms · portable fp16 | 4.99 ms · portable fp16 | – | – | 6.32 ms · kernels fp16 |
| [`yolox-x`](models/detection.md#yolox) | 123 ms · portable fp16 | 93.9 ms · kernels fp16 | 10.9 ms · kernels fp16 | 4.64 ms · kernels fp16 | 10.3 ms · portable fp16 | – | – | 50.9 ms · kernels fp16 |

#### Ocr, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`ppocrv5-mobile`](models/ocr.md#ppocrv5) | 550 ms · portable fp16 | 229 ms · portable fp16 | 109 ms · kernels fp16 | 57.4 ms · kernels fp16 | 99.8 ms · kernels fp16 | 195 ms · kernels fp16 |
| [`ppocrv5-server`](models/ocr.md#ppocrv5) | 1668 ms · portable fp16 | 1234 ms · portable fp16 | 254 ms · portable fp16 | 89.1 ms · portable fp16 | 217 ms · kernels fp16 | 634 ms · kernels fp16 |
| [`ppocrv6-medium`](models/ocr.md#ppocrv6) | 1385 ms · portable fp16 | 879 ms · portable fp16 | – | – | – | 475 ms · kernels fp16 |
| [`ppocrv6-small`](models/ocr.md#ppocrv6) | 546 ms · portable fp16 | 273 ms · portable fp16 | – | – | – | 201 ms · kernels fp16 |
| [`ppocrv6-tiny`](models/ocr.md#ppocrv6) | 288 ms · portable fp16 | 111 ms · portable fp16 | – | – | – | 91.5 ms · kernels fp16 |

#### Vision language, 480x640

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | Jetson Orin Nano Super 8 GB |
|---|---|---|---|
| [`florence-2-base`](models/vision_language.md#florence2) | 361 ms · portable fp16 | 236 ms · portable fp16 | 134 ms · kernels fp16 |
| [`florence-2-base-ft`](models/vision_language.md#florence2) | 303 ms · portable fp16 | 232 ms · portable fp16 | 137 ms · kernels fp16 |
| [`florence-2-large`](models/vision_language.md#florence2) | 736 ms · portable fp16 | 606 ms · portable fp16 | 357 ms · kernels fp16 |
| [`florence-2-large-ft`](models/vision_language.md#florence2) | 753 ms · portable fp16 | 631 ms · portable fp16 | 380 ms · kernels fp16 |

#### Pose, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`dwpose-l`](models/pose.md#rtmpose) | 76.3 ms · portable fp16 | 62.7 ms · portable fp16 | 6.35 ms · kernels fp16 | 2.89 ms · kernels fp16 | 6.21 ms · kernels fp16 | 34.2 ms · kernels fp16 |
| [`dwpose-l-384`](models/pose.md#rtmpose) | 155 ms · kernels fp32 | 121 ms · portable fp16 | 12.9 ms · kernels fp16 | 4.50 ms · kernels fp16 | 12.2 ms · kernels fp16 | 70.2 ms · kernels fp16 |
| [`dwpose-m`](models/pose.md#rtmpose) | 49.8 ms · kernels fp32 | 42.1 ms · portable fp16 | 4.68 ms · kernels fp16 | 2.38 ms · kernels fp16 | 4.63 ms · kernels fp16 | 24.6 ms · kernels fp16 |
| [`dwpose-s`](models/pose.md#rtmpose) | 33.3 ms · portable fp16 | 24.8 ms · portable fp16 | 2.87 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.63 ms · kernels fp16 | 14.7 ms · kernels fp16 |
| [`dwpose-t`](models/pose.md#rtmpose) | 23.2 ms · kernels fp32 | 20.4 ms · portable fp16 | 2.73 ms · kernels fp16 | 1.69 ms · kernels fp16 | 2.44 ms · kernels fp16 | 13.2 ms · kernels fp16 |
| [`hrnet-w32`](models/pose.md#hrnet) | 122 ms · portable fp16 | 94.0 ms · portable fp16 | 10.9 ms · kernels fp16 | 5.06 ms · kernels fp16 | 11.2 ms · kernels fp16 | 58.1 ms · kernels fp16 |
| [`hrnet-w32-384`](models/pose.md#hrnet) | 217 ms · portable fp16 | 188 ms · portable fp16 | 23.6 ms · kernels fp16 | 8.23 ms · kernels fp16 | 21.9 ms · kernels fp16 | 121 ms · kernels fp16 |
| [`hrnet-w48`](models/pose.md#hrnet) | 198 ms · portable fp16 | 170 ms · portable fp16 | 21.0 ms · kernels fp16 | 8.12 ms · kernels fp16 | 20.2 ms · kernels fp16 | 91.7 ms · kernels fp16 |
| [`hrnet-w48-384`](models/pose.md#hrnet) | 369 ms · portable fp16 | 345 ms · portable fp16 | 46.6 ms · kernels fp16 | 15.6 ms · kernels fp16 | 41.7 ms · kernels fp16 | 194 ms · kernels fp16 |
| [`retinaface-mobilenet0.25`](models/pose.md#retinaface) | 14.3 ms · portable fp16 | 13.4 ms · portable fp16 | 2.50 ms · kernels fp16 | 1.15 ms · kernels fp16 | 2.50 ms · kernels fp16 | 12.8 ms · kernels fp16 |
| [`retinaface-resnet50`](models/pose.md#retinaface) | 150 ms · portable fp16 | 131 ms · portable fp16 | 28.2 ms · portable fp16 | 7.15 ms · portable fp16 | 13.1 ms · kernels fp16 | 74.6 ms · kernels fp16 |
| [`rf-detr-keypoint-preview`](models/pose.md#rfdetr_keypoint) | 148 ms · portable fp32 | 62.4 ms · portable fp16 | 7.97 ms · kernels fp16 | 3.98 ms · kernels fp16 | 8.04 ms · kernels fp16 | 33.4 ms · kernels fp16 |
| [`rtmo-l`](models/pose.md#rtmo) | 61.9 ms · portable fp16 | 62.5 ms · portable fp16 | 13.5 ms · portable fp16 | 10.8 ms · portable fp16 | 9.85 ms · portable fp16 | 26.7 ms · kernels fp16 |
| [`rtmo-m`](models/pose.md#rtmo) | 43.9 ms · portable fp16 | 41.8 ms · portable fp16 | 12.8 ms · portable fp16 | 10.1 ms · portable fp16 | – | 17.9 ms · kernels fp16 |
| [`rtmo-s`](models/pose.md#rtmo) | 31.0 ms · portable fp16 | 26.4 ms · portable fp16 | 3.83 ms · kernels fp16 | 8.59 ms · portable fp16 | 3.49 ms · kernels fp16 | 10.5 ms · kernels fp16 |
| [`rtmo-t`](models/pose.md#rtmo) | 19.9 ms · portable fp16 | 15.7 ms · portable fp16 | 12.0 ms · portable fp16 | 8.11 ms · portable fp16 | 6.36 ms · portable fp16 | – |
| [`rtmpose-l`](models/pose.md#rtmpose) | 70.0 ms · portable fp16 | 56.3 ms · portable fp16 | 5.75 ms · kernels fp16 | 2.77 ms · kernels fp16 | 5.71 ms · kernels fp16 | 31.6 ms · kernels fp16 |
| [`rtmpose-l-384`](models/pose.md#rtmpose) | 136 ms · portable fp16 | 103 ms · portable fp16 | 11.8 ms · kernels fp16 | 4.25 ms · kernels fp16 | 11.3 ms · kernels fp16 | 65.7 ms · kernels fp16 |
| [`rtmpose-l-halpe26`](models/pose.md#rtmpose) | 83.7 ms · portable fp16 | 54.1 ms · portable fp16 | 5.66 ms · kernels fp16 | 2.80 ms · kernels fp16 | 5.74 ms · kernels fp16 | 31.7 ms · kernels fp16 |
| [`rtmpose-l-halpe26-384`](models/pose.md#rtmpose) | 160 ms · portable fp16 | 103 ms · portable fp16 | 11.7 ms · kernels fp16 | 9.39 ms · portable fp16 | 11.4 ms · kernels fp16 | 66.2 ms · kernels fp16 |
| [`rtmpose-m`](models/pose.md#rtmpose) | 45.6 ms · kernels fp32 | 35.9 ms · portable fp16 | 4.20 ms · kernels fp16 | 2.28 ms · kernels fp16 | 4.28 ms · kernels fp16 | 22.2 ms · kernels fp16 |
| [`rtmpose-m-384`](models/pose.md#rtmpose) | 83.9 ms · kernels fp32 | 67.7 ms · portable fp16 | 8.73 ms · kernels fp16 | 3.41 ms · kernels fp16 | 8.49 ms · kernels fp16 | 44.2 ms · kernels fp16 |
| [`rtmpose-m-ap10k`](models/pose.md#rtmpose) | 65.8 ms · portable fp16 | 43.1 ms · portable fp16 | 5.09 ms · kernels fp16 | 2.66 ms · kernels fp16 | 5.20 ms · kernels fp16 | 27.4 ms · kernels fp16 |
| [`rtmpose-m-face6`](models/pose.md#rtmpose) | 58.3 ms · kernels fp32 | 50.0 ms · portable fp16 | 9.37 ms · portable fp16 | 2.63 ms · kernels fp16 | 8.24 ms · portable fp16 | 29.0 ms · kernels fp16 |
| [`rtmpose-m-halpe26`](models/pose.md#rtmpose) | 54.4 ms · kernels fp32 | 34.8 ms · portable fp16 | 4.20 ms · kernels fp16 | 2.31 ms · kernels fp16 | 4.27 ms · kernels fp16 | 22.3 ms · kernels fp16 |
| [`rtmpose-m-halpe26-384`](models/pose.md#rtmpose) | 100 ms · kernels fp32 | 67.9 ms · portable fp16 | 8.78 ms · kernels fp16 | 7.45 ms · portable fp16 | 8.52 ms · kernels fp16 | 44.3 ms · kernels fp16 |
| [`rtmpose-m-hand5`](models/pose.md#rtmpose) | 52.6 ms · kernels fp32 | 44.0 ms · portable fp16 | 5.07 ms · kernels fp16 | 2.57 ms · kernels fp16 | 7.72 ms · portable fp16 | 27.5 ms · kernels fp16 |
| [`rtmpose-s`](models/pose.md#rtmpose) | 27.2 ms · kernels fp32 | 18.5 ms · portable fp16 | 2.62 ms · kernels fp16 | 1.64 ms · kernels fp16 | 2.33 ms · kernels fp16 | 12.2 ms · kernels fp16 |
| [`rtmpose-s-face6`](models/pose.md#rtmpose) | 32.8 ms · kernels fp32 | 27.3 ms · portable fp16 | 3.24 ms · kernels fp16 | 1.85 ms · kernels fp16 | 3.04 ms · kernels fp16 | 16.5 ms · kernels fp16 |
| [`rtmpose-s-halpe26`](models/pose.md#rtmpose) | 26.9 ms · kernels fp32 | 19.0 ms · portable fp16 | 2.55 ms · kernels fp16 | 1.65 ms · kernels fp16 | 2.38 ms · kernels fp16 | 12.2 ms · kernels fp16 |
| [`rtmpose-t`](models/pose.md#rtmpose) | 20.9 ms · kernels fp32 | 16.1 ms · portable fp16 | 7.63 ms · portable fp16 | 5.65 ms · portable fp16 | 4.49 ms · portable fp16 | 10.8 ms · kernels fp16 |
| [`rtmpose-t-face6`](models/pose.md#rtmpose) | 26.5 ms · kernels fp32 | 20.4 ms · portable fp16 | 2.95 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.77 ms · kernels fp16 | 14.7 ms · kernels fp16 |
| [`rtmpose-t-halpe26`](models/pose.md#rtmpose) | 21.7 ms · kernels fp32 | 16.1 ms · portable fp16 | 2.50 ms · kernels fp16 | 1.59 ms · kernels fp16 | 2.22 ms · kernels fp16 | 11.0 ms · kernels fp16 |
| [`rtmpose-x-halpe26-384`](models/pose.md#rtmpose) | 219 ms · portable fp16 | 165 ms · portable fp16 | 23.5 ms · kernels fp16 | 9.57 ms · portable fp16 | 20.4 ms · kernels fp16 | 201 ms · portable fp16 |
| [`rtmw-l`](models/pose.md#rtmpose) | 125 ms · portable fp16 | 108 ms · portable fp16 | 9.90 ms · kernels fp16 | 4.32 ms · kernels fp16 | 14.7 ms · portable fp16 | 49.8 ms · kernels fp16 |
| [`rtmw-l-384`](models/pose.md#rtmpose) | 259 ms · portable fp16 | 228 ms · portable fp16 | 20.2 ms · kernels fp16 | 6.98 ms · kernels fp16 | 18.4 ms · kernels fp16 | 105 ms · kernels fp16 |
| [`rtmw-m`](models/pose.md#rtmpose) | 90.0 ms · portable fp16 | 74.4 ms · portable fp16 | 7.47 ms · kernels fp16 | 3.48 ms · kernels fp16 | 6.98 ms · kernels fp16 | 36.7 ms · kernels fp16 |
| [`rtmw-x`](models/pose.md#rtmpose) | 191 ms · portable fp16 | 181 ms · portable fp16 | 17.1 ms · kernels fp16 | 6.25 ms · kernels fp16 | 14.7 ms · kernels fp16 | 84.9 ms · kernels fp16 |
| [`rtmw-x-384`](models/pose.md#rtmpose) | 363 ms · portable fp16 | 319 ms · portable fp16 | 40.1 ms · kernels fp16 | 12.3 ms · kernels fp16 | 34.5 ms · kernels fp16 | 184 ms · kernels fp16 |
| [`vitpose-base`](models/pose.md#vitpose) | 172 ms · kernels fp16 | 151 ms · portable fp16 | 17.3 ms · kernels fp16 | 6.39 ms · portable fp16 | 14.3 ms · kernels fp16 | 79.8 ms · kernels fp16 |
| [`vitpose-base-simple`](models/pose.md#vitpose) | 160 ms · kernels fp16 | 151 ms · portable fp16 | 18.0 ms · kernels fp16 | 6.38 ms · portable fp16 | 14.6 ms · kernels fp16 | 73.9 ms · kernels fp16 |
| [`vitpose-plus-base`](models/pose.md#vitpose) | 174 ms · kernels fp16 | 151 ms · portable fp16 | 17.7 ms · kernels fp16 | 6.40 ms · portable fp16 | 14.2 ms · kernels fp16 | 79.3 ms · kernels fp16 |
| [`vitpose-plus-huge`](models/pose.md#vitpose) | 1158 ms · portable fp16 | 899 ms · portable fp16 | 91.1 ms · kernels fp16 | 30.1 ms · kernels fp16 | 82.1 ms · kernels fp16 | 445 ms · kernels fp16 |
| [`vitpose-plus-large`](models/pose.md#vitpose) | 526 ms · kernels fp16 | 455 ms · portable fp16 | 46.2 ms · kernels fp16 | 16.6 ms · kernels fp16 | 40.4 ms · kernels fp16 | 238 ms · kernels fp16 |
| [`vitpose-plus-small`](models/pose.md#vitpose) | 58.3 ms · kernels fp16 | 64.9 ms · portable fp16 | 7.62 ms · kernels fp16 | 3.57 ms · kernels fp16 | 7.38 ms · kernels fp16 | 36.0 ms · kernels fp16 |
| [`yunet-n`](models/pose.md#yunet) | 21.6 ms · portable fp16 | 13.2 ms · portable fp16 | 2.36 ms · kernels fp16 | 0.986 ms · kernels fp16 | 2.01 ms · kernels fp16 | 12.6 ms · kernels fp16 |
| [`yunet-s`](models/pose.md#yunet) | 19.4 ms · portable fp16 | 11.8 ms · portable fp16 | 1.92 ms · kernels fp16 | 0.921 ms · kernels fp16 | 1.84 ms · kernels fp16 | 11.1 ms · kernels fp16 |

#### Features, 224x224

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|
| [`bioclip`](models/features.md#bioclip) | 15.4 ms · portable fp16 | 14.3 ms · portable fp16 | – | – | – | – | – | 7.55 ms · kernels fp16 |
| [`bioclip-2`](models/features.md#bioclip) | 56.1 ms · portable fp16 | 55.1 ms · portable fp16 | – | – | – | – | – | 29.3 ms · kernels fp16 |
| [`c-radio-v3-b`](models/features.md#c_radio) | 18.5 ms · portable fp16 | 14.6 ms · portable fp16 | 1.83 ms · kernels fp16 | 1.14 ms · kernels fp16 | 1.57 ms · kernels fp16 | – | – | 7.32 ms · kernels fp16 |
| [`c-radio-v3-g`](models/features.md#c_radio) | 155 ms · portable fp16 | 160 ms · portable fp16 | 17.4 ms · portable fp16 | 5.56 ms · kernels fp16 | 13.0 ms · kernels fp16 | – | – | 68.8 ms · kernels fp16 |
| [`c-radio-v3-h`](models/features.md#c_radio) | 85.2 ms · portable fp16 | 88.0 ms · portable fp16 | 13.2 ms · portable fp16 | 3.62 ms · kernels fp16 | 8.80 ms · kernels fp16 | – | – | 41.2 ms · kernels fp16 |
| [`c-radio-v3-l`](models/features.md#c_radio) | 50.1 ms · portable fp16 | 48.9 ms · portable fp16 | 5.08 ms · kernels fp16 | 2.28 ms · kernels fp16 | 3.67 ms · kernels fp16 | – | – | 19.5 ms · kernels fp16 |
| [`c-radio-v4-h`](models/features.md#c_radio) | 86.2 ms · portable fp16 | 88.1 ms · portable fp16 | 10.9 ms · kernels fp16 | 3.62 ms · kernels fp16 | 8.85 ms · kernels fp16 | – | – | 39.2 ms · kernels fp16 |
| [`c-radio-v4-so400m`](models/features.md#c_radio) | 58.1 ms · portable fp16 | 61.8 ms · portable fp16 | 6.91 ms · kernels fp16 | 2.69 ms · kernels fp16 | 5.86 ms · kernels fp16 | – | – | 30.9 ms · kernels fp16 |
| [`clip-b16-laion2b`](models/features.md#clip) | 15.5 ms · portable fp16 | 15.1 ms · portable fp16 | 1.83 ms · kernels fp16 | 1.13 ms · kernels fp16 | 1.48 ms · kernels fp16 | – | – | 7.84 ms · kernels fp16 |
| [`clip-b16-openai`](models/features.md#clip) | 15.9 ms · portable fp16 | 14.4 ms · portable fp16 | 1.81 ms · kernels fp16 | 1.13 ms · kernels fp16 | 1.48 ms · kernels fp16 | – | – | 7.97 ms · kernels fp16 |
| [`clip-h14-378-dfn5b`](models/features.md#clip) | 111 ms · portable fp16 | 110 ms · portable fp16 | 12.0 ms · kernels fp16 | 3.99 ms · kernels fp16 | 12.5 ms · portable fp16 | – | – | 60.2 ms · kernels fp16 |
| [`clip-h14-dfn5b`](models/features.md#clip) | 110 ms · portable fp16 | 107 ms · portable fp16 | 13.8 ms · portable fp16 | 3.98 ms · kernels fp16 | 11.2 ms · kernels fp16 | – | – | 60.0 ms · kernels fp16 |
| [`clip-h14-laion2b`](models/features.md#clip) | 102 ms · portable fp16 | 107 ms · portable fp16 | 12.1 ms · portable fp16 | 3.99 ms · kernels fp16 | 11.3 ms · kernels fp16 | – | – | 59.2 ms · kernels fp16 |
| [`clip-l14-336-openai`](models/features.md#clip) | 61.6 ms · portable fp16 | 56.8 ms · portable fp16 | 6.43 ms · kernels fp16 | 2.56 ms · kernels fp16 | 5.54 ms · kernels fp16 | – | – | 29.3 ms · kernels fp16 |
| [`clip-l14-datacompxl`](models/features.md#clip) | 56.0 ms · portable fp16 | 55.2 ms · portable fp16 | 6.50 ms · kernels fp16 | 2.55 ms · kernels fp16 | 5.44 ms · kernels fp16 | – | – | 29.2 ms · kernels fp16 |
| [`clip-l14-dfn2b`](models/features.md#clip) | 58.7 ms · portable fp16 | 58.9 ms · portable fp16 | 6.54 ms · kernels fp16 | 2.56 ms · kernels fp16 | 5.57 ms · kernels fp16 | – | – | 29.3 ms · kernels fp16 |
| [`clip-l14-laion2b`](models/features.md#clip) | 57.8 ms · portable fp16 | 57.2 ms · portable fp16 | 6.50 ms · kernels fp16 | 2.56 ms · kernels fp16 | 5.46 ms · portable fp16 | – | – | 29.3 ms · kernels fp16 |
| [`clip-l14-openai`](models/features.md#clip) | 59.4 ms · portable fp16 | 55.7 ms · portable fp16 | 6.43 ms · kernels fp16 | 2.54 ms · kernels fp16 | 5.49 ms · kernels fp16 | – | – | 29.7 ms · kernels fp16 |
| [`convnext_base.fb_in22k`](models/features.md#convnext_features) | 25.0 ms · portable fp16 | 14.9 ms · portable fp16 | 2.65 ms · kernels fp16 | 1.61 ms · kernels fp16 | 5.66 ms · portable fp16 | – | – | 9.56 ms · kernels fp16 |
| [`convnext_large.fb_in22k`](models/features.md#convnext_features) | 38.1 ms · portable fp16 | 27.0 ms · portable fp16 | 4.13 ms · kernels fp16 | 2.27 ms · kernels fp16 | 3.40 ms · kernels fp16 | – | – | 14.9 ms · kernels fp16 |
| [`convnext_small.fb_in22k`](models/features.md#convnext_features) | 18.7 ms · portable fp16 | 10.6 ms · portable fp16 | 2.16 ms · kernels fp16 | 1.42 ms · kernels fp16 | 1.94 ms · kernels fp16 | – | – | 7.36 ms · kernels fp16 |
| [`convnext_tiny.fb_in22k`](models/features.md#convnext_features) | 12.1 ms · portable fp16 | 6.91 ms · portable fp16 | 1.46 ms · kernels fp16 | 0.912 ms · kernels fp16 | 1.22 ms · kernels fp16 | – | – | 4.76 ms · kernels fp16 |
| [`dinov2-vitb14`](models/features.md#dinov2) | 21.9 ms · portable fp16 | 18.0 ms · portable fp16 | 2.09 ms · kernels fp16 | 1.18 ms · kernels fp16 | 1.70 ms · kernels fp16 | – | 0.985 ms · kernels fp16 | 9.91 ms · kernels fp16 |
| [`dinov2-vitb14-reg`](models/features.md#dinov2) | 46.4 ms · portable fp16 | 18.0 ms · portable fp16 | 2.08 ms · kernels fp16 | 1.18 ms · kernels fp16 | 1.71 ms · kernels fp16 | – | 0.987 ms · kernels fp16 | 9.79 ms · kernels fp16 |
| [`dinov2-vitg14`](models/features.md#dinov2) | 218 ms · portable fp16 | 197 ms · portable fp16 | 22.4 ms · kernels fp16 | 6.66 ms · kernels fp16 | 18.0 ms · kernels fp16 | 9.51 ms · kernels fp16 | 4.95 ms · kernels fp16 | 94.3 ms · kernels fp16 |
| [`dinov2-vitg14-reg`](models/features.md#dinov2) | 261 ms · portable fp16 | 190 ms · portable fp16 | 23.4 ms · kernels fp16 | 6.61 ms · kernels fp16 | 18.0 ms · kernels fp16 | – | 4.94 ms · kernels fp16 | 94.3 ms · kernels fp16 |
| [`dinov2-vitl14`](models/features.md#dinov2) | 58.5 ms · portable fp16 | 55.3 ms · portable fp16 | 6.34 ms · kernels fp16 | 2.39 ms · kernels fp16 | 5.34 ms · portable fp16 | 3.77 ms · kernels fp16 | 2.00 ms · kernels fp16 | 28.7 ms · kernels fp16 |
| [`dinov2-vitl14-reg`](models/features.md#dinov2) | 95.7 ms · portable fp16 | 59.6 ms · portable fp16 | 6.53 ms · kernels fp16 | 2.48 ms · kernels fp16 | 5.28 ms · portable fp16 | – | 2.00 ms · kernels fp16 | 28.7 ms · kernels fp16 |
| [`dinov2-vits14`](models/features.md#dinov2) | 11.9 ms · portable fp16 | 7.73 ms · portable fp32 | 1.05 ms · kernels fp16 | 0.721 ms · kernels fp16 | 0.996 ms · kernels fp16 | 1.40 ms · kernels fp16 | 0.645 ms · kernels fp16 | 4.61 ms · kernels fp16 |
| [`dinov2-vits14-reg`](models/features.md#dinov2) | 23.7 ms · portable fp16 | 6.63 ms · portable fp16 | 1.17 ms · kernels fp16 | 0.786 ms · kernels fp16 | 1.05 ms · kernels fp16 | – | 0.639 ms · kernels fp16 | 4.77 ms · kernels fp16 |
| [`dinov3-convnext-base`](models/features.md#dinov3_convnext) | 22.9 ms · portable fp16 | 14.7 ms · portable fp16 | 2.84 ms · kernels fp16 | 1.93 ms · kernels fp16 | 2.67 ms · kernels fp16 | – | 1.78 ms · portable fp16 | 9.78 ms · kernels fp16 |
| [`dinov3-convnext-large`](models/features.md#dinov3_convnext) | 36.9 ms · portable fp16 | 27.3 ms · kernels fp16 | 4.42 ms · kernels fp16 | 2.36 ms · kernels fp16 | 3.73 ms · kernels fp16 | 4.10 ms · kernels fp16 | 1.88 ms · portable fp16 | 15.0 ms · kernels fp16 |
| [`dinov3-convnext-small`](models/features.md#dinov3_convnext) | 19.3 ms · portable fp16 | 10.5 ms · portable fp16 | 2.38 ms · kernels fp16 | 1.73 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | 1.78 ms · kernels fp16 | 7.59 ms · kernels fp16 |
| [`dinov3-convnext-tiny`](models/features.md#dinov3_convnext) | 10.4 ms · portable fp16 | 5.85 ms · portable fp16 | 1.46 ms · kernels fp16 | 0.965 ms · kernels fp16 | 1.34 ms · kernels fp16 | 1.79 ms · kernels fp16 | 0.973 ms · kernels fp16 | 4.73 ms · kernels fp16 |
| [`dinov3-vitb16`](models/features.md#dinov3) | 18.6 ms · portable fp16 | 13.8 ms · portable fp16 | 1.86 ms · kernels fp16 | 1.08 ms · kernels fp16 | 1.54 ms · kernels fp16 | – | 0.865 ms · kernels fp16 | 7.21 ms · kernels fp16 |
| [`dinov3-vith16plus`](models/features.md#dinov3) | 143 ms · portable fp16 | 114 ms · portable fp16 | 14.2 ms · kernels fp16 | 4.46 ms · kernels fp16 | 11.4 ms · kernels fp16 | 6.54 ms · kernels fp16 | 3.56 ms · kernels fp16 | 51.8 ms · kernels fp16 |
| [`dinov3-vitl16`](models/features.md#dinov3) | 61.5 ms · portable fp16 | 48.7 ms · portable fp16 | 5.22 ms · kernels fp16 | 2.27 ms · kernels fp16 | 3.76 ms · kernels fp16 | 3.64 ms · kernels fp16 | 1.99 ms · kernels fp16 | 18.7 ms · kernels fp16 |
| [`dinov3-vits16`](models/features.md#dinov3) | 10.4 ms · portable fp16 | 5.72 ms · portable fp16 | 1.02 ms · kernels fp16 | 0.727 ms · kernels fp16 | 1.02 ms · kernels fp16 | 1.47 ms · kernels fp16 | 0.654 ms · kernels fp16 | 3.94 ms · kernels fp16 |
| [`pe-core-b16-224`](models/features.md#perception_encoder) | 17.0 ms · kernels fp16 | 14.2 ms · portable fp16 | 1.91 ms · kernels fp16 | 1.20 ms · kernels fp16 | 1.59 ms · kernels fp16 | – | – | 7.95 ms · kernels fp16 |
| [`pe-core-g14-448`](models/features.md#perception_encoder) | 313 ms · kernels fp16 | 251 ms · portable fp16 | 29.8 ms · kernels fp16 | 9.29 ms · kernels fp16 | 20.1 ms · kernels fp16 | – | – | 124 ms · kernels fp16 |
| [`pe-core-l14-336`](models/features.md#perception_encoder) | 58.5 ms · kernels fp16 | 54.9 ms · portable fp16 | 6.84 ms · kernels fp16 | 2.66 ms · kernels fp16 | 5.78 ms · kernels fp16 | – | – | 30.8 ms · kernels fp16 |
| [`pe-core-s16-384`](models/features.md#perception_encoder) | 10.5 ms · kernels fp16 | 6.24 ms · portable fp16 | 8.55 ms · portable fp16 | 6.14 ms · portable fp16 | 5.00 ms · portable fp16 | – | – | 4.62 ms · kernels fp16 |
| [`pe-core-t16-384`](models/features.md#perception_encoder) | 7.43 ms · portable fp32 | 3.22 ms · portable fp16 | 0.982 ms · kernels fp16 | 0.757 ms · kernels fp16 | 0.894 ms · kernels fp16 | – | – | 3.21 ms · kernels fp16 |
| [`pe-spatial-b16-512`](models/features.md#perception_encoder) | 15.9 ms · kernels fp16 | 14.7 ms · portable fp16 | 1.87 ms · kernels fp16 | 1.15 ms · kernels fp16 | 1.52 ms · kernels fp16 | – | – | 8.08 ms · kernels fp16 |
| [`pe-spatial-g14-448`](models/features.md#perception_encoder) | 376 ms · portable fp32 | 250 ms · portable fp16 | 29.7 ms · kernels fp16 | 9.13 ms · kernels fp16 | 19.6 ms · kernels fp16 | – | – | 123 ms · kernels fp16 |
| [`pe-spatial-l14-448`](models/features.md#perception_encoder) | 69.8 ms · kernels fp16 | 54.2 ms · portable fp16 | 6.57 ms · kernels fp16 | 2.61 ms · kernels fp16 | 5.55 ms · kernels fp16 | – | – | 30.1 ms · kernels fp16 |
| [`pe-spatial-s16-512`](models/features.md#perception_encoder) | 8.31 ms · kernels fp16 | 6.06 ms · portable fp16 | 1.16 ms · kernels fp16 | 0.839 ms · kernels fp16 | 1.05 ms · kernels fp16 | – | – | 4.31 ms · kernels fp16 |
| [`pe-spatial-t16-512`](models/features.md#perception_encoder) | 5.91 ms · kernels fp16 | 3.72 ms · portable fp32 | 8.24 ms · portable fp16 | 5.62 ms · portable fp16 | 4.68 ms · portable fp16 | – | – | 2.69 ms · kernels fp16 |
| [`siglip2-b16-256`](models/features.md#siglip2) | 15.9 ms · portable fp16 | 14.8 ms · portable fp16 | 1.92 ms · kernels fp16 | 1.18 ms · kernels fp16 | 1.55 ms · kernels fp16 | – | – | 7.89 ms · kernels fp16 |
| [`siglip2-b16-512`](models/features.md#siglip2) | 15.8 ms · portable fp16 | 14.7 ms · portable fp16 | 1.88 ms · kernels fp16 | 1.19 ms · kernels fp16 | 1.56 ms · kernels fp16 | – | – | 7.83 ms · kernels fp16 |
| [`siglip2-g16-256`](models/features.md#siglip2) | 143 ms · portable fp16 | 150 ms · portable fp16 | 17.3 ms · portable fp16 | 11.5 ms · portable fp16 | 12.4 ms · kernels fp16 | – | – | 68.5 ms · kernels fp16 |
| [`siglip2-g16-384`](models/features.md#siglip2) | 143 ms · portable fp16 | 159 ms · portable fp16 | 17.3 ms · portable fp16 | 13.5 ms · portable fp16 | 12.5 ms · kernels fp16 | – | – | 69.2 ms · kernels fp16 |
| [`siglip2-l16-256`](models/features.md#siglip2) | 45.8 ms · portable fp16 | 44.8 ms · portable fp16 | 5.28 ms · kernels fp16 | 2.35 ms · kernels fp16 | 3.73 ms · kernels fp16 | – | – | 20.7 ms · kernels fp16 |
| [`siglip2-l16-512`](models/features.md#siglip2) | 45.4 ms · portable fp16 | 44.3 ms · portable fp16 | 5.23 ms · kernels fp16 | 2.35 ms · kernels fp16 | 3.84 ms · kernels fp16 | – | – | 20.7 ms · kernels fp16 |
| [`siglip2-so400m14-224`](models/features.md#siglip2) | 70.2 ms · portable fp16 | 66.6 ms · portable fp16 | 7.13 ms · kernels fp16 | 2.80 ms · kernels fp16 | 6.21 ms · kernels fp16 | – | – | 32.6 ms · kernels fp16 |
| [`siglip2-so400m14-378`](models/features.md#siglip2) | 68.9 ms · portable fp16 | 67.6 ms · portable fp16 | 10.4 ms · portable fp16 | 8.00 ms · portable fp16 | 6.11 ms · kernels fp16 | – | – | 33.2 ms · kernels fp16 |
| [`siglip2-so400m16-256`](models/features.md#siglip2) | 59.8 ms · portable fp16 | 62.2 ms · portable fp16 | 6.84 ms · kernels fp16 | 2.79 ms · kernels fp16 | 5.78 ms · kernels fp16 | – | – | 30.5 ms · kernels fp16 |
| [`siglip2-so400m16-512`](models/features.md#siglip2) | 58.2 ms · portable fp16 | 64.7 ms · portable fp16 | 10.2 ms · portable fp16 | 8.11 ms · portable fp16 | 5.65 ms · kernels fp16 | – | – | 30.6 ms · kernels fp16 |
| [`tipsv2-b14`](models/features.md#tipsv2) | 24.0 ms · portable fp16 | 19.1 ms · portable fp16 | 1.99 ms · kernels fp16 | 1.14 ms · kernels fp16 | 1.67 ms · kernels fp16 | – | – | 9.61 ms · kernels fp16 |
| [`tipsv2-l14`](models/features.md#tipsv2) | 61.7 ms · portable fp16 | 57.8 ms · portable fp16 | 6.24 ms · kernels fp16 | 2.42 ms · kernels fp16 | 5.31 ms · portable fp16 | – | – | 28.7 ms · kernels fp16 |
| [`vjepa2-vitg-fpc64-256`](models/features.md#vjepa2) | 148 ms · portable fp16 | 153 ms · portable fp16 | – | – | – | – | – | 64.0 ms · kernels fp16 |
| [`vjepa2-vitl-fpc64-256`](models/features.md#vjepa2) | 49.1 ms · portable fp16 | 45.3 ms · portable fp16 | – | – | – | – | – | 19.6 ms · kernels fp16 |

#### Retrieval, 480x640

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`bioclip-2-text`](models/retrieval.md#image_text) | 62.0 ms · portable fp16 | 55.2 ms · portable fp16 | – | – | – | 29.8 ms · kernels fp16 |
| [`bioclip-text`](models/retrieval.md#image_text) | 20.4 ms · portable fp16 | 15.0 ms · portable fp16 | – | – | – | 8.52 ms · kernels fp16 |
| [`boq-dinov2`](models/retrieval.md#boq) | 48.2 ms · portable fp16 | 34.8 ms · portable fp16 | 7.69 ms · portable fp16 | 5.46 ms · portable fp16 | 4.75 ms · portable fp16 | 17.7 ms · kernels fp16 |
| [`clip-b16-openai-text`](models/retrieval.md#image_text) | 22.1 ms · portable fp16 | 14.8 ms · portable fp16 | – | – | – | 8.30 ms · kernels fp16 |
| [`clip-b32-openai-text`](models/retrieval.md#image_text) | 14.9 ms · portable fp16 | 6.56 ms · portable fp16 | – | – | – | 5.24 ms · kernels fp16 |
| [`clip-l14-openai-text`](models/retrieval.md#image_text) | 66.8 ms · portable fp16 | 55.3 ms · portable fp16 | – | – | – | 30.0 ms · kernels fp16 |
| [`lvface-b`](models/retrieval.md#lvface) | 18.4 ms · portable fp16 | 14.2 ms · portable fp16 | – | – | – | 8.93 ms · kernels fp16 |
| [`lvface-l`](models/retrieval.md#lvface) | 28.3 ms · portable fp16 | 23.9 ms · portable fp16 | – | – | – | 13.9 ms · kernels fp16 |
| [`lvface-s`](models/retrieval.md#lvface) | 10.1 ms · portable fp16 | 8.88 ms · portable fp16 | – | – | – | 5.58 ms · kernels fp16 |
| [`lvface-t`](models/retrieval.md#lvface) | 6.81 ms · portable fp32 | 5.89 ms · portable fp16 | – | – | – | 3.10 ms · kernels fp16 |
| [`megaloc`](models/retrieval.md#megaloc) | 45.2 ms · portable fp16 | 34.4 ms · portable fp16 | 8.71 ms · portable fp16 | 5.91 ms · portable fp16 | 5.40 ms · portable fp16 | 20.1 ms · kernels fp16 |
| [`siglip2-b16-256-text`](models/retrieval.md#image_text) | 24.0 ms · portable fp32 | 15.4 ms · portable fp16 | – | – | – | 8.42 ms · kernels fp16 |
| [`siglip2-l16-256-text`](models/retrieval.md#image_text) | 56.0 ms · portable fp16 | 46.8 ms · portable fp16 | – | – | – | 22.1 ms · kernels fp16 |

#### Calibration, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`anycalib-pinhole`](models/calibration.md#anycalib) | 266 ms · portable fp32 | 212 ms · portable fp16 | 47.7 ms · portable fp16 | 33.5 ms · portable fp16 | 27.2 ms · portable fp16 | 53.2 ms · kernels fp16 |
| [`geocalib-pinhole`](models/calibration.md#geocalib) | 427 ms · portable fp16 | 212 ms · portable fp16 | 76.6 ms · portable fp16 | 56.0 ms · portable fp16 | 35.0 ms · kernels fp16 | 67.4 ms · kernels fp16 |

#### Multiview, 8x512x640

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | Jetson Orin Nano Super 8 GB |
|---|---|---|---|
| [`anysplat`](models/multiview.md#anysplat) | – | – | 2670 ms · kernels fp16 |
| [`da3-base-multiview`](models/multiview.md#depth_anything_3_multiview) | 1090 ms · portable fp16 | 1093 ms · portable fp16 | 446 ms · kernels fp16 |
| [`da3-giant-1.1-multiview`](models/multiview.md#depth_anything_3_multiview) | 8290 ms · portable fp16 | 6853 ms · portable fp16 | 3447 ms · kernels fp16 |
| [`da3-large-1.1-multiview`](models/multiview.md#depth_anything_3_multiview) | 2973 ms · portable fp16 | 2643 ms · portable fp16 | 1216 ms · kernels fp16 |
| [`da3-small-multiview`](models/multiview.md#depth_anything_3_multiview) | 494 ms · portable fp16 | 608 ms · portable fp16 | 201 ms · kernels fp16 |
| [`depthsplat-small-dl3dv`](models/multiview.md#depthsplat) | 4922 ms · portable fp16 | 2907 ms · portable fp16 | 1847 ms · kernels fp16 |
| [`depthsplat-small-re10k`](models/multiview.md#depthsplat) | – | – | 999 ms · portable fp16 |
| [`lingbot-map`](models/multiview.md#lingbot_map) | – | – | 3278 ms · kernels fp16 |
| [`loopmap`](models/multiview.md#loopmap) | 41986 ms · portable fp32 | 18673 ms · portable fp16 | 9550 ms · kernels fp16 |
| [`mapanything-apache`](models/multiview.md#mapanything) | – | – | 3478 ms · kernels fp16 |
| [`mvsanywhere`](models/multiview.md#mvsanywhere) | – | – | 763 ms · kernels fp16 |
| [`mvsplat-re10k`](models/multiview.md#mvsplat) | – | – | 470 ms · kernels fp16 |
| [`patchmatchnet`](models/multiview.md#patchmatchnet) | – | – | 66.1 ms · kernels fp16 |
| [`pi3`](models/multiview.md#pi3) | – | – | 3474 ms · kernels fp16 |
| [`pi3x`](models/multiview.md#pi3x) | 19972 ms · portable fp16 | 9560 ms · portable fp16 | 4149 ms · kernels fp16 |
| [`resplat-base-re10k`](models/multiview.md#resplat) | – | – | 6008 ms · kernels fp16 |
| [`resplat-small-dl3dv`](models/multiview.md#resplat) | – | – | 1558 ms · kernels fp16 |
| [`vggt-1b`](models/multiview.md#vggt) | – | – | 3500 ms · kernels fp16 |
| [`vggt-omega-1b-512`](models/multiview.md#vggt_omega) | – | – | 2988 ms · kernels fp16 |

#### Flow, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`flowformer-small-chairs`](models/flow.md#flowformer) | 17074 ms · portable fp16 | 11873 ms · portable fp16 | 2137 ms · kernels fp32 | 658 ms · kernels fp32 | 1464 ms · kernels fp32 | 4052 ms · kernels fp32 |
| [`flowformer-small-sintel`](models/flow.md#flowformer) | 17045 ms · portable fp16 | 13111 ms · portable fp16 | 2137 ms · kernels fp32 | 661 ms · kernels fp32 | 1460 ms · kernels fp32 | 4055 ms · kernels fp32 |
| [`flowformer-small-things`](models/flow.md#flowformer) | 17023 ms · portable fp16 | 12179 ms · portable fp16 | 2127 ms · kernels fp32 | 655 ms · kernels fp32 | 1468 ms · kernels fp32 | 4046 ms · kernels fp32 |
| [`flowseek-t`](models/flow.md#flowseek) | 2756 ms · portable fp16 | 1363 ms · portable fp16 | 309 ms · kernels fp16 | 87.8 ms · kernels fp16 | 218 ms · kernels fp16 | 669 ms · kernels fp16 |
| [`flowseek-t-things`](models/flow.md#flowseek) | 2703 ms · portable fp32 | 1360 ms · portable fp16 | 305 ms · kernels fp16 | 87.0 ms · kernels fp16 | 219 ms · kernels fp16 | 671 ms · kernels fp16 |
| [`flowseek-t-things-notartan`](models/flow.md#flowseek) | 2694 ms · portable fp32 | 1396 ms · portable fp16 | 308 ms · kernels fp16 | 87.2 ms · kernels fp16 | 219 ms · kernels fp16 | 671 ms · kernels fp16 |
| [`gmflow-scale1-mixdata`](models/flow.md#gmflow) | 2904 ms · portable fp16 | 1792 ms · portable fp16 | 343 ms · kernels fp16 | 101 ms · kernels fp16 | 250 ms · kernels fp16 | 614 ms · kernels fp16 |
| [`gmflow-scale1-things`](models/flow.md#gmflow) | 2756 ms · portable fp16 | 1799 ms · portable fp16 | 347 ms · kernels fp16 | 101 ms · kernels fp16 | 250 ms · kernels fp16 | 614 ms · kernels fp16 |
| [`gmflow-scale2-mixdata`](models/flow.md#gmflow) | 6039 ms · portable fp16 | 3496 ms · portable fp16 | 773 ms · kernels fp16 | 219 ms · kernels fp16 | 537 ms · kernels fp16 | 1463 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-kitti`](models/flow.md#gmflow) | 10998 ms · portable fp16 | 4416 ms · portable fp16 | 1156 ms · kernels fp16 | 340 ms · kernels fp16 | 816 ms · kernels fp16 | 1899 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-mixdata`](models/flow.md#gmflow) | 11156 ms · portable fp16 | 4521 ms · portable fp16 | 1154 ms · kernels fp16 | 340 ms · kernels fp16 | 816 ms · kernels fp16 | 1901 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-sintelft`](models/flow.md#gmflow) | 10867 ms · portable fp16 | 4650 ms · portable fp16 | 1154 ms · kernels fp16 | 342 ms · kernels fp16 | 818 ms · kernels fp16 | 1900 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-things`](models/flow.md#gmflow) | 11300 ms · portable fp16 | 4635 ms · portable fp16 | 1150 ms · kernels fp16 | 343 ms · kernels fp16 | 815 ms · kernels fp16 | 1899 ms · kernels fp16 |
| [`gmflow-scale2-sintel`](models/flow.md#gmflow) | 5725 ms · portable fp16 | 3614 ms · portable fp16 | 766 ms · kernels fp16 | 222 ms · kernels fp16 | 539 ms · kernels fp16 | 1464 ms · kernels fp16 |
| [`gmflow-scale2-things`](models/flow.md#gmflow) | 5982 ms · portable fp16 | 3703 ms · portable fp16 | 764 ms · kernels fp16 | 221 ms · kernels fp16 | 535 ms · kernels fp16 | 1465 ms · kernels fp16 |
| [`megaflow`](models/flow.md#megaflow) | 11141 ms · portable fp16 | 5487 ms · portable fp16 | 1055 ms · kernels fp16 | 291 ms · kernels fp16 | 900 ms · kernels fp16 | 2966 ms · kernels fp16 |
| [`memflow`](models/flow.md#memflow) | 10016 ms · portable fp32 | 5868 ms · portable fp16 | 720 ms · kernels fp16 | 198 ms · kernels fp16 | 696 ms · kernels fp16 | 1562 ms · kernels fp16 |
| [`memflow-kitti`](models/flow.md#memflow) | 9826 ms · portable fp32 | 5941 ms · portable fp16 | 710 ms · kernels fp16 | 193 ms · kernels fp16 | 691 ms · kernels fp16 | 1561 ms · kernels fp16 |
| [`memflow-sintel`](models/flow.md#memflow) | 10075 ms · portable fp32 | 5771 ms · portable fp16 | 720 ms · kernels fp16 | 194 ms · kernels fp16 | 695 ms · kernels fp16 | 1562 ms · kernels fp16 |
| [`memfof`](models/flow.md#memfof) | 2795 ms · portable fp32 | 2127 ms · portable fp16 | 384 ms · kernels fp16 | 102 ms · kernels fp16 | 294 ms · kernels fp16 | 1235 ms · kernels fp16 |
| [`memfof-kitti`](models/flow.md#memfof) | 99026 ms · portable fp32 | 14593 ms · portable fp16 | 1737 ms · kernels fp16 | 468 ms · kernels fp16 | 1279 ms · kernels fp16 | 6068 ms · kernels fp16 |
| [`memfof-sintel`](models/flow.md#memfof) | OOM | 14251 ms · portable fp16 | 1736 ms · kernels fp16 | 475 ms · kernels fp16 | 1285 ms · kernels fp16 | 6086 ms · kernels fp16 |
| [`memfof-spring`](models/flow.md#memfof) | 2792 ms · portable fp32 | 2140 ms · portable fp16 | 384 ms · kernels fp16 | 102 ms · kernels fp16 | 295 ms · kernels fp16 | 1235 ms · kernels fp16 |
| [`neuflow-v2`](models/flow.md#neuflow_v2) | 702 ms · portable fp16 | 472 ms · portable fp16 | 61.1 ms · kernels fp16 | 17.7 ms · kernels fp16 | 57.1 ms · kernels fp16 | 185 ms · kernels fp16 |
| [`neuflow-v2-sintel`](models/flow.md#neuflow_v2) | 721 ms · portable fp16 | 427 ms · portable fp16 | 60.5 ms · kernels fp16 | 17.8 ms · kernels fp16 | 57.0 ms · kernels fp16 | 179 ms · kernels fp16 |
| [`neuflow-v2-things`](models/flow.md#neuflow_v2) | 739 ms · portable fp16 | 454 ms · portable fp16 | 61.1 ms · kernels fp16 | 17.8 ms · kernels fp16 | 57.0 ms · kernels fp16 | 180 ms · kernels fp16 |
| [`raft-large`](models/flow.md#raft) | 1351 ms · kernels fp16 | 974 ms · portable fp16 | 156 ms · kernels fp16 | 45.3 ms · kernels fp16 | 198 ms · kernels fp16 | 460 ms · kernels fp16 |
| [`raft-large-kitti`](models/flow.md#raft) | 1349 ms · kernels fp16 | 933 ms · portable fp16 | 152 ms · kernels fp16 | 45.6 ms · kernels fp16 | 197 ms · kernels fp16 | 459 ms · kernels fp16 |
| [`raft-large-things`](models/flow.md#raft) | 1348 ms · kernels fp16 | 986 ms · portable fp16 | 152 ms · kernels fp16 | 45.9 ms · kernels fp16 | 200 ms · kernels fp16 | 460 ms · kernels fp16 |
| [`raft-small`](models/flow.md#raft) | 386 ms · kernels fp16 | 334 ms · portable fp16 | 63.6 ms · kernels fp16 | 24.3 ms · kernels fp16 | 81.0 ms · kernels fp16 | 207 ms · kernels fp16 |
| [`recover-cx`](models/flow.md#recover) | 853 ms · portable fp16 | 784 ms · portable fp16 | 119 ms · kernels fp16 | 31.0 ms · kernels fp16 | 84.3 ms · kernels fp16 | 390 ms · kernels fp16 |
| [`recover-mn`](models/flow.md#recover) | 347 ms · portable fp16 | 269 ms · portable fp16 | 49.3 ms · kernels fp16 | 13.6 ms · kernels fp16 | 37.5 ms · kernels fp16 | 160 ms · kernels fp16 |
| [`recover-rn`](models/flow.md#recover) | 382 ms · portable fp16 | 370 ms · portable fp16 | 59.1 ms · kernels fp16 | 14.6 ms · kernels fp16 | 46.9 ms · kernels fp16 | 218 ms · kernels fp16 |
| [`sea-raft-m`](models/flow.md#sea_raft) | 1220 ms · kernels fp16 | 1084 ms · portable fp16 | 111 ms · kernels fp16 | 33.7 ms · kernels fp16 | 114 ms · kernels fp16 | 463 ms · kernels fp16 |
| [`sea-raft-m-kitti`](models/flow.md#sea_raft) | 1222 ms · kernels fp16 | 967 ms · portable fp16 | 119 ms · kernels fp16 | 34.0 ms · kernels fp16 | 116 ms · kernels fp16 | 463 ms · kernels fp16 |
| [`sea-raft-m-spring`](models/flow.md#sea_raft) | 340 ms · kernels fp16 | 312 ms · portable fp16 | 31.1 ms · kernels fp16 | 9.64 ms · kernels fp16 | 32.7 ms · kernels fp16 | 126 ms · kernels fp16 |
| [`sea-raft-m-things`](models/flow.md#sea_raft) | 1221 ms · kernels fp16 | 995 ms · portable fp16 | 119 ms · kernels fp16 | 33.7 ms · kernels fp16 | 116 ms · kernels fp16 | 463 ms · kernels fp16 |
| [`sea-raft-s`](models/flow.md#sea_raft) | 833 ms · kernels fp16 | 651 ms · portable fp16 | 83.5 ms · kernels fp16 | 24.1 ms · kernels fp16 | 89.5 ms · kernels fp16 | 301 ms · kernels fp16 |
| [`sea-raft-s-kitti`](models/flow.md#sea_raft) | 831 ms · kernels fp16 | 644 ms · portable fp16 | 83.7 ms · kernels fp16 | 24.2 ms · kernels fp16 | 89.2 ms · kernels fp16 | 301 ms · kernels fp16 |
| [`sea-raft-s-spring`](models/flow.md#sea_raft) | 233 ms · kernels fp16 | 201 ms · portable fp16 | 22.7 ms · kernels fp16 | 7.17 ms · kernels fp16 | 25.0 ms · kernels fp16 | 84.4 ms · kernels fp16 |
| [`waft-a1`](models/flow.md#waft) | 7168 ms · portable fp16 | 5665 ms · portable fp16 | 582 ms · kernels fp16 | 161 ms · kernels fp16 | 425 ms · kernels fp16 | 2467 ms · kernels fp16 |
| [`waft-a1-kitti`](models/flow.md#waft) | 7384 ms · portable fp16 | 5620 ms · portable fp16 | 568 ms · kernels fp16 | 162 ms · kernels fp16 | 422 ms · kernels fp16 | 2468 ms · kernels fp16 |
| [`waft-a1-sintel`](models/flow.md#waft) | 7430 ms · portable fp16 | 5681 ms · portable fp16 | 575 ms · kernels fp16 | 162 ms · kernels fp16 | 424 ms · kernels fp16 | 2469 ms · kernels fp16 |

#### Matching, 768x1024

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`aliked-flexglue`](models/matching.md#flexglue) | 1069 ms · portable fp16 | 754 ms · portable fp16 | 127 ms · kernels fp16 | 50.6 ms · kernels fp16 | 112 ms · kernels fp16 | 423 ms · kernels fp16 |
| [`aliked-lightglue`](models/matching.md#lightglue) | 206 ms · portable fp32 | 103 ms · portable fp32 | 31.6 ms · kernels fp16 | 16.9 ms · kernels fp16 | 22.4 ms · kernels fp16 | 42.1 ms · kernels fp16 |
| [`dedode-v2-b`](models/matching.md#dedode) | 1464 ms · portable fp32 | 1255 ms · portable fp16 | 313 ms · portable fp16 | 90.9 ms · portable fp16 | 230 ms · portable fp16 | 663 ms · kernels fp16 |
| [`dedode-v2-g`](models/matching.md#dedode) | 3367 ms · portable fp32 | 2643 ms · portable fp16 | 461 ms · portable fp16 | 127 ms · portable fp16 | 339 ms · portable fp16 | 1346 ms · kernels fp16 |
| [`disk-lightglue`](models/matching.md#lightglue) | 1986 ms · portable fp32 | 302 ms · portable fp32 | 67.0 ms · kernels fp16 | 26.5 ms · kernels fp16 | 49.6 ms · kernels fp16 | 212 ms · kernels fp16 |
| [`loftr-indoor`](models/matching.md#loftr) | 701 ms · portable fp16 | 481 ms · portable fp16 | 146 ms · portable fp16 | 45.0 ms · portable fp16 | 94.3 ms · portable fp16 | 324 ms · kernels fp16 |
| [`loftr-outdoor`](models/matching.md#loftr) | 723 ms · portable fp16 | 475 ms · portable fp16 | 123 ms · kernels fp16 | 35.7 ms · kernels fp16 | 90.6 ms · kernels fp16 | 319 ms · kernels fp16 |
| [`loma-b`](models/matching.md#loma) | 3041 ms · portable fp32 | 2423 ms · portable fp16 | 305 ms · kernels fp16 | 79.9 ms · kernels fp16 | 236 ms · kernels fp16 | 1155 ms · kernels fp16 |
| [`loma-b128`](models/matching.md#loma) | 1065 ms · portable fp32 | 912 ms · portable fp16 | 151 ms · kernels fp16 | 39.3 ms · kernels fp16 | 120 ms · kernels fp16 | 458 ms · kernels fp16 |
| [`loma-b64`](models/matching.md#loma) | 917 ms · portable fp32 | 772 ms · portable fp16 | 136 ms · kernels fp16 | 35.4 ms · kernels fp16 | 108 ms · kernels fp16 | 401 ms · kernels fp16 |
| [`loma-g`](models/matching.md#loma) | 3628 ms · portable fp32 | 2897 ms · portable fp16 | 359 ms · kernels fp16 | 89.8 ms · kernels fp16 | 278 ms · kernels fp16 | 1416 ms · kernels fp16 |
| [`loma-l`](models/matching.md#loma) | 3178 ms · portable fp32 | 2649 ms · portable fp16 | 315 ms · kernels fp16 | 81.2 ms · kernels fp16 | 247 ms · kernels fp16 | 1220 ms · kernels fp16 |
| [`loma-r`](models/matching.md#loma) | 3076 ms · portable fp32 | 2418 ms · portable fp16 | 304 ms · kernels fp16 | 79.3 ms · kernels fp16 | 235 ms · kernels fp16 | 1153 ms · kernels fp16 |
| [`romav1`](models/matching.md#romav1) | 3050 ms · portable fp32 | 1575 ms · portable fp16 | 252 ms · kernels fp16 | 68.2 ms · kernels fp16 | 212 ms · kernels fp16 | 963 ms · kernels fp16 |
| [`romav2`](models/matching.md#romav2) | 3981 ms · kernels fp32 | 3368 ms · kernels fp16 | 397 ms · kernels bf16 | 121 ms · kernels bf16 | 331 ms · kernels bf16 | 1397 ms · kernels bf16 |
| [`xfeat`](models/matching.md#xfeat) | 41.7 ms · portable fp32 | 30.0 ms · portable fp32 | 14.2 ms · kernels fp32 | 9.65 ms · kernels fp32 | 10.4 ms · kernels fp32 | 31.5 ms · kernels fp16 |
| [`xfeat-lighterglue`](models/matching.md#xfeat) | 179 ms · portable fp32 | 154 ms · portable fp32 | 26.6 ms · kernels fp32 | 23.5 ms · kernels fp32 | 24.6 ms · kernels fp32 | 83.7 ms · kernels fp16 |

#### Tracking, 480x854

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`alltracker`](models/tracking.md#alltracker) | 3067 ms · portable fp16 | 1545 ms · portable fp16 | 338 ms · kernels fp16 | 83.9 ms · kernels fp16 | 342 ms · portable fp16 | 1004 ms · kernels fp16 |
| [`alltracker-tiny`](models/tracking.md#alltracker) | 2743 ms · portable fp16 | 1335 ms · portable fp16 | 407 ms · portable fp16 | 108 ms · portable fp16 | 295 ms · portable fp16 | 810 ms · kernels fp16 |
| [`bootstapir`](models/tracking.md#tapir) | 1704 ms · portable fp32 | 1180 ms · portable fp16 | 227 ms · kernels fp16 | 88.1 ms · kernels fp16 | 191 ms · kernels fp16 | 525 ms · kernels fp16 |
| [`cotracker3-offline`](models/tracking.md#cotracker) | 1528 ms · portable fp32 | 1113 ms · portable fp16 | 201 ms · portable fp16 | 61.2 ms · portable fp16 | 150 ms · portable fp16 | 543 ms · kernels fp16 |
| [`cotracker3-online`](models/tracking.md#cotracker) | 1829 ms · portable fp32 | 1216 ms · portable fp16 | 222 ms · portable fp16 | 111 ms · portable fp16 | 169 ms · portable fp16 | 621 ms · kernels fp16 |
| [`locotrack-b`](models/tracking.md#locotrack) | 1786 ms · portable fp32 | 767 ms · portable fp16 | 130 ms · kernels fp16 | 73.9 ms · kernels fp16 | 129 ms · kernels fp16 | 389 ms · kernels fp16 |
| [`locotrack-s`](models/tracking.md#locotrack) | 1781 ms · portable fp32 | 553 ms · portable fp16 | 103 ms · kernels fp16 | 64.0 ms · kernels fp16 | 90.9 ms · kernels fp16 | 255 ms · kernels fp16 |
| [`tapir`](models/tracking.md#tapir) | 1356 ms · portable fp32 | 973 ms · portable fp16 | 168 ms · kernels fp16 | 84.9 ms · kernels fp16 | 452 ms · portable fp16 | 374 ms · kernels fp16 |
| [`tapnext`](models/tracking.md#tapnext) | 5855 ms · portable fp32 | 3588 ms · portable fp16 | 674 ms · portable fp16 | 468 ms · portable fp16 | 599 ms · portable fp16 | 1881 ms · kernels fp16 |
| [`tapnext-pp`](models/tracking.md#tapnext) | 5610 ms · portable fp32 | 3587 ms · portable fp16 | 700 ms · portable fp16 | 477 ms · portable fp16 | 598 ms · portable fp16 | 1898 ms · kernels fp16 |
| [`track-on-r`](models/tracking.md#track_on) | 8274 ms · portable fp32 | 2696 ms · portable fp16 | 1125 ms · kernels fp16 | 340 ms · kernels fp16 | 857 ms · kernels fp16 | 2363 ms · kernels fp16 |
| [`track-on2`](models/tracking.md#track_on) | 8370 ms · portable fp32 | 2694 ms · portable fp16 | 1140 ms · kernels fp16 | 340 ms · kernels fp16 | 867 ms · kernels fp16 | 8199 ms · portable fp16 |

#### Interpolation, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`ema-vfi`](models/interpolation.md#ema_vfi) | 1981 ms · portable fp16 | 1472 ms · portable fp16 | 254 ms · kernels fp16 | 68.7 ms · kernels fp16 | 160 ms · kernels fp16 | 635 ms · kernels fp16 |
| [`ema-vfi-small`](models/interpolation.md#ema_vfi) | 556 ms · portable fp16 | 444 ms · portable fp16 | 91.4 ms · kernels fp16 | 26.1 ms · kernels fp16 | 60.2 ms · kernels fp16 | 227 ms · kernels fp16 |
| [`ema-vfi-small-t`](models/interpolation.md#ema_vfi) | 513 ms · portable fp16 | 446 ms · portable fp16 | 91.3 ms · kernels fp16 | 26.0 ms · kernels fp16 | 60.6 ms · kernels fp16 | 227 ms · kernels fp16 |
| [`ema-vfi-t`](models/interpolation.md#ema_vfi) | 2272 ms · portable fp16 | 1370 ms · portable fp16 | 249 ms · kernels fp16 | 67.9 ms · kernels fp16 | 159 ms · kernels fp16 | 634 ms · kernels fp16 |
| [`film`](models/interpolation.md#film) | 4477 ms · portable fp16 | 2728 ms · portable fp16 | 360 ms · kernels fp16 | 98.4 ms · kernels fp16 | 234 ms · kernels fp16 | 1193 ms · kernels fp16 |
| [`gimm-vfi-r`](models/interpolation.md#gimm_vfi) | 17906 ms · portable fp16 | 8653 ms · portable fp16 | 1854 ms · kernels fp16 | 572 ms · kernels fp16 | 1711 ms · kernels fp16 | 5434 ms · kernels fp16 |
| [`gimm-vfi-r-p`](models/interpolation.md#gimm_vfi) | 18002 ms · portable fp16 | 8746 ms · portable fp16 | 1858 ms · kernels fp16 | 571 ms · kernels fp16 | 1710 ms · kernels fp16 | 5446 ms · kernels fp16 |
| [`rife-4.25`](models/interpolation.md#rife) | 106 ms · portable fp16 | 80.3 ms · portable fp16 | 26.2 ms · kernels fp16 | 7.58 ms · kernels fp16 | 22.0 ms · kernels fp16 | 48.9 ms · kernels fp16 |
| [`rife-4.25-lite`](models/interpolation.md#rife) | 80.0 ms · portable fp16 | 72.5 ms · portable fp16 | 21.0 ms · kernels fp16 | 6.06 ms · kernels fp16 | 17.7 ms · kernels fp16 | 38.0 ms · kernels fp16 |
| [`rife-4.26`](models/interpolation.md#rife) | 103 ms · portable fp16 | 83.5 ms · portable fp16 | 26.5 ms · kernels fp16 | 7.59 ms · kernels fp16 | 22.0 ms · kernels fp16 | 48.9 ms · kernels fp16 |

#### Restoration, 512x512

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`big-lama`](models/restoration.md#lama) | 214 ms · portable fp16 | 202 ms · portable fp16 | 23.1 ms · kernels fp16 | 8.56 ms · kernels fp16 | 20.8 ms · kernels fp16 | 99.3 ms · kernels fp16 |
| [`codeformer`](models/restoration.md#codeformer) | 195 ms · portable fp16 | 185 ms · kernels fp16 | 36.5 ms · kernels fp16 | 10.6 ms · kernels fp16 | 35.2 ms · kernels fp16 | 126 ms · kernels fp16 |
| [`dat-2-x4`](models/restoration.md#dat) | 9404 ms · portable fp16 | 5104 ms · portable fp16 | 1374 ms · kernels fp16 | 446 ms · kernels fp16 | 837 ms · kernels fp16 | 3775 ms · kernels fp16 |
| [`dat-light-x4`](models/restoration.md#dat) | 2562 ms · portable fp16 | 975 ms · portable fp16 | 256 ms · kernels fp16 | 65.1 ms · kernels fp16 | 188 ms · kernels fp16 | 611 ms · kernels fp16 |
| [`dat-x4`](models/restoration.md#dat) | 10512 ms · portable fp16 | 5813 ms · portable fp16 | 1608 ms · kernels fp16 | 531 ms · kernels fp16 | 974 ms · kernels fp16 | 4655 ms · kernels fp16 |
| [`drct-l-x4`](models/restoration.md#drct) | 12431 ms · portable fp16 | 8000 ms · portable fp16 | 1825 ms · kernels fp16 | 516 ms · kernels fp16 | 1202 ms · kernels fp16 | 7220 ms · kernels fp16 |
| [`drct-x4`](models/restoration.md#drct) | 6277 ms · portable fp16 | 4146 ms · portable fp16 | 950 ms · kernels fp16 | 267 ms · kernels fp16 | 623 ms · kernels fp16 | 3684 ms · kernels fp16 |
| [`gfpgan-v1.4`](models/restoration.md#gfpgan) | 137 ms · portable fp16 | 118 ms · portable fp16 | 19.0 ms · kernels fp16 | 6.77 ms · kernels fp16 | 17.3 ms · kernels fp16 | 63.0 ms · kernels fp16 |
| [`hat-s-x4`](models/restoration.md#hat) | 13687 ms · portable fp16 | 6498 ms · portable fp16 | 952 ms · kernels fp16 | 277 ms · kernels fp16 | 628 ms · kernels fp16 | 2597 ms · kernels fp16 |
| [`hat-x4`](models/restoration.md#hat) | 8044 ms · portable fp16 | 7461 ms · portable fp16 | 1329 ms · kernels fp16 | 385 ms · kernels fp16 | 930 ms · kernels fp16 | 3624 ms · kernels fp16 |
| [`nafnet-gopro`](models/restoration.md#nafnet) | 368 ms · portable fp16 | 206 ms · portable fp16 | 40.1 ms · kernels fp16 | 24.7 ms · kernels fp16 | 63.9 ms · portable fp16 | 131 ms · kernels fp16 |
| [`nafnet-sidd`](models/restoration.md#nafnet) | 423 ms · portable fp32 | 188 ms · portable fp16 | 33.5 ms · kernels fp16 | 20.9 ms · kernels fp16 | 26.1 ms · kernels fp16 | 155 ms · kernels fp16 |
| [`real-hat-gan-x4`](models/restoration.md#hat) | 8199 ms · portable fp16 | 7476 ms · portable fp16 | 1329 ms · kernels fp16 | 385 ms · kernels fp16 | 934 ms · kernels fp16 | 3648 ms · kernels fp16 |
| [`realesr-animevideov3`](models/restoration.md#compact) | 70.5 ms · portable fp16 | 61.4 ms · kernels fp16 | – | – | – | 57.4 ms · kernels fp16 |
| [`realesr-general-wdn-x4v3`](models/restoration.md#compact) | 132 ms · portable fp16 | 172 ms · kernels fp32 | – | – | – | 104 ms · kernels fp16 |
| [`realesr-general-x4v3`](models/restoration.md#compact) | 132 ms · portable fp16 | 96.3 ms · kernels fp16 | 24.2 ms · kernels fp16 | 6.03 ms · kernels fp16 | 19.7 ms · kernels fp16 | 103 ms · kernels fp16 |
| [`realesrgan-x2plus`](models/restoration.md#realesrgan) | 557 ms · portable fp16 | 482 ms · kernels fp16 | 107 ms · kernels fp16 | 32.4 ms · portable fp16 | 101 ms · kernels fp16 | 386 ms · kernels fp16 |
| [`realesrgan-x4plus`](models/restoration.md#realesrgan) | 2066 ms · portable fp16 | 1691 ms · kernels fp16 | 599 ms · kernels fp16 | 153 ms · kernels fp16 | 390 ms · kernels fp16 | 1526 ms · kernels fp16 |
| [`realesrgan-x4plus-anime-6b`](models/restoration.md#realesrgan) | 690 ms · portable fp16 | 658 ms · kernels fp16 | 186 ms · kernels fp16 | 48.0 ms · kernels fp16 | 122 ms · kernels fp16 | 494 ms · kernels fp16 |
| [`realplksr-nomoswebphoto-x4`](models/restoration.md#realplksr) | 1092 ms · portable fp16 | 903 ms · portable fp16 | 167 ms · kernels fp16 | 41.6 ms · kernels fp16 | 113 ms · kernels fp16 | 805 ms · kernels fp16 |
| [`restormer-deblur`](models/restoration.md#restormer) | 989 ms · portable fp32 | 552 ms · portable fp16 | 194 ms · kernels fp16 | 66.6 ms · kernels fp16 | 129 ms · kernels fp16 | 741 ms · kernels fp16 |
| [`restormer-derain`](models/restoration.md#restormer) | 988 ms · portable fp16 | 551 ms · portable fp16 | 196 ms · kernels fp16 | 66.7 ms · kernels fp16 | 130 ms · kernels fp16 | 739 ms · kernels fp16 |
| [`restormer-sidd`](models/restoration.md#restormer) | 1112 ms · portable fp32 | 547 ms · portable fp16 | 198 ms · kernels fp16 | 66.1 ms · kernels fp16 | 129 ms · kernels fp16 | 739 ms · kernels fp16 |
| [`seedvr2-3b`](models/restoration.md#seedvr2) | unsupported | 14044 ms · portable fp16 | 1360 ms · kernels bf16 | 708 ms · kernels bf16 | 1031 ms · kernels bf16 | failed |
| [`seedvr2-7b`](models/restoration.md#seedvr2) | unsupported | 24123 ms · portable fp16 | 1985 ms · kernels bf16 | 1406 ms · kernels bf16 | 1274 ms · kernels bf16 | – |
| [`span-x2`](models/restoration.md#span) | 74.0 ms · portable fp16 | 62.7 ms · kernels fp16 | 14.9 ms · kernels fp16 | 3.97 ms · kernels fp16 | 11.8 ms · kernels fp16 | 67.1 ms · kernels fp16 |
| [`span-x4`](models/restoration.md#span) | 89.0 ms · portable fp16 | 67.3 ms · kernels fp16 | 15.7 ms · kernels fp16 | 4.17 ms · kernels fp16 | 12.3 ms · kernels fp16 | 70.3 ms · kernels fp16 |
| [`swin2sr-x2`](models/restoration.md#swin2sr) | 4607 ms · portable fp16 | 3577 ms · portable fp16 | 1000 ms · kernels fp16 | 287 ms · kernels fp16 | 634 ms · kernels fp16 | 2574 ms · kernels fp16 |
| [`swin2sr-x4`](models/restoration.md#swin2sr) | 4690 ms · portable fp16 | 3764 ms · portable fp16 | 1056 ms · kernels fp16 | 301 ms · kernels fp16 | 663 ms · kernels fp16 | 2642 ms · kernels fp16 |
| [`swin2sr-x4-real`](models/restoration.md#swin2sr) | 4751 ms · portable fp16 | 3849 ms · portable fp16 | 1023 ms · kernels fp16 | 301 ms · kernels fp16 | 670 ms · kernels fp16 | 2682 ms · kernels fp16 |
| [`swinir-l-x4-real`](models/restoration.md#swinir) | 7252 ms · portable fp16 | 6584 ms · portable fp16 | 1419 ms · kernels fp16 | 406 ms · kernels fp16 | 848 ms · kernels fp16 | 4714 ms · kernels fp16 |
| [`swinir-m-x2`](models/restoration.md#swinir) | 3674 ms · portable fp16 | 3091 ms · portable fp16 | 738 ms · kernels fp16 | 221 ms · kernels fp16 | 478 ms · kernels fp16 | 2268 ms · kernels fp16 |
| [`swinir-m-x4`](models/restoration.md#swinir) | 3748 ms · portable fp16 | 3269 ms · portable fp16 | 777 ms · kernels fp16 | 233 ms · kernels fp16 | 504 ms · kernels fp16 | 2342 ms · kernels fp16 |
| [`swinir-m-x4-real`](models/restoration.md#swinir) | 3829 ms · portable fp16 | 3382 ms · portable fp16 | 778 ms · kernels fp16 | 230 ms · kernels fp16 | 509 ms · kernels fp16 | 2372 ms · kernels fp16 |
| [`uvdoc`](models/restoration.md#uvdoc) | 28.9 ms · portable fp16 | 20.1 ms · portable fp16 | – | – | – | 8.20 ms · kernels fp16 |

#### Volume, 200x200

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`nnfoundation-cnn`](models/volume.md#nnfoundation) | 3302 ms · portable fp16 | 2214 ms · portable fp16 | 240 ms · kernels fp16 | 78.8 ms · kernels fp16 | 153 ms · kernels fp16 | 779 ms · kernels fp16 |
| [`nninteractive`](models/volume.md#nninteractive) | 3525 ms · portable fp32 | 1864 ms · portable fp16 | 207 ms · kernels fp16 | 64.7 ms · kernels fp16 | 143 ms · kernels fp16 | 712 ms · kernels fp16 |
| [`totalsegmentator-total`](models/volume.md#totalsegmentator) | 23070 ms · portable fp16 | 15212 ms · portable fp16 | 1904 ms · kernels fp16 | 616 ms · kernels fp16 | 1300 ms · kernels fp16 | 6181 ms · kernels fp16 |
| [`totalsegmentator-total-3mm`](models/volume.md#totalsegmentator) | 537 ms · portable fp16 | 495 ms · portable fp16 | 91.0 ms · kernels fp16 | 42.4 ms · kernels fp16 | 54.9 ms · kernels fp16 | 157 ms · kernels fp16 |
| [`totalsegmentator-total-6mm`](models/volume.md#totalsegmentator) | 110 ms · portable fp16 | 94.5 ms · portable fp16 | – | – | – | 33.1 ms · kernels fp16 |
| [`totalsegmentator-v3-total`](models/volume.md#totalsegmentator) | 38295 ms · portable fp16 | 13473 ms · portable fp16 | – | – | – | 6177 ms · kernels fp16 |
| [`totalsegmentator-v3-total-3mm`](models/volume.md#totalsegmentator) | 1130 ms · portable fp16 | 461 ms · portable fp16 | – | – | – | 179 ms · kernels fp16 |
| [`totalsegmentator-v3-total-6mm`](models/volume.md#totalsegmentator) | 560 ms · portable fp16 | 76.9 ms · portable fp16 | – | – | – | 59.0 ms · kernels fp16 |
| [`totalsegmentator-v3-total-single`](models/volume.md#totalsegmentator) | OOM | 14434 ms · portable fp16 | – | – | – | 5848 ms · kernels fp16 |
| [`totalsegmentator-v3-total-small`](models/volume.md#totalsegmentator) | 34866 ms · portable fp16 | 28079 ms · portable fp16 | – | – | – | 4672 ms · kernels fp16 |
| [`totalsegmentator-v3-total-small-3mm`](models/volume.md#totalsegmentator) | 866 ms · portable fp16 | 375 ms · portable fp16 | – | – | – | 110 ms · kernels fp16 |
<!-- devices:end -->

## RTX 5060 Ti 16 GB (reference)

<!-- tables:begin (tools/gen_docs.py, from docs/data/speed.jsonl) -->

### Stereo, KITTI 2015, 375x1242

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| aanet-plus-sceneflow | 65.7 | 55.4 | 52.5 | 13.1 | 4.2x | 4.0x | 1139 / 1210 | 461 / 498 | 270 / 386 |
| aanet-sceneflow | 75.4 | 47.9 | 41.0 | 10.8 | 4.4x | 3.8x | 363 / 428 | 301 / 366 | 243 / 346 |
| bridgedepth-rvc-pretrain | 169 | 121 | 112 | 61.6 | 2.0x | 1.8x | 1891 / 2006 | 1822 / 1924 | 946 / 1026 |
| bridgedepth-sf | 164 | 118 | 109 | 58.4 | 2.0x | 1.9x | 1840 / 1970 | 1770 / 1872 | 920 / 1000 |
| c-fast-foundationstereo | 203 | 143 | 96.1 | 50.9 | 2.8x | 1.9x | 1006 / 1138 | 735 / 816 | 438 / 554 |
| c-foundationstereo-s | 2499 | 1121 | – | – | – | – | 2781 / 3204 | – | – |
| cas-gwcnet-c-sceneflow | 195 | 115 | 96.3 | 30.6 | 3.8x | 3.1x | 917 / 990 | 566 / 748 | 382 / 470 |
| cas-gwcnet-gc-sceneflow | 250 | 161 | 130 | 36.7 | 4.4x | 3.5x | 2634 / 2772 | 696 / 828 | 410 / 474 |
| cfnet-sceneflow | 194 | 155 | – | – | – | – | 2211 / 2584 | – | – |
| crestereo-eth3d | 636 | 480 | 206 | 71.9 | 6.7x | 2.9x | 516 / 642 | 285 / 348 | 235 / 272 |
| defom-stereo-vitl-sceneflow | 947 | 509 | 384 | 184 | 2.8x | 2.1x | 2458 / 2610 | 2318 / 2596 | 1604 / 1846 |
| dlnr-middlebury | 292 | 168 | 117 | 53.0 | 3.2x | 2.2x | 1173 / 1334 | 584 / 1064 | 382 / 632 |
| dlnr-sceneflow | 292 | 168 | 117 | 53.1 | 3.2x | 2.2x | 1173 / 1334 | 584 / 1064 | 382 / 632 |
| fast-acvnet-generalization | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-acvnet-kitti12 | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-acvnet-kitti15 | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-acvnet-plus-generalization | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-plus-kitti12 | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-plus-kitti15 | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-plus-sceneflow | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-sceneflow | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-foundationstereo | 203 | 142 | 96.1 | 51.0 | 2.8x | 1.9x | 1052 / 1108 | 735 / 816 | 438 / 554 |
| foundationstereo-vit-l | 2801 | 1272 | 906 | 401 | 3.2x | 2.3x | 3614 / 3754 | 1694 / 1798 | 1593 / 1838 |
| foundationstereo-vit-s | 2139 | 1052 | 737 | 311 | 3.4x | 2.4x | 2388 / 2484 | 1082 / 1170 | 969 / 1028 |
| great-igev-eth3d | 659 | 425 | 302 | 126 | 3.4x | 2.4x | 2831 / 3074 | 1031 / 1158 | 572 / 704 |
| great-igev-kitti | 659 | 425 | 302 | 126 | 3.4x | 2.4x | 2831 / 3074 | 1031 / 1158 | 572 / 704 |
| great-igev-middlebury | 1055 | 705 | 494 | 139 | 5.1x | 3.5x | 10728 / 10974 | 1157 / 1280 | 1057 / 1136 |
| great-igev-sceneflow | 659 | 425 | 302 | 126 | 3.4x | 2.4x | 2831 / 3074 | 1031 / 1158 | 572 / 704 |
| gwcnet-g-sceneflow | 175 | 104 | 99.9 | 24.3 | 4.3x | 4.1x | 1622 / 1734 | 535 / 722 | 328 / 422 |
| gwcnet-gc-sceneflow | 183 | 107 | 103 | 25.9 | 4.1x | 4.0x | 1867 / 1976 | 602 / 802 | 395 / 482 |
| hitnet-eth3d | 63.1 | 46.0 | – | – | – | – | 746 / – | – | – |
| hitnet-middlebury-d400 | 177 | 130 | – | – | – | – | 2124 / – | – | – |
| igev-plusplus-eth3d | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-kitti12 | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-kitti15 | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-middlebury | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-sceneflow | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-stereo-eth3d | 449 | 279 | 213 | 84.7 | 3.3x | 2.5x | 626 / 702 | 418 / 512 | 365 / 450 |
| igev-stereo-kitti12 | 449 | 279 | 213 | 85.2 | 3.3x | 2.5x | 626 / 702 | 418 / 512 | 365 / 450 |
| igev-stereo-kitti15 | 449 | 279 | 213 | 84.9 | 3.3x | 2.5x | 626 / 702 | 418 / 512 | 365 / 450 |
| igev-stereo-middlebury | 449 | 279 | 213 | 84.9 | 3.3x | 2.5x | 626 / 702 | 418 / 512 | 365 / 450 |
| igev-stereo-sceneflow | 449 | 279 | 213 | 85.0 | 3.3x | 2.5x | 626 / 702 | 418 / 512 | 365 / 450 |
| las2-h | 51.1 | 36.4 | – | – | – | – | 352 / 386 | – | – |
| las2-l | 46.9 | 30.1 | 30.9 | 8.96 | 3.4x | 3.4x | 422 / 488 | 424 / 458 | 169 / 380 |
| las2-m | 23.9 | 20.0 | 23.2 | 5.28 | 3.8x | 4.4x | 360 / 404 | 360 / 386 | 136 / 332 |
| las2-s | 19.3 | 17.3 | – | – | – | – | 345 / 382 | – | – |
| mocha-v1-sceneflow | 648 | 451 | 322 | 120 | 3.8x | 2.7x | 1430 / 1608 | 660 / 770 | 580 / 666 |
| mocha-v2-sceneflow | 615 | 398 | 314 | 118 | 3.4x | 2.7x | 1411 / 1588 | 660 / 770 | 580 / 670 |
| monster-mix-all | 993 | 995 | – | – | – | – | 2733 / 2958 | – | – |
| monster-plusplus-mix-all | 1012 | 1009 | 432 | 195 | 5.2x | 2.2x | 2810 / 3018 | 1206 / 1340 | 1308 / 1660 |
| monster-sceneflow | 993 | 995 | – | – | – | – | 2733 / 2958 | – | – |
| nmrf-sceneflow | 122 | 78.1 | 56.9 | 32.2 | 2.4x | 1.8x | 587 / 634 | 442 / 486 | 312 / 384 |
| psmnet-sceneflow | 248 | 204 | – | – | – | – | 1950 / 1990 | – | – |
| raft-stereo-eth3d | 543 | 291 | 214 | 87.7 | 3.3x | 2.4x | 816 / 872 | 468 / 516 | 282 / 362 |
| raft-stereo-middlebury | 543 | 291 | 214 | 87.7 | 3.3x | 2.4x | 816 / 872 | 468 / 516 | 282 / 362 |
| raft-stereo-sceneflow | 543 | 291 | 214 | 87.7 | 3.3x | 2.4x | 816 / 872 | 468 / 516 | 282 / 362 |
| rt-monster-plusplus-mix-all | 91.8 | 91.3 | – | – | – | – | 1051 / 1106 | – | – |
| s2m2-l | 597 | 283 | – | 104 | 2.7x | – | 1747 / 1998 | – | 708 / 908 |
| s2m2-m | 356 | 184 | – | 61.7 | 3.0x | – | 1080 / 1284 | – | 459 / 530 |
| s2m2-s | 163 | 99.1 | 80.7 | 27.2 | 3.6x | 3.0x | 676 / 748 | 618 / 752 | 306 / 390 |
| s2m2-xl | 1063 | 529 | – | 196 | 2.7x | – | 3315 / 3484 | – | 1151 / 1218 |
| selective-igev-eth3d-finetune | 637 | 422 | – | – | – | – | 698 / 740 | – | – |
| selective-igev-eth3d-train | 637 | 422 | 278 | 98.3 | 4.3x | 2.8x | 698 / 740 | 419 / 528 | 366 / 452 |
| selective-igev-kitti12 | 637 | 422 | 278 | 98.3 | 4.3x | 2.8x | 698 / 740 | 419 / 528 | 366 / 452 |
| selective-igev-kitti15 | 637 | 422 | 278 | 98.4 | 4.3x | 2.8x | 698 / 740 | 419 / 528 | 366 / 452 |
| selective-igev-middlebury-finetune | 637 | 422 | 279 | 98.2 | 4.3x | 2.8x | 698 / 740 | 419 / 528 | 366 / 452 |
| selective-igev-middlebury-train | 637 | 422 | 278 | 98.2 | 4.3x | 2.8x | 698 / 740 | 419 / 528 | 366 / 452 |
| selective-igev-sceneflow | 637 | 422 | 278 | 98.2 | 4.3x | 2.8x | 698 / 740 | 419 / 528 | 366 / 452 |
| waft-stereo-b | 380 | 208 | 190 | 54.8 | 3.8x | 3.5x | 1674 / 1860 | 1089 / 1234 | 624 / 758 |
| waft-stereo-s | 234 | 128 | 115 | 35.3 | 3.6x | 3.3x | 1326 / 1480 | 590 / 684 | 378 / 466 |

### Stereo, Middlebury 2014 half, 994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| aanet-plus-sceneflow | 263 | 194 | 148 | 45.3 | 4.3x | 3.3x | 3652 / 3784 | 1139 / 1276 | 637 / 760 |
| aanet-sceneflow | 289 | 178 | 115 | 37.7 | 4.7x | 3.0x | 1000 / 1126 | 843 / 962 | 534 / 662 |
| bridgedepth-rvc-pretrain | 629 | 470 | 426 | 237 | 2.0x | 1.8x | 2903 / 3200 | 2715 / 3006 | 1354 / 1546 |
| bridgedepth-sf | 616 | 460 | 421 | 225 | 2.0x | 1.9x | 2852 / 3144 | 2664 / 2936 | 1328 / 1442 |
| c-fast-foundationstereo | 741 | 527 | 330 | 135 | 3.9x | 2.4x | 2892 / 2996 | 2142 / 2496 | 1196 / 1516 |
| c-foundationstereo-s | OOM | 3874 | 3305 | – | – | – | 8338 / 12870 | 3255 / 4254 | – |
| cas-gwcnet-c-sceneflow | 656 | 389 | 326 | 99.0 | 3.9x | 3.3x | 2791 / 2970 | 1704 / 2188 | 1180 / 1430 |
| cas-gwcnet-gc-sceneflow | 862 | 567 | 472 | 358 | 1.6x | 1.3x | 8317 / 8730 | 2338 / 2794 | 2272 / 2514 |
| cfnet-sceneflow | 659 | 545 | – | – | – | – | 6765 / 7880 | – | – |
| crestereo-eth3d | 1980 | 1597 | 725 | 204 | 7.8x | 3.6x | 1541 / 1752 | 810 / 946 | 641 / 710 |
| defom-stereo-vitl-sceneflow | 4175 | 2816 | 1531 | 659 | 4.3x | 2.3x | 8639 / 8766 | 4362 / 4838 | 3154 / 3566 |
| dlnr-middlebury | 978 | 598 | 398 | 180 | 3.3x | 2.2x | 3004 / 3552 | 2635 / 3142 | 860 / 984 |
| dlnr-sceneflow | 978 | 598 | 398 | 180 | 3.3x | 2.2x | 3004 / 3552 | 1551 / 3140 | 860 / 984 |
| fast-acvnet-generalization | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-acvnet-kitti12 | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-acvnet-kitti15 | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-acvnet-plus-generalization | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-plus-kitti12 | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-plus-kitti15 | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-plus-sceneflow | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-sceneflow | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-foundationstereo | 741 | 527 | 330 | 135 | 3.9x | 2.4x | 2939 / 3306 | 2142 / 2496 | 1196 / 1576 |
| foundationstereo-vit-l | 9228 | 4237 | 2988 | 1261 | 3.4x | 2.4x | 8286 / 8750 | 2451 / 2758 | 2357 / 2802 |
| foundationstereo-vit-s | 7129 | 3609 | 2511 | 992 | 3.6x | 2.5x | 6987 / 7280 | 1834 / 2170 | 1672 / 1892 |
| great-igev-eth3d | 2252 | 1458 | 1086 | 393 | 3.7x | 2.8x | 8861 / 9206 | 1399 / 1598 | 1192 / 1564 |
| great-igev-kitti | 2252 | 1458 | 1086 | 393 | 3.7x | 2.8x | 8861 / 9206 | 1399 / 1598 | 1192 / 1564 |
| great-igev-middlebury | OOM | OOM | 1785 | 456 | – | 3.9x | – | 1875 / 2078 | 1475 / 1636 |
| great-igev-sceneflow | 2252 | 1458 | 1086 | 393 | 3.7x | 2.8x | 8861 / 9206 | 1399 / 1598 | 1192 / 1564 |
| gwcnet-g-sceneflow | 604 | 352 | 335 | 77.2 | 4.6x | 4.3x | 5105 / 5414 | 1620 / 1920 | 1025 / 1302 |
| gwcnet-gc-sceneflow | 632 | 365 | 353 | 257 | 1.4x | 1.4x | 5887 / 6214 | 2082 / 2402 | 1768 / 1962 |
| hitnet-eth3d | 234 | 182 | – | – | – | – | 2433 / – | – | – |
| hitnet-middlebury-d400 | 637 | 483 | – | – | – | – | 6831 / – | – | – |
| igev-plusplus-eth3d | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-kitti12 | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-kitti15 | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-middlebury | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-sceneflow | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-stereo-eth3d | 1518 | 941 | 765 | 255 | 3.7x | 3.0x | 1789 / 1936 | 1234 / 1452 | 829 / 1068 |
| igev-stereo-kitti12 | 1518 | 941 | 765 | 255 | 3.7x | 3.0x | 1789 / 1936 | 1234 / 1452 | 829 / 1068 |
| igev-stereo-kitti15 | 1518 | 941 | 765 | 255 | 3.7x | 3.0x | 1789 / 1936 | 1234 / 1452 | 829 / 1068 |
| igev-stereo-middlebury | 1518 | 941 | 765 | 254 | 3.7x | 3.0x | 1789 / 1936 | 1234 / 1452 | 829 / 1068 |
| igev-stereo-sceneflow | 1518 | 941 | 765 | 255 | 3.7x | 3.0x | 1789 / 1936 | 1234 / 1452 | 829 / 1068 |
| las2-h | 205 | 135 | – | – | – | – | 1022 / 1084 | – | – |
| las2-l | 154 | 90.8 | 80.3 | 29.9 | 3.0x | 2.7x | 1010 / 1082 | 1036 / 1098 | 397 / 600 |
| las2-m | 79.1 | 52.4 | 54.1 | 18.3 | 2.9x | 3.0x | 948 / 1000 | 972 / 1026 | 329 / 572 |
| las2-s | 62.0 | 43.5 | – | – | – | – | 933 / 978 | – | – |
| mocha-v1-sceneflow | 2148 | 1456 | 1057 | 382 | 3.8x | 2.8x | 3637 / 3982 | 1630 / 1888 | 1355 / 1462 |
| mocha-v2-sceneflow | 2054 | 1295 | 1034 | 378 | 3.4x | 2.7x | 3576 / 3982 | 1629 / 1848 | 1355 / 1486 |
| monster-mix-all | 4275 | 4277 | – | – | – | – | 6382 / 6430 | – | – |
| monster-plusplus-mix-all | 4339 | 4334 | 1636 | 587 | 7.4x | 2.8x | 6382 / 6430 | 2181 / 2394 | 1814 / 2140 |
| monster-sceneflow | 4275 | 4277 | – | – | – | – | 6382 / 6430 | – | – |
| nmrf-sceneflow | 445 | 313 | 208 | 122 | 2.6x | 1.7x | 1656 / 2054 | 1201 / 1290 | 771 / 846 |
| psmnet-sceneflow | 760 | 608 | – | – | – | – | 6015 / 6090 | – | – |
| raft-stereo-eth3d | 1775 | 1037 | 745 | 273 | 3.8x | 2.7x | 2516 / 2628 | 1388 / 1516 | 765 / 802 |
| raft-stereo-middlebury | 1775 | 1037 | 745 | 273 | 3.8x | 2.7x | 2516 / 2628 | 1388 / 1516 | 765 / 802 |
| raft-stereo-sceneflow | 1775 | 1037 | 745 | 273 | 3.8x | 2.7x | 2516 / 2628 | 1388 / 1516 | 765 / 802 |
| rt-monster-plusplus-mix-all | 252 | 251 | – | – | – | – | 2922 / 3044 | – | – |
| s2m2-l | 1934 | 1005 | – | 342 | 2.9x | – | 3248 / 4090 | – | 1123 / 1348 |
| s2m2-m | 1242 | 666 | – | 203 | 3.3x | – | 2371 / 2920 | – | 789 / 968 |
| s2m2-s | 582 | 350 | 316 | 94.9 | 3.7x | 3.3x | 1759 / 1986 | 1691 / 1970 | 662 / 848 |
| s2m2-xl | 3510 | 1796 | – | 645 | 2.8x | – | 5606 / 6080 | – | 1764 / 1960 |
| selective-igev-eth3d-finetune | 2201 | 1455 | – | – | – | – | 2013 / 2152 | – | – |
| selective-igev-eth3d-train | 2201 | 1455 | 998 | 298 | 4.9x | 3.3x | 2013 / 2152 | 1235 / 1448 | 830 / 1072 |
| selective-igev-kitti12 | 2201 | 1455 | 998 | 298 | 4.9x | 3.3x | 2013 / 2152 | 1235 / 1448 | 830 / 1072 |
| selective-igev-kitti15 | 2201 | 1455 | 998 | 298 | 4.9x | 3.3x | 2013 / 2152 | 1235 / 1448 | 830 / 1072 |
| selective-igev-middlebury-finetune | 2201 | 1455 | 998 | 298 | 4.9x | 3.4x | 2013 / 2152 | 1235 / 1448 | 830 / 1072 |
| selective-igev-middlebury-train | 2201 | 1455 | 998 | 298 | 4.9x | 3.3x | 2013 / 2152 | 1235 / 1448 | 830 / 1072 |
| selective-igev-sceneflow | 2201 | 1455 | 998 | 298 | 4.9x | 3.3x | 2013 / 2152 | 1235 / 1448 | 830 / 1072 |
| waft-stereo-b | 1898 | 1140 | 1137 | 225 | 5.1x | 5.0x | 5743 / 5876 | 5775 / 5852 | 1297 / 1492 |
| waft-stereo-s | 1252 | 689 | 649 | 152 | 4.5x | 4.3x | 3314 / 3398 | 1464 / 1642 | 833 / 920 |

### Stereo, synthetic, 994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): portable | kernels |
|---|---|---|---|---|---|---|---|
| bridgedepth-rvc-pretrain | – | – | 444 | 355 | 1.2x | 2836 / 3144 | 2226 / 2522 |
| c-fast-foundationstereo | – | – | – | 100 | – | – | 1120 / 1238 |
| c-foundationstereo-s | OOM | – | 3631 | 927 | 3.9x | 4357 / 4950 | 2205 / 2506 |
| cas-gwcnet-gc-sceneflow | – | – | 438 | 119 | 3.7x | 2111 / 2248 | 1260 / 1432 |
| cfnet-sceneflow | – | – | 368 | 91.8 | 4.0x | 1819 / 2276 | 796 / 1056 |
| defom-stereo-vitl-sceneflow | – | – | 1438 | 539 | 2.7x | 3144 / 3514 | 2267 / 2674 |
| dlnr-middlebury | – | – | 398 | 215 | 1.9x | 1543 / 3020 | 851 / 982 |
| fast-acvnet-generalization | – | – | 53.2 | 20.6 | 2.6x | 685 / 796 | 536 / 636 |
| fast-acvnet-kitti12 | – | – | 53.2 | 20.6 | 2.6x | 685 / 796 | 536 / 636 |
| fast-acvnet-kitti15 | – | – | 53.2 | 20.6 | 2.6x | 685 / 796 | 536 / 636 |
| fast-acvnet-plus-generalization | – | – | 63.8 | 19.3 | 3.3x | 683 / 776 | 533 / 658 |
| fast-acvnet-plus-kitti12 | – | – | 63.9 | 19.3 | 3.3x | 683 / 776 | 533 / 658 |
| fast-acvnet-plus-kitti15 | – | – | 63.9 | 19.3 | 3.3x | 683 / 776 | 533 / 658 |
| fast-acvnet-plus-sceneflow | – | – | 63.9 | 19.4 | 3.3x | 683 / 776 | 533 / 658 |
| fast-acvnet-sceneflow | – | – | 53.2 | 20.6 | 2.6x | 685 / 796 | 536 / 636 |
| fast-foundationstereo | – | – | – | 100 | – | – | 1120 / 1238 |
| foundationstereo-vit-l | – | – | 2992 | 1432 | 2.1x | 2923 / 3136 | 2597 / 2920 |
| great-igev-eth3d | – | – | – | 332 | – | – | 1129 / 1296 |
| great-igev-kitti | – | – | – | 332 | – | – | 1129 / 1296 |
| great-igev-middlebury | OOM | OOM | 1788 | 580 | 3.1x | 1602 / 1740 | 1472 / 1642 |
| great-igev-sceneflow | – | – | – | 333 | – | – | 1129 / 1296 |
| gwcnet-gc-sceneflow | – | – | 344 | 82.4 | 4.2x | 1824 / 2122 | 1229 / 1502 |
| hitnet-eth3d | – | – | 68.0 | 15.4 | 4.4x | 866 / 1088 | 623 / 770 |
| hitnet-middlebury-d400 | – | – | 177 | 37.5 | 4.7x | 1701 / 2134 | 1207 / 1496 |
| igev-plusplus-eth3d | – | – | 1069 | 332 | 3.2x | 1583 / 1836 | 921 / 1112 |
| igev-plusplus-kitti12 | – | – | 1069 | 333 | 3.2x | 1583 / 1836 | 921 / 1112 |
| igev-plusplus-kitti15 | – | – | 1069 | 333 | 3.2x | 1583 / 1836 | 921 / 1114 |
| igev-plusplus-middlebury | – | – | 1069 | 333 | 3.2x | 1583 / 1836 | 921 / 1112 |
| igev-plusplus-sceneflow | – | – | 1069 | 333 | 3.2x | 1583 / 1836 | 921 / 1112 |
| las2-h | – | – | 113 | 32.4 | 3.5x | 1002 / 1046 | 525 / 580 |
| las2-l | – | – | 75.8 | 20.2 | 3.8x | 637 / 674 | 290 / 362 |
| las2-m | – | – | 37.4 | 10.9 | 3.4x | 573 / 622 | 221 / 298 |
| las2-s | – | – | 27.9 | 8.51 | 3.3x | 557 / 606 | 213 / 282 |
| monster-mix-all | – | – | 1586 | 579 | 2.7x | 1926 / 2132 | 1805 / 1940 |
| monster-plusplus-mix-all | – | – | – | 657 | – | – | 2438 / 2754 |
| monster-sceneflow | – | – | 1586 | 579 | 2.7x | 1926 / 2132 | 1805 / 1940 |
| psmnet-sceneflow | – | – | 309 | 84.2 | 3.7x | 1912 / 2312 | 1744 / 1862 |
| raft-stereo-eth3d | – | – | – | 272 | – | – | 736 / 758 |
| raft-stereo-middlebury | – | – | – | 272 | – | – | 736 / 758 |
| raft-stereo-sceneflow | – | – | – | 272 | – | – | 736 / 758 |
| rt-monster-plusplus-mix-all | – | – | 93.2 | 36.3 | 2.6x | 1018 / 1098 | 832 / 940 |
| s2m2-l | – | – | 966 | – | – | 3587 / 3856 | – |
| s2m2-m | – | – | 634 | – | – | 2546 / 2788 | – |
| s2m2-xl | – | – | 1727 | – | – | 5761 / 5994 | – |
| selective-igev-eth3d-finetune | – | – | 996 | 297 | 3.3x | 1227 / 1448 | 822 / 1072 |
| waft-stereo-b | – | – | 1089 | 388 | 2.8x | 2712 / 2974 | 1664 / 1932 |
| waft-stereo-s | – | – | – | 284 | – | – | 954 / 1102 |

### Depth, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| any2full-b | 994x1482 | – | 108 | 27.2 | 14.4 | 7.5x | 1.9x | 1109 / 1160 | 538 / 596 | 461 / 536 |
| any2full-l | 994x1482 | – | 269 | 68.5 | 37.4 | 7.2x | 1.8x | 2436 / 2788 | 1178 / 1270 | 984 / 1048 |
| any2full-s | 994x1482 | – | 47.5 | 12.7 | 5.94 | 8.0x | 2.1x | 646 / 670 | 274 / 312 | 231 / 292 |
| da3-base | 518x770 | – | – | 9.67 | 5.33 | – | 1.8x | – | 318 / 378 | 317 / 378 |
| da3-giant-1.1 | 994x1482 | – | – | 68.6 | 37.4 | – | 1.8x | – | 2481 / 2546 | 2467 / 2528 |
| da3-large-1.1 | 994x1482 | – | – | 26.8 | 14.0 | – | 1.9x | – | 835 / 886 | 824 / 888 |
| da3-small | 518x770 | – | – | 4.83 | 2.59 | – | 1.9x | – | 144 / 208 | 145 / 208 |
| da3metric-large | 994x1482 | – | – | 23.8 | 13.4 | – | 1.8x | – | 784 / 848 | 776 / 808 |
| da3mono-large | 994x1482 | – | – | 23.8 | 13.5 | – | 1.8x | – | 784 / 848 | 778 / 808 |
| da3nested-giant-large-1.1 | 994x1482 | – | – | 91.6 | 50.7 | – | 1.8x | – | 3118 / 3174 | 3112 / 3178 |
| depth-anything-v2-b | 518x770 | 88.8 | 53.8 | 18.8 | 9.88 | 5.4x | 1.9x | 928 / 1026 | 428 / 494 | 294 / 312 |
| depth-anything-v2-l | 518x770 | 240 | 136 | 55.0 | 30.3 | 4.5x | 1.8x | 2560 / 2654 | 1005 / 1072 | 818 / 850 |
| depth-anything-v2-metric-hypersim-b | 994x1482 | – | – | 18.9 | 9.99 | – | 1.9x | – | 441 / 494 | 307 / 332 |
| depth-anything-v2-metric-hypersim-l | 994x1482 | – | – | 55.1 | 30.5 | – | 1.8x | – | 1017 / 1092 | 830 / 850 |
| depth-anything-v2-metric-hypersim-s | 994x1482 | – | – | 7.79 | 3.99 | – | 1.9x | – | 240 / 288 | 147 / 184 |
| depth-anything-v2-metric-vkitti-b | 994x1482 | – | – | 18.9 | 9.99 | – | 1.9x | – | 441 / 494 | 307 / 332 |
| depth-anything-v2-metric-vkitti-l | 994x1482 | – | – | 55.1 | 30.5 | – | 1.8x | – | 1017 / 1092 | 830 / 850 |
| depth-anything-v2-metric-vkitti-s | 994x1482 | – | – | 7.79 | 4.00 | – | 1.9x | – | 240 / 288 | 147 / 184 |
| depth-anything-v2-s | 518x770 | 45.5 | 38.1 | 7.67 | 3.91 | 9.8x | 2.0x | 373 / 418 | 232 / 312 | 122 / 184 |
| depth-pro | 994x1482 | – | – | 525 | 277 | – | 1.9x | – | 3036 / 3298 | 2213 / 2318 |
| depthfm-v1 | 994x1482 | OOM | OOM | 4901 | 2166 | – | 2.3x | – | 4893 / 5950 | 3689 / 4252 |
| distill-any-depth-b | 994x1482 | – | – | 18.9 | 9.96 | – | 1.9x | – | 441 / 494 | 307 / 332 |
| distill-any-depth-l | 994x1482 | – | – | 55.1 | 30.4 | – | 1.8x | – | 1017 / 1092 | 830 / 850 |
| distill-any-depth-s | 994x1482 | – | – | 7.79 | 3.98 | – | 2.0x | – | 240 / 288 | 147 / 184 |
| lingbot-depth | 994x1482 | – | 297 | 279 | 159 | 1.9x | 1.8x | 2267 / 2338 | 1503 / 1652 | 1125 / 1170 |
| lingbot-depth-dc | 994x1482 | – | 297 | 279 | 159 | 1.9x | 1.8x | 2267 / 2338 | 1503 / 1652 | 1125 / 1170 |
| lotus-normal-d-v1-1 | 994x1482 | – | 344 | 269 | 105 | 3.3x | 2.6x | 3835 / 3898 | 2632 / 2938 | 2322 / 2548 |
| lotus-normal-g-v1-1 | 994x1482 | – | 344 | 269 | 105 | 3.3x | 2.6x | 3836 / 3898 | 2632 / 2938 | 2322 / 2548 |
| marigold-depth-v1-1 | 994x1482 | – | – | 411 | 172 | – | 2.4x | – | 2680 / 3000 | 2373 / 2700 |
| marigold-normals-lcm-v0-1 | 994x1482 | – | 280 | 273 | 109 | 2.6x | 2.5x | 3441 / 3640 | 2646 / 2940 | 2220 / 2408 |
| marigold-normals-v1-1 | 994x1482 | – | 283 | 273 | 108 | 2.6x | 2.5x | 3441 / 3640 | 2646 / 2940 | 2220 / 2408 |
| marigold-v2-depth | 994x1482 | – | OOM | 4768 | 2684 | – | 1.8x | – | 1408 / 1698 | 1408 / 1678 |
| metric3d-vit-large | 994x1482 | – | – | 165 | 87.1 | – | 1.9x | – | 1135 / 1190 | 1107 / 1162 |
| midas-dpt-beit-large-512 | 518x770 | 399 | 320 | 60.7 | 26.7 | 12.0x | 2.3x | 2759 / 2858 | 939 / 1058 | 903 / 998 |
| moge-2-vitb-normal | 994x1482 | – | – | 74.3 | 34.1 | – | 2.2x | – | 681 / 774 | 636 / 708 |
| moge-2-vitl-normal | 518x770 | 500 | 169 | 136 | 68.1 | 2.5x | 2.0x | 2326 / 2418 | 1113 / 1272 | 1063 / 1170 |
| moge-2-vits-normal | 994x1482 | – | – | 56.2 | 23.5 | – | 2.4x | – | 530 / 612 | 492 / 588 |
| moge-3-vitl | 994x1482 | – | – | 323 | 128 | – | 2.5x | – | 1315 / 1404 | 1150 / 1262 |
| omni-dc | 994x1482 | – | 875 | 396 | 156 | 5.6x | 2.5x | 5966 / 6732 | 2670 / 2940 | 2095 / 2284 |
| pointdit-b-512 | 994x1482 | – | – | 29.1 | 18.7 | – | 1.6x | – | 444 / 504 | 446 / 548 |
| pointdit-l-512 | 994x1482 | – | – | 90.6 | 45.7 | – | 2.0x | – | 1297 / 1366 | 1282 / 1448 |
| prompt-depth-anything-l | 994x1482 | 572 | 381 | 111 | 60.6 | – | 1.8x | 2544 / 3268 | 1082 / 1168 | 976 / 1008 |
| prompt-depth-anything-s | 994x1482 | 81.4 | 74.2 | 16.4 | 8.23 | – | 2.0x | 592 / 878 | 300 / 342 | 192 / 242 |
| sapiens2-normal-0.4b | 2048x1536 | – | – | 153 | 78.0 | – | 2.0x | – | 1518 / 1700 | 1297 / 1520 |
| sapiens2-normal-1b | 2048x1536 | – | – | 371 | 191 | – | 1.9x | – | 3590 / 3784 | 3370 / 3586 |
| stablenormal-turbo | 994x1482 | – | 299 | 273 | 109 | 2.8x | 2.5x | 4156 / 4374 | 3356 / 3592 | 2886 / 3070 |
| unidepth-v2-vitl14 | 994x1482 | – | – | – | 58.2 | – | – | – | – | 992 / 1092 |
| unik3d-vitl | 518x770 | 123 | 123 | 95.6 | 53.2 | 2.3x | 1.8x | 3220 / 3530 | 1024 / 1088 | 953 / 1046 |
| video-depth-anything-metric-s | 994x1482 | 1812 | 1437 | 160 | 18.0 | – | 8.9x | 5609 / 8422 | 1076 / 1266 | 467 / 508 |
| video-depth-anything-s | 994x1482 | 1814 | 1441 | 160 | 17.9 | – | 8.9x | 5609 / 8422 | 1076 / 1266 | 467 / 508 |
| zipdepth-base | 994x1482 | – | – | – | 0.902 | – | – | – | – | 104 / 154 |
| zipdepth-base-npu | 994x1482 | – | – | – | 0.844 | – | – | – | – | 96 / 134 |
| zoedepth-nk | 994x1482 | – | – | 120 | – | – | – | – | 1849 / 1944 | – |

### Depth, Middlebury 2014 half, 994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| da3-base | – | – | 9.92 | 5.22 | – | 1.9x | – | 295 / 398 | 276 / 378 |
| da3-giant-1.1 | 410 | 227 | 81.8 | 44.2 | 5.1x | 1.9x | 8590 / 8718 | 2638 / 4608 | 2628 / 2710 |
| da3-large-1.1 | 208 | 166 | 37.4 | 17.1 | 9.7x | 2.2x | 3374 / 3472 | 992 / 1350 | 985 / 1090 |
| da3-small | – | – | 5.05 | 2.47 | – | 2.0x | – | 142 / 228 | 119 / 208 |
| da3metric-large | 128 | 85.1 | 24.1 | 14.7 | 5.8x | 1.6x | 2996 / 3050 | 815 / 1328 | 811 / 868 |
| da3mono-large | 127 | 85.2 | 23.9 | 14.6 | 5.8x | 1.6x | 2997 / 3052 | 818 / 1328 | 814 / 868 |
| da3nested-giant-large-1.1 | 533 | 308 | 108 | 58.2 | 5.3x | 1.9x | 10332 / 10402 | 3275 / 5914 | 3271 / 3378 |
| depth-anything-v2-b | 93.6 | 63.2 | 18.8 | 9.87 | 6.4x | 1.9x | 928 / 1026 | 445 / 514 | 311 / 332 |
| depth-anything-v2-l | 245 | 140 | 55.2 | 30.4 | 4.6x | 1.8x | 2560 / 2654 | 1022 / 1092 | 834 / 850 |
| depth-anything-v2-metric-hypersim-b | 91.4 | 60.7 | – | – | – | – | 928 / 1026 | – | – |
| depth-anything-v2-metric-hypersim-l | 246 | 141 | – | – | – | – | 2560 / 2654 | – | – |
| depth-anything-v2-metric-hypersim-s | 53.0 | 43.6 | – | – | – | – | 373 / 418 | – | – |
| depth-anything-v2-metric-vkitti-b | 90.8 | 60.6 | – | – | – | – | 928 / 1026 | – | – |
| depth-anything-v2-metric-vkitti-l | 245 | 141 | – | – | – | – | 2560 / 2654 | – | – |
| depth-anything-v2-metric-vkitti-s | 46.1 | 36.0 | – | – | – | – | 373 / 418 | – | – |
| depth-anything-v2-s | 53.6 | 41.0 | 7.71 | 3.89 | 10.5x | 2.0x | 373 / 418 | 244 / 288 | 151 / 184 |
| depth-pro | 1776 | 569 | – | – | – | – | 3828 / 4294 | – | – |
| distill-any-depth-b | 90.5 | 59.8 | – | – | – | – | 928 / 1026 | – | – |
| distill-any-depth-l | 244 | 139 | – | – | – | – | 2560 / 2654 | – | – |
| distill-any-depth-s | 45.3 | 35.2 | – | – | – | – | 373 / 418 | – | – |
| marigold-depth-v1-1 | 963 | 439 | – | – | – | – | 3414 / 3580 | – | – |
| metric3d-vit-large | 629 | 438 | – | – | – | – | 3275 / 3350 | – | – |
| midas-dpt-beit-large-512 | 386 | 333 | 61.1 | 26.7 | 12.5x | 2.3x | 2759 / 2898 | 956 / 1078 | 920 / 998 |
| moge-2-vitb-normal | 237 | 102 | – | – | – | – | 1469 / 1596 | – | – |
| moge-2-vitl-normal | 501 | 171 | 137 | 68.5 | 2.5x | 2.0x | 2339 / 2438 | 1130 / 1292 | 1079 / 1130 |
| moge-2-vits-normal | 162 | 82.6 | – | – | – | – | 1193 / 1268 | – | – |
| moge-3-vitl | 843 | 486 | – | – | – | – | 2505 / 2630 | – | – |
| pointdit-b-512 | 105 | 48.7 | – | – | – | – | 1214 / 1246 | – | – |
| pointdit-l-512 | 335 | 112 | – | – | – | – | 3953 / 4010 | – | – |
| unidepth-v2-vitl14 | 132 | 132 | 100 | 66.4 | 2.0x | 1.5x | 3230 / 3508 | 995 / 1052 | 1211 / 1472 |
| unik3d-vitl | 134 | 134 | 104 | 57.8 | 2.3x | 1.8x | 3307 / 3570 | 1063 / 1128 | 991 / 1066 |
| zipdepth-base | 4.44 | 7.35 | 3.07 | – | – | – | 136 / 174 | 97 / 112 | – |
| zipdepth-base-npu | 4.37 | 7.32 | 3.09 | – | – | – | 137 / 178 | 97 / 112 | – |
| zoedepth-nk | 408 | 271 | 124 | 32.2 | 8.4x | 3.8x | 2040 / 2146 | 2037 / 2124 | 1330 / 1502 |

### Depth, Synthetic 32-frame clip, 32x994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| video-depth-anything-metric-s | 3900 | 3018 | 620 | 356 | 8.5x | 1.7x | 5935 / 8422 | 1321 / 2180 | 923 / 1316 |
| video-depth-anything-s | 4175 | 3064 | 619 | 354 | 8.6x | 1.7x | 5935 / 8422 | 1321 / 2180 | 923 / 1316 |

### Depth, Synthetic 40-frame clip, 40x480x640

| model | time (ms): portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): portable | kernels |
|---|---|---|---|---|---|
| video-depth-anything-metric-s | 449 | 220 | 2.0x | 1099 / 1444 | 992 / 1282 |
| video-depth-anything-s | 448 | 219 | 2.0x | 1099 / 1444 | 992 / 1282 |

### Depth, TUM RGB-D fr1_room, 88x1080x1920

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| video-depth-anything-metric-s | 11337 | 10776 | 1388 | 736 | 14.6x ‡ | 1.9x | 8264 / 11916 | 4146 / 4526 | 3675 / 3952 |
| video-depth-anything-s | 12158 | 11626 | 1389 | 737 | 15.8x ‡ | 1.9x | 8263 / 11890 | 4146 / 4526 | 3675 / 3952 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Classification, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| alexnet.tv_in1k | 224x224 | 1.17 | 1.82 | 0.788 | 0.695 | 1.7x | 1.1x | 383 / 404 | 183 / 206 | 151 / 186 |
| coatnet_0_rw_224.sw_in1k | 224x224 | 7.64 | 9.59 | 1.70 | 1.04 | 7.3x | 1.6x | 194 / 210 | 127 / 152 | 104 / 134 |
| coatnet_1_rw_224.sw_in1k | 224x224 | 12.3 | 15.7 | 2.71 | 1.50 | 8.2x | 1.8x | 277 / 294 | 163 / 202 | 138 / 180 |
| coatnet_2_rw_224.sw_in12k_ft_in1k | 224x224 | 14.6 | 15.7 | 3.34 | 1.92 | 7.6x | 1.7x | 466 / 470 | 228 / 284 | 207 / 260 |
| coatnet_nano_rw_224.sw_in1k | 224x224 | 7.88 | 10.6 | 1.45 | 0.862 | 9.1x | 1.7x | 124 / 146 | 100 / 130 | 74 / 112 |
| coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k | 224x224 | 13.9 | 18.3 | 2.72 | 1.45 | 9.6x | 1.9x | 278 / 296 | 163 / 202 | 138 / 182 |
| coatnet_rmlp_1_rw_224.sw_in1k | 224x224 | 14.0 | 18.4 | 2.74 | 1.49 | 9.4x | 1.8x | 278 / 296 | 163 / 202 | 138 / 180 |
| coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k | 224x224 | 15.3 | 18.6 | 3.47 | 2.00 | 7.7x | 1.7x | 466 / 470 | 228 / 284 | 207 / 286 |
| coatnet_rmlp_2_rw_224.sw_in1k | 224x224 | 15.3 | 18.6 | 3.42 | 1.75 | 8.8x | 2.0x | 466 / 472 | 228 / 284 | 207 / 284 |
| coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k | 384x384 | 27.9 | 17.9 | 7.62 | 4.30 | 4.2x | 1.8x | 516 / 528 | 443 / 522 | 368 / 464 |
| coatnet_rmlp_nano_rw_224.sw_in1k | 224x224 | 8.95 | 12.1 | 1.50 | 0.881 | 10.2x | 1.7x | 124 / 146 | 101 / 130 | 74 / 112 |
| convnext_base.fb_in1k | 224x224 | 7.77 | 11.2 | 2.11 | 1.56 | 5.0x | 1.3x | 541 / 566 | 243 / 258 | 209 / 234 |
| convnext_base.fb_in22k_ft_in1k | 224x224 | 7.78 | 11.3 | 2.12 | 1.56 | 5.0x | 1.4x | 541 / 566 | 243 / 258 | 209 / 234 |
| convnext_base.fb_in22k_ft_in1k_384 | 224x224 | 11.6 | 11.2 | 3.60 | 2.27 | 4.9x | 1.6x | 549 / 562 | 263 / 336 | 220 / 252 |
| convnext_large.fb_in1k | 224x224 | 10.7 | 11.5 | 3.42 | 2.54 | 4.2x | 1.3x | 1166 / 1180 | 456 / 494 | 421 / 450 |
| convnext_large.fb_in22k_ft_in1k | 224x224 | 10.7 | 11.5 | 3.42 | 2.53 | 4.2x | 1.4x | 1166 / 1180 | 456 / 494 | 421 / 450 |
| convnext_large.fb_in22k_ft_in1k_384 | 224x224 | 22.9 | 11.5 | 6.25 | 4.15 | 2.8x | 1.5x | 1177 / 1260 | 483 / 554 | 436 / 472 |
| convnext_small.fb_in1k | 224x224 | 7.44 | 11.3 | 1.91 | 1.36 | 5.5x | 1.4x | 321 / 338 | 168 / 192 | 134 / 170 |
| convnext_small.fb_in22k_ft_in1k | 224x224 | 7.51 | 11.3 | 1.91 | 1.36 | 5.5x | 1.4x | 321 / 338 | 168 / 192 | 134 / 170 |
| convnext_small.fb_in22k_ft_in1k_384 | 224x224 | 8.04 | 11.2 | 2.87 | 1.74 | 4.6x | 1.6x | 328 / 338 | 183 / 234 | 143 / 190 |
| convnext_tiny.fb_in1k | 224x224 | 4.05 | 6.14 | 1.22 | 0.889 | 4.6x | 1.4x | 198 / 216 | 127 / 152 | 93 / 128 |
| convnext_tiny.fb_in22k_ft_in1k | 224x224 | 4.11 | 6.13 | 1.23 | 0.889 | 4.6x | 1.4x | 198 / 216 | 127 / 152 | 93 / 128 |
| convnext_tiny.fb_in22k_ft_in1k_384 | 224x224 | 4.59 | 6.05 | 1.83 | 1.14 | 4.0x | 1.6x | 204 / 216 | 142 / 194 | 101 / 150 |
| convnextv2_base.fcmae_ft_in22k_in1k | 224x224 | 10.7 | 14.6 | 2.79 | 2.02 | 5.3x | 1.4x | 542 / 566 | 252 / 278 | 212 / 238 |
| davit_base.msft_in1k | 224x224 | 13.4 | 20.0 | 2.26 | 1.83 | 7.3x | 1.2x | 537 / 548 | 244 / 286 | 207 / 242 |
| davit_small.msft_in1k | 224x224 | 13.0 | 18.8 | 2.00 | 1.55 | 8.4x | 1.3x | 319 / 324 | 169 / 194 | 133 / 172 |
| davit_tiny.msft_in1k | 224x224 | 6.93 | 9.88 | 1.28 | 0.984 | 7.0x | 1.3x | 196 / 204 | 128 / 140 | 92 / 118 |
| deit_base_patch16_224.fb_in1k | 224x224 | 6.39 | 5.46 | 1.48 | 1.32 | 4.1x | 1.1x | 531 / 548 | 235 / 268 | 204 / 228 |
| densenet121.tv_in1k | 224x224 | 10.7 | 13.6 | 1.51 | 0.912 | 11.8x | 1.7x | 80 / 102 | 81 / 112 | 53 / 92 |
| dinov2_vitl14_lc | 224x224 | 22.4 | 10.8 | 5.01 | 3.90 | 2.8x | 1.3x | 1782 / 1806 | 656 / 708 | 624 / 668 |
| docling-figure-classifier-v2.5 | 224x224 | 6.98 | 7.73 | 1.07 | 0.626 | 11.2x | 1.7x | 47 / 66 | 74 / 98 | 46 / 58 |
| efficientformer_l1.snap_dist_in1k | 224x224 | 4.87 | 6.40 | 0.899 | 0.578 | 8.4x | 1.6x | 104 / 124 | 90 / 166 | 58 / 126 |
| efficientformer_l3.snap_dist_in1k | 224x224 | 8.39 | 11.0 | 1.44 | 0.938 | 8.9x | 1.5x | 214 / 236 | 126 / 220 | 95 / 176 |
| efficientformer_l7.snap_dist_in1k | 224x224 | 12.3 | 15.9 | 2.81 | 1.61 | 7.6x | 1.7x | 505 / 522 | 224 / 364 | 193 / 322 |
| efficientformerv2_l.snap_dist_in1k | 224x224 | 19.9 | 29.0 | 3.16 | 1.32 | 15.1x | 2.4x | 186 / 198 | 117 / 182 | 86 / 162 |
| efficientformerv2_s0.snap_dist_in1k | 224x224 | 8.16 | 11.8 | 1.23 | 0.635 | 12.9x | 1.9x | 55 / 64 | 74 / 106 | 42 / 66 |
| efficientformerv2_s1.snap_dist_in1k | 224x224 | 10.1 | 14.9 | 1.42 | 0.709 | 14.2x | 2.0x | 70 / 80 | 79 / 110 | 47 / 70 |
| efficientformerv2_s2.snap_dist_in1k | 224x224 | 15.2 | 21.8 | 2.25 | 0.952 | 16.0x | 2.4x | 108 / 116 | 91 / 122 | 60 / 82 |
| efficientnet_b0.tv_in1k | 224x224 | 5.64 | 7.91 | 1.12 | 0.639 | 8.8x | 1.8x | 64 / 84 | 76 / 98 | 48 / 78 |
| efficientnet_b4.tv_in1k | 224x224 | 11.1 | 15.7 | 3.14 | 1.47 | 7.6x | 2.1x | 147 / 174 | 106 / 154 | 90 / 138 |
| efficientnet_v2_s.tv_in1k | 224x224 | 12.1 | 16.6 | 2.60 | 1.36 | 8.9x | 1.9x | 159 / 176 | 110 / 148 | 81 / 108 |
| efficientvit_b2.r288_in1k | 224x224 | 10.7 | 14.7 | 1.95 | 0.866 | 12.3x | 2.3x | 173 / 194 | 118 / 188 | 85 / 144 |
| eva02_base_patch14_448.mim_in22k_ft_in22k_in1k | 224x224 | – | – | 6.24 | 4.30 | – | 1.5x | – | 259 / 306 | 228 / 266 |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 224x224 | 83.7 | 32.1 | 18.4 | 12.8 | 2.5x | 1.4x | 1819 / 1864 | 682 / 746 | 654 / 766 |
| falconsai-nsfw-vit | 224x224 | 6.76 | 5.74 | 1.44 | 1.30 | 4.4x | 1.1x | 200 / 226 | 234 / 288 | 203 / 228 |
| fastvit_sa24.apple_dist_in1k | 256x256 | 7.10 | 10.9 | 1.68 | 0.953 | 7.5x | 1.8x | 157 / 176 | 108 / 154 | 78 / 132 |
| fastvit_t12.apple_dist_in1k | 256x256 | 3.61 | 5.66 | 0.991 | 0.581 | 6.2x | 1.7x | 77 / 84 | 81 / 118 | 51 / 96 |
| fastvit_t8.apple_dist_in1k | 256x256 | 3.07 | 4.91 | 0.887 | 0.521 | 5.9x | 1.7x | 57 / 76 | 74 / 94 | 43 / 74 |
| focalnet_base_lrf.ms_in1k | 224x224 | 18.0 | 22.1 | 6.18 | 2.27 | 7.9x | 2.7x | 546 / 560 | 235 / 278 | 212 / 284 |
| focalnet_base_srf.ms_in1k | 224x224 | 17.1 | 20.0 | 5.77 | 2.07 | 8.2x | 2.8x | 542 / 558 | 234 / 278 | 210 / 280 |
| focalnet_small_lrf.ms_in1k | 224x224 | 16.8 | 22.0 | 4.56 | 2.00 | 8.4x | 2.3x | 323 / 338 | 162 / 196 | 136 / 182 |
| focalnet_small_srf.ms_in1k | 224x224 | 15.9 | 20.1 | 4.25 | 1.79 | 8.9x | 2.4x | 320 / 336 | 161 / 194 | 134 / 182 |
| focalnet_tiny_lrf.ms_in1k | 224x224 | 8.92 | 11.4 | 2.58 | 1.23 | 7.2x | 2.1x | 199 / 208 | 121 / 162 | 93 / 140 |
| focalnet_tiny_srf.ms_in1k | 224x224 | 8.39 | 10.4 | 2.42 | 1.12 | 7.5x | 2.2x | 197 / 206 | 120 / 160 | 93 / 142 |
| freepik-nsfw-eva02-base | 224x224 | – | – | 6.25 | 4.27 | – | 1.5x | – | 257 / 306 | 227 / 266 |
| hgnetv2_b0.ssld_stage2_ft_in1k | 224x224 | 4.45 | 5.89 | 0.660 | 0.442 | 10.1x | 1.5x | 68 / 72 | 77 / 90 | 46 / 70 |
| hgnetv2_b1.ssld_stage2_ft_in1k | 224x224 | 4.57 | 6.17 | 0.698 | 0.478 | 9.6x | 1.5x | 70 / 92 | 78 / 114 | 48 / 92 |
| hgnetv2_b2.ssld_stage2_ft_in1k | 224x224 | 6.25 | 7.98 | 0.916 | 0.549 | 11.4x | 1.7x | 98 / 118 | 87 / 116 | 57 / 92 |
| hgnetv2_b3.ssld_stage2_ft_in1k | 224x224 | 7.16 | 9.30 | 1.04 | 0.644 | 11.1x | 1.6x | 127 / 140 | 97 / 138 | 67 / 96 |
| hgnetv2_b4.ssld_stage2_ft_in1k | 224x224 | 7.06 | 8.41 | 1.10 | 0.724 | 9.8x | 1.5x | 147 / 166 | 104 / 138 | 74 / 98 |
| hgnetv2_b5.ssld_stage2_ft_in1k | 224x224 | 11.4 | 13.8 | 1.65 | 1.05 | 10.9x | 1.6x | 260 / 280 | 141 / 172 | 113 / 132 |
| hgnetv2_b6.ssld_stage2_ft_in1k | 224x224 | 16.5 | 17.9 | 2.77 | 1.73 | 9.5x | 1.6x | 465 / 490 | 209 / 246 | 185 / 206 |
| inception_v3.tv_in1k | 224x224 | 7.88 | 10.3 | 1.46 | 0.930 | 8.5x | 1.6x | 185 / 206 | 113 / 156 | 84 / 116 |
| mobilenet_v2.tv2_in1k | 224x224 | 3.60 | 5.14 | 0.697 | 0.457 | 7.9x | 1.5x | 54 / 72 | 73 / 92 | 43 / 72 |
| mobilenet_v3_large.tv2_in1k | 224x224 | 4.33 | 6.20 | 0.736 | 0.524 | 8.3x | 1.4x | 65 / 80 | 76 / 112 | 46 / 92 |
| mobilenetv1_100.ra4_e3600_r224_in1k | 224x224 | 2.19 | 2.96 | 0.540 | 0.398 | 5.5x | 1.4x | 58 / 74 | 74 / 94 | 44 / 72 |
| mobilenetv4_conv_medium.e500_r256_in1k | 224x224 | 5.78 | 7.77 | 1.05 | 0.547 | 10.6x | 1.9x | 90 / 106 | 85 / 126 | 23 / 84 |
| pplcnet-doc-ori | 224x224 | 2.90 | 3.21 | 0.529 | 0.396 | 7.3x ‡ | 1.3x | 62 / 62 | 69 / 88 | 38 / 68 |
| regnety_160.tv2_in1k | 224x224 | 12.1 | 12.2 | 2.63 | 1.70 | 7.1x | 1.5x | 512 / 524 | 225 / 312 | 201 / 274 |
| repvit_m0_9.dist_300e_in1k | 224x224 | 8.45 | 12.7 | 0.933 | 0.629 | 13.4x | 1.5x | 65 / 84 | 76 / 98 | 44 / 56 |
| repvit_m0_9.dist_450e_in1k | 224x224 | 8.55 | 12.6 | 0.938 | 0.632 | 13.5x | 1.5x | 65 / 84 | 76 / 98 | 44 / 56 |
| repvit_m1_0.dist_300e_in1k | 224x224 | 8.79 | 12.6 | 0.966 | 0.656 | 13.4x | 1.5x | 75 / 92 | 79 / 100 | 48 / 58 |
| repvit_m1_0.dist_450e_in1k | 224x224 | 8.80 | 12.6 | 0.970 | 0.659 | 13.4x | 1.5x | 75 / 92 | 79 / 100 | 48 / 58 |
| repvit_m1_1.dist_300e_in1k | 224x224 | 8.14 | 11.7 | 0.927 | 0.638 | 12.8x | 1.5x | 84 / 98 | 82 / 104 | 51 / 62 |
| repvit_m1_1.dist_450e_in1k | 224x224 | 8.07 | 11.7 | 0.929 | 0.637 | 12.7x | 1.5x | 84 / 98 | 82 / 104 | 51 / 62 |
| repvit_m1_5.dist_300e_in1k | 224x224 | 13.9 | 20.4 | 1.42 | 0.882 | 15.8x | 1.6x | 118 / 124 | 93 / 116 | 62 / 74 |
| repvit_m1_5.dist_450e_in1k | 224x224 | 13.9 | 20.5 | 1.42 | 0.887 | 15.7x | 1.6x | 118 / 124 | 93 / 116 | 62 / 74 |
| repvit_m2_3.dist_300e_in1k | 224x224 | 17.9 | 26.1 | 2.10 | 1.25 | 14.3x | 1.7x | 170 / 184 | 110 / 146 | 79 / 124 |
| repvit_m2_3.dist_450e_in1k | 224x224 | 18.2 | 26.1 | 2.10 | 1.25 | 14.7x | 1.7x | 170 / 184 | 110 / 146 | 79 / 124 |
| resnet152.tv2_in1k | 224x224 | 12.8 | 16.3 | 1.98 | 1.33 | 9.6x | 1.5x | 378 / 390 | 181 / 242 | 152 / 222 |
| resnet18.tv_in1k | 224x224 | 1.91 | 2.44 | 0.620 | 0.449 | 4.3x | 1.4x | 105 / 130 | 88 / 110 | 58 / 88 |
| resnet50.tv2_in1k | 224x224 | 4.74 | 5.84 | 1.00 | 0.705 | 6.7x | 1.4x | 180 / 192 | 115 / 160 | 86 / 142 |
| shufflenet_v2_x1_0.tv_in1k | 224x224 | 4.79 | 6.53 | 0.580 | 0.453 | 10.6x | 1.3x | 47 / 48 | 70 / 110 | 7 / 28 |
| shvit_s1.in1k | 224x224 | 8.41 | 11.1 | 0.893 | 0.663 | 12.7x | 1.3x | 70 / 76 | 78 / 102 | 46 / 62 |
| shvit_s2.in1k | 224x224 | 8.37 | 11.1 | 1.04 | 0.727 | 11.5x | 1.4x | 99 / 120 | 88 / 108 | 56 / 88 |
| shvit_s3.in1k | 224x224 | 9.40 | 12.5 | 1.09 | 0.749 | 12.6x | 1.5x | 115 / 134 | 93 / 112 | 61 / 92 |
| shvit_s4.in1k | 256x256 | 11.5 | 14.6 | 1.86 | 0.887 | 13.0x | 2.1x | 129 / 146 | 99 / 120 | 67 / 98 |
| squeezenet1_1.tv_in1k | 224x224 | 1.72 | 2.63 | 0.522 | 0.380 | 4.5x | 1.4x | 10 / 30 | 8 / 32 | 7 / 10 |
| starnet_s1.in1k | 224x224 | 4.57 | 7.29 | 0.877 | 0.581 | 7.9x | 1.5x | 51 / 60 | 72 / 96 | 9 / 12 |
| starnet_s2.in1k | 224x224 | 3.64 | 5.63 | 0.765 | 0.521 | 7.0x | 1.5x | 55 / 64 | 73 / 100 | 11 / 20 |
| starnet_s3.in1k | 224x224 | 4.96 | 7.67 | 0.949 | 0.609 | 8.1x | 1.6x | 67 / 76 | 77 / 108 | 15 / 28 |
| starnet_s4.in1k | 224x224 | 6.84 | 11.3 | 1.21 | 0.741 | 9.2x | 1.6x | 77 / 86 | 80 / 110 | 19 / 30 |
| swin_base_patch4_window7_224.ms_in22k_ft_in1k | 224x224 | 15.0 | 19.1 | 2.32 | 1.69 | 8.9x | 1.4x | 538 / 550 | 244 / 298 | 222 / 256 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 224x224 | 5.95 | 8.27 | 0.990 | 0.666 | 8.9x | 1.5x | 106 / 122 | 95 / 130 | 92 / 120 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 224x224 | 6.05 | 8.37 | 1.28 | 0.862 | 7.0x | 1.5x | 168 / 188 | 118 / 168 | 113 / 144 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 384x384 | 5.84 | 7.95 | 1.96 | 1.26 | 4.6x | 1.6x | 270 / 290 | 186 / 246 | 159 / 178 |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 512x512 | 11.2 | 8.13 | 3.32 | 1.96 | 4.1x | 1.7x | 525 / 570 | 338 / 404 | 266 / 318 |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 224x224 | 5.92 | 8.54 | 0.967 | 0.622 | 9.5x | 1.6x | 71 / 90 | 83 / 104 | 79 / 98 |
| vgg16.tv_in1k | 224x224 | 3.62 | 4.09 | 2.01 | 1.49 | 2.4x | 1.3x | 825 / 846 | 330 / 388 | 309 / 346 |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 224x224 | 6.33 | 5.48 | 1.49 | 1.31 | 4.2x | 1.1x | 531 / 548 | 235 / 268 | 204 / 228 |
| vit_so400m_patch14_siglip_378.webli_ft_in1k | 224x224 | 76.9 | 25.8 | 13.4 | 11.6 | 2.2x | 1.2x | 2495 / 2564 | 877 / 904 | 877 / 904 |
| wd-convnext-tagger-v3 | 448x448 | 15.3 | 9.60 | 4.77 | 3.10 | 3.1x | 1.5x | 259 / 292 | 294 / 336 | 249 / 276 |
| wd-eva02-large-tagger-v3 | 448x448 | 84.4 | 26.6 | 18.4 | 12.9 | 2.1x | 1.4x | 668 / 684 | 703 / 746 | 675 / 784 |
| wd-vit-large-tagger-v3 | 448x448 | 76.8 | 19.9 | 13.1 | 11.2 | 1.8x | 1.2x | 662 / 682 | 669 / 682 | 667 / 682 |
| wd-vit-tagger-v3 | 448x448 | 19.0 | 5.78 | 4.15 | 3.46 | 1.7x | 1.2x | 231 / 242 | 270 / 324 | 235 / 262 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Segmentation, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| bisenet-face-parsing | 1024x2048 | 25.0 | 24.3 | 3.19 | 2.38 | 10.2x ‡ | 1.3x | 155 / 202 | 151 / 202 | 162 / 208 |
| deeplabv3-r101-d8-ade20k | 1024x2048 | 108 | 54.8 | 48.4 | 19.9 | 2.7x | 2.4x | 2031 / 2162 | 411 / 452 | 356 / 414 |
| deeplabv3plus-r101-d8-ade20k | 1024x2048 | 104 | 53.4 | 47.6 | 17.1 | 3.1x | 2.8x | 1891 / 2024 | 396 / 452 | 355 / 414 |
| dinov2-b-linear-ade20k | 1024x2048 | 115 | 40.1 | 32.5 | 18.2 | 2.2x | 1.8x | 2063 / 2426 | 602 / 722 | 608 / 722 |
| dinov2-l-linear-ade20k | 1024x2048 | 332 | 95.7 | 83.7 | 49.1 | 1.9x | 1.7x | 3308 / 3726 | 1018 / 1062 | 1026 / 1122 |
| dinov2-s-linear-ade20k | 1024x2048 | 55.8 | 24.7 | 17.4 | 9.49 | 2.6x | 1.8x | 1694 / 2046 | 479 / 516 | 488 / 556 |
| eomt-l-dinov2-ade20k | 1024x2048 | 178 | 63.7 | 49.9 | 28.0 | 2.3x | 1.8x | 3827 / 4086 | 1357 / 1484 | 961 / 1024 |
| eomt-l-dinov3-ade20k | 1024x2048 | 186 | 72.1 | 53.5 | 28.0 | 2.6x | 1.9x | 3822 / 4086 | 1355 / 1484 | 960 / 1044 |
| fcn-r101-d8-ade20k | 1024x2048 | 94.2 | 47.0 | 41.2 | 16.4 | 2.9x | 2.5x | 1925 / 2102 | 327 / 392 | 288 / 394 |
| hrnet-w48-fcn-ade20k | 1024x2048 | 48.1 | 54.8 | 27.3 | 8.99 | 5.3x | 3.0x | 1915 / 2010 | 333 / 368 | 268 / 406 |
| mask2former-swinl-ade20k | 1024x2048 | 244 | 145 | 101 | 33.6 | 4.3x | 3.0x | 3572 / 3878 | 1058 / 1220 | 771 / 1020 |
| oneformer-swinl-ade20k | 1024x2048 | 307 | 205 | 137 | 41.2 | 5.0x | 3.3x | 7395 / 7792 | 1765 / 1896 | 798 / 886 |
| pspnet-r101-d8-ade20k | 1024x2048 | 92.5 | 47.2 | 49.1 | 15.9 | 3.0x | 3.1x | 1922 / 2222 | 350 / 412 | 335 / 414 |
| sapiens-seg-0.3b-goliath | 1024x2048 | 466 | 173 | 133 | 75.9 | 2.3x | 1.8x | 2520 / 2724 | 1289 / 1422 | 1259 / 1402 |
| sapiens-seg-1b-goliath | 1024x2048 | 1189 | 354 | 278 | 162 | 2.2x | 1.7x | 5721 / 5906 | 2889 / 3024 | 2861 / 3022 |
| sapiens2-seg-0.4b | 2048x1536 | – | – | 123 | 61.7 | – | 2.0x | – | 1072 / 1180 | 1016 / 1200 |
| sapiens2-seg-1b | 2048x1536 | – | – | 337 | 173 | – | 1.9x | – | 3102 / 3206 | 3047 / 3228 |
| segformer-b0-ade20k | 1024x2048 | 17.2 | 17.4 | 11.7 | 1.70 | 10.1x | 6.9x | 1590 / 1766 | 248 / 276 | 137 / 198 |
| segformer-b2-clothes | 1024x2048 | 20.0 | 14.7 | 8.81 | 3.85 | 3.8x | 2.3x | 451 / 480 | 205 / 270 | 156 / 214 |
| segformer-b5-ade20k | 1024x2048 | 132 | 72.0 | 39.2 | 17.3 | 4.2x | 2.3x | 2531 / 2620 | 444 / 470 | 336 / 428 |
| segformer-b5-face-parsing | 1024x2048 | 39.9 | 37.0 | 23.4 | 9.53 | 3.9x | 2.5x | 561 / 590 | 332 / 398 | 279 / 338 |
| segnext-mscan-b-ade20k | 1024x2048 | 44.8 | 33.9 | 28.7 | 6.71 | 5.0x | 4.3x | 1727 / 1838 | 285 / 324 | 190 / 264 |
| segnext-mscan-l-ade20k | 1024x2048 | 69.7 | 52.2 | 43.5 | 11.3 | 4.6x | 3.8x | 1849 / 1894 | 326 / 358 | 277 / 360 |
| segnext-mscan-s-ade20k | 1024x2048 | 28.6 | 23.3 | 18.9 | 3.90 | 6.0x | 4.8x | 1649 / 1700 | 259 / 282 | 164 / 222 |
| segnext-mscan-t-ade20k | 1024x2048 | 21.1 | 23.8 | 16.1 | 2.84 | 7.4x | 5.7x | 1593 / 1648 | 241 / 278 | 110 / 158 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Matting, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| ben2 | 201 | 105 | 42.1 | 4.8x | 2.5x | 2466 / 2772 | 923 / 1036 | 654 / 792 |
| birefnet | 234 | 119 | 47.9 | 4.9x | 2.5x | 1666 / 1930 | 1035 / 1192 | 839 / 988 |
| birefnet-hr-matting | – | 480 | 191 | – | 2.5x | – | 2605 / 2818 | 1944 / 2666 |
| birefnet-lite | 75.1 | 51.0 | 20.3 | 3.7x | 2.5x | 913 / 974 | 618 / 696 | 417 / 538 |
| birefnet-matting | – | 119 | 47.9 | – | 2.5x | – | 1035 / 1192 | 839 / 988 |
| birefnet-portrait | – | 119 | 47.9 | – | 2.5x | – | 1035 / 1192 | 839 / 988 |
| inspyrenet | 241 | 107 | 33.6 | 7.2x | 3.2x | 3240 / 3262 | 1153 / 1468 | 1041 / 1190 |
| inspyrenet-fast | 71.1 | 15.5 | 5.38 | 13.2x | 2.9x | 810 / 836 | 395 / 494 | 361 / 414 |
| isnet | 38.5 | 17.6 | 6.79 | 5.7x | 2.6x | 993 / 1042 | 502 / 582 | 225 / 298 |
| isnet-general-use | 38.5 | 17.6 | 6.77 | 5.7x | 2.6x | 993 / 1042 | 502 / 582 | 225 / 298 |
| matanyone | 1220 | 843 | 240 | 5.1x | 3.5x | 2978 / 3208 | 2069 / 2368 | 1431 / 1646 |
| rmbg-2.0 | 149 | 119 | 48.0 | 3.1x | 2.5x | 1672 / 1990 | 1035 / 1192 | 839 / 988 |
| u2net | 15.9 | 6.61 | 3.20 | 5.0x | 2.1x | 476 / 502 | 236 / 298 | 153 / 240 |
| u2net-human-seg | 16.0 | 6.62 | 3.23 | 5.0x | 2.0x | 476 / 502 | 236 / 298 | 153 / 240 |
| u2netp | 14.8 | 3.98 | 1.95 | 7.6x | 2.0x | 280 / 314 | 138 / 194 | 69 / 130 |
| vitmatte-b | 257 | 179 | 63.6 | 4.0x | 2.8x | 5070 / 5128 | 707 / 816 | 676 / 790 |
| vitmatte-s | 140 | 98.0 | 34.0 | 4.1x | 2.9x | 2536 / 2582 | 560 / 668 | 544 / 604 |

### Matting, YouTubeMatte youtubematte_motion/0004 (100 frames), 100x288x512

| model | time (ms): portable | peak memory (MiB, allocated / reserved): portable |
|---|---|---|
| matanyone | 1721 | 414 / 496 |

### Edges, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|
| anyline | 585 | 37.3 | 8.87 | 4.2x | 909 / 1002 | 648 / 682 | 249 / 282 |
| hed | 38.5 | 11.0 | 4.87 | 2.2x | 300 / 324 | 192 / 224 | 169 / 224 |
| lineart | 29.8 | 18.3 | 6.80 | 2.7x | 221 / 264 | 222 / 264 | 138 / 184 |
| lineart-anime | 25.2 | 7.16 | 3.04 | 2.4x | 407 / 448 | 217 / 244 | 223 / 310 |
| lineart-coarse | 30.4 | 18.2 | 6.84 | 2.7x | 221 / 264 | 222 / 264 | 138 / 184 |
| mlsd | 35.6 | 8.58 | 2.96 | 2.9x | 185 / 212 | 132 / 190 | 128 / 236 |
| pidinet | 35.9 | 13.0 | 7.48 | 1.7x | 339 / 368 | 330 / 392 | 258 / 290 |
| teed | 29.6 | 3.95 | 1.28 | 3.1x | 149 / 184 | 122 / 146 | 68 / 132 |

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| clipseg | – | 15.3 | 4.66 | 2.24 | 6.8x ‡ | 2.1x | 346 / 404 | 328 / 356 | 336 / 382 |
| edgetam | 22.0 | 24.7 | 9.35 | 3.29 | 6.7x ‡ | 2.8x | 351 / 470 | 123 / 162 | 163 / 270 |
| efficientvit-sam-l0 | 26.9 | 26.3 | 11.3 | 2.76 | 9.5x | 4.1x | 211 / 232 | 156 / 190 | 157 / 256 |
| efficientvit-sam-l1 | 30.1 | 29.9 | 14.2 | 3.29 | 9.1x | 4.3x | 260 / 278 | 180 / 214 | 182 / 280 |
| efficientvit-sam-l2 | 34.4 | 34.4 | 17.0 | 3.98 | 8.6x | 4.3x | 313 / 344 | 206 / 240 | 208 / 306 |
| efficientvit-sam-xl0 | 46.9 | 28.2 | 16.8 | 7.98 | 3.5x | 2.1x | 654 / 670 | 421 / 506 | 372 / 468 |
| efficientvit-sam-xl1 | 72.6 | 40.9 | 26.7 | 12.3 | 3.3x | 2.2x | 984 / 1022 | 586 / 656 | 538 / 680 |
| insid3-vitl16 | 1649 | 713 | 244 | 139 | 5.1x | 1.8x | 2148 / 2226 | 986 / 1106 | 986 / 1106 |
| mobile-sam | 30.3 | 23.5 | 9.54 | 4.07 | 5.8x | 2.3x | 207 / 286 | 163 / 210 | 167 / 272 |
| sam-hq-vit-b | 172 | 103 | 46.1 | 22.6 | 4.6x | 2.0x | 1704 / 1756 | 363 / 422 | 394 / 524 |
| sam-hq-vit-h | 738 | 311 | 209 | 107 | 2.9x | 1.9x | 4266 / 4318 | 1468 / 1506 | 1518 / 1688 |
| sam-hq-vit-l | 412 | 202 | 112 | 55.2 | 3.7x | 2.0x | 2969 / 3018 | 818 / 882 | 838 / 986 |
| sam-vit-b | 168 | 98.2 | 44.0 | 20.7 | 4.8x | 2.1x | 1769 / 1802 | 353 / 400 | 373 / 442 |
| sam-vit-h | 734 | 306 | 207 | 105 | 2.9x | 2.0x | 5295 / 5404 | 1452 / 1504 | 1494 / 1606 |
| sam-vit-l | 406 | 197 | 110 | 53.1 | 3.7x | 2.1x | 3411 / 3464 | 805 / 862 | 817 / 904 |
| sam2.1-hiera-base-plus | 107 | 47.2 | 31.3 | 15.9 | 3.0x | 2.0x | 823 / 870 | 400 / 444 | 380 / 450 |
| sam2.1-hiera-large | 242 | 86.4 | 67.5 | 35.8 | 2.4x | 1.9x | 1656 / 1724 | 730 / 748 | 700 / 776 |
| sam2.1-hiera-small | 74.8 | 41.8 | 18.0 | 9.48 | 4.4x | 1.9x | 618 / 662 | 305 / 346 | 290 / 352 |
| sam2.1-hiera-tiny | 66.3 | 38.0 | 15.9 | 8.41 | 4.5x | 1.9x | 577 / 636 | 292 / 342 | 277 / 348 |
| sam3 | 695 | 254 | 160 | 86.2 | 2.9x | 1.9x | 2052 / 2124 | 1815 / 1864 | 1952 / 2046 |
| sam3.1 | 699 | 259 | 159 | 86.1 | 3.0x | 1.9x | 1998 / 2106 | 1815 / 1864 | 1952 / 2046 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Promptable segmentation, EdgeTAM repo notebooks/images/truck.jpg, 1200x1800

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| edgetam | 48.5 | 39.0 | 9.42 | 3.30 | 11.8x | 2.9x | 351 / 470 | 142 / 162 | 167 / 290 |

### Detection, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| cellpose-sam | 2048x2048 | – | – | 2493 | 1244 | – | 2.0x | – | 1029 / 1098 | 940 / 1044 |
| deepforest-bird | 800x1344 | 141 | 34.7 | 21.8 | 8.35 | 4.2x | 2.6x | 402 / 536 | 222 / 278 | 179 / 220 |
| deepforest-tree | 800x1344 | 142 | 35.8 | 22.3 | 8.84 | 4.0x | 2.5x | 402 / 536 | 222 / 278 | 173 / 198 |
| deim-l-coco | 800x1344 | – | 36.1 | 15.9 | 3.57 | 10.1x ‡ | 4.4x | 264 / 322 | 143 / 172 | 142 / 176 |
| deim-m-coco | 800x1344 | – | 31.4 | 13.2 | 2.70 | 11.6x ‡ | 4.9x | 210 / 250 | 116 / 142 | 112 / 144 |
| deim-n-coco | 800x1344 | – | 24.6 | 9.85 | 1.37 | 17.9x ‡ | 7.2x | 93 / 124 | 67 / 96 | 61 / 98 |
| deim-s-coco | 800x1344 | – | 26.4 | 10.9 | 1.94 | 13.6x ‡ | 5.6x | 154 / 180 | 96 / 110 | 95 / 132 |
| deim-x-coco | 800x1344 | – | 41.3 | 18.4 | 5.46 | 7.6x ‡ | 3.4x | 462 / 502 | 218 / 238 | 212 / 242 |
| detr-r101-coco | 800x1344 | 78.9 | 80.8 | 18.4 | 7.38 | 10.7x ‡ | 2.5x | 531 / 650 | 307 / 350 | 246 / 290 |
| detr-r50-coco | 800x1344 | 55.5 | 62.0 | 12.1 | 5.18 | 10.7x ‡ | 2.3x | 459 / 558 | 270 / 312 | 210 / 252 |
| dfine-l-coco | 800x1344 | 37.1 | 44.9 | 16.1 | 3.56 | 10.4x ‡ | 4.5x | 278 / 350 | 143 / 174 | 142 / 176 |
| dfine-l-obj2coco | 800x1344 | – | – | 16.0 | 3.56 | – | 4.5x | – | 143 / 174 | 142 / 176 |
| dfine-m-coco | 800x1344 | 30.8 | 38.2 | 13.3 | 2.70 | 11.4x ‡ | 4.9x | 209 / 256 | 116 / 142 | 112 / 144 |
| dfine-m-obj2coco | 800x1344 | – | – | 13.3 | 2.70 | – | 4.9x | – | 116 / 142 | 112 / 144 |
| dfine-n-coco | 800x1344 | 24.3 | 29.1 | 9.88 | 1.36 | 17.8x ‡ | 7.2x | 92 / 126 | 67 / 96 | 61 / 98 |
| dfine-s-coco | 800x1344 | 25.7 | 31.9 | 10.8 | 1.90 | 13.5x ‡ | 5.7x | 152 / 184 | 96 / 110 | 95 / 132 |
| dfine-s-obj2coco | 800x1344 | – | – | 10.9 | 1.90 | – | 5.7x | – | 96 / 110 | 95 / 132 |
| dfine-x-coco | 800x1344 | 44.9 | 54.6 | 18.1 | 5.44 | 8.3x ‡ | 3.3x | 476 / 536 | 218 / 238 | 212 / 242 |
| dfine-x-obj2coco | 800x1344 | – | – | 18.3 | 5.46 | – | 3.3x | – | 218 / 238 | 212 / 242 |
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 83.6 | 41.4 | 22.0 | 11.1 | 3.7x | 2.0x | 626 / 708 | 331 / 382 | 281 / 342 |
| grounding-dino-base | 800x1344 | – | 230 | 117 | 36.7 | 6.3x ‡ | 3.2x | 2895 / 3094 | 801 / 966 | 717 / 844 |
| grounding-dino-tiny | 800x1344 | – | 199 | 94.6 | 26.8 | 7.4x ‡ | 3.5x | 2541 / 2716 | 657 / 770 | 562 / 698 |
| llmdet-base | 800x1344 | 342 | 228 | 117 | 37.0 | 6.2x ‡ | 3.2x | 2923 / 3504 | 802 / 966 | 719 / 846 |
| llmdet-large | 800x1344 | 1226 | 852 | 410 | 113 | 7.5x ‡ | 3.6x | 9382 / 11462 | 1788 / 2112 | 1408 / 1674 |
| llmdet-tiny | 800x1344 | 274 | 200 | 94.7 | 27.0 | 7.4x ‡ | 3.5x | 2565 / 3086 | 658 / 790 | 560 / 694 |
| lw-detr-large-coco | 800x1344 | – | 22.8 | 9.61 | 3.66 | 6.2x ‡ | 2.6x | 355 / 382 | 200 / 230 | 185 / 238 |
| lw-detr-medium-coco | 800x1344 | – | 23.3 | 8.59 | 2.56 | 9.1x ‡ | 3.4x | 228 / 274 | 123 / 136 | 122 / 166 |
| lw-detr-small-coco | 800x1344 | – | 19.9 | 8.44 | 1.92 | 10.4x ‡ | 4.4x | 129 / 166 | 85 / 118 | 90 / 120 |
| lw-detr-tiny-coco | 800x1344 | – | 16.4 | 6.93 | 1.53 | 10.7x ‡ | 4.5x | 114 / 132 | 80 / 92 | 85 / 114 |
| lw-detr-xlarge-coco | 800x1344 | – | 25.5 | 12.1 | 7.02 | 3.6x ‡ | 1.7x | 762 / 850 | 340 / 360 | 327 / 404 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 85.4 | 43.5 | 23.4 | 12.3 | 3.5x | 1.9x | 604 / 650 | 342 / 402 | 286 / 342 |
| mm-grounding-dino-base | 800x1344 | – | 232 | 117 | 36.8 | 6.3x ‡ | 3.2x | 2895 / 3094 | 802 / 966 | 719 / 846 |
| mm-grounding-dino-large | 800x1344 | 1226 | 851 | 411 | 113 | 7.5x ‡ | 3.6x | 9382 / 11462 | 1788 / 2112 | 1408 / 1674 |
| mm-grounding-dino-tiny | 800x1344 | – | 202 | 94.6 | 26.8 | 7.5x ‡ | 3.5x | 2541 / 2716 | 658 / 770 | 564 / 698 |
| owlv2-b16 | 800x1344 | – | 92.3 | 31.1 | 18.0 | 5.1x ‡ | 1.7x | 921 / 960 | 423 / 446 | 425 / 466 |
| owlv2-l14 | 800x1344 | – | 212 | 156 | 87.7 | 2.4x ‡ | 1.8x | 2550 / 2606 | 1027 / 1062 | 1029 / 1062 |
| rf-detr-l-coco | 800x1344 | – | 11.8 | 8.51 | 3.20 | 3.7x | 2.7x | 219 / 240 | 129 / 156 | 135 / 180 |
| rf-detr-m-coco | 800x1344 | – | 11.8 | 8.64 | 2.35 | 5.0x | 3.7x | 140 / 174 | 120 / 142 | 132 / 182 |
| rf-detr-n-coco | 800x1344 | – | 10.5 | 7.62 | 1.51 | 6.9x | 5.1x | 118 / 160 | 105 / 130 | 123 / 174 |
| rf-detr-s-coco | 800x1344 | – | 11.2 | 7.99 | 2.08 | 5.4x | 3.8x | 189 / 238 | 114 / 136 | 128 / 178 |
| rf-detr-seg-2xl-coco | 800x1344 | – | 25.6 | 19.6 | 8.53 | 3.0x | 2.3x | 287 / 352 | 192 / 224 | 216 / 268 |
| rf-detr-seg-l-coco | 800x1344 | – | 15.3 | 11.7 | 3.50 | 4.4x | 3.4x | 459 / 492 | 143 / 160 | 165 / 222 |
| rf-detr-seg-m-coco | 800x1344 | – | 14.4 | 11.3 | 2.77 | 5.2x | 4.1x | 381 / 424 | 134 / 166 | 155 / 208 |
| rf-detr-seg-n-coco | 800x1344 | – | 13.0 | 9.50 | 1.90 | 6.8x | 5.0x | 255 / 298 | 119 / 138 | 140 / 200 |
| rf-detr-seg-s-coco | 800x1344 | – | 13.0 | 9.65 | 2.32 | 5.6x | 4.2x | 327 / 382 | 126 / 142 | 147 / 204 |
| rf-detr-seg-xl-coco | 800x1344 | – | 18.7 | 14.5 | 5.39 | 3.5x | 2.7x | 182 / 248 | 165 / 182 | 187 / 246 |
| rtdetrv2-l-coco | 800x1344 | 30.3 | 38.4 | 12.1 | 3.70 | 8.2x ‡ | 3.3x | 354 / 412 | 158 / 180 | 174 / 244 |
| rtdetrv2-m-coco | 800x1344 | 17.1 | 20.9 | 9.56 | 2.75 | 6.2x ‡ | 3.5x | 254 / 270 | 136 / 170 | 144 / 194 |
| rtdetrv2-ms-coco | 800x1344 | 24.7 | 22.5 | 9.27 | 2.92 | 7.7x ‡ | 3.2x | 309 / 358 | 147 / 182 | 150 / 204 |
| rtdetrv2-s-coco | 800x1344 | 14.1 | 16.8 | 7.66 | 2.13 | 6.6x ‡ | 3.6x | 192 / 220 | 114 / 146 | 118 / 170 |
| rtdetrv2-x-coco | 800x1344 | 36.3 | 46.8 | 14.4 | 5.64 | 6.4x ‡ | 2.6x | 589 / 622 | 234 / 258 | 239 / 320 |
| rtdetrv4-l-coco | 800x1344 | 28.5 | 36.2 | 16.0 | 3.55 | 8.0x ‡ | 4.5x | 268 / 312 | 143 / 172 | 142 / 176 |
| rtdetrv4-m-coco | 800x1344 | 24.8 | 31.3 | 13.4 | 2.71 | 9.2x ‡ | 4.9x | 213 / 252 | 116 / 142 | 112 / 144 |
| rtdetrv4-s-coco | 800x1344 | 21.2 | 26.3 | 10.8 | 1.90 | 11.1x ‡ | 5.7x | 155 / 194 | 96 / 110 | 95 / 132 |
| rtdetrv4-x-coco | 800x1344 | 34.3 | 41.6 | 18.4 | 5.47 | 6.3x ‡ | 3.4x | 473 / 530 | 218 / 238 | 212 / 242 |
| rtmdet-l-coco | 800x1344 | 19.5 | 20.4 | 9.50 | 4.18 | 4.7x ‡ | 2.3x | 332 / 356 | 170 / 210 | 155 / 250 |
| rtmdet-m-coco | 800x1344 | 14.7 | 17.8 | 7.54 | 2.82 | 5.2x ‡ | 2.7x | 168 / 198 | 92 / 112 | 81 / 212 |
| rtmdet-m-person | 800x1344 | 14.1 | 16.3 | 7.27 | 2.47 | 5.7x ‡ | 2.9x | 168 / 198 | 92 / 112 | 81 / 210 |
| rtmdet-nano-person | 800x1344 | 12.9 | 16.0 | 7.54 | 1.15 | 11.2x ‡ | 6.6x | 12 / 30 | 9 / 28 | 13 / 48 |
| rtmdet-s-coco | 800x1344 | 12.1 | 14.5 | 6.09 | 1.87 | 6.5x ‡ | 3.3x | 73 / 92 | 49 / 82 | 43 / 122 |
| rtmdet-tiny-coco | 800x1344 | 10.7 | 13.8 | 5.80 | 1.61 | 6.7x ‡ | 3.6x | 48 / 64 | 36 / 56 | 33 / 100 |
| rtmdet-x-coco | 800x1344 | 32.2 | 24.2 | 12.9 | 6.29 | 3.8x ‡ | 2.0x | 585 / 604 | 254 / 298 | 235 / 338 |
| tatr-detection | 800x1344 | 23.6 | 27.7 | 2.88 | 1.71 | 13.8x ‡ | 1.7x | 215 / 282 | 119 / 142 | 110 / 140 |
| tatr-structure | 800x1344 | 33.7 | 37.7 | 4.02 | 2.33 | 14.5x ‡ | 1.7x | 252 / 334 | 135 / 162 | 121 / 162 |
| tatr-structure-v1.1 | 800x1344 | 26.9 | 31.7 | 4.01 | 2.33 | 11.5x ‡ | 1.7x | 252 / 334 | 135 / 162 | 121 / 162 |
| yolox-l | 800x1344 | – | 15.1 | 7.96 | 3.73 | 4.0x ‡ | 2.1x | 265 / 298 | 151 / 170 | 151 / 232 |
| yolox-m | 800x1344 | – | 12.4 | 6.18 | 2.12 | 5.8x ‡ | 2.9x | 142 / 160 | 87 / 112 | 90 / 194 |
| yolox-s | 800x1344 | – | 10.4 | 5.30 | 1.51 | 6.8x ‡ | 3.5x | 67 / 90 | 46 / 60 | 52 / 100 |
| yolox-tiny | 800x1344 | – | 9.79 | 5.20 | 1.10 | 8.9x ‡ | 4.7x | 32 / 58 | 22 / 56 | 27 / 118 |
| yolox-x | 800x1344 | – | 17.2 | 11.3 | 5.96 | 2.9x ‡ | 1.9x | 450 / 504 | 246 / 280 | 243 / 340 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Ocr, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| parseq | 32x128 | 15.9 | 19.6 | 2.60 | 1.64 | 9.7x ‡ | 1.6x | 126 / 144 | 114 / 202 | 114 / 202 |
| parseq-tiny | 32x128 | 14.6 | 18.0 | 1.69 | 1.44 | 10.1x ‡ | 1.2x | 56 / 58 | 78 / 116 | 78 / 116 |
| ppocrv5-mobile | 1080x1920 | 619 | 418 | 101 | 24.6 | 17.0x | 4.1x | 393 / 1005 | 303 / 372 | 231 / 394 |
| ppocrv5-server | 1080x1920 | – | 762 (fp32) | 241 | 71.8 | 10.6x | 3.4x | 2355 / 2901 | 615 / 732 | 475 / 672 |
| ppocrv6-medium | 1080x1920 | – | 490 | 215 | 58.5 | 8.4x | 3.7x | 516 / 950 | 663 / 680 | 351 / 400 |
| ppocrv6-small | 1080x1920 | – | 386 | 78.2 | 24.3 | 15.9x | 3.2x | 415 / 1024 | 295 / 336 | 184 / 316 |
| ppocrv6-tiny | 1080x1920 | – | 203 | 40.5 | 14.4 | 14.1x | 2.8x | 196 / 355 | 262 / 308 | 142 / 208 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Vision language, synthetic, 480x640

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| florence-2-base | 129 | 99.0 | 93.5 | 24.5 | 4.0x | 3.8x | 656 / 674 | 679 / 746 | 615 / 684 |
| florence-2-base-ft | – | – | 88.0 | 23.6 | – | 3.7x | – | 679 / 746 | 615 / 684 |
| florence-2-large | – | – | 163 | 59.1 | – | 2.8x | – | 1845 / 1872 | 1730 / 1790 |
| florence-2-large-ft | – | – | 177 | 62.9 | – | 2.8x | – | 1833 / 1852 | 1718 / 1770 |

### Pose, synthetic, 1080x1920

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| dwpose-l | 178 | 184 | 7.56 | 3.67 | 48.5x ‡ | 2.1x | 393 / 428 | 204 / 282 | 175 / 226 |
| dwpose-l-384 | 194 | 203 | 16.1 | 7.20 | 26.9x ‡ | 2.2x | 773 / 816 | 300 / 380 | 234 / 340 |
| dwpose-m | 169 | 164 | 5.27 | 2.48 | 66.4x ‡ | 2.1x | 756 / 792 | 162 / 218 | 141 / 200 |
| dwpose-s | 173 | 180 | 3.45 | 1.65 | 105.0x ‡ | 2.1x | 806 / 848 | 129 / 178 | 117 / 160 |
| dwpose-t | 160 | 174 | 3.03 | 1.42 | 112.5x ‡ | 2.1x | 832 / 858 | 113 / 156 | 104 / 154 |
| gem-x-body | – | – | 222 | 110 | – | 2.0x | – | 2177 / 2224 | 1951 / 1988 |
| hrnet-w32 | 176 | 190 | 13.6 | 6.07 | 29.0x ‡ | 2.2x | 336 / 398 | 203 / 300 | 154 / 214 |
| hrnet-w32-384 | 216 | 190 | 29.5 | 11.7 | 16.2x ‡ | 2.5x | 653 / 760 | 360 / 478 | 249 / 334 |
| hrnet-w48 | 200 | 206 | 25.7 | 9.92 | 20.2x ‡ | 2.6x | 440 / 462 | 270 / 366 | 221 / 284 |
| hrnet-w48-384 | 276 | 245 | 58.1 | 20.1 | 12.2x ‡ | 2.9x | 1014 / 1082 | 408 / 460 | 297 / 340 |
| mediapipe-face-landmarker | – | – | 0.764 | – | – | – | – | 27 / 72 | – |
| mediapipe-hand-landmarker | – | – | 1.15 | – | – | – | – | 33 / 54 | – |
| nlf-l | – | 107 | 58.9 | 28.6 | 3.7x | 2.1x | 534 / 658 | 454 / 592 | 448 / 528 |
| retinaface-mobilenet0.25 | 75.9 | 77.4 | 3.68 | 1.64 | 46.4x | 2.2x | 87 / 110 | 84 / 108 | 127 / 172 |
| retinaface-resnet50 | 81.0 | 79.4 | 22.6 | 10.2 | 7.8x | 2.2x | 371 / 490 | 301 / 382 | 274 / 324 |
| rf-detr-keypoint-preview | 29.4 | 19.3 | 12.9 | 4.58 | 4.2x | 2.8x | 186 / 244 | 150 / 190 | 175 / 232 |
| rtmo-l | 17.1 | 21.4 | 9.84 | 3.63 | 4.7x ‡ | 2.7x | 800 / 824 | 208 / 246 | 179 / 238 |
| rtmo-m | 14.3 | 17.0 | 7.48 | 2.45 | 5.9x ‡ | 3.1x | 422 / 462 | 166 / 192 | 133 / 184 |
| rtmo-s | 11.4 | 15.5 | 6.38 | 1.66 | 6.9x ‡ | 3.9x | 228 / 252 | 142 / 160 | 103 / 150 |
| rtmo-t | 11.3 | 13.3 | 6.65 | 1.29 | 8.7x ‡ | 5.1x | 118 / 122 | 121 / 156 | 84 / 124 |
| rtmpose-l | 161 | 176 | 7.08 | 3.33 | 48.4x ‡ | 2.1x | 1105 / 1154 | 193 / 260 | 165 / 222 |
| rtmpose-l-384 | 192 | 171 | 14.9 | 6.59 | 26.0x ‡ | 2.3x | 366 / 410 | 289 / 316 | 223 / 302 |
| rtmpose-l-halpe26 | 180 | 164 | 7.09 | 3.32 | 49.6x ‡ | 2.1x | 529 / 572 | 194 / 260 | 165 / 220 |
| rtmpose-l-halpe26-384 | 206 | 206 | 14.9 | 6.60 | 31.2x ‡ | 2.3x | 975 / 1038 | 290 / 316 | 224 / 302 |
| rtmpose-m | 179 | 180 | 4.91 | 2.21 | 80.8x ‡ | 2.2x | 316 / 364 | 153 / 196 | 133 / 176 |
| rtmpose-m-384 | 174 | 167 | 10.4 | 4.20 | 39.8x ‡ | 2.5x | 505 / 582 | 224 / 316 | 177 / 256 |
| rtmpose-m-ap10k | 196 | 186 | 6.26 | 2.66 | 70.0x ‡ | 2.4x | 757 / 814 | 169 / 238 | 141 / 176 |
| rtmpose-m-face6 | 198 | 207 | 6.59 | 2.90 | 68.5x ‡ | 2.3x | 652 / 698 | 175 / 258 | 148 / 196 |
| rtmpose-m-halpe26 | 179 | 181 | 4.92 | 2.18 | 82.3x ‡ | 2.3x | 283 / 318 | 154 / 196 | 133 / 176 |
| rtmpose-m-halpe26-384 | 192 | 193 | 10.4 | 4.18 | 45.9x ‡ | 2.5x | 690 / 764 | 225 / 316 | 178 / 256 |
| rtmpose-m-hand5 | 192 | 195 | 6.26 | 2.67 | 71.9x ‡ | 2.3x | 425 / 472 | 169 / 238 | 141 / 194 |
| rtmpose-s | 161 | 165 | 3.20 | 1.43 | 112.4x ‡ | 2.2x | 449 / 480 | 124 / 156 | 112 / 152 |
| rtmpose-s-face6 | 258 | 237 | 3.95 | 1.80 | 131.9x ‡ | 2.2x | 504 / 540 | 143 / 218 | 126 / 156 |
| rtmpose-s-halpe26 | 172 | 173 | 3.21 | 1.45 | 118.2x ‡ | 2.2x | 162 / 200 | 124 / 156 | 112 / 156 |
| rtmpose-t | 165 | 151 | 2.78 | 1.24 | 122.2x ‡ | 2.3x | 459 / 490 | 109 / 152 | 100 / 152 |
| rtmpose-t-face6 | 188 | 204 | 3.42 | 1.57 | 119.3x ‡ | 2.2x | 424 / 464 | 127 / 194 | 116 / 154 |
| rtmpose-t-halpe26 | 181 | 172 | 2.80 | 1.24 | 138.7x ‡ | 2.3x | 103 / 144 | 109 / 154 | 101 / 132 |
| rtmpose-x-halpe26-384 | 247 | 217 | 26.3 | 12.2 | 17.8x ‡ | 2.2x | 470 / 556 | 369 / 440 | 285 / 400 |
| rtmw-l | 213 | 203 | 15.2 | 6.03 | 33.6x ‡ | 2.5x | 865 / 908 | 256 / 328 | 221 / 294 |
| rtmw-l-384 | 274 | 275 | 31.5 | 11.4 | 24.1x ‡ | 2.8x | 1094 / 1144 | 371 / 488 | 280 / 392 |
| rtmw-m | 169 | 205 | 10.8 | 3.94 | 43.0x ‡ | 2.7x | 379 / 410 | 181 / 226 | 168 / 230 |
| rtmw-x | 218 | 207 | 24.1 | 9.38 | 22.1x ‡ | 2.6x | 604 / 636 | 335 / 410 | 291 / 376 |
| rtmw-x-384 | 306 | 291 | 50.5 | 19.5 | 14.9x ‡ | 2.6x | 1874 / 1940 | 466 / 632 | 366 / 474 |
| vitpose-base | 139 | 105 | 17.4 | 9.18 | 11.5x ‡ | 1.9x | 713 / 762 | 299 / 322 | 256 / 282 |
| vitpose-base-simple | 145 | 109 | 17.6 | 8.60 | 12.7x ‡ | 2.0x | 828 / 962 | 312 / 342 | 281 / 304 |
| vitpose-plus-base | 162 | 113 | 17.4 | 9.15 | 12.4x ‡ | 1.9x | 918 / 1002 | 299 / 322 | 265 / 304 |
| vitpose-plus-huge | 610 | 242 | 102 | 55.7 | 4.3x ‡ | 1.8x | 5732 / 5846 | 1382 / 1424 | 1335 / 1364 |
| vitpose-plus-large | 331 | 165 | 52.3 | 28.1 | 5.9x ‡ | 1.9x | 2873 / 3004 | 736 / 762 | 691 / 722 |
| vitpose-plus-small | 120 | 104 | 7.37 | 3.76 | 27.7x ‡ | 2.0x | 312 / 376 | 172 / 238 | 120 / 158 |
| yunet-n | – | 6.04 | 2.91 | 1.47 | 4.1x | 2.0x | 134 / 168 | 96 / 126 | 103 / 148 |
| yunet-s | – | 5.55 | 2.60 | 1.35 | 4.1x | 1.9x | 118 / 148 | 96 / 124 | 103 / 146 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Pose, camera.png (scikit-image), 512x512

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| gnm-head | – | – | 12.3 | 8.01 | – | 1.5x | – | 1009 / 1032 | 1040 / 1074 |
| gnm-landmarks-l | – | – | 24.0 | 14.8 | – | 1.6x | – | 822 / 842 | 859 / 924 |
| gnm-landmarks-s | – | – | 6.69 | 2.08 | – | 3.2x | – | 102 / 120 | 95 / 122 |
| sam-3d-body-dinov3-h | 1017 | 576 | 285 | 110 | 5.2x ‡ | 2.6x | 3492 / 3712 | 2241 / 2278 | 2106 / 2350 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Pose, COCO val2017 000000013291.jpg, 335x500

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| sapiens2-pose-0.4b | 690 | 294 | 126 | 59.9 | 4.9x | 2.1x | 2754 / 2930 | 1095 / 1160 | 957 / 1060 |
| sapiens2-pose-1b | 1749 | 556 | 351 | 177 | 3.1x | 2.0x | 9093 / 9696 | 3229 / 3326 | 3094 / 3226 |

### Features, synthetic, 224x224

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| bioclip | 6.21 | 5.21 | 2.26 | 1.32 | 3.9x | 1.7x | 544 / 578 | 235 / 270 | 172 / 210 |
| bioclip-2 | 21.6 | 10.2 | 6.09 | 3.86 | 2.6x | 1.6x | 1779 / 1812 | 654 / 688 | 591 / 628 |
| c-radio-v3-b | 6.31 | 5.75 | 2.27 | 1.31 | 4.4x | 1.7x | 589 / 626 | 234 / 308 | 216 / 246 |
| c-radio-v3-g | 58.0 | 29.5 | 14.8 | 10.5 | 2.8x | 1.4x | 6672 / 6804 | 2263 / 2308 | 2267 / 2290 |
| c-radio-v3-h | 34.5 | 17.0 | 9.05 | 6.75 | 2.5x | 1.3x | 3810 / 4110 | 1286 / 1348 | 1289 / 1308 |
| c-radio-v3-l | 16.8 | 10.7 | 4.80 | 3.08 | 3.5x | 1.6x | 1838 / 1878 | 651 / 688 | 647 / 686 |
| c-radio-v4-h | – | 17.1 | 9.07 | 6.72 | 2.5x | 1.3x | 6214 / 6250 | 1286 / 1348 | 1289 / 1308 |
| c-radio-v4-so400m | – | 11.5 | 6.33 | 3.98 | 2.9x | 1.6x | 4115 / 4150 | 861 / 910 | 864 / 888 |
| clip-b16-laion2b | 6.22 | 5.29 | 2.26 | 1.32 | 4.0x | 1.7x | 544 / 580 | 235 / 270 | 172 / 210 |
| clip-b16-openai | 6.28 | 5.65 | 2.31 | 1.31 | 4.3x | 1.8x | 544 / 580 | 236 / 270 | 172 / 230 |
| clip-h14-378-dfn5b | 47.9 | 19.5 | 11.6 | 7.92 | 2.5x | 1.5x | 3722 / 4038 | 1285 / 1330 | 1221 / 1270 |
| clip-h14-dfn5b | 47.5 | 19.4 | 11.6 | 7.87 | 2.5x | 1.5x | 3720 / 4038 | 1284 / 1330 | 1219 / 1272 |
| clip-h14-laion2b | 47.2 | 19.3 | 11.4 | 7.94 | 2.4x | 1.4x | 3720 / 4032 | 1282 / 1310 | 1219 / 1252 |
| clip-l14-336-openai | 22.1 | 10.8 | 6.27 | 3.90 | 2.8x | 1.6x | 1779 / 1814 | 656 / 688 | 591 / 648 |
| clip-l14-datacompxl | 21.6 | 10.1 | 6.11 | 3.89 | 2.6x | 1.6x | 1779 / 1812 | 654 / 688 | 591 / 628 |
| clip-l14-dfn2b | 22.0 | 10.6 | 6.26 | 3.91 | 2.7x | 1.6x | 1779 / 1812 | 656 / 688 | 591 / 628 |
| clip-l14-laion2b | 21.6 | 10.1 | 6.11 | 3.88 | 2.6x | 1.6x | 1779 / 1812 | 654 / 688 | 591 / 628 |
| clip-l14-openai | 22.0 | 10.8 | 6.28 | 3.89 | 2.8x | 1.6x | 1779 / 1812 | 656 / 688 | 591 / 628 |
| convnext_base.fb_in22k | 7.68 | 11.2 | 5.93 | 1.55 | 5.0x | 3.8x | 537 / 544 | 209 / 214 | 174 / 214 |
| convnext_large.fb_in22k | 10.5 | 11.5 | 5.96 | 2.52 | 4.2x | 2.4x | 1160 / 1180 | 420 / 430 | 383 / 430 |
| convnext_small.fb_in22k | 7.51 | 11.2 | 6.16 | 1.35 | 5.6x | 4.5x | 318 / 336 | 134 / 150 | 100 / 150 |
| convnext_tiny.fb_in22k | 3.89 | 5.91 | 3.45 | 0.882 | 4.4x | 3.9x | 194 / 214 | 93 / 108 | 59 / 108 |
| dinov2-vitb14 | 6.90 | 4.50 | 2.27 | 1.45 | 3.1x | 1.6x | 530 / 548 | 237 / 268 | 175 / 228 |
| dinov2-vitb14-reg | 7.00 | 4.30 | 2.34 | 1.46 | 2.9x | 1.6x | 530 / 548 | 237 / 268 | 178 / 228 |
| dinov2-vitg14 | 86.4 | 33.9 | 18.9 | 12.3 | 2.8x | 1.5x | 6542 / 6548 | 2248 / 2288 | 2186 / 2250 |
| dinov2-vitg14-reg | 86.6 | 34.2 | 18.9 | 12.3 | 2.8x | 1.5x | 6542 / 6568 | 2217 / 2228 | 2191 / 2250 |
| dinov2-vitl14 | 22.8 | 9.80 | 6.24 | 3.88 | 2.5x | 1.6x | 1777 / 1784 | 654 / 688 | 594 / 628 |
| dinov2-vitl14-reg | 22.5 | 10.7 | 6.31 | 3.89 | 2.8x | 1.6x | 1777 / 1786 | 655 / 688 | 597 / 628 |
| dinov2-vits14 | 3.30 | 4.40 | 1.33 | 0.847 | 3.9x | 1.6x | 160 / 166 | 111 / 140 | 48 / 80 |
| dinov2-vits14-reg | 4.11 | 5.59 | 1.37 | 0.845 | 4.9x | 1.6x | 160 / 168 | 111 / 140 | 49 / 80 |
| dinov3-convnext-base | 7.38 | 6.62 | 5.54 | 1.55 | 4.3x | 3.6x | 207 / 232 | 208 / 232 | 175 / 214 |
| dinov3-convnext-large | 10.5 | 6.72 | 5.63 | 2.52 | 2.7x | 2.2x | 418 / 430 | 419 / 430 | 385 / 432 |
| dinov3-convnext-small | 5.97 | 6.62 | 5.50 | 1.35 | – | 4.1x | 133 / 168 | 133 / 148 | 101 / 152 |
| dinov3-convnext-tiny | 2.96 | 3.60 | 3.15 | 0.878 | – | 3.6x | 91 / 128 | 92 / 108 | 59 / 110 |
| dinov3-vitb16 | 6.95 | 6.72 | 2.47 | 1.35 | 5.0x | 1.8x | 200 / 206 | 233 / 248 | 167 / 210 |
| dinov3-vith16plus | 48.0 | 16.0 | 12.6 | 8.39 | 1.9x | 1.5x | 1645 / 1816 | 1679 / 1730 | 1609 / 1648 |
| dinov3-vitl16 | 19.2 | 11.2 | 5.24 | 3.19 | 3.5x | 1.6x | 617 / 640 | 649 / 688 | 583 / 628 |
| dinov3-vits16 | 6.47 | 6.45 | 1.20 | 0.821 | 7.9x | 1.5x | 76 / 118 | 109 / 128 | 44 / 68 |
| pe-core-b16-224 | 7.14 | 9.35 | 2.58 | 1.41 | 5.1x | 1.8x | 584 / 620 | 251 / 288 | 218 / 248 |
| pe-core-g14-448 | 97.7 | 52.4 | 26.3 | 17.2 | 3.0x | 1.5x | 10848 / 11330 | 3672 / 3712 | 3639 / 3652 |
| pe-core-l14-336 | 23.3 | 17.7 | 6.80 | 4.07 | 4.3x | 1.7x | 1848 / 1888 | 681 / 708 | 648 / 672 |
| pe-core-s16-384 | 7.02 | 9.28 | 1.30 | 0.853 | 8.2x | 1.5x | 171 / 180 | 114 / 144 | 82 / 124 |
| pe-core-t16-384 | 6.74 | 9.04 | 0.922 | 0.630 | 10.7x | 1.5x | 68 / 70 | 79 / 98 | 47 / 58 |
| pe-spatial-b16-512 | 7.02 | 8.79 | 2.52 | 1.34 | 5.2x | 1.9x | 544 / 580 | 237 / 268 | 176 / 208 |
| pe-spatial-g14-448 | 97.9 | 52.7 | 26.3 | 17.0 | 3.1x | 1.5x | 10688 / 11178 | 3615 / 3652 | 3552 / 3632 |
| pe-spatial-l14-448 | 23.0 | 17.2 | 6.71 | 3.99 | 4.3x | 1.7x | 1780 / 1816 | 656 / 688 | 594 / 632 |
| pe-spatial-s16-512 | 6.70 | 8.79 | 1.25 | 0.827 | 8.1x | 1.5x | 161 / 178 | 111 / 122 | 48 / 62 |
| pe-spatial-t16-512 | 6.56 | 8.73 | 0.907 | 0.611 | 10.7x | 1.5x | 66 / 68 | 78 / 96 | 15 / 18 |
| siglip2-b16-256 | 6.29 | 6.11 | 2.33 | 1.38 | 4.4x | 1.7x | 583 / 620 | 248 / 288 | 217 / 250 |
| siglip2-b16-512 | 6.32 | 5.99 | 2.33 | 1.38 | 4.4x | 1.7x | 583 / 618 | 249 / 288 | 218 / 250 |
| siglip2-g16-256 | 59.8 | 30.9 | 14.8 | 10.7 | 2.9x | 1.4x | 6733 / 6854 | 2294 / 2330 | 2264 / 2290 |
| siglip2-g16-384 | 59.9 | 31.0 | 14.8 | 10.7 | 2.9x | 1.4x | 6735 / 6854 | 2295 / 2330 | 2265 / 2290 |
| siglip2-l16-256 | 17.4 | 11.1 | 4.83 | 3.16 | 3.5x | 1.5x | 1843 / 1890 | 675 / 708 | 644 / 670 |
| siglip2-l16-512 | 17.5 | 11.1 | 4.83 | 3.17 | 3.5x | 1.5x | 1846 / 1888 | 676 / 708 | 645 / 670 |
| siglip2-so400m14-224 | 23.9 | 12.4 | 6.51 | 4.13 | 3.0x | 1.6x | 2515 / 2632 | 891 / 910 | 859 / 890 |
| siglip2-so400m14-378 | 23.9 | 12.5 | 6.51 | 4.15 | 3.0x | 1.6x | 2516 / 2632 | 892 / 928 | 860 / 890 |
| siglip2-so400m16-256 | 22.8 | 12.6 | 6.43 | 4.08 | 3.1x | 1.6x | 2515 / 2636 | 889 / 930 | 858 / 890 |
| siglip2-so400m16-512 | 22.8 | 12.4 | 6.41 | 4.08 | 3.0x | 1.6x | 2518 / 2636 | 891 / 930 | 860 / 890 |
| tipsv2-b14 | 7.03 | 7.21 | 2.23 | 1.41 | 5.0x | 1.6x | 529 / 548 | 235 / 268 | 175 / 206 |
| tipsv2-l14 | 21.9 | 14.2 | 6.24 | 3.87 | 3.7x | 1.6x | 1776 / 1786 | 653 / 686 | 593 / 626 |
| vjepa2-vitg-fpc64-256 | 104 | 107 | 15.3 | 9.68 | 10.7x | 1.6x | 4196 / 4536 | 2006 / 2030 | 2001 / 2028 |
| vjepa2-vitl-fpc64-256 | 64.6 | 82.1 | 5.27 | 3.15 | 20.5x | 1.7x | 1410 / 1428 | 652 / 668 | 649 / 668 |

### Features, DAVIS 2017 bear, 64x256x256

| model | time (ms): original fp32 | original | portable | peak memory (MiB, allocated / reserved): original | portable |
|---|---|---|---|---|---|
| vjepa2-vitg-fpc64-256 | 5089 | 1156 | 796 | 4838 / 5392 | 2801 / 3106 |
| vjepa2-vitl-fpc64-256 | 2651 | 549 | 298 | 2052 / 2282 | 1332 / 1464 |

### Retrieval, synthetic, 480x640

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| bioclip-2-text | 27.6 | 10.4 | 7.35 | 3.98 | 2.6x ‡ | 1.8x | 858 / 934 | 858 / 868 | 860 / 910 |
| bioclip-text | 9.78 | 6.99 | 4.19 | 1.43 | 4.9x ‡ | 2.9x | 329 / 382 | 328 / 350 | 330 / 374 |
| boq-dinov2 | – | 7.44 | 4.70 | 2.47 | 3.0x | 1.9x | 231 / 256 | 231 / 254 | 259 / 294 |
| clip-b16-openai-text | 7.85 | 5.07 | 4.47 | 1.42 | 3.6x | 3.1x | 330 / 380 | 328 / 350 | 298 / 354 |
| clip-b32-openai-text | 6.61 | 6.28 | 4.49 | 1.11 | 5.7x | 4.1x | 329 / 398 | 331 / 350 | 339 / 372 |
| clip-l14-openai-text | 26.3 | 8.79 | 7.91 | 3.97 | 2.2x | 2.0x | 860 / 934 | 859 / 868 | 828 / 890 |
| lvface-b | 17.1 | 17.4 | 6.60 | 1.52 | 11.2x | 4.3x | 688 / 704 | 254 / 276 | 223 / 238 |
| lvface-l | 17.4 | 18.2 | 6.96 | 2.31 | 7.5x | 3.0x | 1500 / 1510 | 526 / 546 | 495 / 508 |
| lvface-s | 8.76 | 9.18 | 3.64 | 1.03 | 8.5x | 3.5x | 472 / 486 | 182 / 210 | 151 / 172 |
| lvface-t | 8.64 | 8.65 | 3.51 | 0.671 | 12.9x | 5.2x | 146 / 160 | 73 / 100 | 41 / 62 |
| megaloc | – | 9.68 | 5.39 | 3.11 | 3.1x | 1.7x | 1347 / 1368 | 483 / 488 | 514 / 550 |
| siglip2-b16-256-text | 9.49 | 5.52 | 4.97 | 1.48 | 3.7x | 3.4x | 767 / 1164 | 383 / 406 | 386 / 430 |
| siglip2-l16-256-text | 20.8 | 9.03 | 8.36 | 3.31 | 2.7x | 2.5x | 1720 / 2220 | 1224 / 1248 | 1227 / 1272 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Calibration, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| anycalib-pinhole | 38.4 | 41.1 | 6.79 | 5.7x | 6.1x | 1343 / 1352 | 705 / 742 | 674 / 730 |
| geocalib-pinhole | 106 | 53.9 | 8.91 | 11.9x | 6.1x | 502 / 558 | 299 / 340 | 235 / 312 |

### Multiview, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| anysplat | 8x512x640 | 2365 | 948 | 629 | 343 | 2.8x | 1.8x | 9122 / 9656 | 4372 / 4596 | 3955 / 4154 |
| da3-base-multiview | 8x512x640 | – | – | 108 | 55.8 | – | 1.9x | – | 688 / 834 | 666 / 834 |
| da3-giant-1.1-multiview | 8x512x640 | – | – | 796 | 433 | – | 1.8x | – | 3203 / 3632 | 2982 / 3148 |
| da3-large-1.1-multiview | 8x512x640 | – | – | 299 | 156 | – | 1.9x | – | 1421 / 1668 | 1280 / 1528 |
| da3-small-multiview | 8x512x640 | – | – | 47.2 | 22.9 | – | 2.1x | – | 395 / 424 | 405 / 464 |
| depthsplat-small-dl3dv | 8x512x640 | – | – | 906 | 255 | – | 3.5x | – | 7395 / 7808 | 2754 / 4086 |
| depthsplat-small-re10k | 8x512x640 | 235 | 175 | 116 | 39.1 | 4.5x | 3.0x | 7139 / 7372 | 969 / 1126 | 723 / 1114 |
| lingbot-map | 8x512x640 | 3299 | 1076 | 782 | 419 | 2.6x | 1.9x | 7043 / 7594 | 3909 / 3990 | 3477 / 3830 |
| loopmap | 8x512x640 | 8977 | 2878 | 2562 | 1202 | 2.4x | 2.1x | 5544 / 5632 | 3493 / 3610 | 2585 / 2712 |
| mapanything-apache | 8x512x640 | 3344 | 2203 | 738 | 424 | 5.2x | 1.7x | 10609 / 11394 | 3488 / 3930 | 3366 / 3888 |
| mvsanywhere | 8x512x640 | 315 | 232 | 114 | 33.9 | 6.8x | 3.4x | 1561 / 1654 | 764 / 924 | 654 / 766 |
| mvsplat-re10k | 8x512x640 | 470 | 371 | 143 | 54.7 | 6.8x | 2.6x | 3711 / 3782 | 1221 / 1430 | 692 / 934 |
| patchmatchnet | 8x512x640 | 71.4 | 67.2 | 45.6 | 7.29 | 9.2x | 6.3x | 307 / 396 | 280 / 350 | 212 / 268 |
| pi3 | 8x512x640 | 3622 | 1019 | 825 | 445 | 2.3x | 1.9x | 5937 / 6016 | 2224 / 2296 | 2177 / 2234 |
| pi3x | 8x512x640 | 3995 | 1389 | 1335 | 542 | 2.6x | 2.5x | 9406 / 9636 | 5000 / 5134 | 3183 / 3382 |
| resplat-base-re10k | 8x512x640 | OOM | 2834 | 2449 | 719 | 3.9x | 3.4x | 10902 / 13684 | 4041 / 5034 | 3004 / 3604 |
| resplat-small-dl3dv | 8x512x640 | 942 | 557 | 882 | 184 | 3.0x | 4.8x | 5623 / 5858 | 1195 / 1340 | 1053 / 1208 |
| triposr | 512x512 | – | – | 360 | 74.6 | – | 4.8x | – | 1603 / 1786 | 1025 / 1086 |
| vggt-1b | 8x512x640 | 3446 | 1254 | 839 | 452 | 2.8x | 1.9x | 9231 / 9818 | 3719 / 4132 | 3299 / 3612 |
| vggt-omega-1b-512 | 8x512x640 | 2680 | 914 | 700 | 369 | 2.5x | 1.9x | 7515 / 7674 | 3070 / 3232 | 2591 / 2710 |

Each depth model receives eight 512 x 640 RGB images and may resize them internally. TripoSR reconstructs a mesh from one image. LoopMap uses BF16 by default. Its FP32 control disables both upstream autocast regions.

### Flow, synthetic, 1080x1920

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| flowformer-small-chairs | OOM | OOM | 2301 | 493 | – | 4.7x | – | 967 / 1096 | 347 / 424 |
| flowformer-small-sintel | OOM | OOM | 2300 | 493 | – | 4.7x | – | 967 / 1096 | 347 / 424 |
| flowformer-small-things | OOM | OOM | 2301 | 493 | – | 4.7x | – | 967 / 1096 | 347 / 424 |
| flowseek-t | 650 | 457 | 376 | 86.7 | 5.3x | 4.3x | 8693 / 9880 | 5964 / 6094 | 734 / 894 |
| flowseek-t-things | 650 | 458 | 376 | 86.6 | 5.3x | 4.3x | 8693 / 9820 | 5964 / 6094 | 734 / 894 |
| flowseek-t-things-notartan | 651 | 458 | 376 | 86.7 | 5.3x | 4.3x | 8693 / 9820 | 5964 / 6094 | 734 / 894 |
| gmflow-scale1-mixdata | 1246 | 750 | 455 | 94.8 | 7.9x | 4.8x | 8360 / 8448 | 1956 / 2040 | 545 / 618 |
| gmflow-scale1-things | 1245 | 750 | 455 | 94.9 | 7.9x | 4.8x | 8360 / 8468 | 1956 / 2040 | 545 / 618 |
| gmflow-scale2-mixdata | 2544 | 1608 | 895 | 227 | 7.1x | 3.9x | 8425 / 8572 | 2882 / 3084 | 1135 / 1364 |
| gmflow-scale2-regrefine6-kitti | 3255 | 2188 | 1363 | 292 | 7.5x | 4.7x | 8537 / 8822 | 3020 / 3192 | 1140 / 1372 |
| gmflow-scale2-regrefine6-mixdata | 3254 | 2188 | 1363 | 292 | 7.5x | 4.7x | 8537 / 8822 | 3020 / 3192 | 1140 / 1372 |
| gmflow-scale2-regrefine6-sintelft | 3255 | 2184 | 1363 | 292 | 7.5x | 4.7x | 8537 / 8822 | 3020 / 3192 | 1140 / 1372 |
| gmflow-scale2-regrefine6-things | 3230 | 2175 | 1363 | 292 | 7.5x | 4.7x | 8537 / 8822 | 3020 / 3192 | 1139 / 1370 |
| gmflow-scale2-sintel | 2541 | 1607 | 895 | 227 | 7.1x | 3.9x | 8425 / 8552 | 2882 / 3084 | 1135 / 1364 |
| gmflow-scale2-things | 2537 | 1599 | 895 | 227 | 7.0x | 3.9x | 8425 / 8552 | 2882 / 3084 | 1135 / 1364 |
| megaflow | – | 1588 | 1003 | 373 | 4.3x | 2.7x | 8230 / 8786 | 2664 / 2868 | 2603 / 2806 |
| memflow | – | 3116 | 955 | 275 | 11.3x | 3.5x | 15061 / 15594 | 6032 / 6164 | 1607 / 1758 |
| memflow-kitti | – | 3247 | 955 | 275 | 11.8x | 3.5x | 15061 / 15594 | 6032 / 6144 | 1607 / 1758 |
| memflow-sintel | – | 3214 | 955 | 275 | 11.7x | 3.5x | 15061 / 15634 | 6032 / 6164 | 1607 / 1760 |
| memfof | – | 531 | 356 | 171 | 3.1x | 2.1x | 2003 / 2144 | 1464 / 1636 | 613 / 756 |
| memfof-kitti | OOM | OOM | 2205 | 851 | – | 2.6x | – | 13971 / 14294 | 3277 / 3578 |
| memfof-sintel | – | OOM | 2206 | 852 | – | 2.6x | – | 13971 / 14294 | 3277 / 3578 |
| memfof-spring | – | 1035 | 356 | 172 | 6.0x | 2.1x | 2340 / 2676 | 1464 / 1634 | 613 / 714 |
| neuflow-v2 | 171 | 75.6 | 63.2 | 30.8 | 2.5x | 2.1x | 4367 / 4556 | 2309 / 2336 | 350 / 378 |
| neuflow-v2-sintel | 171 | 75.7 | 63.1 | 30.2 | 2.5x | 2.1x | 4367 / 4576 | 2309 / 2336 | 350 / 378 |
| neuflow-v2-things | 172 | 75.8 | 63.1 | 30.5 | 2.5x | 2.1x | 4374 / 4720 | 2309 / 2336 | 350 / 378 |
| raft-large | 480 | 567 | 278 | 56.3 | 8.5x | 4.9x | 7164 / 10928 | 5768 / 5860 | 328 / 372 |
| raft-large-kitti | 480 | 567 | 278 | 56.2 | 8.5x | 4.9x | 7164 / 10928 | 5768 / 5860 | 328 / 372 |
| raft-large-things | 481 | 566 | 277 | 56.3 | 8.5x | 4.9x | 7164 / 10928 | 5768 / 5860 | 328 / 372 |
| raft-small | 196 | 395 | 138 | 22.7 | 8.6x | 6.1x | 7032 / 10888 | 5648 / 5688 | 208 / 224 |
| recover-cx | – | 179 | 103 | 47.4 | 3.8x | 2.2x | 1066 / 1168 | 733 / 892 | 560 / 612 |
| recover-mn | – | 103 | 44.6 | 18.2 | 5.7x | 2.5x | 921 / 1036 | 545 / 616 | 282 / 316 |
| recover-rn | – | 130 | 63.0 | 27.6 | 4.7x | 2.3x | 950 / 1046 | 554 / 592 | 394 / 452 |
| sea-raft-m | 504 | 367 | 247 | 58.8 | 6.2x | 4.2x | 7385 / 8570 | 5792 / 5876 | 355 / 374 |
| sea-raft-m-kitti | 504 | 367 | 247 | 58.8 | 6.3x | 4.2x | 7385 / 8570 | 5792 / 5876 | 355 / 374 |
| sea-raft-m-spring | 96.1 | 56.7 | 41.4 | 15.6 | 3.6x | 2.7x | 761 / 812 | 548 / 578 | 153 / 198 |
| sea-raft-m-things | 504 | 367 | 247 | 58.7 | 6.3x | 4.2x | 7385 / 8570 | 5792 / 5876 | 355 / 374 |
| sea-raft-s | 365 | 300 | 195 | 36.9 | 8.1x | 5.3x | 7323 / 8502 | 5772 / 5874 | 335 / 352 |
| sea-raft-s-kitti | 365 | 299 | 195 | 36.8 | 8.1x | 5.3x | 7323 / 8502 | 5772 / 5874 | 335 / 352 |
| sea-raft-s-spring | 67.1 | 42.4 | 29.3 | 9.95 | 4.3x | 2.9x | 699 / 764 | 527 / 556 | 132 / 176 |
| waft-a1 | – | 1533 | 742 | 324 | 4.7x | 2.3x | 5537 / 5916 | 1880 / 2056 | 1144 / 1324 |
| waft-a1-kitti | – | 1533 | 742 | 324 | 4.7x | 2.3x | 5537 / 5936 | 1880 / 2056 | 1144 / 1324 |
| waft-a1-sintel | – | 1533 | 743 | 324 | 4.7x | 2.3x | 5537 / 5916 | 1880 / 2056 | 1144 / 1324 |

### Flow, KITTI 2015, 375x1242

| model | time (ms): portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): portable | kernels |
|---|---|---|---|---|---|
| raft-large | 44.7 | 21.0 | 2.1x | 419 / 518 | 85 / 112 |
| raft-large-kitti | 44.7 | 21.0 | 2.1x | 419 / 518 | 85 / 112 |
| raft-large-things | 44.6 | 21.1 | 2.1x | 419 / 518 | 85 / 112 |
| raft-small | 19.7 | 12.1 | 1.6x | 379 / 428 | 48 / 66 |

### Matching, synthetic, 768x1024

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| aliked-flexglue | – | 348 | 121 | 52.1 | 6.7x | 2.3x | 1801 / 1892 | 1457 / 1546 | 465 / 568 |
| aliked-lightglue | – | 41.8 | 39.6 | 6.82 | 6.1x | 5.8x | 1305 / 1364 | 1300 / 1406 | 233 / 260 |
| dedode-v2-b | – | 318 | 236 | 79.1 | 4.0x | 3.0x | 1734 / 1992 | 1010 / 1212 | 531 / 568 |
| dedode-v2-g | – | 666 | 381 | 164 | 4.1x | 2.3x | 2335 / 2472 | 1610 / 2134 | 1121 / 1148 |
| disk-lightglue | – | 117 | 116 | 27.6 | 4.2x | 4.2x | 1955 / 2412 | 1950 / 2400 | 542 / 596 |
| loftr-indoor | – | 242 | 110 | 42.9 | 5.6x | 2.6x | 1751 / 1910 | 740 / 944 | 561 / 786 |
| loftr-outdoor | – | 241 | 110 | 42.6 | 5.7x | 2.6x | 1739 / 1870 | 733 / 944 | 557 / 706 |
| loma-b | 1039 | 383 | 309 | 141 | 2.7x | 2.2x | 1853 / 3494 | 1542 / 1818 | 1041 / 1130 |
| loma-b128 | 369 | 222 | 150 | 55.3 | 4.0x | 2.7x | 962 / 1696 | 878 / 964 | 382 / 468 |
| loma-b64 | 316 | 196 | 129 | 47.8 | 4.1x | 2.7x | 938 / 1276 | 854 / 942 | 361 / 444 |
| loma-g | 1238 | 433 | 358 | 174 | 2.5x | 2.1x | 2529 / 4076 | 2219 / 2506 | 1379 / 1466 |
| loma-l | 1088 | 393 | 319 | 149 | 2.6x | 2.1x | 1993 / 3628 | 1678 / 1972 | 1109 / 1200 |
| loma-r | 1036 | 383 | 308 | 141 | 2.7x | 2.2x | 1853 / 3494 | 1542 / 1818 | 1041 / 1128 |
| romav1 | – | 386 | 378 | 110 | 3.5x | 3.4x | 3887 / 4094 | 1395 / 1538 | 1266 / 1358 |
| romav2 | 1412 | 741 | 532 | 168 | 4.4x | 3.2x | 9881 / 10124 | 1990 / 2394 | 1455 / 1636 |
| xfeat | – | 8.89 | 15.9 | 4.49 | 2.0x | 3.5x | 128 / 174 | 296 / 354 | 107 / 174 |
| xfeat-lighterglue | – | 23.6 | 28.9 | 13.4 | 1.8x | 2.2x | 448 / 478 | 300 / 338 | 153 / 202 |

### Tracking, synthetic, 480x854

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| alltracker | 485 | 399 | 115 | 4.2x | 3.5x | 2100 / 2318 | 853 / 956 | 770 / 796 |
| alltracker-tiny | 424 | 338 | 96.9 | 4.4x | 3.5x | 1995 / 2200 | 816 / 976 | 733 / 756 |
| bootstapir | 243 | 226 | 69.6 | 3.5x | 3.3x | 639 / 774 | 499 / 578 | 435 / 498 |
| cotracker3-offline | 244 | 159 | 72.9 | 3.3x | 2.2x | 2221 / 2480 | 755 / 862 | 578 / 644 |
| cotracker3-online | 328 | 179 | 82.8 | 4.0x | 2.2x | 1659 / 1886 | 755 / 886 | 577 / 646 |
| locotrack-b | 203 | 165 | 48.0 | 4.2x | 3.4x | 719 / 784 | 513 / 584 | 398 / 476 |
| locotrack-s | 193 | 140 | 35.9 | 5.4x | 3.9x | 706 / 812 | 507 / 584 | 386 / 502 |
| tapir | 187 | 175 | 48.7 | 3.8x | 3.6x | 498 / 574 | 454 / 518 | 390 / 458 |
| tapnext | 909 | 519 | 242 | 3.8x | 2.1x | 1721 / 1902 | 1028 / 1072 | 772 / 794 |
| tapnext-pp | 1493 | 519 | 242 | 6.2x | 2.1x | 1527 / 1718 | 1028 / 1072 | 772 / 794 |
| track-on-r | 2022 | 1094 | 203 | 10.0x | 5.4x | 1801 / 1928 | 1022 / 1150 | 499 / 562 |
| track-on2 | 1953 | 1102 | 200 | 9.8x | 5.5x | 1403 / 1558 | 1022 / 1150 | 499 / 562 |

### Tracking, Synthetic video

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| cotracker3-online | 8x256x256 | – | – | 97.2 | – | – | – | – | 936 / 1298 | – |
| locotrack-b | 8x480x854 | 42.6 | 40.4 | 27.2 | 17.4 | 2.3x | 1.6x | 279 / 334 | 241 / 278 | 232 / 290 |
| locotrack-s | 8x480x854 | 39.6 | 36.2 | 25.3 | 15.5 | 2.3x | 1.6x | 265 / 316 | 229 / 280 | 220 / 286 |

### Interpolation, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| ema-vfi | 296 | 225 | 122 | 2.4x | 1.8x | 3940 / 4290 | 1673 / 2084 | 1559 / 1804 |
| ema-vfi-small | 121 | 85.9 | 45.7 | 2.7x | 1.9x | 2272 / 2384 | 1018 / 1254 | 994 / 1134 |
| ema-vfi-small-t | 114 | 85.8 | 45.6 | 2.5x | 1.9x | 2272 / 2384 | 1018 / 1254 | 994 / 1134 |
| ema-vfi-t | 287 | 225 | 122 | 2.4x | 1.8x | 3940 / 4290 | 1673 / 2084 | 1559 / 1804 |
| film | 464 | 381 | 160 | 2.9x | 2.4x | 2953 / 3556 | 2397 / 2720 | 1826 / 2332 |
| gimm-vfi-r | OOM | 2512 | 747 | – | 3.4x | – | 4414 / 5138 | 3195 / 3374 |
| gimm-vfi-r-p | OOM | 2512 | 749 | – | 3.4x | – | 4414 / 5138 | 3195 / 3372 |
| rife-4.25 | 24.5 | 23.0 | 6.23 | 3.9x | 3.7x | 987 / 1154 | 589 / 676 | 386 / 414 |
| rife-4.25-lite | 21.3 | 18.6 | 5.09 | 4.2x | 3.7x | 1012 / 1214 | 573 / 636 | 385 / 438 |
| rife-4.26 | 24.2 | 23.0 | 6.24 | 3.9x | 3.7x | 1004 / 1154 | 589 / 676 | 386 / 414 |

### Restoration, synthetic, 512x512

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| big-lama | – | 38.0 | 26.1 | 10.8 | 3.5x | 2.4x | 239 / 286 | 219 / 262 | 217 / 264 |
| codeformer | – | 85.7 | 48.9 | 16.1 | 5.3x | 3.0x | 959 / 1090 | 512 / 638 | 418 / 544 |
| dat-2-x4 | – | 4880 | 1017 | 387 | 12.6x | 2.6x | 2436 / 2518 | 1189 / 1698 | 971 / 1250 |
| dat-light-x4 | – | 2204 | 217 | 60.6 | 36.4x | 3.6x | 1606 / 1656 | 397 / 432 | 336 / 414 |
| dat-x4 | – | 9564 | 1184 | 443 | 21.6x | 2.7x | 2443 / 2528 | 1286 / 1706 | 997 / 1276 |
| drct-l-x4 | – | 14651 | 1554 | 735 | 19.9x | 2.1x | 5574 / 6926 | 1692 / 1992 | 758 / 968 |
| drct-x4 | – | 7492 | 797 | 377 | 19.9x | 2.1x | 3359 / 3944 | 1624 / 1928 | 642 / 816 |
| gfpgan-v1.4 | – | 21.9 | 20.4 | 8.87 | 2.5x | 2.3x | 563 / 670 | 429 / 466 | 336 / 410 |
| hat-s-x4 | – | 2402 | 862 | 277 | 8.7x | 3.1x | 5018 / 5644 | 1177 / 1510 | 717 / 732 |
| hat-x4 | – | 3038 | 1185 | 398 | 7.6x | 3.0x | 5318 / 6106 | 1380 / 1732 | 949 / 982 |
| nafnet-gopro | – | 63.7 | 60.0 | 15.5 | 4.1x | 3.9x | 484 / 612 | 439 / 472 | 281 / 352 |
| nafnet-sidd | – | 71.6 | 60.3 | 17.7 | 4.0x | 3.4x | 608 / 730 | 563 / 610 | 405 / 470 |
| real-hat-gan-x4 | – | 3038 | 1185 | 398 | 7.6x | 3.0x | 5318 / 6106 | 1380 / 1732 | 949 / 980 |
| realesr-animevideov3 | – | – | 16.0 | 6.34 | – | 2.5x | – | 79 / 122 | 76 / 82 |
| realesr-general-wdn-x4v3 | – | – | 29.9 | 11.8 | – | 2.5x | – | 80 / 124 | 77 / 84 |
| realesr-general-x4v3 | – | 42.1 | 29.9 | 11.8 | 3.6x | 2.5x | 157 / 206 | 80 / 124 | 77 / 84 |
| realesrgan-x2plus | – | 128 | 97.3 | 44.4 | 2.9x | 2.2x | 592 / 656 | 184 / 214 | 172 / 194 |
| realesrgan-x4plus | – | 631 | 472 | 177 | 3.6x | 2.7x | 2266 / 2496 | 292 / 354 | 293 / 314 |
| realesrgan-x4plus-anime-6b | – | 205 | 157 | 56.2 | 3.6x | 2.8x | 2243 / 2472 | 269 / 330 | 269 / 290 |
| realplksr-nomoswebphoto-x4 | – | 267 | 183 | 85.0 | 3.1x | 2.1x | 244 / 320 | 179 / 216 | 147 / 156 |
| restormer-deblur | – | 234 | 182 | 76.2 | 3.1x | 2.4x | 1221 / 1418 | 724 / 740 | 607 / 682 |
| restormer-derain | – | 234 | 182 | 76.4 | 3.1x | 2.4x | 1221 / 1418 | 724 / 740 | 607 / 682 |
| restormer-sidd | – | 218 | 181 | 76.2 | 2.9x | 2.4x | 1221 / 1416 | 724 / 740 | 607 / 682 |
| seedvr2-3b | – | 13150 | 2180 | 939 | 14.0x | 2.3x | 7598 / 15268 | 3441 / 4212 | 1895 / 2208 |
| seedvr2-7b | – | OOM | 2645 | 1404 | – | 1.9x | – | 3703 / 3814 | 2157 / 2590 |
| span-x2 | – | 24.6 | 18.1 | 5.36 | 4.6x | 3.4x | 611 / 648 | 487 / 502 | 173 / 182 |
| span-x4 | – | 26.9 | 19.0 | 5.78 | 4.7x | 3.3x | 611 / 648 | 487 / 502 | 173 / 182 |
| swin2sr-x2 | – | 2565 | 844 | 239 | 10.7x | 3.5x | 1488 / 1578 | 1459 / 1636 | 547 / 692 |
| swin2sr-x4 | – | 2922 | 874 | 249 | 11.7x | 3.5x | 1488 / 2160 | 1459 / 1736 | 1166 / 1594 |
| swin2sr-x4-real | – | 2527 | 882 | 250 | 10.1x | 3.5x | 2321 / 2660 | 1459 / 1636 | 547 / 754 |
| swinir-l-x4-real | – | 3709 | 1072 | 478 | 7.8x | 2.2x | 2357 / 2746 | 1600 / 1914 | 716 / 832 |
| swinir-m-x2 | – | 3252 | 655 | 226 | 14.4x | 2.9x | 1500 / 1818 | 1191 / 1336 | 530 / 658 |
| swinir-m-x4 | – | 3497 | 679 | 236 | 14.8x | 2.9x | 1500 / 2058 | 1191 / 1336 | 531 / 660 |
| swinir-m-x4-real | – | 2462 | 691 | 237 | 10.4x | 2.9x | 2321 / 2978 | 1191 / 1336 | 531 / 660 |
| uvdoc | 9.48 | 10.7 | 4.96 | 1.26 | 7.6x ‡ | 4.0x | 62 / 94 | 35 / 60 | 37 / 66 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Volume, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| nnfoundation-cnn | 200x200 | 501 | 274 | 220 | 159 | 1.7x ‡ | 1.4x | 3818 / 4628 | 2092 / 2652 | 2092 / 2652 |
| nnfoundation-vit | 192x192 | OOM | 1930 | 1730 | 940 | 2.1x ‡ | 1.8x | 3930 / 4298 | 1474 / 1544 | 1387 / 1424 |
| nninteractive | 200x200 | 705 | 460 | 196 | 100 | 4.6x | 2.0x | 4076 / 4636 | 2018 / 2352 | 1518 / 1532 |
| totalsegmentator-total | 200x200 | 4888 | 2614 | 1795 | 773 | 3.4x | 2.3x | 1902 / 2312 | 1246 / 1362 | 1064 / 1182 |
| totalsegmentator-total-3mm | 200x200 | 192 | 149 | 49.8 | 18.6 | 8.0x | 2.7x | 1000 / 1332 | 636 / 690 | 528 / 648 |
| totalsegmentator-total-6mm | 200x200 | 108 | 102 | 16.0 | 11.4 | – | 1.4x | 276 / 352 | 201 / 286 | 200 / 286 |
| totalsegmentator-v3-total | 200x200 | 5104 | 2673 | 2054 | 1434 | 1.9x | 1.4x | 1902 / 2312 | 1851 / 2650 | 1194 / 1606 |
| totalsegmentator-v3-total-3mm | 200x200 | 192 | 150 | 87.2 | 40.1 | – | 2.2x | 1000 / 1332 | 904 / 1404 | 900 / 1376 |
| totalsegmentator-v3-total-6mm | 200x200 | 107 | 103 | 16.9 | 12.7 | – | 1.3x | 276 / 352 | 201 / 286 | 200 / 286 |
| totalsegmentator-v3-total-single | 200x200 | – | 2261 | 2351 | 1567 | – | 1.5x | 4301 / 5088 | 6089 / 8990 | 3213 / 3406 |
| totalsegmentator-v3-total-small | 200x200 | 5229 | 3370 | 3398 | 1634 | 2.1x | 2.1x | 1328 / 1508 | 1624 / 3174 | 1093 / 1872 |
| totalsegmentator-v3-total-small-3mm | 200x200 | 143 | 127 | 91.4 | 30.2 | – | 3.0x | 424 / 490 | 1054 / 1218 | 1050 / 1218 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Startup and first call

load: from the load call until the model is on the GPU; first call: the whole first inference call, including one normal inference (see the speed table for the warm time). The weight file is in the file cache already; loads measured before 2026-12-25 may include reading it from the disk. Seconds, at each task's standard size (another size is shown in brackets).

| model | load (s): original | portable | kernels | first call (s): original | portable | kernels |
|---|---|---|---|---|---|---|
| aanet-plus-sceneflow | 0.15 (375x1242) | 0.24 (375x1242) | 0.63 (375x1242) | 0.70 (375x1242) | 0.75 (375x1242) | 0.13 (375x1242) |
| aanet-sceneflow | 0.12 (375x1242) | 0.25 (375x1242) | 0.63 (375x1242) | 0.07 (375x1242) | 0.49 (375x1242) | 0.15 (375x1242) |
| bridgedepth-rvc-pretrain | 5.87 (375x1242) | 0.52 (375x1242) | 0.71 (375x1242) | 1.36 (375x1242) | 0.88 (375x1242) | 0.28 (375x1242) |
| bridgedepth-sf | 4.86 (375x1242) | 0.41 (375x1242) | 0.72 (375x1242) | 0.12 (375x1242) | 0.83 (375x1242) | 0.26 (375x1242) |
| c-fast-foundationstereo | 0.17 (375x1242) | 0.25 (375x1242) | 0.63 (375x1242) | 0.17 (375x1242) | 1.25 (375x1242) | 0.39 (375x1242) |
| c-foundationstereo-s | 1.67 (375x1242) | 0.64 (375x1242) | 0.72 (375x1242) | 2.73 (375x1242) | 2.04 (375x1242) | 0.66 (375x1242) |
| cas-gwcnet-c-sceneflow | 0.48 (375x1242) | 0.37 (375x1242) | 0.65 (375x1242) | 0.41 (375x1242) | 0.23 (375x1242) | 0.07 (375x1242) |
| cas-gwcnet-gc-sceneflow | 0.39 | 0.37 (375x1242) | 0.64 (375x1242) | 0.64 | 0.28 (375x1242) | 0.07 (375x1242) |
| cfnet-sceneflow | 0.55 | 0.66 (375x1242) | 0.71 (375x1242) | 0.56 | 0.29 (375x1242) | 0.15 (375x1242) |
| crestereo-eth3d | 0.05 | 0.15 (375x1242) | 0.25 (375x1242) | 1.50 | 0.78 (375x1242) | 0.34 (375x1242) |
| defom-stereo-vitl-sceneflow | 4.24 | 0.53 (375x1242) | 0.72 (375x1242) | 2.83 | 0.92 (375x1242) | 0.21 (375x1242) |
| dlnr-middlebury | 0.83 (375x1242) | 0.37 (375x1242) | 0.62 (375x1242) | 1.71 (375x1242) | 0.55 (375x1242) | 0.26 (375x1242) |
| dlnr-sceneflow | 0.83 (375x1242) | 0.37 (375x1242) | 0.62 (375x1242) | 1.71 (375x1242) | 0.56 (375x1242) | 0.27 (375x1242) |
| fast-acvnet-generalization | 0.24 (375x1242) | 0.24 (375x1242) | 0.36 (375x1242) | 1.73 (375x1242) | 0.78 (375x1242) | 0.18 (375x1242) |
| fast-acvnet-kitti12 | 0.24 (375x1242) | 0.24 (375x1242) | 0.35 (375x1242) | 1.73 (375x1242) | 0.78 (375x1242) | 0.18 (375x1242) |
| fast-acvnet-kitti15 | 0.24 (375x1242) | 0.24 (375x1242) | 0.60 (375x1242) | 1.73 (375x1242) | 0.78 (375x1242) | 0.16 (375x1242) |
| fast-acvnet-plus-generalization | 0.23 (375x1242) | 0.24 (375x1242) | 0.61 (375x1242) | 0.04 (375x1242) | 0.74 (375x1242) | 0.10 (375x1242) |
| fast-acvnet-plus-kitti12 | 0.23 (375x1242) | 0.24 (375x1242) | 0.61 (375x1242) | 0.04 (375x1242) | 0.74 (375x1242) | 0.10 (375x1242) |
| fast-acvnet-plus-kitti15 | 0.23 (375x1242) | 0.24 (375x1242) | 0.62 (375x1242) | 0.04 (375x1242) | 0.74 (375x1242) | 0.10 (375x1242) |
| fast-acvnet-plus-sceneflow | 0.23 (375x1242) | 0.24 (375x1242) | 0.63 (375x1242) | 0.04 (375x1242) | 0.75 (375x1242) | 0.10 (375x1242) |
| fast-acvnet-sceneflow | 0.24 (375x1242) | 0.24 (375x1242) | 0.60 (375x1242) | 1.73 (375x1242) | 0.80 (375x1242) | 0.17 (375x1242) |
| fast-foundationstereo | 0.16 (375x1242) | 0.25 (375x1242) | 0.63 (375x1242) | 0.14 (375x1242) | 1.23 (375x1242) | 0.37 (375x1242) |
| foundationstereo-vit-l | 10.86 (375x1242) | 1.48 (375x1242) | 1.80 (375x1242) | 2.56 (375x1242) | 1.70 (375x1242) | 0.75 (375x1242) |
| foundationstereo-vit-s | 1.44 (375x1242) | 0.65 (375x1242) | 0.65 (375x1242) | 1.06 (375x1242) | 1.52 (375x1242) | 0.65 (375x1242) |
| great-igev-eth3d | 0.44 (375x1242) | 0.36 (375x1242) | 0.66 (375x1242) | 4.60 (375x1242) | 1.36 (375x1242) | 0.31 (375x1242) |
| great-igev-kitti | 0.44 (375x1242) | 0.36 (375x1242) | 0.64 (375x1242) | 4.60 (375x1242) | 1.35 (375x1242) | 0.30 (375x1242) |
| great-igev-middlebury | 0.39 (375x1242) | 0.59 (375x1242) | 0.69 (375x1242) | 4.59 (375x1242) | 1.51 (375x1242) | 0.33 (375x1242) |
| great-igev-sceneflow | 0.44 (375x1242) | 0.36 (375x1242) | 0.65 (375x1242) | 4.60 (375x1242) | 1.34 (375x1242) | 0.30 (375x1242) |
| gwcnet-g-sceneflow | 0.26 (375x1242) | 0.25 (375x1242) | 0.38 (375x1242) | 0.46 (375x1242) | 0.30 (375x1242) | 0.04 (375x1242) |
| gwcnet-gc-sceneflow | 0.29 (375x1242) | 0.25 (375x1242) | 0.35 (375x1242) | 0.12 (375x1242) | 0.29 (375x1242) | 0.04 (375x1242) |
| hitnet-eth3d | 0.31 | 0.15 (375x1242) | 0.16 (375x1242) | 2.06 | 0.37 (375x1242) | 0.31 (375x1242) |
| hitnet-middlebury-d400 | 0.57 | 0.15 (375x1242) | 0.24 (375x1242) | 3.51 | 0.41 (375x1242) | 0.19 (375x1242) |
| igev-plusplus-eth3d | 0.42 (375x1242) | 0.35 (375x1242) | 0.62 (375x1242) | 2.33 (375x1242) | 0.83 (375x1242) | 0.17 (375x1242) |
| igev-plusplus-kitti12 | 0.42 (375x1242) | 0.36 (375x1242) | 0.60 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.17 (375x1242) |
| igev-plusplus-kitti15 | 0.42 (375x1242) | 0.35 (375x1242) | 0.60 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.17 (375x1242) |
| igev-plusplus-middlebury | 0.42 (375x1242) | 0.36 (375x1242) | 0.61 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.17 (375x1242) |
| igev-plusplus-sceneflow | 0.42 (375x1242) | 0.36 (375x1242) | 0.61 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.17 (375x1242) |
| igev-stereo-eth3d | 0.32 (375x1242) | 0.36 (375x1242) | 0.60 (375x1242) | 2.56 (375x1242) | 0.74 (375x1242) | 0.14 (375x1242) |
| igev-stereo-kitti12 | 0.32 (375x1242) | 0.34 (375x1242) | 0.58 (375x1242) | 2.56 (375x1242) | 0.74 (375x1242) | 0.14 (375x1242) |
| igev-stereo-kitti15 | 0.32 (375x1242) | 0.34 (375x1242) | 0.60 (375x1242) | 2.56 (375x1242) | 0.74 (375x1242) | 0.14 (375x1242) |
| igev-stereo-middlebury | 0.32 (375x1242) | 0.34 (375x1242) | 0.59 (375x1242) | 2.56 (375x1242) | 0.74 (375x1242) | 0.14 (375x1242) |
| igev-stereo-sceneflow | 0.32 (375x1242) | 0.35 (375x1242) | 0.63 (375x1242) | 2.56 (375x1242) | 0.74 (375x1242) | 0.14 (375x1242) |
| las2-h | 0.26 (375x1242) | 0.33 (375x1242) | 0.59 (375x1242) | 1.21 (375x1242) | 0.36 (375x1242) | 0.14 (375x1242) |
| las2-l | 0.39 (375x1242) | 0.35 (375x1242) | 0.61 (375x1242) | 0.04 (375x1242) | 0.34 (375x1242) | 0.04 (375x1242) |
| las2-m | 0.17 (375x1242) | 0.25 (375x1242) | 0.61 (375x1242) | 0.02 (375x1242) | 0.34 (375x1242) | 0.04 (375x1242) |
| las2-s | 0.11 (375x1242) | 0.26 (375x1242) | 0.59 (375x1242) | 0.02 (375x1242) | 0.33 (375x1242) | 0.04 (375x1242) |
| mocha-v1-sceneflow | 1.95 (375x1242) | 0.67 (375x1242) | 0.76 (375x1242) | 1.85 (375x1242) | 0.82 (375x1242) | 0.33 (375x1242) |
| mocha-v2-sceneflow | 2.37 (375x1242) | 0.68 (375x1242) | 0.76 (375x1242) | 0.40 (375x1242) | 0.82 (375x1242) | 0.33 (375x1242) |
| monster-mix-all | 5.85 (375x1242) | 0.69 (375x1242) | 0.75 (375x1242) | 1.26 (375x1242) | 0.68 (375x1242) | 0.27 (375x1242) |
| monster-plusplus-mix-all | 8.37 (375x1242) | 0.71 (375x1242) | 0.71 (375x1242) | 1.23 (375x1242) | 0.67 (375x1242) | 0.26 (375x1242) |
| monster-sceneflow | 5.85 (375x1242) | 0.71 (375x1242) | 0.76 (375x1242) | 1.26 (375x1242) | 0.68 (375x1242) | 0.27 (375x1242) |
| nmrf-sceneflow | 0.21 (375x1242) | 0.15 (375x1242) | 0.25 (375x1242) | 0.77 (375x1242) | 0.74 (375x1242) | 0.49 (375x1242) |
| psmnet-sceneflow | 0.20 (375x1242) | 0.24 (375x1242) | 0.35 (375x1242) | 0.53 (375x1242) | 0.29 (375x1242) | 0.05 (375x1242) |
| raft-stereo-eth3d | 0.27 (375x1242) | 0.25 (375x1242) | 0.23 (375x1242) | 1.45 (375x1242) | 0.45 (375x1242) | 0.10 (375x1242) |
| raft-stereo-middlebury | 0.27 (375x1242) | 0.25 (375x1242) | 0.16 (375x1242) | 1.45 (375x1242) | 0.45 (375x1242) | 0.10 (375x1242) |
| raft-stereo-sceneflow | 0.27 (375x1242) | 0.25 (375x1242) | 0.16 (375x1242) | 1.45 (375x1242) | 0.45 (375x1242) | 0.10 (375x1242) |
| rt-monster-plusplus-mix-all | 0.99 (375x1242) | 0.35 (375x1242) | 0.64 (375x1242) | 0.66 (375x1242) | 0.45 (375x1242) | 0.40 (375x1242) |
| s2m2-l | 1.38 | 0.63 (375x1242) | 0.62 (375x1242) | 1.01 | 0.61 (375x1242) | 0.42 (375x1242) |
| s2m2-m | 3.95 (375x1242) | 0.37 (375x1242) | 0.61 (375x1242) | 0.27 (375x1242) | 0.66 (375x1242) | 0.38 (375x1242) |
| s2m2-s | 0.22 (375x1242) | 0.24 (375x1242) | 0.59 (375x1242) | 0.14 (375x1242) | 0.58 (375x1242) | 0.37 (375x1242) |
| s2m2-xl | 4.50 (375x1242) | 0.70 (375x1242) | 0.67 (375x1242) | 0.53 (375x1242) | 0.81 (375x1242) | 0.52 (375x1242) |
| selective-igev-eth3d-finetune | 0.36 (375x1242) | 0.35 (375x1242) | 0.61 (375x1242) | 2.25 (375x1242) | 0.85 (375x1242) | 0.19 (375x1242) |
| selective-igev-eth3d-train | 0.36 (375x1242) | 0.34 (375x1242) | 0.60 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.18 (375x1242) |
| selective-igev-kitti12 | 0.36 (375x1242) | 0.33 (375x1242) | 0.60 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.18 (375x1242) |
| selective-igev-kitti15 | 0.36 (375x1242) | 0.34 (375x1242) | 0.60 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.17 (375x1242) |
| selective-igev-middlebury-finetune | 0.36 (375x1242) | 0.34 (375x1242) | 0.59 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.17 (375x1242) |
| selective-igev-middlebury-train | 0.36 (375x1242) | 0.33 (375x1242) | 0.59 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.18 (375x1242) |
| selective-igev-sceneflow | 0.36 (375x1242) | 0.34 (375x1242) | 0.58 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.18 (375x1242) |
| waft-stereo-b | 3.07 (375x1242) | 0.60 (375x1242) | 0.64 (375x1242) | 0.44 (375x1242) | 0.45 (375x1242) | 0.10 (375x1242) |
| waft-stereo-s | 1.60 (375x1242) | 0.34 (375x1242) | 0.61 (375x1242) | 0.14 (375x1242) | 0.43 (375x1242) | 0.09 (375x1242) |
| any2full-b | 3.73 | 0.26 | 0.29 | 0.34 | 0.46 | 0.36 |
| any2full-l | 9.41 | 0.43 | 0.44 | 0.47 | 0.36 | 0.13 |
| any2full-s | 2.55 | 0.26 | 0.25 | 0.74 | 0.39 | 0.35 |
| da3-base | – | 0.84 (518x770) | 0.86 (518x770) | – | 0.35 (518x770) | 0.20 (518x770) |
| da3-giant-1.1 | 12.39 | 4.67 (518x770) | 1.63 (518x770) | 0.68 | 0.16 (518x770) | 0.25 (518x770) |
| da3-large-1.1 | 3.46 | 1.10 (518x770) | 1.73 (518x770) | 0.45 | 0.27 (518x770) | 0.20 (518x770) |
| da3-small | – | 0.81 (518x770) | 0.85 (518x770) | – | 0.30 (518x770) | 0.20 (518x770) |
| da3metric-large | 2.70 | 1.05 (518x770) | 1.00 (518x770) | 0.28 | 0.24 (518x770) | 0.17 (518x770) |
| da3mono-large | 2.96 | 1.02 (504x504) | 1.01 (504x504) | 0.28 | 0.11 (504x504) | 0.16 (504x504) |
| da3nested-giant-large-1.1 | 28.67 | 3.03 (518x770) | 1.87 (518x770) | 1.63 | 0.20 (518x770) | 0.30 (518x770) |
| depth-anything-v2-b | 3.94 | 0.27 (518x770) | 0.18 (518x770) | 0.08 | 0.25 (518x770) | 0.02 (518x770) |
| depth-anything-v2-l | 5.66 | 0.39 (518x770) | 0.42 (518x770) | 0.15 | 0.15 (518x770) | 0.05 (518x770) |
| depth-anything-v2-metric-hypersim-b | 2.13 | 0.26 (518x770) | 0.18 (518x770) | 0.07 | 0.26 (518x770) | 0.03 (518x770) |
| depth-anything-v2-metric-hypersim-l | 4.87 | 0.39 (518x770) | 0.42 (518x770) | 0.15 | 0.16 (518x770) | 0.06 (518x770) |
| depth-anything-v2-metric-hypersim-s | 1.54 | 0.15 (518x770) | 0.15 (518x770) | 0.17 | 0.26 (518x770) | 0.08 (518x770) |
| depth-anything-v2-metric-vkitti-b | 2.06 | 0.26 (518x770) | 0.18 (518x770) | 0.06 | 0.26 (518x770) | 0.03 (518x770) |
| depth-anything-v2-metric-vkitti-l | 4.87 | 0.39 (518x770) | 0.41 (518x770) | 0.14 | 0.15 (518x770) | 0.06 (518x770) |
| depth-anything-v2-metric-vkitti-s | 1.46 | 0.15 (518x770) | 0.16 (518x770) | 0.04 | 0.25 (518x770) | 0.08 (518x770) |
| depth-anything-v2-s | 0.71 | 0.15 (518x770) | 0.15 (518x770) | 0.38 | 0.25 (518x770) | 0.06 (518x770) |
| depth-pro | 17.34 | 1.32 (518x770) | 1.47 (518x770) | 0.74 | 0.68 (518x770) | 0.43 (518x770) |
| depthfm-v1 | – | 1.08 | 1.12 | – | 5.21 | 2.40 |
| distill-any-depth-b | 0.84 | 0.17 (518x770) | 0.17 (518x770) | 0.06 | 0.33 (518x770) | 0.02 (518x770) |
| distill-any-depth-l | 3.03 | 0.41 (518x770) | 0.42 (518x770) | 0.14 | 0.14 (518x770) | 0.05 (518x770) |
| distill-any-depth-s | 0.25 | 0.15 (518x770) | 0.16 (518x770) | 0.04 | 0.25 (518x770) | 0.06 (518x770) |
| lingbot-depth | 4.81 | 0.40 | 0.42 | 1.38 | 0.53 | 0.20 |
| lingbot-depth-dc | 7.54 | 0.40 | 0.43 | 1.36 | 0.53 | 0.21 |
| lotus-normal-d-v1-1 | 2.10 | 0.96 | 1.09 | 0.56 | 0.56 | 0.32 |
| lotus-normal-g-v1-1 | 10.43 | 1.07 | 1.19 | 1.15 | 0.57 | 0.32 |
| marigold-depth-v1-1 | 1.32 | 0.91 (518x770) | 1.10 (518x770) | 0.60 | 0.71 (518x770) | 0.35 (518x770) |
| marigold-normals-lcm-v0-1 | 6.02 | 0.93 | 1.12 | 2.86 | 0.60 | 0.32 |
| marigold-normals-v1-1 | 8.30 | 0.67 | 0.85 | 0.89 | 0.60 | 0.32 |
| marigold-v2-depth | 174.65 (518x770) | 37.96 (480x640) | 9.35 (518x770) | 1.76 (518x770) | 1.92 (480x640) | 1.26 (518x770) |
| metric3d-vit-large | 9.96 | 0.73 (518x770) | 0.71 (518x770) | 0.88 | 0.39 (518x770) | 0.26 (518x770) |
| midas-dpt-beit-large-512 | 5.16 | 0.40 (518x770) | 0.71 (518x770) | 1.14 | 0.17 (518x770) | 0.09 (518x770) |
| moge-2-vitb-normal | 1.26 | 0.26 (518x770) | 0.27 (518x770) | 0.24 | 0.39 (518x770) | 0.28 (518x770) |
| moge-2-vitl-normal | 7.24 | 0.41 (518x770) | 0.42 (518x770) | 0.17 | 0.35 (518x770) | 0.15 (518x770) |
| moge-2-vits-normal | 0.88 | 0.24 (518x770) | 0.26 (518x770) | 1.50 | 0.39 (518x770) | 0.31 (518x770) |
| moge-3-vitl | 10.60 | 0.66 (480x640) | 0.43 (518x770) | 2.92 | 0.69 (480x640) | 0.32 (518x770) |
| omni-dc | 9.52 | 0.68 (480x640) | 0.70 | 2.04 | 0.53 (480x640) | 0.37 |
| pointdit-b-512 | 2.57 | 0.62 (518x770) | 1.70 (518x770) | 0.11 | 0.20 (518x770) | 0.18 (518x770) |
| pointdit-l-512 | 9.47 | 0.91 (518x770) | 0.85 (518x770) | 0.12 | 0.25 (518x770) | 0.12 (518x770) |
| prompt-depth-anything-l | 4.22 | 0.39 (756x1008) | 0.42 (756x1008) | 0.63 | 0.31 (756x1008) | 0.12 (756x1008) |
| prompt-depth-anything-s | 0.38 | 0.15 (756x1008) | 0.24 (756x1008) | 0.68 | 0.35 (756x1008) | 0.16 (756x1008) |
| sapiens2-normal-0.4b | 2.97 (2048x1536) | 0.43 (1024x768) | 0.52 (1024x768) | 0.34 (2048x1536) | 0.29 (1024x768) | 0.16 (1024x768) |
| sapiens2-normal-1b | 3.88 (2048x1536) | 2.28 (1024x768) | 1.18 (1024x768) | 0.59 (2048x1536) | 0.53 (1024x768) | 0.26 (1024x768) |
| stablenormal-turbo | 6.36 | 0.82 | 1.09 | 1.13 | 0.56 | 0.32 |
| unidepth-v2-vitl14 | 3.80 | 0.39 (518x770) | 0.64 (518x770) | 0.38 | 0.37 (518x770) | 0.33 (518x770) |
| unik3d-vitl | 7.28 | 0.66 (518x770) | 0.67 (518x770) | 0.57 | 0.20 (518x770) | 0.14 (518x770) |
| video-depth-anything-metric-s | 0.39 | 0.27 (480x640) | 0.26 (480x640) | 1.83 | 0.35 (480x640) | 0.09 (480x640) |
| video-depth-anything-s | 0.40 | 0.26 (480x640) | 0.28 (480x640) | 1.84 | 0.34 (480x640) | 0.09 (480x640) |
| zipdepth-base | 0.15 | 0.16 (518x770) | 0.28 (518x770) | 0.55 | 0.39 (518x770) | 0.12 (518x770) |
| zipdepth-base-npu | 0.14 | 0.16 (518x770) | 0.28 (518x770) | 0.01 | 0.39 (518x770) | 0.12 (518x770) |
| zoedepth-nk | 8.35 | 0.40 (518x770) | 0.65 (518x770) | 1.53 | 0.52 (518x770) | 0.18 (518x770) |
| alexnet.tv_in1k | 2.51 | 0.39 | 0.60 | 0.81 | 0.09 | 0.04 |
| coatnet_0_rw_224.sw_in1k | 0.38 | 1.33 | 1.87 | 0.31 | 0.34 | 0.05 |
| coatnet_1_rw_224.sw_in1k | 0.47 | 1.37 | 2.10 | 0.15 | 0.32 | 0.05 |
| coatnet_2_rw_224.sw_in12k_ft_in1k | 0.74 | 1.40 | 1.98 | 0.31 | 0.39 | 0.06 |
| coatnet_nano_rw_224.sw_in1k | 0.28 | 1.30 | 2.00 | 0.54 | 0.33 | 0.06 |
| coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k | 0.47 | 1.40 | 2.11 | 0.02 | 0.32 | 0.05 |
| coatnet_rmlp_1_rw_224.sw_in1k | 0.47 | 1.38 | 2.11 | 0.02 | 0.32 | 0.05 |
| coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k | 0.71 | 1.44 | 2.09 | 0.02 | 0.39 | 0.06 |
| coatnet_rmlp_2_rw_224.sw_in1k | 0.71 | 1.42 | 2.18 | 0.02 | 0.39 | 0.05 |
| coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k | 0.74 (384x384) | 1.46 (384x384) | 2.04 (384x384) | 0.05 (384x384) | 0.55 (384x384) | 0.20 (384x384) |
| coatnet_rmlp_nano_rw_224.sw_in1k | 0.26 | 1.35 | 1.88 | 0.19 | 0.33 | 0.05 |
| convnext_base.fb_in1k | 0.95 | 1.43 | 1.30 | 0.01 | 0.19 | 0.02 |
| convnext_base.fb_in22k_ft_in1k | 0.89 | 1.44 | 1.30 | 0.01 | 0.19 | 0.02 |
| convnext_base.fb_in22k_ft_in1k_384 | 0.87 | 1.41 | 1.29 | 0.01 | 0.19 | 0.02 |
| convnext_large.fb_in1k | 1.89 | 1.59 | 1.49 | 0.02 | 0.18 | 0.02 |
| convnext_large.fb_in22k_ft_in1k | 1.91 | 1.61 | 1.51 | 0.01 | 0.18 | 0.02 |
| convnext_large.fb_in22k_ft_in1k_384 | 1.75 | 1.62 | 1.56 | 0.02 | 0.18 | 0.02 |
| convnext_small.fb_in1k | 0.65 | 1.36 | 1.23 | 0.01 | 0.22 | 0.02 |
| convnext_small.fb_in22k_ft_in1k | 0.52 | 1.34 | 1.23 | 0.01 | 0.21 | 0.02 |
| convnext_small.fb_in22k_ft_in1k_384 | 0.52 | 1.37 | 1.24 | 0.01 | 0.22 | 0.02 |
| convnext_tiny.fb_in1k | 0.41 | 1.30 | 1.19 | 0.49 | 0.23 | 0.02 |
| convnext_tiny.fb_in22k_ft_in1k | 0.35 | 1.28 | 1.22 | 0.01 | 0.23 | 0.02 |
| convnext_tiny.fb_in22k_ft_in1k_384 | 0.35 | 1.32 | 1.19 | 0.01 | 0.23 | 0.02 |
| convnextv2_base.fcmae_ft_in22k_in1k | 2.70 | 1.49 | 1.78 | 0.63 | 0.25 | 0.03 |
| davit_base.msft_in1k | 0.99 | 1.41 | 2.06 | 0.56 | 0.20 | 0.04 |
| davit_small.msft_in1k | 0.53 | 1.36 | 1.98 | 0.02 | 0.22 | 0.06 |
| davit_tiny.msft_in1k | 0.39 | 1.29 | 1.64 | 0.85 | 0.22 | 0.04 |
| deit_base_patch16_224.fb_in1k | 2.52 | 1.38 | 1.44 | 0.31 | 0.04 | 0.03 |
| densenet121.tv_in1k | 1.22 | 0.93 | 1.10 | 0.56 | 0.09 | 0.04 |
| dinov2_vitl14_lc | 5.80 | 1.83 | 1.94 | 0.32 | 0.05 | 0.04 |
| docling-figure-classifier-v2.5 | 0.09 | 1.64 | 1.73 | 0.01 | 0.68 | 0.04 |
| efficientformer_l1.snap_dist_in1k | 0.22 | 1.67 | 1.76 | 0.22 | 0.06 | 0.04 |
| efficientformer_l3.snap_dist_in1k | 0.37 | 1.76 | 1.86 | 0.03 | 0.06 | 0.04 |
| efficientformer_l7.snap_dist_in1k | 0.93 | 1.93 | 2.07 | 0.03 | 0.06 | 0.04 |
| efficientformerv2_l.snap_dist_in1k | 0.32 | 2.14 | 2.31 | 0.73 | 0.40 | 0.05 |
| efficientformerv2_s0.snap_dist_in1k | 0.17 | 1.76 | 1.84 | 1.76 | 0.40 | 0.04 |
| efficientformerv2_s1.snap_dist_in1k | 0.19 | 1.81 | 1.90 | 0.59 | 0.40 | 0.04 |
| efficientformerv2_s2.snap_dist_in1k | 0.24 | 1.99 | 2.10 | 0.86 | 0.40 | 0.05 |
| efficientnet_b0.tv_in1k | 1.25 | 0.81 | 0.91 | 2.86 | 0.56 | 0.07 |
| efficientnet_b4.tv_in1k | 0.41 | 1.02 | 1.14 | 1.72 | 0.78 | 0.05 |
| efficientnet_v2_s.tv_in1k | 1.48 | 0.97 | 1.07 | 0.97 | 0.41 | 0.05 |
| efficientvit_b2.r288_in1k | 1.84 | 1.83 | 1.81 | 1.89 | 0.58 | 0.04 |
| eva02_base_patch14_448.mim_in22k_ft_in22k_in1k | – | 1.42 | 1.48 | – | 0.06 | 0.04 |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 6.98 | 1.98 | 1.92 | 0.39 | 0.06 | 0.04 |
| falconsai-nsfw-vit | 2.95 | 1.36 | 1.41 | 0.27 | 0.03 | 0.03 |
| fastvit_sa24.apple_dist_in1k | 0.31 (256x256) | 1.85 (256x256) | 1.95 (256x256) | 0.03 (256x256) | 0.41 (256x256) | 0.04 (256x256) |
| fastvit_t12.apple_dist_in1k | 0.14 (256x256) | 1.68 (256x256) | 1.76 (256x256) | 0.71 (256x256) | 0.39 (256x256) | 0.04 (256x256) |
| fastvit_t8.apple_dist_in1k | 0.21 (256x256) | 1.71 (256x256) | 1.72 (256x256) | 0.98 (256x256) | 0.53 (256x256) | 0.04 (256x256) |
| focalnet_base_lrf.ms_in1k | 0.91 | 1.44 | 2.04 | 0.03 | 0.54 | 0.05 |
| focalnet_base_srf.ms_in1k | 0.89 | 1.43 | 1.98 | 0.05 | 0.41 | 0.05 |
| focalnet_small_lrf.ms_in1k | 0.54 | 1.38 | 1.94 | 0.03 | 0.56 | 0.06 |
| focalnet_small_srf.ms_in1k | 0.54 | 1.35 | 1.91 | 0.02 | 0.43 | 0.06 |
| focalnet_tiny_lrf.ms_in1k | 0.36 | 1.33 | 1.61 | 0.15 | 0.58 | 0.05 |
| focalnet_tiny_srf.ms_in1k | 0.40 | 1.29 | 1.59 | 0.45 | 0.45 | 0.05 |
| freepik-nsfw-eva02-base | – | 1.41 | 1.44 | – | 0.06 | 0.03 |
| hgnetv2_b0.ssld_stage2_ft_in1k | 0.19 | 1.61 | 1.66 | 1.36 | 0.36 | 0.04 |
| hgnetv2_b1.ssld_stage2_ft_in1k | 0.31 | 1.61 | 1.69 | 0.31 | 0.36 | 0.04 |
| hgnetv2_b2.ssld_stage2_ft_in1k | 0.23 | 1.71 | 1.78 | 0.59 | 0.39 | 0.04 |
| hgnetv2_b3.ssld_stage2_ft_in1k | 0.27 | 1.73 | 1.83 | 0.17 | 0.39 | 0.04 |
| hgnetv2_b4.ssld_stage2_ft_in1k | 0.32 | 1.64 | 1.75 | 0.30 | 0.36 | 0.04 |
| hgnetv2_b5.ssld_stage2_ft_in1k | 0.49 | 1.77 | 1.90 | 0.30 | 0.36 | 0.04 |
| hgnetv2_b6.ssld_stage2_ft_in1k | 0.86 | 1.93 | 2.08 | 0.45 | 0.36 | 0.04 |
| inception_v3.tv_in1k | 1.62 | 0.93 | 1.08 | 0.40 | 0.08 | 0.04 |
| mobilenet_v2.tv2_in1k | 1.23 | 0.74 | 0.80 | 1.65 | 0.35 | 0.04 |
| mobilenet_v3_large.tv2_in1k | 1.25 | 0.77 | 0.83 | 1.97 | 0.53 | 0.04 |
| mobilenetv1_100.ra4_e3600_r224_in1k | 1.34 | 1.48 | 1.54 | 1.50 | 0.34 | 0.04 |
| mobilenetv4_conv_medium.e500_r256_in1k | 1.56 | 1.61 | 1.69 | 2.29 | 0.50 | 0.02 |
| pplcnet-doc-ori | 0.61 | 1.60 | 1.58 | 0.63 | 0.54 | 0.03 |
| regnety_160.tv2_in1k | 3.07 | 1.34 | 1.46 | 0.48 | 0.18 | 0.04 |
| repvit_m0_9.dist_300e_in1k | 0.20 | 1.52 | 1.70 | 2.43 | 0.27 | 0.06 |
| repvit_m0_9.dist_450e_in1k | 0.19 | 1.50 | 1.60 | 0.01 | 0.27 | 0.06 |
| repvit_m1_0.dist_300e_in1k | 0.20 | 1.52 | 1.69 | 1.44 | 0.27 | 0.06 |
| repvit_m1_0.dist_450e_in1k | 0.20 | 1.51 | 1.64 | 0.01 | 0.27 | 0.06 |
| repvit_m1_1.dist_300e_in1k | 0.20 | 1.50 | 1.59 | 1.36 | 0.29 | 0.05 |
| repvit_m1_1.dist_450e_in1k | 0.21 | 1.50 | 1.63 | 0.01 | 0.27 | 0.05 |
| repvit_m1_5.dist_300e_in1k | 0.26 | 1.61 | 1.73 | 0.02 | 0.27 | 0.06 |
| repvit_m1_5.dist_450e_in1k | 0.25 | 1.63 | 1.76 | 0.02 | 0.27 | 0.06 |
| repvit_m2_3.dist_300e_in1k | 0.33 | 1.70 | 1.85 | 1.54 | 0.28 | 0.06 |
| repvit_m2_3.dist_450e_in1k | 0.34 | 1.70 | 1.81 | 0.03 | 0.28 | 0.06 |
| resnet152.tv2_in1k | 2.34 | 0.91 | 0.94 | 0.24 | 0.05 | 0.03 |
| resnet18.tv_in1k | 0.27 | 0.71 | 0.74 | 0.00 | 0.04 | 0.04 |
| resnet50.tv2_in1k | 0.51 | 0.77 | 0.80 | 0.01 | 0.06 | 0.04 |
| shufflenet_v2_x1_0.tv_in1k | 1.13 | 0.82 | 0.39 | 1.15 | 0.32 | 0.03 |
| shvit_s1.in1k | 0.31 | 1.56 | 1.63 | 0.92 | 0.45 | 0.11 |
| shvit_s2.in1k | 0.20 | 1.52 | 1.60 | 0.30 | 0.51 | 0.09 |
| shvit_s3.in1k | 0.21 | 1.59 | 1.63 | 0.57 | 0.50 | 0.09 |
| shvit_s4.in1k | 0.23 (256x256) | 1.58 (256x256) | 1.71 (256x256) | 0.31 (256x256) | 0.45 (256x256) | 0.09 (256x256) |
| squeezenet1_1.tv_in1k | 1.09 | 0.29 | 0.37 | 0.37 | 0.10 | 0.02 |
| starnet_s1.in1k | 0.18 | 1.55 | 1.61 | 0.26 | 0.22 | 0.02 |
| starnet_s2.in1k | 0.17 | 1.52 | 1.58 | 0.02 | 0.22 | 0.02 |
| starnet_s3.in1k | 0.30 | 1.55 | 1.60 | 0.01 | 0.22 | 0.02 |
| starnet_s4.in1k | 0.21 | 1.58 | 1.68 | 0.01 | 0.22 | 0.02 |
| swin_base_patch4_window7_224.ms_in22k_ft_in1k | 2.71 | 1.45 | 1.49 | 0.41 | 0.06 | 0.03 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 0.56 | 1.44 | 1.23 | 0.60 | 0.41 | 0.04 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 0.37 | 1.43 | 1.29 | 0.99 | 0.41 | 0.04 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 0.69 (384x384) | 1.80 (384x384) | 1.63 (384x384) | 0.80 (384x384) | 0.40 (384x384) | 0.03 (384x384) |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 1.46 (512x512) | 2.69 (512x512) | 2.62 (512x512) | 0.16 (512x512) | 0.39 (512x512) | 0.03 (512x512) |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 0.26 | 1.42 | 1.25 | 1.28 | 0.27 | 0.05 |
| vgg16.tv_in1k | 3.22 | 1.03 | 1.02 | 0.30 | 0.05 | 0.02 |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 2.49 | 1.43 | 1.42 | 0.28 | 0.04 | 0.03 |
| vit_so400m_patch14_siglip_378.webli_ft_in1k | 7.52 | 2.17 | 2.11 | 0.35 | 0.05 | 0.04 |
| wd-convnext-tagger-v3 | 2.92 (448x448) | 1.59 (448x448) | 1.81 (448x448) | 0.48 (448x448) | 0.19 (448x448) | 0.05 (448x448) |
| wd-eva02-large-tagger-v3 | 4.82 (448x448) | 1.81 (448x448) | 1.93 (448x448) | 0.35 (448x448) | 0.06 (448x448) | 0.04 (448x448) |
| wd-vit-large-tagger-v3 | 4.74 (448x448) | 1.77 (448x448) | 1.91 (448x448) | 0.44 (448x448) | 0.04 (448x448) | 0.04 (448x448) |
| wd-vit-tagger-v3 | 2.33 (448x448) | 1.47 (448x448) | 1.43 (448x448) | 0.32 (448x448) | 0.05 (448x448) | 0.03 (448x448) |
| bisenet-face-parsing | 0.16 | 0.17 (512x512) | 0.27 (512x512) | 0.47 | 0.25 (512x512) | 0.07 (512x512) |
| deeplabv3-r101-d8-ade20k | 1.64 (512x512) | 0.80 (512x512) | 0.76 (512x512) | 0.03 (512x512) | 0.15 (512x512) | 0.04 (512x512) |
| deeplabv3plus-r101-d8-ade20k | 4.72 (512x512) | 0.71 (512x512) | 0.70 (512x512) | 0.66 (512x512) | 0.11 (512x512) | 0.03 (512x512) |
| dinov2-b-linear-ade20k | 12.01 (512x512) | 0.17 (512x512) | 0.26 (512x512) | 0.02 (512x512) | 0.15 (512x512) | 0.04 (512x512) |
| dinov2-l-linear-ade20k | 7.86 (512x512) | 0.31 (512x512) | 0.38 (512x512) | 0.38 (512x512) | 0.09 (512x512) | 0.05 (512x512) |
| dinov2-s-linear-ade20k | 4.02 (512x512) | 0.17 (512x512) | 0.16 (512x512) | 0.30 (512x512) | 0.15 (512x512) | 0.12 (512x512) |
| eomt-l-dinov2-ade20k | 4.80 (512x512) | 3.02 (512x512) | 3.18 (512x512) | 0.54 (512x512) | 0.18 (512x512) | 0.07 (512x512) |
| eomt-l-dinov3-ade20k | 1.83 (512x512) | 2.92 (512x512) | 2.83 (512x512) | 0.07 (512x512) | 0.26 (512x512) | 0.07 (512x512) |
| fcn-r101-d8-ade20k | 4.72 (512x512) | 0.80 (512x512) | 0.69 (512x512) | 0.39 (512x512) | 0.16 (512x512) | 0.02 (512x512) |
| hrnet-w48-fcn-ade20k | 1.48 (512x512) | 0.67 (512x512) | 0.66 (512x512) | 0.08 (512x512) | 0.09 (512x512) | 0.03 (512x512) |
| mask2former-swinl-ade20k | 4.86 (512x512) | 2.84 (512x512) | 2.91 (512x512) | 0.76 (512x512) | 0.24 (512x512) | 0.18 (512x512) |
| oneformer-swinl-ade20k | 5.08 (512x512) | 2.94 (512x512) | 2.97 (512x512) | 0.81 (512x512) | 0.27 (512x512) | 0.18 (512x512) |
| pspnet-r101-d8-ade20k | 1.35 (512x512) | 0.80 (512x512) | 0.76 (512x512) | 0.09 (512x512) | 0.17 (512x512) | 0.04 (512x512) |
| sapiens-seg-0.3b-goliath | 4.92 (512x512) | 0.32 (512x512) | 0.42 (512x512) | 1.02 (512x512) | 0.29 (512x512) | 0.16 (512x512) |
| sapiens-seg-1b-goliath | 11.33 (512x512) | 0.78 (512x512) | 0.84 (512x512) | 0.57 (512x512) | 0.43 (512x512) | 0.24 (512x512) |
| sapiens2-seg-0.4b | 4.17 (2048x1536) | 0.34 (1024x768) | 0.45 (1024x768) | 0.27 (2048x1536) | 0.29 (1024x768) | 0.11 (1024x768) |
| sapiens2-seg-1b | 4.78 (2048x1536) | 54.50 (1024x768) | 7.46 (1024x768) | 0.54 (2048x1536) | 0.60 (1024x768) | 0.20 (1024x768) |
| segformer-b0-ade20k | 4.83 (512x512) | 2.47 (512x512) | 2.34 (512x512) | 2.23 (512x512) | 0.21 (512x512) | 0.06 (512x512) |
| segformer-b2-clothes | 2.80 | 2.49 (512x512) | 2.50 (512x512) | 1.23 | 0.21 (512x512) | 0.05 (512x512) |
| segformer-b5-ade20k | 1.24 (512x512) | 2.75 (512x512) | 2.82 (512x512) | 0.50 (512x512) | 0.20 (512x512) | 0.05 (512x512) |
| segformer-b5-face-parsing | 3.22 | 2.69 (512x512) | 2.73 (512x512) | 1.00 | 0.20 (512x512) | 0.05 (512x512) |
| segnext-mscan-b-ade20k | 0.37 | 0.36 (512x512) | 0.37 (512x512) | 0.19 | 0.51 (512x512) | 0.10 (512x512) |
| segnext-mscan-l-ade20k | 0.57 | 0.62 (512x512) | 0.64 (512x512) | 0.06 | 0.40 (512x512) | 0.08 (512x512) |
| segnext-mscan-s-ade20k | 0.23 | 0.26 (512x512) | 0.26 (512x512) | 0.32 | 0.62 (512x512) | 0.19 (512x512) |
| segnext-mscan-t-ade20k | 0.19 | 0.30 (512x512) | 0.25 (512x512) | 0.34 | 0.62 (512x512) | 0.21 (512x512) |
| ben2 | 2.29 | 0.30 | 0.65 | 0.93 | 0.45 | 0.14 |
| birefnet | 3.60 | 0.41 | 0.69 | 0.39 | 0.34 | 0.09 |
| birefnet-hr-matting | – | 0.41 | 0.70 | – | 0.69 | 0.23 |
| birefnet-lite | 8.04 | 0.35 | 0.29 | 1.10 | 0.37 | 0.30 |
| birefnet-matting | – | 0.28 | 0.39 | – | 0.57 | 0.13 |
| birefnet-portrait | – | 0.28 | 0.37 | – | 0.57 | 0.13 |
| inspyrenet | 6.68 | 0.60 | 0.64 | 1.49 | 0.42 | 0.26 |
| inspyrenet-fast | 5.93 | 0.61 | 0.64 | 1.33 | 0.58 | 0.45 |
| isnet | 1.58 | 0.31 | 0.64 | 0.41 | 0.16 | 0.03 |
| isnet-general-use | 1.58 | 0.31 | 0.64 | 0.41 | 0.16 | 0.03 |
| matanyone | 3.39 | 0.61 | 0.61 | 2.37 | 1.34 | 0.61 |
| rmbg-2.0 | 6.42 | 0.29 | 0.39 | 0.94 | 0.57 | 0.13 |
| u2net | 0.64 | 0.42 | 0.67 | 0.40 | 0.10 | 0.05 |
| u2net-human-seg | 0.54 | 0.43 | 0.70 | 0.38 | 0.10 | 0.04 |
| u2netp | 0.18 | 0.24 | 0.38 | 0.47 | 0.18 | 0.07 |
| vitmatte-b | 0.21 | 0.90 | 0.95 | 0.56 | 0.25 | 0.09 |
| vitmatte-s | 2.85 | 0.89 | 0.92 | 0.72 | 0.29 | 0.07 |
| anyline | 0.11 | 0.15 (1024x1024) | 0.15 (1024x1024) | 0.62 | 0.54 (1024x1024) | 0.37 (1024x1024) |
| hed | 0.24 | 0.16 (1024x1024) | 0.16 (1024x1024) | 0.06 | 0.26 (1024x1024) | 0.20 (1024x1024) |
| lineart | 0.65 | 0.15 (1024x1024) | 0.24 (1024x1024) | 0.05 | 0.27 (1024x1024) | 0.07 (1024x1024) |
| lineart-anime | 0.74 | 0.34 (1024x1024) | 0.35 (1024x1024) | 0.04 | 0.14 (1024x1024) | 0.06 (1024x1024) |
| lineart-coarse | 0.16 | 0.15 (1024x1024) | 0.16 (1024x1024) | 0.05 | 0.28 (1024x1024) | 0.07 (1024x1024) |
| mlsd | 0.21 | 0.15 (1024x1024) | 0.36 (1024x1024) | 0.06 | 0.63 (1024x1024) | 0.31 (1024x1024) |
| pidinet | 0.28 | 0.15 (1024x1024) | 0.15 (1024x1024) | 0.06 | 0.57 (1024x1024) | 0.20 (1024x1024) |
| teed | 0.13 | 0.15 (1024x1024) | 0.14 (1024x1024) | 0.08 | 0.41 (1024x1024) | 0.15 (1024x1024) |
| clipseg | 3.05 | 3.06 | 2.78 | 0.02 | 0.24 | 0.19 |
| edgetam | 0.26 | 1.51 | 1.61 | 0.03 | 0.54 | 0.10 |
| efficientvit-sam-l0 | 0.35 | 0.73 | 0.77 | 0.82 | 0.66 | 0.12 |
| efficientvit-sam-l1 | 0.31 | 0.75 | 0.83 | 0.03 | 0.64 | 0.12 |
| efficientvit-sam-l2 | 0.39 | 0.78 | 0.87 | 0.04 | 0.63 | 0.12 |
| efficientvit-sam-xl0 | 0.62 | 4.50 | 2.22 | 0.59 | 0.51 | 0.18 |
| efficientvit-sam-xl1 | 1.06 | 1.41 | 1.47 | 0.04 | 0.49 | 0.18 |
| insid3-vitl16 | 1.06 | 1.53 | 1.44 | 1.11 | 0.41 | 0.33 |
| mobile-sam | 0.21 | 0.72 | 0.91 | 1.01 | 0.38 | 0.08 |
| sam-hq-vit-b | 0.77 | 0.27 | 0.26 | 0.19 | 0.47 | 0.45 |
| sam-hq-vit-h | 3.92 | 0.51 | 0.77 | 0.32 | 0.54 | 0.40 |
| sam-hq-vit-l | 1.98 | 0.32 | 0.39 | 0.20 | 0.51 | 0.38 |
| sam-vit-b | 0.75 | 0.18 | 0.26 | 0.18 | 0.50 | 0.40 |
| sam-vit-h | 4.61 | 0.53 | 0.50 | 0.38 | 0.50 | 0.38 |
| sam-vit-l | 1.80 | 0.32 | 0.39 | 0.27 | 0.48 | 0.33 |
| sam2.1-hiera-base-plus | 0.74 | 0.27 | 0.36 | 0.14 | 0.37 | 0.11 |
| sam2.1-hiera-large | 1.95 | 0.40 | 0.66 | 0.18 | 0.31 | 0.11 |
| sam2.1-hiera-small | 0.48 | 0.28 | 0.36 | 0.14 | 0.37 | 0.12 |
| sam2.1-hiera-tiny | 0.41 | 0.28 | 0.35 | 0.15 | 0.37 | 0.12 |
| sam3 | 1.35 | 1.22 | 1.41 | 0.26 | 0.29 | 0.21 |
| sam3.1 | 2.09 | 1.14 | 1.44 | 0.26 | 0.23 | 0.24 |
| cellpose-sam | 2.13 (2048x2048) | 0.31 (383x512) | 0.31 (383x512) | 1.08 (2048x2048) | 0.59 (383x512) | 0.48 (383x512) |
| deepforest-bird | 0.35 | 0.19 | 0.18 | 0.15 | 0.41 | 0.16 |
| deepforest-tree | 0.36 | 0.19 | 0.18 | 0.16 | 0.42 | 0.19 |
| deim-l-coco | 2.34 | 0.61 | 0.63 | 0.52 | 0.65 | 0.27 |
| deim-m-coco | 2.24 | 0.37 | 0.37 | 0.58 | 0.71 | 0.33 |
| deim-n-coco | 2.39 | 0.26 | 0.65 | 0.62 | 0.94 | 0.28 |
| deim-s-coco | 2.08 | 0.27 | 0.36 | 0.53 | 0.83 | 0.34 |
| deim-x-coco | 2.63 | 0.67 | 0.65 | 0.48 | 0.60 | 0.21 |
| detr-r101-coco | 0.95 | 0.43 | 0.47 | 0.06 | 0.14 | 0.08 |
| detr-r50-coco | 2.55 | 0.31 | 0.42 | 0.83 | 0.30 | 0.11 |
| dfine-l-coco | 3.68 | 0.37 | 0.38 | 1.41 | 0.69 | 0.29 |
| dfine-l-obj2coco | – | 0.37 | 0.37 | – | 0.70 | 0.29 |
| dfine-m-coco | 3.63 | 0.26 | 0.34 | 1.55 | 0.80 | 0.32 |
| dfine-m-obj2coco | – | 0.26 | 0.35 | – | 0.81 | 0.32 |
| dfine-n-coco | 5.24 | 0.24 | 0.35 | 4.07 | 0.94 | 0.30 |
| dfine-s-coco | 2.99 | 0.26 | 0.33 | 1.44 | 0.83 | 0.33 |
| dfine-s-obj2coco | – | 0.24 | 0.33 | – | 0.83 | 0.34 |
| dfine-x-coco | 3.88 | 0.44 | 0.65 | 1.45 | 0.65 | 0.22 |
| dfine-x-obj2coco | – | 0.44 | 0.65 | – | 0.65 | 0.22 |
| faster-rcnn-r50-fpn-3x-coco | 0.73 | 0.41 | 0.28 | 0.04 | 0.44 | 0.37 |
| grounding-dino-base | 4.16 | 2.90 | 3.02 | 0.99 | 0.46 | 0.34 |
| grounding-dino-tiny | 4.06 | 3.34 (320x320) | 3.05 (320x320) | 1.18 | 0.42 (320x320) | 0.36 (320x320) |
| llmdet-base | 1.58 | 2.97 | 3.09 | 0.37 | 0.48 | 0.36 |
| llmdet-large | 1.67 | 2.99 | 3.10 | 0.99 | 0.74 | 0.38 |
| llmdet-tiny | 1.52 | 2.85 | 3.05 | 0.37 | 0.47 | 0.37 |
| lw-detr-large-coco | 3.82 | 2.50 | 2.58 | 0.72 | 0.33 | 0.30 |
| lw-detr-medium-coco | 3.91 | 2.36 | 2.41 | 0.64 | 0.32 | 0.30 |
| lw-detr-small-coco | 4.14 | 2.31 | 2.41 | 0.63 | 0.32 | 0.30 |
| lw-detr-tiny-coco | 3.80 | 2.47 | 2.75 | 0.64 | 0.32 | 0.29 |
| lw-detr-xlarge-coco | 4.72 | 2.56 | 2.65 | 0.71 | 0.34 | 0.30 |
| mask-rcnn-r50-fpn-3x-coco | 0.97 | 0.41 | 0.40 | 0.84 | 0.44 | 0.29 |
| mm-grounding-dino-base | 4.10 | 2.92 | 3.11 | 1.03 | 0.47 | 0.34 |
| mm-grounding-dino-large | 1.60 | 2.98 | 3.20 | 0.99 | 0.74 | 0.38 |
| mm-grounding-dino-tiny | 4.17 | 2.82 (320x320) | 3.08 (320x320) | 0.99 | 0.43 (320x320) | 0.37 (320x320) |
| owlv2-b16 | 8.22 | 2.61 | 2.82 | 0.74 | 0.26 | 0.24 |
| owlv2-l14 | 9.55 | 3.15 | 3.33 | 1.18 | 0.41 | 0.41 |
| rf-detr-l-coco | 1.10 | 0.18 | 0.42 | 0.02 | 0.58 | 0.26 |
| rf-detr-m-coco | 2.77 | 0.25 | 0.41 | 0.02 | 0.49 | 0.26 |
| rf-detr-n-coco | 5.93 | 0.17 | 0.40 | 0.56 | 0.57 | 0.26 |
| rf-detr-s-coco | 2.74 | 0.27 | 0.40 | 0.02 | 0.49 | 0.26 |
| rf-detr-seg-2xl-coco | 0.47 | 0.18 | 0.38 | 0.06 | 0.59 | 0.28 |
| rf-detr-seg-l-coco | 0.44 | 0.17 | 0.38 | 0.02 | 0.59 | 0.27 |
| rf-detr-seg-m-coco | 0.44 | 0.17 | 0.38 | 0.02 | 0.67 | 0.27 |
| rf-detr-seg-n-coco | 0.43 | 0.17 | 0.38 | 0.03 | 0.59 | 0.27 |
| rf-detr-seg-s-coco | 0.42 | 0.17 | 0.39 | 0.02 | 0.58 | 0.27 |
| rf-detr-seg-xl-coco | 0.61 | 0.17 | 0.38 | 0.04 | 0.58 | 0.27 |
| rtdetrv2-l-coco | 0.66 | 0.39 | 0.37 | 0.04 | 0.37 | 0.24 |
| rtdetrv2-m-coco | 0.45 | 0.28 | 0.37 | 0.02 | 0.47 | 0.25 |
| rtdetrv2-ms-coco | 0.52 | 0.37 | 0.37 | 0.06 | 0.39 | 0.25 |
| rtdetrv2-s-coco | 1.32 | 0.32 | 0.35 | 0.42 | 0.53 | 0.29 |
| rtdetrv2-x-coco | 1.13 | 0.44 | 0.67 | 0.08 | 0.33 | 0.17 |
| rtdetrv4-l-coco | 1.43 | 0.72 | 0.73 | 0.71 | 0.52 | 0.14 |
| rtdetrv4-m-coco | 1.22 | 0.67 | 0.65 | 0.85 | 0.60 | 0.23 |
| rtdetrv4-s-coco | 1.01 | 0.39 | 0.61 | 0.79 | 0.78 | 0.32 |
| rtdetrv4-x-coco | 1.95 | 1.05 | 1.08 | 0.73 | 0.49 | 0.14 |
| rtmdet-l-coco | 0.68 | 0.71 | 0.87 | 0.32 | 0.33 | 0.09 |
| rtmdet-m-coco | 0.46 | 0.40 | 0.67 | 0.31 | 0.49 | 0.11 |
| rtmdet-m-person | 0.51 | 0.27 | 0.64 | 0.03 | 0.36 | 0.11 |
| rtmdet-nano-person | 0.14 | 0.15 | 0.50 | 2.69 | 0.78 | 0.19 |
| rtmdet-s-coco | 0.27 | 0.25 | 0.52 | 0.58 | 0.51 | 0.15 |
| rtmdet-tiny-coco | 0.22 | 0.26 | 0.60 | 1.24 | 0.45 | 0.21 |
| rtmdet-x-coco | 1.00 | 0.78 | 1.03 | 0.61 | 0.30 | 0.10 |
| tatr-detection | 0.33 | 0.29 | 0.27 | 0.12 | 0.38 | 0.26 |
| tatr-structure | 0.32 | 0.28 | 0.27 | 0.14 | 0.41 | 0.29 |
| tatr-structure-v1.1 | 0.32 | 0.19 | 0.29 | 0.14 | 0.48 | 0.35 |
| yolox-l | 0.65 | 0.31 | 0.67 | 0.03 | 0.39 | 0.19 |
| yolox-m | 0.32 | 0.27 | 0.59 | 0.03 | 0.25 | 0.15 |
| yolox-s | 0.22 | 0.16 | 0.35 | 0.03 | 0.45 | 0.30 |
| yolox-tiny | 1.55 | 0.15 | 0.35 | 0.52 | 0.39 | 0.25 |
| yolox-x | 0.76 | 0.47 | 0.84 | 0.08 | 0.18 | 0.13 |
| parseq | 0.53 (32x128) | 0.27 (32x128) | 0.35 (32x128) | 1.04 (32x128) | 0.46 (32x128) | 0.43 (32x128) |
| parseq-tiny | 0.34 (32x128) | 0.25 (32x128) | 0.36 (32x128) | 0.95 (32x128) | 0.47 (32x128) | 0.42 (32x128) |
| ppocrv5-mobile | 1.51 | 0.16 | 0.61 | 1.82 | 2.67 | 0.24 |
| ppocrv5-server | 2.07 | 0.39 | 0.63 | 2.03 | 1.48 | 0.19 |
| ppocrv6-medium | 1.16 | 0.37 | 0.62 | 1.09 | 2.36 | 0.18 |
| ppocrv6-small | 0.87 | 0.15 | 0.35 | 1.16 | 2.32 | 0.19 |
| ppocrv6-tiny | 0.93 | 0.15 | 0.25 | 1.19 | 2.54 | 0.14 |
| florence-2-base | 0.87 | 2.96 | 3.04 | 1.59 | 1.22 | 0.39 |
| florence-2-base-ft | – | 2.94 | 3.00 | – | 1.08 | 0.38 |
| florence-2-large | – | 3.19 | 3.21 | – | 1.14 | 0.43 |
| florence-2-large-ft | – | 3.18 | 3.22 | – | 1.14 | 0.44 |
| dwpose-l | 0.50 | 0.30 | 0.68 | 1.14 | 1.20 | 0.16 |
| dwpose-l-384 | 0.42 | 0.29 | 0.67 | 0.42 | 0.46 | 0.15 |
| dwpose-m | 0.26 | 0.17 | 0.37 | 0.60 | 0.55 | 0.19 |
| dwpose-s | 0.19 | 0.16 | 0.36 | 0.47 | 0.58 | 0.21 |
| dwpose-t | 0.16 | 0.16 | 0.26 | 0.33 | 0.59 | 0.22 |
| gem-x-body | – | 4.34 (360x640) | 4.55 (360x640) | – | 0.30 (360x640) | 0.15 (360x640) |
| gnm-head | – | 1.79 (512x512) | 1.68 (512x512) | – | 0.11 (512x512) | 0.12 (512x512) |
| gnm-landmarks-l | – | 1.57 (512x512) | 1.63 (512x512) | – | 0.10 (512x512) | 0.10 (512x512) |
| gnm-landmarks-s | – | 0.26 (512x512) | 0.34 (512x512) | – | 0.63 (512x512) | 0.22 (512x512) |
| hrnet-w32 | 0.45 | 0.28 | 0.78 | 0.38 | 0.28 | 0.21 |
| hrnet-w32-384 | 0.42 | 0.29 | 0.77 | 0.23 | 0.29 | 0.22 |
| hrnet-w48 | 0.72 | 0.44 | 0.99 | 0.23 | 0.20 | 0.12 |
| hrnet-w48-384 | 0.53 | 0.42 | 0.99 | 0.24 | 0.21 | 0.13 |
| mediapipe-face-landmarker | 0.04 | 0.15 (256x256) | – | 0.01 | 0.58 (256x256) | – |
| mediapipe-hand-landmarker | 0.04 | 0.15 (640x960) | – | 0.03 | 0.50 (640x960) | – |
| nlf-l | 2.49 | 0.73 (360x640) | 1.23 (360x640) | 0.23 | 0.41 (360x640) | 0.08 (360x640) |
| retinaface-mobilenet0.25 | 0.13 | 0.59 | 0.66 | 1.37 | 0.36 | 0.04 |
| retinaface-resnet50 | 0.43 | 0.67 | 0.73 | 0.31 | 0.07 | 0.04 |
| rf-detr-keypoint-preview | 1.49 | 0.17 | 0.39 | 0.08 | 0.58 | 0.31 |
| rtmo-l | 0.55 | 0.43 | 0.70 | 0.06 | 0.16 | 0.21 |
| rtmo-m | 0.37 | 0.29 | 0.63 | 0.08 | 0.27 | 0.24 |
| rtmo-s | 0.27 | 0.18 | 0.62 | 0.08 | 0.39 | 0.30 |
| rtmo-t | 0.26 | 0.17 | 0.35 | 0.32 | 0.41 | 0.34 |
| rtmpose-l | 0.38 | 0.28 | 0.65 | 0.18 | 0.46 | 0.15 |
| rtmpose-l-384 | 0.58 | 0.29 | 0.65 | 0.17 | 0.46 | 0.15 |
| rtmpose-l-halpe26 | 0.37 | 0.30 | 0.65 | 0.45 | 0.46 | 0.16 |
| rtmpose-l-halpe26-384 | 0.41 | 0.30 | 0.65 | 0.38 | 0.46 | 0.15 |
| rtmpose-m | 0.23 | 0.17 | 0.35 | 0.16 | 0.54 | 0.18 |
| rtmpose-m-384 | 0.23 | 0.17 | 0.36 | 0.35 | 0.55 | 0.20 |
| rtmpose-m-ap10k | 0.23 | 0.17 | 0.35 | 0.19 | 0.54 | 0.18 |
| rtmpose-m-face6 | 0.29 | 0.19 | 0.35 | 0.20 | 0.55 | 0.18 |
| rtmpose-m-halpe26 | 0.25 | 0.17 | 0.35 | 0.45 | 0.54 | 0.18 |
| rtmpose-m-halpe26-384 | 0.26 | 0.17 | 0.34 | 0.34 | 0.54 | 0.18 |
| rtmpose-m-hand5 | 0.23 | 0.18 | 0.34 | 0.22 | 0.54 | 0.18 |
| rtmpose-s | 0.16 | 0.15 | 0.26 | 0.16 | 0.57 | 0.22 |
| rtmpose-s-face6 | 0.31 | 0.16 | 0.34 | 0.35 | 0.58 | 0.21 |
| rtmpose-s-halpe26 | 0.19 | 0.16 | 0.33 | 0.61 | 0.57 | 0.22 |
| rtmpose-t | 0.13 | 0.15 | 0.25 | 0.15 | 0.59 | 0.22 |
| rtmpose-t-face6 | 0.18 | 0.16 | 0.24 | 0.34 | 0.59 | 0.22 |
| rtmpose-t-halpe26 | 0.18 | 0.16 | 0.23 | 0.71 | 0.59 | 0.22 |
| rtmpose-x-halpe26-384 | 0.89 | 0.44 | 0.81 | 0.94 | 0.39 | 0.08 |
| rtmw-l | 0.76 | 0.37 | 0.72 | 0.63 | 0.80 | 0.13 |
| rtmw-l-384 | 0.75 | 0.36 | 0.73 | 0.56 | 0.94 | 0.13 |
| rtmw-m | 0.54 | 0.29 | 0.64 | 1.21 | 0.82 | 0.15 |
| rtmw-x | 1.23 | 0.69 | 1.05 | 0.64 | 0.59 | 0.08 |
| rtmw-x-384 | 1.05 | 0.73 | 1.07 | 0.42 | 0.75 | 0.09 |
| sam-3d-body-dinov3-h | 11.89 (512x512) | 1.15 (512x512) | 1.53 (512x512) | 2.01 (512x512) | 0.48 (512x512) | 0.37 (512x512) |
| sapiens2-pose-0.4b | – | 0.43 (335x500) | 0.43 (335x500) | – | 0.51 (335x500) | 0.25 (335x500) |
| sapiens2-pose-1b | – | 1.71 (335x500) | 1.22 (335x500) | – | 0.68 (335x500) | 0.32 (335x500) |
| vitpose-base | 0.16 | 0.17 | 0.26 | 0.33 | 0.42 | 0.26 |
| vitpose-base-simple | 0.15 | 0.16 | 0.17 | 0.17 | 0.49 | 0.38 |
| vitpose-plus-base | 0.19 | 0.17 | 0.25 | 0.12 | 0.41 | 0.25 |
| vitpose-plus-huge | 0.65 | 1.04 | 0.51 | 0.25 | 0.43 | 0.34 |
| vitpose-plus-large | 0.41 | 0.32 | 0.41 | 0.17 | 0.40 | 0.28 |
| vitpose-plus-small | 0.15 | 0.15 | 0.17 | 0.12 | 0.41 | 0.32 |
| yunet-n | 0.49 | 0.58 | 0.62 | 0.48 | 0.20 | 0.05 |
| yunet-s | 0.19 | 0.58 | 0.61 | 0.01 | 0.20 | 0.05 |
| bioclip | 1.21 | 1.58 | 1.60 | 0.06 | 0.03 | 0.02 |
| bioclip-2 | 3.29 | 1.66 | 1.72 | 0.07 | 0.03 | 0.03 |
| c-radio-v3-b | – | 1.20 | 1.34 | 0.14 | 0.07 | 0.06 |
| c-radio-v3-g | – | 1.84 | 1.74 | 0.17 | 0.07 | 0.07 |
| c-radio-v3-h | – | 1.57 | 1.52 | 0.16 | 0.06 | 0.07 |
| c-radio-v3-l | – | 1.39 | 1.39 | 0.15 | 0.08 | 0.06 |
| c-radio-v4-h | 5.55 | 1.63 | 1.56 | 0.20 | 0.06 | 0.06 |
| c-radio-v4-so400m | 3.42 | 1.50 | 1.48 | 0.20 | 0.06 | 0.06 |
| clip-b16-laion2b | 13.69 | 1.28 | 1.31 | 0.16 | 0.02 | 0.02 |
| clip-b16-openai | 16.66 | 1.29 | 1.34 | 0.09 | 0.03 | 0.02 |
| clip-h14-378-dfn5b | 78.39 | 1.56 | 1.70 | 0.18 | 0.07 | 0.04 |
| clip-h14-dfn5b | 79.37 | 1.60 | 1.99 | 0.18 | 0.07 | 0.04 |
| clip-h14-laion2b | 78.69 | 1.60 | 1.60 | 0.18 | 0.06 | 0.05 |
| clip-l14-336-openai | 30.98 | 1.38 | 1.45 | 0.17 | 0.07 | 0.04 |
| clip-l14-datacompxl | 39.60 | 1.42 | 1.42 | 0.17 | 0.05 | 0.05 |
| clip-l14-dfn2b | 39.79 | 1.41 | 1.46 | 0.17 | 0.07 | 0.04 |
| clip-l14-laion2b | 39.40 | 1.40 | 1.45 | 0.17 | 0.05 | 0.05 |
| clip-l14-openai | 41.72 | 1.39 | 1.51 | 0.07 | 0.07 | 0.04 |
| convnext_base.fb_in22k | 0.90 | 1.34 | 1.35 | 0.02 | 0.18 | 0.03 |
| convnext_large.fb_in22k | 2.17 | 1.54 | 1.55 | 0.02 | 0.18 | 0.03 |
| convnext_small.fb_in22k | 0.65 | 1.28 | 1.25 | 0.01 | 0.20 | 0.03 |
| convnext_tiny.fb_in22k | 0.40 | 1.22 | 1.22 | 0.28 | 0.22 | 0.03 |
| dinov2-vitb14 | 1.51 | 0.81 | 0.86 | 0.01 | 0.08 | 0.05 |
| dinov2-vitb14-reg | 1.71 | 0.80 | 0.87 | 0.04 | 0.08 | 0.05 |
| dinov2-vitg14 | 19.29 | 1.28 | 1.52 | 0.05 | 0.11 | 0.06 |
| dinov2-vitg14-reg | 14.67 | 3.89 | 1.30 | 0.09 | 0.37 | 0.06 |
| dinov2-vitl14 | 7.06 | 1.00 | 1.08 | 0.01 | 0.08 | 0.08 |
| dinov2-vitl14-reg | 4.60 | 1.01 | 1.08 | 0.07 | 0.08 | 0.08 |
| dinov2-vits14 | 0.41 | 0.76 | 0.81 | 0.17 | 0.08 | 0.07 |
| dinov2-vits14-reg | 1.32 | 0.75 | 0.82 | 0.11 | 0.08 | 0.07 |
| dinov3-convnext-base | 0.42 | 0.18 | 0.17 | 0.01 | 0.32 | 0.06 |
| dinov3-convnext-large | 1.64 | 0.23 | 0.30 | 0.02 | 0.33 | 0.06 |
| dinov3-convnext-small | 0.27 | 0.16 | 0.16 | 0.01 | 0.32 | 0.06 |
| dinov3-convnext-tiny | 0.43 | 0.16 | 0.15 | 1.03 | 0.32 | 0.06 |
| dinov3-vitb16 | 0.68 | 0.18 | 0.18 | 0.01 | 0.21 | 0.09 |
| dinov3-vith16plus | 5.95 | 0.82 | 1.07 | 0.05 | 0.08 | 0.08 |
| dinov3-vitl16 | 2.37 | 0.39 | 0.45 | 0.02 | 0.19 | 0.09 |
| dinov3-vits16 | 0.48 | 0.16 | 0.17 | 0.95 | 0.21 | 0.10 |
| pe-core-b16-224 | 14.55 | 1.30 | 1.36 | 0.19 | 0.06 | 0.04 |
| pe-core-g14-448 | 232.98 | 2.25 | 3.19 | 0.28 | 0.14 | 0.10 |
| pe-core-l14-336 | 41.39 | 1.43 | 1.45 | 0.20 | 0.12 | 0.09 |
| pe-core-s16-384 | 5.70 | 1.20 | 1.25 | 0.18 | 0.08 | 0.07 |
| pe-core-t16-384 | 3.20 | 1.26 | 1.61 | 0.19 | 0.10 | 0.09 |
| pe-spatial-b16-512 | 13.65 | 1.27 | 1.31 | 0.16 | 0.04 | 0.04 |
| pe-spatial-g14-448 | 227.90 | 2.70 | 2.32 | 0.36 | 0.13 | 0.08 |
| pe-spatial-l14-448 | 44.48 | 1.43 | 1.41 | 0.17 | 0.10 | 0.08 |
| pe-spatial-s16-512 | 5.40 | 1.20 | 1.25 | 0.16 | 0.07 | 0.06 |
| pe-spatial-t16-512 | 3.09 | 1.20 | 1.19 | 0.16 | 0.09 | 0.08 |
| siglip2-b16-256 | 14.20 | 1.31 | 1.31 | 0.18 | 0.03 | 0.03 |
| siglip2-b16-512 | 14.17 | 1.28 | 1.34 | 0.18 | 0.03 | 0.03 |
| siglip2-g16-256 | 140.56 | 1.84 | 2.22 | 0.22 | 0.08 | 0.08 |
| siglip2-g16-384 | 139.99 | 1.87 | 2.01 | 0.22 | 0.08 | 0.08 |
| siglip2-l16-256 | 40.91 | 1.39 | 1.52 | 0.19 | 0.07 | 0.07 |
| siglip2-l16-512 | 41.54 | 1.40 | 1.42 | 0.18 | 0.07 | 0.07 |
| siglip2-so400m14-224 | 54.40 | 1.47 | 1.54 | 0.20 | 0.07 | 0.07 |
| siglip2-so400m14-378 | 54.79 | 1.46 | 1.53 | 0.20 | 0.07 | 0.07 |
| siglip2-so400m16-256 | 54.53 | 1.44 | 1.85 | 0.20 | 0.08 | 0.07 |
| siglip2-so400m16-512 | 54.67 | 1.51 | 1.56 | 0.20 | 0.08 | 0.08 |
| tipsv2-b14 | 0.90 | 0.80 | 0.85 | 0.07 | 0.07 | 0.04 |
| tipsv2-l14 | 3.10 | 0.99 | 1.18 | 0.02 | 0.07 | 0.07 |
| vjepa2-vitg-fpc64-256 | 1.25 | 1.14 | 1.13 | 0.26 | 0.06 | 0.09 |
| vjepa2-vitl-fpc64-256 | 1.37 | 0.45 | 0.36 | 0.29 | 0.18 | 0.07 |
| bioclip-2-text | 2.95 | 2.57 | 4.29 | 0.03 | 0.16 | 0.12 |
| bioclip-text | 1.48 | 2.44 | 2.71 | 0.03 | 0.15 | 0.12 |
| boq-dinov2 | 1.22 | 0.31 | 0.37 | 0.04 | 0.16 | 0.06 |
| clip-b16-openai-text | 0.27 | 2.83 | 3.02 | 0.04 | 0.18 | 0.10 |
| clip-b32-openai-text | 0.31 | 2.59 | 2.88 | 0.04 | 0.17 | 0.12 |
| clip-l14-openai-text | 0.45 | 2.73 | 3.00 | 0.08 | 0.17 | 0.10 |
| lvface-b | 1.52 | 0.18 | 0.43 | 0.02 | 0.25 | 0.07 |
| lvface-l | 3.17 | 0.23 | 0.44 | 0.02 | 0.24 | 0.07 |
| lvface-s | 0.96 | 0.18 | 0.41 | 0.01 | 0.24 | 0.07 |
| lvface-t | 0.26 | 0.16 | 0.38 | 0.02 | 0.26 | 0.07 |
| megaloc | 2.49 | 0.48 | 0.56 | 0.56 | 0.42 | 0.29 |
| siglip2-b16-256-text | 1.79 | 3.29 | 3.36 | 0.46 | 0.12 | 0.11 |
| siglip2-l16-256-text | 2.14 | 3.74 | 3.85 | 0.03 | 0.12 | 0.11 |
| anycalib-pinhole | 4.09 | 0.62 (480x640) | 0.73 | 0.58 | 0.51 (480x640) | 0.08 |
| geocalib-pinhole | 1.80 | 0.37 | 0.34 | 0.84 | 1.16 | 0.44 |
| anysplat | 8.38 | 1.44 (336x518) | 1.54 (336x518) | 2.21 | 0.87 (336x518) | 0.55 (336x518) |
| da3-base-multiview | – | 0.87 (336x518) | 0.95 (336x518) | – | 0.47 (336x518) | 0.38 (336x518) |
| da3-giant-1.1-multiview | – | 1.89 (336x518) | 1.45 (336x518) | – | 0.94 (336x518) | 0.58 (336x518) |
| da3-large-1.1-multiview | – | 1.19 (336x518) | 1.10 (336x518) | – | 0.57 (336x518) | 0.44 (336x518) |
| da3-small-multiview | – | 0.82 (336x518) | 0.93 (336x518) | – | 0.45 (336x518) | 0.38 (336x518) |
| depthsplat-small-dl3dv | – | 0.36 (336x518) | 0.60 (336x518) | – | 1.27 (336x518) | 0.64 (336x518) |
| depthsplat-small-re10k | 5.02 | 0.36 (336x518) | 0.36 (336x518) | 2.04 | 0.81 (336x518) | 0.76 (336x518) |
| lingbot-map | 74.27 | 1.68 (480x640) | 1.92 (480x640) | 6.47 | 1.00 (480x640) | 0.54 (480x640) |
| loopmap | 35.00 | 1.73 | 1.64 | 3.38 | 2.84 | 1.44 |
| mapanything-apache | 8.95 | 0.90 (336x518) | 1.27 (336x518) | 2.85 | 1.07 (336x518) | 0.59 (336x518) |
| mvsanywhere | 13.85 | 0.87 (448x672) | 0.68 (448x672) | 1.57 | 0.46 (448x672) | 0.44 (448x672) |
| mvsplat-re10k | 5.62 | 0.24 (336x518) | 0.35 (336x518) | 3.53 | 0.95 (336x518) | 0.77 (336x518) |
| patchmatchnet | 2.72 | 0.15 (1536x1024) | 0.26 (1536x1024) | 0.85 | 0.76 (1536x1024) | 0.34 (1536x1024) |
| pi3 | 10.93 | 3.11 (336x518) | 1.43 (336x518) | 1.56 | 1.23 (336x518) | 0.71 (336x518) |
| pi3x | 34.94 | 1.58 | 1.74 | 3.27 | 1.77 | 0.95 |
| resplat-base-re10k | 5.22 | 0.39 (480x640) | 0.66 (480x640) | 3.69 | 2.39 (480x640) | 1.29 (480x640) |
| resplat-small-dl3dv | 3.18 | 0.37 (256x448) | 0.63 (480x640) | 2.67 | 1.53 (256x448) | 0.77 (480x640) |
| triposr | 11.06 (512x512) | 0.35 (512x512) | 0.42 (512x512) | 3.25 (512x512) | 0.82 (512x512) | 0.45 (512x512) |
| vggt-1b | 24.52 | 1.61 (336x518) | 1.73 (336x518) | 2.34 | 0.88 (336x518) | 0.47 (336x518) |
| vggt-omega-1b-512 | 24.25 | 1.51 (336x518) | 2.10 (336x518) | 1.28 | 0.91 (336x518) | 0.59 (336x518) |
| flowformer-small-chairs | 0.16 (375x1242) | 1.21 (375x1242) | 1.25 (375x1242) | 0.37 (375x1242) | 0.61 (375x1242) | 0.30 (375x1242) |
| flowformer-small-sintel | 0.15 (375x1242) | 1.21 (375x1242) | 1.25 (375x1242) | 0.30 (375x1242) | 0.60 (375x1242) | 0.30 (375x1242) |
| flowformer-small-things | 0.15 (375x1242) | 1.20 (375x1242) | 1.25 (375x1242) | 0.30 (375x1242) | 0.61 (375x1242) | 0.30 (375x1242) |
| flowseek-t | 0.87 | 0.37 (375x1242) | 0.61 (375x1242) | 0.63 | 0.41 (375x1242) | 0.13 (375x1242) |
| flowseek-t-things | 0.78 | 0.36 (375x1242) | 0.60 (375x1242) | 0.46 | 0.41 (375x1242) | 0.13 (375x1242) |
| flowseek-t-things-notartan | 0.81 | 0.39 (375x1242) | 0.60 (375x1242) | 0.46 | 0.41 (375x1242) | 0.13 (375x1242) |
| gmflow-scale1-mixdata | 0.13 | 0.15 (375x1242) | 0.23 (375x1242) | 0.76 | 0.51 (375x1242) | 0.20 (375x1242) |
| gmflow-scale1-things | 0.14 | 0.15 (375x1242) | 0.24 | 0.94 | 0.51 (375x1242) | 0.25 |
| gmflow-scale2-mixdata | 0.13 | 0.15 (375x1242) | 0.24 (375x1242) | 1.62 | 0.61 (375x1242) | 0.23 (375x1242) |
| gmflow-scale2-regrefine6-kitti | 0.15 | 0.15 (375x1242) | 0.24 (375x1242) | 2.20 | 0.79 (375x1242) | 0.26 (375x1242) |
| gmflow-scale2-regrefine6-mixdata | 0.14 | 0.15 (375x1242) | 0.24 (375x1242) | 2.20 | 0.79 (375x1242) | 0.26 (375x1242) |
| gmflow-scale2-regrefine6-sintelft | 0.15 | 0.15 (375x1242) | 0.23 (375x1242) | 2.37 | 0.79 (375x1242) | 0.26 (375x1242) |
| gmflow-scale2-regrefine6-things | 0.15 | 0.15 (375x1242) | 0.23 | 2.19 | 0.79 (375x1242) | 0.48 |
| gmflow-scale2-sintel | 0.13 | 0.15 (375x1242) | 0.24 (375x1242) | 1.62 | 0.62 (375x1242) | 0.23 (375x1242) |
| gmflow-scale2-things | 0.14 | 0.15 (375x1242) | 0.23 (375x1242) | 1.61 | 0.64 (375x1242) | 0.23 (375x1242) |
| megaflow | 9.56 | 1.98 (375x1242) | 2.03 (375x1242) | 6.77 | 0.53 (375x1242) | 0.17 (375x1242) |
| memflow | 0.16 | 0.16 (375x1242) | 0.34 (375x1242) | 3.82 | 1.12 (375x1242) | 0.11 (375x1242) |
| memflow-kitti | 0.14 | 0.15 (375x1242) | 0.34 (375x1242) | 3.06 | 1.11 (375x1242) | 0.11 (375x1242) |
| memflow-sintel | 0.14 | 0.15 (375x1242) | 0.34 (375x1242) | 3.06 | 1.11 (375x1242) | 0.11 (375x1242) |
| memfof | 2.06 | 0.43 (375x1242) | 0.42 (375x1242) | 1.29 | 0.36 (375x1242) | 0.10 (375x1242) |
| memfof-kitti | 2.59 (375x1242) | 0.43 (375x1242) | 0.42 (375x1242) | 0.96 (375x1242) | 0.59 (375x1242) | 0.20 (375x1242) |
| memfof-sintel | 1.30 (375x1242) | 0.46 (375x1242) | 0.42 (375x1242) | 0.90 (375x1242) | 0.60 (375x1242) | 0.20 (375x1242) |
| memfof-spring | 1.12 | 0.43 | 0.43 | 1.04 | 0.62 | 0.22 |
| neuflow-v2 | 0.20 | 0.15 (375x1242) | 0.17 (375x1242) | 0.22 | 0.42 (375x1242) | 0.19 (375x1242) |
| neuflow-v2-sintel | 0.17 | 0.17 (375x1242) | 0.16 (375x1242) | 0.08 | 0.42 (375x1242) | 0.19 (375x1242) |
| neuflow-v2-things | 0.17 | 0.16 (375x1242) | 0.25 (375x1242) | 0.08 | 0.42 (375x1242) | 0.19 (375x1242) |
| raft-large | 0.14 | 0.15 (375x1242) | 0.16 (375x1242) | 0.76 | 0.43 (375x1242) | 0.04 (375x1242) |
| raft-large-kitti | 0.14 | 0.15 (375x1242) | 0.16 (375x1242) | 0.58 | 0.43 (375x1242) | 0.04 (375x1242) |
| raft-large-things | 0.13 | 0.15 (375x1242) | 0.15 (375x1242) | 0.58 | 0.43 (375x1242) | 0.04 (375x1242) |
| raft-small | 0.09 | 0.15 (375x1242) | 0.15 (375x1242) | 0.43 | 0.43 (375x1242) | 0.04 (375x1242) |
| recover-cx | 3.28 | 0.28 (375x1242) | 0.44 (375x1242) | 0.74 | 0.34 (375x1242) | 0.04 (375x1242) |
| recover-mn | 2.03 | 0.16 (375x1242) | 0.41 (375x1242) | 0.53 | 1.06 (375x1242) | 0.06 (375x1242) |
| recover-rn | 2.44 | 0.16 (375x1242) | 0.45 (375x1242) | 0.51 | 0.40 (375x1242) | 0.04 (375x1242) |
| sea-raft-m | 0.53 | 0.17 (375x1242) | 0.25 (375x1242) | 0.37 | 0.50 (375x1242) | 0.03 (375x1242) |
| sea-raft-m-kitti | 0.67 | 0.16 (375x1242) | 0.25 (375x1242) | 0.37 | 0.49 (375x1242) | 0.03 (375x1242) |
| sea-raft-m-spring | 0.57 | 0.16 (375x1242) | 0.25 (375x1242) | 0.06 | 0.48 (375x1242) | 0.03 (375x1242) |
| sea-raft-m-things | 0.55 | 0.17 (375x1242) | 0.26 (375x1242) | 0.37 | 0.49 (375x1242) | 0.03 (375x1242) |
| sea-raft-s | 0.30 | 0.15 (375x1242) | 0.16 (375x1242) | 0.30 | 0.48 (375x1242) | 0.03 (375x1242) |
| sea-raft-s-kitti | 0.30 | 0.15 (375x1242) | 0.16 (375x1242) | 0.30 | 0.48 (375x1242) | 0.03 (375x1242) |
| sea-raft-s-spring | 0.31 | 0.15 (375x1242) | 0.16 (375x1242) | 0.04 | 0.48 (375x1242) | 0.03 (375x1242) |
| waft-a1 | 5.87 | 0.28 (375x1242) | 0.62 (375x1242) | 3.41 | 0.26 (375x1242) | 0.08 (375x1242) |
| waft-a1-kitti | 4.06 | 0.28 (375x1242) | 0.62 (375x1242) | 2.87 | 0.26 (375x1242) | 0.08 (375x1242) |
| waft-a1-sintel | 2.93 | 0.28 (375x1242) | 0.62 (375x1242) | 2.87 | 0.26 (375x1242) | 0.08 (375x1242) |
| aliked-flexglue | 4.50 | 0.41 | 0.68 | 1.66 | 0.74 | 0.36 |
| aliked-lightglue | 1.49 | 0.15 | 0.36 | 0.73 | 0.78 | 0.40 |
| dedode-v2-b | 3.73 | 0.34 | 0.60 | 1.10 | 0.65 | 0.39 |
| dedode-v2-g | 6.36 | 0.72 | 0.68 | 1.51 | 0.75 | 0.44 |
| disk-lightglue | 1.43 | 0.16 | 0.33 | 0.64 | 0.69 | 0.30 |
| loftr-indoor | 1.49 | 0.16 | 0.34 | 0.69 | 0.71 | 0.39 |
| loftr-outdoor | 0.35 | 0.16 | 0.33 | 0.24 | 0.73 | 0.38 |
| loma-b | 8.07 | 0.85 | 0.91 | 0.78 | 0.72 | 0.41 |
| loma-b128 | 3.71 | 0.35 | 0.59 | 0.90 | 0.80 | 0.36 |
| loma-b64 | 3.58 | 0.36 | 0.59 | 0.90 | 0.78 | 0.35 |
| loma-g | 9.92 | 0.96 | 1.00 | 0.86 | 0.72 | 0.41 |
| loma-l | 8.24 | 0.91 | 0.92 | 0.79 | 0.69 | 0.43 |
| loma-r | 8.02 | 0.93 | 0.90 | 0.78 | 0.71 | 0.41 |
| romav1 | 6.28 | 0.72 | 0.70 | 2.57 | 0.82 | 0.46 |
| romav2 | 5.45 | 1.16 | 1.36 | 2.09 | 0.93 | 0.30 |
| xfeat | 1.51 | 0.14 | 0.25 | 0.63 | 0.62 | 0.48 |
| xfeat-lighterglue | 1.46 | 0.15 | 0.24 | 0.69 | 0.69 | 0.55 |
| alltracker | 1.68 | 0.17 | 0.28 | 1.31 | 0.93 | 0.34 |
| alltracker-tiny | 1.22 | 0.15 | 0.25 | 1.40 | 0.78 | 0.32 |
| bootstapir | 0.60 | 0.30 | 0.28 | 0.90 | 0.72 | 0.30 |
| cotracker3-offline | 0.65 | 0.32 | 0.28 | 0.87 | 0.41 | 0.29 |
| cotracker3-online | 0.54 | 0.27 | 0.27 | 0.54 | 0.41 | 0.29 |
| locotrack-b | 0.14 (8x480x854) | 0.15 | 0.35 | 0.77 (8x480x854) | 0.66 | 0.27 |
| locotrack-s | 0.11 (8x480x854) | 0.16 | 0.32 | 0.78 (8x480x854) | 0.62 | 0.26 |
| tapir | 0.35 | 0.17 | 0.28 | 0.83 | 0.75 | 0.29 |
| tapnext | 16.92 | 0.87 | 0.96 | 2.17 | 0.71 | 0.34 |
| tapnext-pp | 4.83 | 0.44 | 0.69 | 1.80 | 0.70 | 0.31 |
| track-on-r | 0.88 | 0.27 | 0.61 | 2.91 | 1.69 | 0.55 |
| track-on2 | 3.77 | 0.26 | 0.62 | 3.63 | 1.71 | 0.56 |
| ema-vfi | 2.69 | 0.67 (480x854) | 0.65 (480x854) | 0.50 | 0.40 (480x854) | 0.13 (480x854) |
| ema-vfi-small | 0.36 | 0.26 (480x854) | 0.36 (480x854) | 0.18 | 0.40 (480x854) | 0.14 (480x854) |
| ema-vfi-small-t | 1.05 | 0.27 (480x854) | 0.35 (480x854) | 0.17 | 0.40 (480x854) | 0.14 (480x854) |
| ema-vfi-t | 2.77 | 0.64 (480x854) | 0.65 (480x854) | 0.49 | 0.39 (480x854) | 0.12 (480x854) |
| film | 0.29 | 0.32 (480x854) | 0.33 (480x854) | 0.95 | 0.25 (480x854) | 0.07 (480x854) |
| gimm-vfi-r | 2.05 (480x854) | 0.27 (480x854) | 0.67 (480x854) | 1.34 (480x854) | 0.90 (480x854) | 0.33 (480x854) |
| gimm-vfi-r-p | 2.96 (480x854) | 0.26 (480x854) | 0.59 (480x854) | 1.44 (480x854) | 0.88 (480x854) | 0.33 (480x854) |
| rife-4.25 | 1.42 | 0.15 | 0.24 | 0.27 | 0.29 | 0.05 |
| rife-4.25-lite | 0.18 | 0.15 | 0.16 | 0.12 | 0.30 | 0.12 |
| rife-4.26 | 0.18 | 0.15 | 0.16 | 0.05 | 0.28 | 0.11 |
| big-lama | 0.52 | 0.40 | 0.36 | 0.33 | 0.46 | 0.10 |
| codeformer | 1.24 | 0.40 | 0.73 | 0.41 | 0.26 | 0.14 |
| dat-2-x4 | 2.04 | 0.61 | 0.71 | 5.52 | 1.31 | 0.47 |
| dat-light-x4 | 3.48 | 0.36 | 0.66 | 2.72 | 0.61 | 0.21 |
| dat-x4 | 2.20 | 0.61 | 0.71 | 6.13 | 1.49 | 0.52 |
| drct-l-x4 | 2.09 | 0.65 (256x256) | 0.77 | 15.38 | 0.41 (256x256) | 0.75 |
| drct-x4 | 1.88 | 0.48 | 0.63 | 8.66 | 0.85 | 0.41 |
| gfpgan-v1.4 | 0.86 | 0.83 | 0.57 | 0.33 | 0.21 | 0.05 |
| hat-s-x4 | 3.14 | 0.61 (256x256) | 0.66 | 4.41 | 0.40 (256x256) | 0.34 |
| hat-x4 | 1.75 | 0.64 (256x256) | 0.66 | 5.42 | 0.52 (256x256) | 0.48 |
| nafnet-gopro | 1.50 | 0.31 | 0.39 | 0.39 | 0.26 | 0.04 |
| nafnet-sidd | 1.16 | 0.44 | 0.43 | 0.29 | 0.25 | 0.05 |
| real-hat-gan-x4 | 1.96 | 0.60 (256x256) | 0.66 | 5.41 | 0.51 (256x256) | 0.47 |
| realesr-animevideov3 | – | 0.14 | 0.15 | – | 0.11 | 0.10 |
| realesr-general-wdn-x4v3 | – | 0.15 | 0.14 | – | 0.13 | 0.09 |
| realesr-general-x4v3 | 0.16 | 0.15 | 0.16 | 0.20 | 0.13 | 0.09 |
| realesrgan-x2plus | 1.54 | 0.25 | 0.51 | 0.42 | 0.14 | 0.07 |
| realesrgan-x4plus | 1.62 | 0.25 | 0.52 | 1.64 | 0.52 | 0.19 |
| realesrgan-x4plus-anime-6b | 1.30 | 0.15 | 0.29 | 0.50 | 0.27 | 0.08 |
| realplksr-nomoswebphoto-x4 | 0.21 | 0.17 | 0.25 | 0.76 | 0.41 | 0.21 |
| restormer-deblur | 0.36 | 0.27 | 0.36 | 0.90 | 0.62 | 0.12 |
| restormer-derain | 0.34 | 0.27 | 0.35 | 0.90 | 0.62 | 0.12 |
| restormer-sidd | 0.34 | 0.26 | 0.34 | 0.89 | 0.65 | 0.12 |
| seedvr2-3b | 96.20 | 3.52 | 3.77 | 13.89 | 2.34 | 1.06 |
| seedvr2-7b | – | 30.80 | 8.08 | – | 2.94 | 1.54 |
| span-x2 | 0.23 | 0.34 | 0.36 | 0.32 | 0.10 | 0.06 |
| span-x4 | 0.45 | 0.50 | 1.07 | 0.58 | 0.14 | 0.11 |
| swin2sr-x2 | 1.81 | 0.35 | 0.64 | 4.12 | 1.15 | 0.31 |
| swin2sr-x4 | 1.63 | 0.34 | 0.62 | 3.58 | 1.16 | 0.31 |
| swin2sr-x4-real | 1.89 | 0.34 | 0.71 | 3.75 | 1.17 | 0.31 |
| swinir-l-x4-real | 2.15 | 0.64 | 0.71 | 5.95 | 1.17 | 0.53 |
| swinir-m-x2 | 2.95 | 0.34 | 0.66 | 4.49 | 0.80 | 0.25 |
| swinir-m-x4 | 2.07 | 0.36 | 0.65 | 3.27 | 0.82 | 0.27 |
| swinir-m-x4-real | 2.06 | 0.35 | 0.68 | 3.33 | 0.84 | 0.27 |
| uvdoc | 0.28 | 0.16 | 0.26 | 0.38 | 0.23 | 0.09 |
| nnfoundation-cnn | 1.18 | 0.72 | 1.06 | 0.69 | 0.46 | 0.31 |
| nnfoundation-vit | 9.54 (192x192) | 1.00 (192x192) | 7.22 (192x192) | 2.37 (192x192) | 1.80 (192x192) | 1.07 (192x192) |
| nninteractive | 3.23 | 0.36 | 0.84 | 1.04 | 0.46 | 0.48 |
| totalsegmentator-total | 0.27 | 0.76 | 0.84 | 8.54 | 1.99 | 0.88 |
| totalsegmentator-total-3mm | 0.05 | 1.14 | 1.15 | 2.64 | 0.26 | 0.15 |
| totalsegmentator-total-6mm | 0.29 | 1.35 | 1.20 | 3.53 | 0.25 | 0.14 |
| totalsegmentator-v3-total | 0.07 | 1.35 | 0.98 | 8.59 | 2.29 | 1.55 |
| totalsegmentator-v3-total-3mm | 0.05 | 1.33 | 1.19 | 2.51 | 0.32 | 0.18 |
| totalsegmentator-v3-total-6mm | 0.05 | 1.39 | 1.19 | 2.99 | 0.25 | 0.16 |
| totalsegmentator-v3-total-single | 0.35 | 0.41 | 0.52 | 7.11 | 2.67 | 1.75 |
| totalsegmentator-v3-total-small | 0.05 | 1.17 | 0.96 | 7.76 | 3.55 | 1.73 |
| totalsegmentator-v3-total-small-3mm | 0.05 | 1.28 | 1.26 | 2.80 | 0.34 | 0.18 |
<!-- tables:end -->

## torch.compile and TensorRT

Portable with `model.compile()` (Inductor, default mode) and the fp16 TensorRT engine of the portable model
(`export_tensorrt`), one variant per family at the task's standard size, next to portable and `kernels`
([export](export.md) has the methods). The compile time is the cold first call (empty Inductor cache); the engine
runs `module()` on synthetic inputs of the shape the timed call gives the network (classifier crop, all views of a
scene; "only" marks engines of part of the call) and its memory is the engine's device memory plus torch's peak (the engine allocates outside torch; `unknown` = the engine's memory was not recorded). Rows measured by
`tools/speed_check.py run --modes compile tensorrt`; a failure is shown as `fails: reason`.

<!-- compile:begin (tools/gen_docs.py, from docs/data/speed_compile.jsonl) -->
| model | input | time: portable | compile | TensorRT (fp16 unless shown) | kernels | preparation: compile (cold first call) | ONNX + engine build | peak MiB (alloc / reserved): portable | compile | kernels | TensorRT (engine + torch) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| aanet-plus-sceneflow | 994x1482 | 148 ms | 143 ms | 202 ms | 45.3 ms | 89.3 s | 145 s | 1139 / 1276 | 3020 / 3716 | 637 / 760 | 1786 / 1834 |
| aanet-sceneflow | 994x1482 | 115 ms | 91.8 ms | 91.2 ms | 37.7 ms | 79.9 s | 211 s | 843 / 962 | 754 / 928 | 534 / 662 | 602 / 620 |
| bridgedepth-rvc-pretrain | 994x1482 | 426 ms | 337 ms | public API unavailable | 237 ms | 118 s | – | 2715 / 3006 | 2329 / 2360 | 1354 / 1546 | – |
| bridgedepth-rvc-pretrain | 375x1242 | 112 ms | – | 284 ms, fp32 engine (DINOv2 and DPT monocular branch with eager stereo inference) | 61.6 ms | – | 50.0 s | 1822 / 1924 | – | 946 / 1026 | 2410 / 2588 |
| bridgedepth-sf | 994x1482 | 421 ms | 325 ms | public API unavailable | 225 ms | 111 s | – | 2664 / 2936 | 2280 / 2308 | 1328 / 1442 | – |
| bridgedepth-sf | 375x1242 | 109 ms | – | 284 ms, fp32 engine (DINOv2 and DPT monocular branch with eager stereo inference) | 58.4 ms | – | 54.1 s | 1770 / 1872 | – | 920 / 1000 | 2358 / 2508 |
| c-fast-foundationstereo | 994x1482 | 330 ms | 339 ms | 451 ms | 100 ms | 75.4 s | 240 s | 2142 / 2496 | 1649 / 1792 | 1120 / 1238 | 1425 / 1462 |
| c-foundationstereo-s | 994x1482 | 3305 ms | 2773 ms | 2229 ms | 927 ms | 626 s | 444 s | 3255 / 4254 | 7298 / 7624 | 2205 / 2506 | 10027 / 10108 |
| cas-gwcnet-c-sceneflow | 994x1482 | 326 ms | 295 ms | public API unavailable | 99.0 ms | 61.7 s | – | 1704 / 2188 | 2098 / 2448 | 1180 / 1430 | – |
| cas-gwcnet-gc-sceneflow | 994x1482 | 438 ms | 383 ms | public API unavailable | 119 ms | 63.7 s | – | 2111 / 2248 | 6592 / 6670 | 1260 / 1432 | – |
| cfnet-sceneflow | 994x1482 | 368 ms | 249 ms | 171 ms | 91.8 ms | 53.0 s | 139 s | 1819 / 2276 | 1026 / 1398 | 796 / 1056 | 1357 / 1410 |
| crestereo-eth3d | 994x1482 | 725 ms | 398 ms | 298 ms | 204 ms | 120 s | 224 s | 810 / 946 | 695 / 748 | 641 / 710 | 703 / 740 |
| defom-stereo-vitl-sceneflow | 994x1482 | 1438 ms | 1002 ms | public API unavailable | 539 ms | 122 s | – | 3144 / 3514 | 3021 / 3292 | 2267 / 2674 | – |
| defom-stereo-vitl-sceneflow | 375x1242 | 384 ms | – | 1151 ms, bf16 engine (whole graph at fixed 375 x 1242) | 149 ms | – | 168 s | 2318 / 2596 | – | 1234 / 1402 | 1782 / 1790 |
| dlnr-middlebury | 994x1482 | 398 ms | 303 ms | 241 ms | 180 ms | 67.9 s | 156 s | 1543 / 3020 | 1343 / 1692 | 860 / 984 | 1455 / 1546 |
| dlnr-sceneflow | 994x1482 | 398 ms | 301 ms | 241 ms | 180 ms | 69.0 s | 161 s | 1551 / 3140 | 1343 / 1672 | 860 / 984 | 1711 / 1784 |
| fast-acvnet-generalization | 994x1482 | 53.2 ms | 36.4 ms | 36.1 ms | 20.6 ms | 41.9 s | 68.4 s | 685 / 796 | 549 / 678 | 536 / 636 | 573 / 624 |
| fast-acvnet-kitti12 | 994x1482 | 53.2 ms | 36.2 ms | 36.2 ms | 20.6 ms | 42.0 s | 68.7 s | 685 / 796 | 549 / 678 | 536 / 636 | 573 / 624 |
| fast-acvnet-kitti15 | 994x1482 | 53.2 ms | 36.5 ms | 36.2 ms | 20.6 ms | 42.2 s | 70.3 s | 685 / 796 | 549 / 678 | 536 / 636 | 573 / 624 |
| fast-acvnet-plus-generalization | 994x1482 | 63.8 ms | 42.0 ms | 40.8 ms | 19.3 ms | 40.9 s | 74.1 s | 683 / 776 | 549 / 830 | 533 / 658 | 1127 / 1178 |
| fast-acvnet-plus-kitti12 | 994x1482 | 63.9 ms | 42.1 ms | 40.6 ms | 19.3 ms | 41.9 s | 71.9 s | 683 / 776 | 549 / 830 | 533 / 658 | 1127 / 1178 |
| fast-acvnet-plus-kitti15 | 994x1482 | 63.9 ms | 42.1 ms | 40.7 ms | 19.3 ms | 39.5 s | 73.9 s | 683 / 776 | 549 / 830 | 533 / 658 | 1127 / 1178 |
| fast-acvnet-plus-sceneflow | 994x1482 | 63.9 ms | 41.9 ms | 40.9 ms | 19.4 ms | 40.6 s | 72.8 s | 683 / 776 | 549 / 830 | 533 / 658 | 1127 / 1178 |
| fast-acvnet-sceneflow | 994x1482 | 53.2 ms | 36.2 ms | 36.7 ms | 20.6 ms | 41.8 s | 71.3 s | 685 / 796 | 584 / 698 | 536 / 636 | 563 / 576 |
| fast-foundationstereo | 994x1482 | 330 ms | 339 ms | 156 ms | 100 ms | 78.4 s | 157 s | 2142 / 2496 | 1613 / 1752 | 1120 / 1238 | 1342 / 1398 |
| foundationstereo-vit-l | 994x1482 | 2988 ms | 2501 ms | 1513 ms | 1261 ms | 226 s | 611 s | 2451 / 2758 | 3453 / 3954 | 2357 / 2802 | 4253 / 4322 |
| foundationstereo-vit-s | 994x1482 | 2511 ms | 2044 ms | 1196 ms | 992 ms | 212 s | 545 s | 1834 / 2170 | 2822 / 3646 | 1672 / 1892 | 2794 / 2872 |
| great-igev-eth3d | 994x1482 | 1086 ms | 829 ms | 940 ms | 332 ms | 224 s | 685 s | 1399 / 1598 | 2831 / 3362 | 1129 / 1296 | 6151 / 6172 |
| great-igev-kitti | 994x1482 | 1086 ms | 830 ms | 942 ms | 332 ms | 225 s | 687 s | 1399 / 1598 | 2831 / 3362 | 1129 / 1296 | 6155 / 6234 |
| great-igev-middlebury | 994x1482 | 1788 ms | 1676 ms | fails: unsupported: the engine builds, but its execution context needs 16.4 GB of activation memory at 994x1482 (more than the 16 GB GPU) | 456 ms | 326 s | – | 1602 / 1740 | 5228 / 5720 | 1475 / 1636 | – |
| great-igev-middlebury | 375x1242 | 494 ms | – | 3697 ms, fp32 engine (MobileNetV2 feature pyramid with eager stereo inference) | 139 ms | – | 13.1 s | 1157 / 1280 | – | 1057 / 1136 | 2388 / 4022 |
| great-igev-sceneflow | 994x1482 | 1086 ms | 830 ms | 944 ms | 333 ms | 224 s | 675 s | 1399 / 1598 | 2831 / 3362 | 1129 / 1296 | 6155 / 6234 |
| gwcnet-g-sceneflow | 994x1482 | 335 ms | 417 ms | 275 ms | 77.2 ms | 52.6 s | 66.0 s | 1620 / 1920 | 1527 / 1864 | 1025 / 1302 | 3634 / 3648 |
| gwcnet-gc-sceneflow | 994x1482 | 344 ms | 420 ms | 669 ms | 82.4 ms | 83.8 s | 117 s | 1824 / 2122 | 1774 / 2246 | 1229 / 1502 | 2732 / 2786 |
| hitnet-eth3d | 994x1482 | 68.0 ms | 27.7 ms | 31.1 ms | 15.4 ms | 39.1 s | 136 s | 866 / 1088 | 719 / 728 | 623 / 770 | 912 / 920 |
| hitnet-middlebury-d400 | 994x1482 | 177 ms | 71.5 ms | 74.9 ms | 37.5 ms | 55.4 s | 166 s | 1701 / 2134 | 1296 / 1332 | 1207 / 1496 | 1985 / 2014 |
| igev-plusplus-eth3d | 994x1482 | 1069 ms | 716 ms | 494 ms | 332 ms | 159 s | 425 s | 1583 / 1836 | 952 / 1074 | 921 / 1112 | 3765 / 3786 |
| igev-plusplus-kitti12 | 994x1482 | 1069 ms | 718 ms | 494 ms | 333 ms | 158 s | 422 s | 1583 / 1836 | 917 / 1054 | 921 / 1112 | 3821 / 3900 |
| igev-plusplus-kitti15 | 994x1482 | 1069 ms | 718 ms | 494 ms | 333 ms | 159 s | 425 s | 1583 / 1836 | 917 / 1052 | 921 / 1114 | 3821 / 3900 |
| igev-plusplus-middlebury | 994x1482 | 1069 ms | 718 ms | 494 ms | 333 ms | 157 s | 436 s | 1583 / 1836 | 917 / 1054 | 921 / 1112 | 3821 / 3900 |
| igev-plusplus-sceneflow | 994x1482 | 1069 ms | 718 ms | 495 ms | 333 ms | 158 s | 426 s | 1583 / 1836 | 917 / 1054 | 921 / 1112 | 3821 / 3900 |
| igev-stereo-eth3d | 994x1482 | 765 ms | 527 ms | 339 ms | 255 ms | 111 s | 213 s | 1234 / 1452 | 807 / 1052 | 829 / 1068 | 1350 / 1370 |
| igev-stereo-kitti12 | 994x1482 | 765 ms | 527 ms | 340 ms | 255 ms | 112 s | 215 s | 1234 / 1452 | 771 / 1012 | 829 / 1068 | 1313 / 1372 |
| igev-stereo-kitti15 | 994x1482 | 765 ms | 527 ms | 340 ms | 255 ms | 110 s | 214 s | 1234 / 1452 | 771 / 1012 | 829 / 1068 | 1315 / 1374 |
| igev-stereo-middlebury | 994x1482 | 765 ms | 527 ms | 338 ms | 254 ms | 110 s | 214 s | 1234 / 1452 | 771 / 1012 | 829 / 1068 | 1317 / 1376 |
| igev-stereo-sceneflow | 994x1482 | 765 ms | 527 ms | 340 ms | 255 ms | 111 s | 216 s | 1234 / 1452 | 771 / 1012 | 829 / 1068 | 1317 / 1376 |
| las2-h | 994x1482 | 113 ms | 75.0 ms | public API unavailable | 32.4 ms | 37.5 s | – | 1002 / 1046 | 579 / 724 | 525 / 580 | – |
| las2-h | 375x1242 | 35.6 ms | – | 17.5 ms (whole graph at fixed 375 x 1242) | 9.90 ms | – | 100 s | 365 / 390 | – | 209 / 266 | 300 / 308 |
| las2-l | 994x1482 | 75.8 ms | 46.6 ms | 23.4 ms | 20.2 ms | 30.5 s | 97.5 s | 637 / 674 | 385 / 432 | 290 / 362 | 393 / 424 |
| las2-m | 994x1482 | 37.4 ms | 28.6 ms | 13.2 ms | 10.9 ms | 24.0 s | 98.3 s | 573 / 622 | 252 / 300 | 221 / 298 | 343 / 386 |
| las2-s | 994x1482 | 27.9 ms | 23.7 ms | 10.3 ms | 8.51 ms | 22.4 s | 86.9 s | 557 / 606 | 238 / 264 | 213 / 282 | 258 / 304 |
| mocha-v1-sceneflow | 994x1482 | 1057 ms | 735 ms | 447 ms | 382 ms | 154 s | 371 s | 1630 / 1888 | 1129 / 1268 | 1355 / 1462 | 1466 / 1590 |
| mocha-v2-sceneflow | 994x1482 | 1034 ms | 713 ms | 437 ms | 378 ms | 148 s | 361 s | 1629 / 1848 | 1122 / 1308 | 1355 / 1486 | 1400 / 1486 |
| monster-mix-all | 994x1482 | 1586 ms | 1098 ms | 674 ms | 579 ms | 105 s | 391 s | 1926 / 2132 | 2081 / 2272 | 1805 / 1940 | 2898 / 2960 |
| monster-plusplus-mix-all | 994x1482 | 1636 ms | 1126 ms | 697 ms | 587 ms | 109 s | 416 s | 2181 / 2394 | 2328 / 2532 | 1814 / 2140 | 3489 / 3552 |
| monster-sceneflow | 994x1482 | 1586 ms | 1096 ms | 671 ms | 579 ms | 103 s | 384 s | 1926 / 2132 | 2081 / 2272 | 1805 / 1940 | 2865 / 2928 |
| nmrf-sceneflow | 994x1482 | 208 ms | 161 ms | 184 ms | 122 ms | 84.8 s | 142 s | 1201 / 1290 | 854 / 1104 | 771 / 846 | 1027 / 1134 |
| psmnet-sceneflow | 994x1482 | 309 ms | 440 ms | 669 ms | 84.2 ms | 60.0 s | 88.9 s | 1912 / 2312 | 1760 / 2082 | 1744 / 1862 | 1611 / 1630 |
| raft-stereo-eth3d | 994x1482 | 745 ms | 506 ms | 333 ms | 272 ms | 99.9 s | 132 s | 1388 / 1516 | 815 / 988 | 736 / 758 | 952 / 972 |
| raft-stereo-middlebury | 994x1482 | 745 ms | 506 ms | 334 ms | 272 ms | 100 s | 132 s | 1388 / 1516 | 780 / 988 | 736 / 758 | 1012 / 1090 |
| raft-stereo-sceneflow | 994x1482 | 745 ms | 507 ms | 333 ms | 272 ms | 100 s | 132 s | 1388 / 1516 | 780 / 988 | 736 / 758 | 1014 / 1092 |
| rt-monster-plusplus-mix-all | 994x1482 | 93.2 ms | 77.0 ms | 44.1 ms | 36.3 ms | 69.4 s | 150 s | 1018 / 1098 | 2750 / 2942 | 832 / 940 | 1139 / 1210 |
| s2m2-l | 994x1482 | 966 ms | 650 ms | 497 ms | 342 ms | 144 s | 374 s | 3587 / 3856 | 3169 / 3514 | 1123 / 1348 | 2910 / 2982 |
| s2m2-m | 994x1482 | 634 ms | 420 ms | 285 ms | 203 ms | 126 s | 305 s | 2546 / 2788 | 2197 / 2572 | 789 / 968 | 1958 / 2002 |
| s2m2-s | 994x1482 | 316 ms | 186 ms | 137 ms | 94.9 ms | 95.9 s | 363 s | 1691 / 1970 | 1579 / 1710 | 662 / 848 | 1186 / 1240 |
| s2m2-xl | 994x1482 | 1727 ms | 1298 ms | 753 ms | 645 ms | 153 s | 408 s | 5761 / 5994 | 5594 / 6014 | 1764 / 1960 | 5283 / 5338 |
| selective-igev-eth3d-finetune | 994x1482 | 996 ms | 691 ms | 461 ms | 297 ms | 126 s | 256 s | 1227 / 1448 | 919 / 1088 | 822 / 1072 | 1279 / 1316 |
| selective-igev-eth3d-train | 994x1482 | 998 ms | 691 ms | 462 ms | 298 ms | 127 s | 260 s | 1235 / 1448 | 915 / 1028 | 830 / 1072 | 1278 / 1334 |
| selective-igev-kitti12 | 994x1482 | 998 ms | 691 ms | 462 ms | 298 ms | 125 s | 255 s | 1235 / 1448 | 915 / 1028 | 830 / 1072 | 1278 / 1334 |
| selective-igev-kitti15 | 994x1482 | 998 ms | 691 ms | 462 ms | 298 ms | 127 s | 256 s | 1235 / 1448 | 915 / 1028 | 830 / 1072 | 1278 / 1334 |
| selective-igev-middlebury-finetune | 994x1482 | 998 ms | 692 ms | 462 ms | 298 ms | 127 s | 258 s | 1235 / 1448 | 915 / 1028 | 830 / 1072 | 1280 / 1316 |
| selective-igev-middlebury-train | 994x1482 | 998 ms | 692 ms | 462 ms | 298 ms | 128 s | 256 s | 1235 / 1448 | 915 / 1028 | 830 / 1072 | 1278 / 1334 |
| selective-igev-sceneflow | 994x1482 | 998 ms | 692 ms | 463 ms | 298 ms | 127 s | 255 s | 1235 / 1448 | 915 / 1028 | 830 / 1072 | 1278 / 1334 |
| waft-stereo-b | 994x1482 | 1089 ms | 571 ms | public API unavailable | 225 ms | 104 s | – | 2712 / 2974 | 3908 / 3936 | 1297 / 1492 | – |
| waft-stereo-b | 384x1248 | 363 ms | – | 1209 ms, fp32 engine (standalone build) | – | – | 107 s | 1528 / 1826 | – | – | 1447 / 1454 |
| waft-stereo-s | 994x1482 | 649 ms | 357 ms | 170 ms | 152 ms | 95.1 s | 152 s | 1464 / 1642 | 2024 / 2058 | 833 / 920 | 1061 / 1114 |
| any2full-b | 994x1482 | 27.2 ms | 24.2 ms | 15.8 ms | 14.4 ms | 97.0 s | 64.4 s | 538 / 596 | 442 / 496 | 461 / 536 | 731 / 794 |
| any2full-l | 994x1482 | 68.5 ms | 63.8 ms | 40.2 ms | 37.4 ms | 33.9 s | 79.0 s | 1178 / 1270 | 987 / 1092 | 984 / 1048 | 1860 / 1928 |
| any2full-s | 994x1482 | 12.7 ms | 9.88 ms | 6.72 ms | 5.94 ms | 26.4 s | 59.0 s | 274 / 312 | 223 / 294 | 231 / 292 | 366 / 398 |
| da3-giant-1.1 | 994x1482 | 68.6 ms | 64.3 ms | 37.2 ms | 37.4 ms | 47.2 s | 84.1 s | 2481 / 2546 | 2487 / 2528 | 2467 / 2528 | 4795 / 4842 |
| da3-large-1.1 | 994x1482 | 26.8 ms | 26.5 ms | 13.8 ms | 14.0 ms | 45.4 s | 62.6 s | 835 / 886 | 841 / 868 | 824 / 888 | 1562 / 1622 |
| da3metric-large | 994x1482 | 23.8 ms | 21.2 ms | 14.4 ms | 13.4 ms | 26.6 s | 58.2 s | 784 / 848 | 792 / 828 | 776 / 808 | 1465 / 1502 |
| da3mono-large | 994x1482 | 23.8 ms | 21.2 ms | 14.4 ms | 13.5 ms | 25.0 s | 52.3 s | 784 / 848 | 792 / 828 | 778 / 808 | 1463 / 1520 |
| da3nested-giant-large-1.1 | 994x1482 | 91.6 ms | 85.4 ms | 51.9 ms | 50.7 ms | 60.0 s | 154 s | 3118 / 3174 | 3124 / 3194 | 3112 / 3178 | 6152 / 6226 |
| depth-anything-v2-b | 994x1482 | 18.8 ms | 17.0 ms | 10.9 ms | 9.87 ms | 14.2 s | 32.7 s | 445 / 514 | 340 / 394 | 311 / 332 | 539 / 596 |
| depth-anything-v2-l | 994x1482 | 55.2 ms | 51.7 ms | 32.4 ms | 30.4 ms | 20.6 s | 43.5 s | 1022 / 1092 | 850 / 952 | 834 / 850 | 1579 / 1634 |
| depth-anything-v2-metric-hypersim-b | 994x1482 | 18.9 ms | 17.0 ms | 10.8 ms | 9.99 ms | 16.0 s | 32.0 s | 441 / 494 | 340 / 394 | 307 / 332 | 539 / 614 |
| depth-anything-v2-metric-hypersim-l | 994x1482 | 55.1 ms | 51.3 ms | 32.3 ms | 30.5 ms | 20.2 s | 43.5 s | 1017 / 1092 | 850 / 910 | 830 / 850 | 1579 / 1634 |
| depth-anything-v2-metric-hypersim-s | 994x1482 | 7.79 ms | 6.67 ms | 4.47 ms | 3.99 ms | 15.8 s | 29.8 s | 240 / 288 | 201 / 224 | 147 / 184 | 305 / 348 |
| depth-anything-v2-metric-vkitti-b | 994x1482 | 18.9 ms | 17.0 ms | 10.9 ms | 9.99 ms | 15.9 s | 32.0 s | 441 / 494 | 340 / 394 | 307 / 332 | 539 / 614 |
| depth-anything-v2-metric-vkitti-l | 994x1482 | 55.1 ms | 51.3 ms | 32.4 ms | 30.5 ms | 20.1 s | 43.4 s | 1017 / 1092 | 850 / 910 | 830 / 850 | 1579 / 1634 |
| depth-anything-v2-metric-vkitti-s | 994x1482 | 7.79 ms | 6.68 ms | 4.47 ms | 4.00 ms | 15.8 s | 29.9 s | 240 / 288 | 201 / 224 | 147 / 184 | 305 / 348 |
| depth-anything-v2-s | 994x1482 | 7.71 ms | 6.65 ms | 4.46 ms | 3.89 ms | 15.7 s | 29.9 s | 244 / 288 | 201 / 224 | 151 / 184 | 273 / 308 |
| depth-pro | 994x1482 | 525 ms | 488 ms | 299 ms | 277 ms | 39.2 s | 163 s | 3036 / 3298 | 3053 / 3198 | 2213 / 2318 | 4816 / 4882 |
| depthfm-v1 | 994x1482 | 4901 ms | 3947 ms | 2235 ms | 2166 ms | 102 s | 608 s | 4893 / 5950 | 9240 / 10292 | 3689 / 4252 | 12696 / 12746 |
| depthfm-v1 | 480x640 | 907 ms | – | 353 ms (fixed-shape exported depth network) | – | – | – | 4430 / 7296 | – | – | 3479 / 3494 |
| distill-any-depth-b | 994x1482 | 18.9 ms | 17.0 ms | 10.8 ms | 9.96 ms | 16.2 s | 33.0 s | 441 / 494 | 340 / 394 | 307 / 332 | 539 / 614 |
| distill-any-depth-l | 994x1482 | 55.1 ms | 51.6 ms | 32.4 ms | 30.4 ms | 20.1 s | 42.5 s | 1017 / 1092 | 850 / 910 | 830 / 850 | 1579 / 1634 |
| distill-any-depth-s | 994x1482 | 7.79 ms | 6.67 ms | 4.46 ms | 3.98 ms | 15.9 s | 29.9 s | 240 / 288 | 201 / 224 | 147 / 184 | 305 / 348 |
| lingbot-depth | 994x1482 | 279 ms | 251 ms | 188 ms | 159 ms | 28.0 s | 65.5 s | 1503 / 1652 | 1381 / 1572 | 1125 / 1170 | 1821 / 1876 |
| lingbot-depth-dc | 994x1482 | 279 ms | 252 ms | 188 ms | 159 ms | 32.4 s | 67.3 s | 1503 / 1652 | 1381 / 1572 | 1125 / 1170 | 1821 / 1876 |
| lotus-normal-d-v1-1 | 994x1482 | 269 ms | 222 ms | 107 ms | 105 ms | 63.9 s | 183 s | 2632 / 2938 | 2344 / 2416 | 2322 / 2548 | 4215 / 4242 |
| lotus-normal-g-v1-1 | 994x1482 | 269 ms | 222 ms | 107 ms | 105 ms | 63.4 s | 183 s | 2632 / 2938 | 2344 / 2416 | 2322 / 2548 | 4213 / 4240 |
| marigold-depth-v1-1 | 994x1482 | 411 ms | 342 ms | 172 ms | 172 ms | 127 s | 285 s | 2680 / 3000 | 2341 / 2418 | 2373 / 2700 | 4263 / 4318 |
| marigold-normals-lcm-v0-1 | 994x1482 | 273 ms | 223 ms | 109 ms | 109 ms | 64.5 s | 182 s | 2646 / 2940 | 2348 / 2436 | 2220 / 2408 | 4220 / 4250 |
| marigold-v2-depth | 994x1482 | 4768 ms | 4599 ms | public API unavailable | 2684 ms | 141 s | – | 1408 / 1698 | 1959 / 2120 | 1408 / 1678 | – |
| marigold-v2-depth | 480x640 | 1170 ms | – | 1156 ms, bf16 engine (VAE encoder and decoder with eager streamed NF4 transformer) | – | – | 137 s | 716 / 816 | – | – | 2042 / 2198 |
| metric3d-vit-large | 994x1482 | 165 ms | 149 ms | 91.4 ms | 87.1 ms | 54.7 s | 96.6 s | 1135 / 1190 | 1126 / 1148 | 1107 / 1162 | 1867 / 1952 |
| midas-dpt-beit-large-512 | 994x1482 | 61.1 ms | 58.8 ms | 52.2 ms | 26.7 ms | 32.6 s | 53.5 s | 956 / 1078 | 1088 / 1116 | 920 / 998 | 1514 / 1592 |
| moge-2-vitb-normal | 994x1482 | 74.3 ms | 60.9 ms | 35.5 ms | 34.1 ms | 133 s | 127 s | 681 / 774 | 972 / 1172 | 636 / 708 | 1044 / 1092 |
| moge-2-vitl-normal | 994x1482 | 137 ms | 124 ms | 75.6 ms | 68.5 ms | 152 s | 173 s | 1130 / 1292 | 1411 / 1634 | 1079 / 1130 | 1882 / 1936 |
| moge-2-vits-normal | 994x1482 | 56.2 ms | 43.9 ms | 24.5 ms | 23.5 ms | 124 s | 131 s | 530 / 612 | 836 / 992 | 492 / 588 | 768 / 852 |
| moge-3-vitl | 994x1482 | 323 ms | 311 ms | 1015 ms, fp32 engine (standalone FP32 DINOv2 encoder only) | 128 ms | 136 s | 33.1 s | 1315 / 1404 | 1500 / 1724 | 1150 / 1262 | 4590 / 5382 |
| moge-3-vitl | 480x640 | 353 ms | – | fails: unsupported: torch.export stops at a data-dependent grid size in the sparse level selection (moge/sparse.py:142, GuardOnDataDependentSymNode) | – | – | – | 1316 / 1402 | – | – | – |
| omni-dc | 994x1482 | 396 ms | 411 ms | 915 ms, fp32 engine (standalone FP32 Depth Anything V2 network only) | 156 ms | 137 s | 39.5 s | 2670 / 2940 | 4201 / 5932 | 2095 / 2284 | 5034 / 6260 |
| omni-dc | 480x640 | 135 ms | – | fails: unsupported: torch.export stops at the data-dependent convergence test of the iterative solver (omni_dc/net.py:626, if bool(st.done), GuardOnDataDependentSymNode) | – | – | – | 1334 / 1442 | – | – | – |
| pointdit-b-512 | 994x1482 | 29.1 ms | 23.7 ms | 15.5 ms | 18.7 ms | 33.6 s | 86.5 s | 444 / 504 | 465 / 524 | 446 / 548 | 795 / 898 |
| pointdit-l-512 | 994x1482 | 90.6 ms | 76.0 ms | 49.1 ms | 45.7 ms | 57.3 s | 150 s | 1297 / 1366 | 1316 / 1430 | 1282 / 1448 | 2474 / 2626 |
| prompt-depth-anything-l | 756x1008 | 126 ms | 117 ms | 75.3 ms | 68.1 ms | 21.2 s | 52.5 s | 1122 / 1188 | 968 / 1148 | 989 / 1026 | 1649 / 1714 |
| prompt-depth-anything-l | 994x1482 | 111 ms | 104 ms (single-image call, CUDA tensor input) | 67.9 ms (single-image engine) | 60.6 ms | 23.4 s | 55.6 s | 1082 / 1168 | 950 / 1108 | 976 / 1008 | 1631 / 1714 |
| prompt-depth-anything-s | 756x1008 | 18.7 ms | 16.3 ms | 10.5 ms | 9.66 ms | 14.7 s | 46.6 s | 317 / 342 | 260 / 322 | 188 / 242 | 368 / 410 |
| prompt-depth-anything-s | 994x1482 | 16.4 ms | 14.0 ms (single-image call, CUDA tensor input) | 9.84 ms (single-image engine) | 8.23 ms | 20.4 s | 40.0 s | 300 / 342 | 254 / 302 | 192 / 242 | 336 / 376 |
| sapiens2-normal-0.4b | 1024x768 | 152 ms | 127 ms | 280 ms | 77.2 ms | 26.0 s | 65.7 s | 1491 / 1620 | 1322 / 1360 | 1270 / 1460 | 2324 / 2360 |
| sapiens2-normal-0.4b | 2048x1536 | 153 ms | 127 ms | 285 ms | 78.0 ms | 27.4 s | 65.8 s | 1518 / 1700 | 1349 / 1500 | 1297 / 1520 | 2421 / 2436 |
| sapiens2-normal-1b | 1024x768 | 370 ms | 318 ms | 394 ms | 189 ms | 38.2 s | 120 s | 3563 / 3704 | 3394 / 3524 | 3343 / 3546 | 6444 / 6492 |
| sapiens2-normal-1b | 2048x1536 | 371 ms | 318 ms | 399 ms | 191 ms | 38.7 s | 124 s | 3590 / 3784 | 3421 / 3544 | 3370 / 3586 | 6541 / 6568 |
| stablenormal-turbo | 994x1482 | 273 ms | 238 ms | 118 ms | 109 ms | 76.3 s | 198 s | 3356 / 3592 | 3019 / 3106 | 2886 / 3070 | 5587 / 5626 |
| unidepth-v2-vitl14 | 994x1482 | 100 ms | 96.4 ms | 64.3 ms | 58.2 ms | 31.1 s | 119 s | 995 / 1052 | 1304 / 1392 | 992 / 1092 | 1815 / 1842 |
| unik3d-vitl | 994x1482 | 104 ms | 94.4 ms | 58.0 ms | 57.8 ms | 32.8 s | 105 s | 1063 / 1128 | 1258 / 1312 | 991 / 1066 | 1609 / 1678 |
| video-depth-anything-metric-s | 480x640 | 143 ms | 101 ms (single image) | 60.2 ms (single image) | 16.1 ms | 32.5 s | 82.1 s | 953 / 1166 | 1143 / 1464 | 406 / 448 | 886 / 914 |
| video-depth-anything-metric-s | 994x1482 | 160 ms | 112 ms (single-image call, CUDA tensor input) | 67.7 ms (single-image engine) | 18.0 ms | 34.2 s | 92.5 s | 1076 / 1266 | 1263 / 1524 | 467 / 508 | 988 / 1022 |
| video-depth-anything-metric-s | 32x994x1482 | 620 ms | 721 ms (32-frame clip, decoded CPU RGB to CPU depth) | 253 ms (32-frame clip, CUDA tensors in and out) | 356 ms | 65.9 s | 110 s | 1321 / 2180 | 1513 / 1992 | 923 / 1316 | 1995 / 2370 |
| video-depth-anything-s | 88x1080x1920 | 1389 ms | 1314 ms (full 88-frame clip) | – | 737 ms | 82.7 s | – | 4146 / 4526 | 7762 / 8530 | 3675 / 3952 | – |
| video-depth-anything-s | 480x640 | 143 ms | 100 ms (single image) | 60.3 ms (single image) | 16.0 ms | 34.8 s | 103 s | 953 / 1166 | 1143 / 1344 | 406 / 448 | 886 / 914 |
| video-depth-anything-s | 88x480x640 | 935 ms | 762 ms (full 88-frame clip) | 524 ms (full 88-frame clip) | 479 ms | 51.8 s | 181 s | 1429 / 1888 | 2587 / 3260 | 1323 / 1646 | 2753 / 3148 |
| video-depth-anything-s | 994x1482 | 160 ms | 112 ms (single-image call, CUDA tensor input) | 67.7 ms (single-image engine) | 17.9 ms | 33.6 s | 100 s | 1076 / 1266 | 1263 / 1524 | 467 / 508 | 988 / 1022 |
| video-depth-anything-s | 32x994x1482 | 619 ms | 719 ms (32-frame clip, decoded CPU RGB to CPU depth) | 253 ms (32-frame clip, CUDA tensors in and out) | 354 ms | 62.9 s | 104 s | 1321 / 2180 | 1513 / 1990 | 923 / 1316 | 1995 / 2370 |
| zipdepth-base | 994x1482 | 3.07 ms | 1.60 ms | 0.725 ms | 0.902 ms | 9.36 s | 23.9 s | 97 / 112 | 112 / 130 | 104 / 154 | 138 / 182 |
| zipdepth-base-npu | 994x1482 | 3.09 ms | 1.63 ms | 0.669 ms | 0.844 ms | 9.10 s | 16.1 s | 97 / 112 | 112 / 130 | 96 / 134 | 138 / 182 |
| zoedepth-nk | 994x1482 | 120 ms | 71.7 ms | 73.3 ms | 32.2 ms | 93.8 s | 138 s | 1849 / 1944 | 1813 / 1880 | 1330 / 1502 | 2246 / 2306 |
| alexnet.tv_in1k | 224x224 | 0.788 ms | 0.824 ms | 0.401 ms | 0.695 ms | 4.33 s | 13.4 s | 183 / 206 | 183 / 204 | 151 / 186 | 278 / 312 |
| coatnet_0_rw_224.sw_in1k | 224x224 | 1.70 ms | 3.59 ms | 0.849 ms | 1.04 ms | 12.1 s | 38.2 s | 127 / 152 | 120 / 142 | 104 / 134 | 158 / 170 |
| coatnet_1_rw_224.sw_in1k | 224x224 | 2.71 ms | 5.58 ms | 1.38 ms | 1.50 ms | 16.2 s | 42.0 s | 163 / 202 | 149 / 176 | 138 / 180 | 231 / 250 |
| coatnet_2_rw_224.sw_in12k_ft_in1k | 224x224 | 3.34 ms | 5.53 ms | 1.73 ms | 1.92 ms | 16.2 s | 36.0 s | 228 / 284 | 211 / 240 | 207 / 260 | 374 / 416 |
| coatnet_nano_rw_224.sw_in1k | 224x224 | 1.45 ms | 4.71 ms | 0.709 ms | 0.862 ms | 13.9 s | 31.8 s | 100 / 130 | 96 / 126 | 74 / 112 | 102 / 124 |
| coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k | 224x224 | 2.72 ms | 6.63 ms | 1.55 ms | 1.45 ms | 17.9 s | 42.6 s | 163 / 202 | 162 / 176 | 138 / 182 | 257 / 276 |
| coatnet_rmlp_1_rw_224.sw_in1k | 224x224 | 2.74 ms | 6.54 ms | 1.47 ms | 1.49 ms | 18.6 s | 43.8 s | 163 / 202 | 155 / 176 | 138 / 180 | 243 / 262 |
| coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k | 224x224 | 3.47 ms | 6.52 ms | 1.87 ms | 2.00 ms | 18.4 s | 41.0 s | 228 / 284 | 238 / 260 | 207 / 286 | 402 / 444 |
| coatnet_rmlp_2_rw_224.sw_in1k | 224x224 | 3.42 ms | 6.34 ms | 1.92 ms | 1.75 ms | 18.4 s | 45.9 s | 228 / 284 | 238 / 260 | 207 / 284 | 404 / 446 |
| coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k | 384x384 | 7.62 ms | 6.92 ms | 3.69 ms | 4.30 ms | 18.6 s | 42.3 s | 443 / 522 | 326 / 370 | 368 / 464 | 464 / 500 |
| coatnet_rmlp_nano_rw_224.sw_in1k | 224x224 | 1.50 ms | 9.89 ms | 0.868 ms | 0.881 ms | 13.9 s | 37.1 s | 101 / 130 | 110 / 126 | 74 / 112 | 122 / 144 |
| convnext_base.fb_in1k | 224x224 | 2.11 ms | 3.37 ms | 1.45 ms | 1.56 ms | 10.9 s | 32.5 s | 243 / 258 | 323 / 334 | 209 / 234 | 482 / 494 |
| convnext_base.fb_in22k_ft_in1k | 224x224 | 2.12 ms | 3.37 ms | 1.45 ms | 1.56 ms | 11.4 s | 31.3 s | 243 / 258 | 323 / 334 | 209 / 234 | 482 / 494 |
| convnext_base.fb_in22k_ft_in1k_384 | 224x224 | 3.60 ms | 3.41 ms | 2.31 ms | 2.27 ms | 10.8 s | 31.2 s | 263 / 336 | 336 / 354 | 220 / 252 | 493 / 522 |
| convnext_large.fb_in1k | 224x224 | 3.42 ms | 3.45 ms | 2.50 ms | 2.54 ms | 10.8 s | 33.9 s | 456 / 494 | 642 / 652 | 421 / 450 | 986 / 1006 |
| convnext_large.fb_in22k_ft_in1k | 224x224 | 3.42 ms | 3.44 ms | 2.50 ms | 2.53 ms | 10.8 s | 35.0 s | 456 / 494 | 642 / 652 | 421 / 450 | 986 / 1006 |
| convnext_large.fb_in22k_ft_in1k_384 | 224x224 | 6.25 ms | 5.80 ms | 4.23 ms | 4.15 ms | 10.7 s | 33.4 s | 483 / 554 | 654 / 672 | 436 / 472 | 1001 / 1040 |
| convnext_small.fb_in1k | 224x224 | 1.91 ms | 3.47 ms | 1.16 ms | 1.36 ms | 10.6 s | 30.5 s | 168 / 192 | 211 / 230 | 134 / 170 | 278 / 294 |
| convnext_small.fb_in22k_ft_in1k | 224x224 | 1.91 ms | 3.50 ms | 1.17 ms | 1.36 ms | 10.5 s | 30.9 s | 168 / 192 | 211 / 230 | 134 / 170 | 278 / 294 |
| convnext_small.fb_in22k_ft_in1k_384 | 224x224 | 2.87 ms | 3.36 ms | 1.68 ms | 1.74 ms | 10.7 s | 31.8 s | 183 / 234 | 223 / 232 | 143 / 190 | 317 / 350 |
| convnext_tiny.fb_in1k | 224x224 | 1.22 ms | 2.09 ms | 0.682 ms | 0.889 ms | 8.22 s | 27.4 s | 127 / 152 | 150 / 170 | 93 / 128 | 184 / 200 |
| convnext_tiny.fb_in22k_ft_in1k | 224x224 | 1.23 ms | 2.08 ms | 0.687 ms | 0.889 ms | 8.09 s | 28.3 s | 127 / 152 | 150 / 170 | 93 / 128 | 184 / 200 |
| convnext_tiny.fb_in22k_ft_in1k_384 | 224x224 | 1.83 ms | 2.05 ms | 0.970 ms | 1.14 ms | 7.90 s | 28.2 s | 142 / 194 | 162 / 170 | 101 / 150 | 192 / 226 |
| convnextv2_base.fcmae_ft_in22k_in1k | 224x224 | 2.79 ms | 3.85 ms | 2.13 ms | 2.02 ms | 14.4 s | 35.1 s | 252 / 278 | 324 / 356 | 212 / 238 | 486 / 518 |
| davit_base.msft_in1k | 224x224 | 2.26 ms | 5.48 ms | 2.28 ms | 1.83 ms | 21.8 s | 71.1 s | 244 / 286 | 242 / 262 | 207 / 242 | 403 / 422 |
| davit_small.msft_in1k | 224x224 | 2.00 ms | 5.54 ms | 1.92 ms | 1.55 ms | 21.8 s | 66.4 s | 169 / 194 | 166 / 190 | 133 / 172 | 234 / 254 |
| davit_tiny.msft_in1k | 224x224 | 1.28 ms | 3.10 ms | 1.03 ms | 0.984 ms | 15.5 s | 53.8 s | 128 / 140 | 125 / 136 | 92 / 118 | 159 / 166 |
| deit_base_patch16_224.fb_in1k | 224x224 | 1.48 ms | 2.09 ms | 1.12 ms | 1.32 ms | 7.27 s | 28.3 s | 235 / 268 | 238 / 266 | 204 / 228 | 394 / 420 |
| densenet121.tv_in1k | 224x224 | 1.51 ms | 5.49 ms | 0.686 ms | 0.912 ms | 20.4 s | 33.6 s | 81 / 112 | 89 / 112 | 53 / 92 | 85 / 106 |
| dinov2_vitl14_lc | 224x224 | 5.01 ms | 5.09 ms | 4.22 ms | 3.90 ms | 12.1 s | 38.2 s | 656 / 708 | 660 / 688 | 624 / 668 | 1233 / 1262 |
| docling-figure-classifier-v2.5 | 224x224 | 1.07 ms | 5.47 ms | 0.537 ms | 0.626 ms | 10.7 s | 19.9 s | 74 / 98 | 78 / 94 | 46 / 58 | 79 / 92 |
| efficientformer_l1.snap_dist_in1k | 224x224 | 0.899 ms | 1.69 ms | 0.335 ms | 0.578 ms | 9.10 s | 35.4 s | 90 / 166 | 125 / 144 | 58 / 126 | 128 / 142 |
| efficientformer_l3.snap_dist_in1k | 224x224 | 1.44 ms | 2.57 ms | 0.750 ms | 0.938 ms | 11.8 s | 39.4 s | 126 / 220 | 193 / 216 | 95 / 176 | 227 / 286 |
| efficientformer_l7.snap_dist_in1k | 224x224 | 2.81 ms | 3.69 ms | 1.40 ms | 1.61 ms | 14.4 s | 40.0 s | 224 / 364 | 332 / 364 | 193 / 322 | 460 / 490 |
| efficientformerv2_l.snap_dist_in1k | 224x224 | 3.16 ms | 7.43 ms | 1.21 ms | 1.32 ms | – | – | 117 / 182 | 132 / 206 | 86 / 162 | unknown |
| efficientformerv2_s0.snap_dist_in1k | 224x224 | 1.23 ms | 3.27 ms | 0.545 ms | 0.635 ms | – | – | 74 / 106 | 77 / 100 | 42 / 66 | unknown |
| efficientformerv2_s1.snap_dist_in1k | 224x224 | 1.42 ms | 3.91 ms | 0.632 ms | 0.709 ms | 12.7 s | 41.2 s | 79 / 110 | 82 / 108 | 47 / 70 | 86 / 126 |
| efficientformerv2_s2.snap_dist_in1k | 224x224 | 2.25 ms | 5.67 ms | 0.924 ms | 0.952 ms | – | – | 91 / 122 | 98 / 120 | 60 / 82 | unknown |
| efficientnet_b0.tv_in1k | 224x224 | 1.12 ms | 2.88 ms | 0.536 ms | 0.639 ms | 9.12 s | 25.8 s | 76 / 98 | 80 / 96 | 48 / 78 | 81 / 92 |
| efficientnet_b4.tv_in1k | 224x224 | 3.14 ms | 5.39 ms | 1.63 ms | 1.47 ms | 13.8 s | 34.9 s | 106 / 154 | 124 / 154 | 90 / 138 | 157 / 200 |
| efficientnet_v2_s.tv_in1k | 224x224 | 2.60 ms | 5.39 ms | 1.35 ms | 1.36 ms | 12.1 s | 32.0 s | 110 / 148 | 116 / 146 | 81 / 108 | 149 / 198 |
| efficientvit_b2.r288_in1k | 224x224 | 1.95 ms | 6.91 ms | 0.790 ms | 0.866 ms | 11.0 s | 35.3 s | 118 / 188 | 120 / 164 | 85 / 144 | 154 / 216 |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 224x224 | 18.4 ms | 14.9 ms | 12.4 ms | 12.8 ms | 21.0 s | 43.5 s | 682 / 746 | 674 / 684 | 654 / 766 | 1259 / 1286 |
| falconsai-nsfw-vit | 224x224 | 1.44 ms | 2.02 ms | 1.12 ms | 1.30 ms | 8.29 s | 27.4 s | 234 / 288 | 236 / 266 | 203 / 228 | 393 / 420 |
| fastvit_sa24.apple_dist_in1k | 256x256 | 1.68 ms | 3.97 ms | 0.818 ms | 0.953 ms | 8.44 s | 54.5 s | 108 / 154 | 113 / 148 | 78 / 132 | 148 / 200 |
| fastvit_t12.apple_dist_in1k | 256x256 | 0.991 ms | 2.32 ms | 0.431 ms | 0.581 ms | 7.39 s | 39.7 s | 81 / 118 | 86 / 94 | 51 / 96 | 89 / 114 |
| fastvit_t8.apple_dist_in1k | 256x256 | 0.887 ms | 2.55 ms | 0.368 ms | 0.521 ms | 6.81 s | 30.8 s | 74 / 94 | 77 / 92 | 43 / 74 | 78 / 108 |
| focalnet_base_lrf.ms_in1k | 224x224 | 6.18 ms | 7.47 ms | 2.08 ms | 2.27 ms | 19.7 s | 63.9 s | 235 / 278 | 235 / 274 | 212 / 284 | 404 / 432 |
| focalnet_base_srf.ms_in1k | 224x224 | 5.77 ms | 6.94 ms | 1.74 ms | 2.07 ms | 17.8 s | 63.8 s | 234 / 278 | 234 / 272 | 210 / 280 | 401 / 430 |
| focalnet_small_lrf.ms_in1k | 224x224 | 4.56 ms | 7.28 ms | 1.70 ms | 2.00 ms | 19.5 s | 62.5 s | 162 / 196 | 162 / 192 | 136 / 182 | 265 / 286 |
| focalnet_small_srf.ms_in1k | 224x224 | 4.25 ms | 6.90 ms | 1.49 ms | 1.79 ms | 17.8 s | 65.3 s | 161 / 194 | 161 / 190 | 134 / 182 | 234 / 256 |
| focalnet_tiny_lrf.ms_in1k | 224x224 | 2.58 ms | 3.94 ms | 0.952 ms | 1.23 ms | 13.3 s | 49.9 s | 121 / 162 | 120 / 138 | 93 / 140 | 158 / 186 |
| focalnet_tiny_srf.ms_in1k | 224x224 | 2.42 ms | 3.72 ms | 0.864 ms | 1.12 ms | 12.9 s | 52.0 s | 120 / 160 | 120 / 136 | 93 / 142 | 159 / 188 |
| hgnetv2_b0.ssld_stage2_ft_in1k | 224x224 | 0.660 ms | 1.78 ms | 0.334 ms | 0.442 ms | 6.74 s | 21.2 s | 77 / 90 | 78 / 110 | 46 / 70 | 77 / 100 |
| hgnetv2_b1.ssld_stage2_ft_in1k | 224x224 | 0.698 ms | 1.84 ms | 0.307 ms | 0.478 ms | 7.07 s | 20.1 s | 78 / 114 | 80 / 108 | 48 / 92 | 81 / 104 |
| hgnetv2_b2.ssld_stage2_ft_in1k | 224x224 | 0.916 ms | 2.33 ms | 0.383 ms | 0.549 ms | 7.65 s | 23.4 s | 87 / 116 | 89 / 134 | 57 / 92 | 91 / 128 |
| hgnetv2_b3.ssld_stage2_ft_in1k | 224x224 | 1.04 ms | 2.55 ms | 0.436 ms | 0.644 ms | 7.99 s | 24.6 s | 97 / 138 | 99 / 152 | 67 / 96 | 100 / 150 |
| hgnetv2_b4.ssld_stage2_ft_in1k | 224x224 | 1.10 ms | 2.66 ms | 0.463 ms | 0.724 ms | 7.84 s | 19.8 s | 104 / 138 | 107 / 134 | 74 / 98 | 139 / 182 |
| hgnetv2_b5.ssld_stage2_ft_in1k | 224x224 | 1.65 ms | 4.13 ms | 0.758 ms | 1.05 ms | 9.97 s | 23.8 s | 141 / 172 | 146 / 190 | 113 / 132 | 209 / 250 |
| hgnetv2_b6.ssld_stage2_ft_in1k | 224x224 | 2.77 ms | 5.44 ms | 1.42 ms | 1.73 ms | 11.2 s | 26.9 s | 209 / 246 | 217 / 264 | 185 / 206 | 347 / 394 |
| inception_v3.tv_in1k | 224x224 | 1.46 ms | 3.03 ms | 0.685 ms | 0.930 ms | 8.61 s | 22.4 s | 113 / 156 | 152 / 184 | 84 / 116 | 184 / 234 |
| mobilenet_v2.tv2_in1k | 224x224 | 0.697 ms | 1.82 ms | 0.261 ms | 0.457 ms | 6.56 s | 16.3 s | 73 / 92 | 77 / 92 | 43 / 72 | 76 / 84 |
| mobilenet_v3_large.tv2_in1k | 224x224 | 0.736 ms | 2.19 ms | 0.393 ms | 0.524 ms | 10.2 s | 36.5 s | 76 / 112 | 79 / 90 | 46 / 92 | 80 / 106 |
| mobilenetv1_100.ra4_e3600_r224_in1k | 224x224 | 0.540 ms | 1.21 ms | 0.176 ms | 0.398 ms | 4.59 s | 14.1 s | 74 / 94 | 77 / 90 | 44 / 72 | 77 / 106 |
| mobilenetv4_conv_medium.e500_r256_in1k | 224x224 | 1.05 ms | 2.48 ms | 0.345 ms | 0.547 ms | 6.98 s | 19.6 s | 85 / 126 | 87 / 102 | 23 / 84 | 88 / 116 |
| pplcnet-doc-ori | 224x224 | 0.529 ms | 1.51 ms | 0.269 ms | 0.396 ms | 5.52 s | 32.0 s | 69 / 88 | 70 / 88 | 38 / 68 | 68 / 78 |
| regnety_160.tv2_in1k | 224x224 | 2.63 ms | 5.42 ms | 1.78 ms | 1.70 ms | 8.01 s | 28.1 s | 225 / 312 | 236 / 290 | 201 / 274 | 364 / 420 |
| repvit_m0_9.dist_300e_in1k | 224x224 | 0.933 ms | 3.30 ms | 0.509 ms | 0.629 ms | 8.62 s | 33.7 s | 76 / 98 | 77 / 96 | 44 / 56 | 75 / 108 |
| repvit_m0_9.dist_450e_in1k | 224x224 | 0.938 ms | 3.34 ms | 0.489 ms | 0.632 ms | 8.11 s | 30.5 s | 76 / 98 | 77 / 96 | 44 / 56 | 77 / 110 |
| repvit_m1_0.dist_300e_in1k | 224x224 | 0.966 ms | 3.33 ms | 0.503 ms | 0.656 ms | 8.20 s | 35.2 s | 79 / 100 | 80 / 118 | 48 / 58 | 78 / 110 |
| repvit_m1_0.dist_450e_in1k | 224x224 | 0.970 ms | 3.21 ms | 0.477 ms | 0.659 ms | 8.29 s | 40.2 s | 79 / 100 | 80 / 118 | 48 / 58 | 80 / 112 |
| repvit_m1_1.dist_300e_in1k | 224x224 | 0.927 ms | 6.12 ms | 0.470 ms | 0.638 ms | 7.72 s | 33.0 s | 82 / 104 | 83 / 102 | 51 / 62 | 83 / 96 |
| repvit_m1_1.dist_450e_in1k | 224x224 | 0.929 ms | 6.07 ms | 0.478 ms | 0.637 ms | 7.57 s | 33.4 s | 82 / 104 | 83 / 102 | 51 / 62 | 83 / 96 |
| repvit_m1_5.dist_300e_in1k | 224x224 | 1.42 ms | 4.89 ms | 0.766 ms | 0.882 ms | 10.2 s | 38.9 s | 93 / 116 | 94 / 114 | 62 / 74 | 96 / 130 |
| repvit_m1_5.dist_450e_in1k | 224x224 | 1.42 ms | 4.93 ms | 0.760 ms | 0.887 ms | 10.1 s | 33.8 s | 93 / 116 | 94 / 114 | 62 / 74 | 94 / 128 |
| repvit_m2_3.dist_300e_in1k | 224x224 | 2.10 ms | 6.51 ms | 1.03 ms | 1.25 ms | 11.9 s | 41.2 s | 110 / 146 | 112 / 148 | 79 / 124 | 149 / 200 |
| repvit_m2_3.dist_450e_in1k | 224x224 | 2.10 ms | 6.49 ms | 1.03 ms | 1.25 ms | 11.8 s | 40.8 s | 110 / 146 | 112 / 148 | 79 / 124 | 149 / 200 |
| resnet152.tv2_in1k | 224x224 | 1.98 ms | 4.55 ms | 1.09 ms | 1.33 ms | 8.82 s | 22.7 s | 181 / 242 | 185 / 240 | 152 / 222 | 282 / 334 |
| resnet18.tv_in1k | 224x224 | 0.620 ms | 1.04 ms | 0.220 ms | 0.449 ms | 4.31 s | 14.0 s | 88 / 110 | 91 / 108 | 58 / 88 | 89 / 120 |
| resnet50.tv2_in1k | 224x224 | 1.00 ms | 2.10 ms | 0.466 ms | 0.705 ms | 8.31 s | 24.0 s | 115 / 160 | 119 / 138 | 86 / 142 | 152 / 166 |
| shufflenet_v2_x1_0.tv_in1k | 224x224 | 0.580 ms | 1.98 ms | 0.329 ms | 0.453 ms | 7.73 s | 16.9 s | 70 / 110 | 71 / 88 | 7 / 28 | 70 / 80 |
| shvit_s1.in1k | 224x224 | 0.893 ms | 3.11 ms | 0.510 ms | 0.663 ms | 10.2 s | 23.3 s | 78 / 102 | 78 / 98 | 46 / 62 | 77 / 90 |
| shvit_s2.in1k | 224x224 | 1.04 ms | 3.90 ms | 0.533 ms | 0.727 ms | 10.1 s | 24.0 s | 88 / 108 | 88 / 128 | 56 / 88 | 87 / 120 |
| shvit_s3.in1k | 224x224 | 1.09 ms | 3.64 ms | 0.575 ms | 0.749 ms | 10.9 s | 24.6 s | 93 / 112 | 94 / 132 | 61 / 92 | 92 / 144 |
| shvit_s4.in1k | 256x256 | 1.86 ms | 4.11 ms | 0.658 ms | 0.887 ms | 11.3 s | 26.3 s | 99 / 120 | 99 / 138 | 67 / 98 | 101 / 154 |
| squeezenet1_1.tv_in1k | 224x224 | 0.522 ms | 1.13 ms | 0.214 ms | 0.380 ms | 4.49 s | 9.10 s | 8 / 32 | 39 / 48 | 7 / 10 | 38 / 40 |
| starnet_s1.in1k | 224x224 | 0.877 ms | 2.41 ms | 0.774 ms | 0.581 ms | 6.23 s | 24.4 s | 72 / 96 | 73 / 92 | 9 / 12 | 73 / 86 |
| starnet_s2.in1k | 224x224 | 0.765 ms | 1.96 ms | 0.622 ms | 0.521 ms | 5.71 s | 24.7 s | 73 / 100 | 75 / 94 | 11 / 20 | 74 / 88 |
| starnet_s3.in1k | 224x224 | 0.949 ms | 2.60 ms | 0.878 ms | 0.609 ms | 6.03 s | 27.5 s | 77 / 108 | 79 / 100 | 15 / 28 | 80 / 96 |
| starnet_s4.in1k | 224x224 | 1.21 ms | 3.37 ms | 1.18 ms | 0.741 ms | 6.84 s | 28.0 s | 80 / 110 | 82 / 106 | 19 / 30 | 85 / 104 |
| swin_base_patch4_window7_224.ms_in22k_ft_in1k | 224x224 | 2.32 ms | 4.19 ms | 1.48 ms | 1.69 ms | 26.9 s | 64.2 s | 244 / 298 | 243 / 270 | 222 / 256 | 404 / 432 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 224x224 | 0.990 ms | 2.92 ms | 0.513 ms | 0.666 ms | 13.4 s | 60.7 s | 95 / 130 | 93 / 130 | 92 / 120 | 98 / 128 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 224x224 | 1.28 ms | 2.95 ms | 0.714 ms | 0.862 ms | 12.8 s | 50.3 s | 118 / 168 | 114 / 166 | 113 / 144 | 153 / 216 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 384x384 | 1.96 ms | 2.79 ms | 1.31 ms | 1.26 ms | 11.9 s | 65.7 s | 186 / 246 | 174 / 204 | 159 / 178 | 255 / 298 |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 512x512 | 3.32 ms | 3.14 ms | 2.13 ms | 1.96 ms | 11.9 s | 79.3 s | 338 / 404 | 314 / 362 | 266 / 318 | 499 / 518 |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 224x224 | 0.967 ms | 2.92 ms | 0.514 ms | 0.622 ms | 13.8 s | 54.0 s | 83 / 104 | 81 / 102 | 79 / 98 | 86 / 118 |
| vgg16.tv_in1k | 224x224 | 2.01 ms | 1.86 ms | 1.17 ms | 1.49 ms | 4.08 s | 15.9 s | 330 / 388 | 342 / 368 | 309 / 346 | 599 / 628 |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 224x224 | 1.49 ms | 2.10 ms | 1.14 ms | 1.31 ms | 7.26 s | 28.6 s | 235 / 268 | 238 / 266 | 204 / 228 | 394 / 420 |
| vit_so400m_patch14_siglip_378.webli_ft_in1k | 224x224 | 13.4 ms | 13.3 ms | 11.4 ms | 11.6 ms | 14.2 s | 60.7 s | 877 / 904 | 909 / 944 | 877 / 904 | 1701 / 1752 |
| wd-convnext-tagger-v3 | 448x448 | 4.77 ms | 4.45 ms | 3.10 ms | 3.10 ms | 12.2 s | 39.7 s | 294 / 336 | 380 / 392 | 249 / 276 | 521 / 548 |
| wd-eva02-large-tagger-v3 | 448x448 | 18.4 ms | 15.7 ms | 12.4 ms | 12.9 ms | 22.4 s | 39.5 s | 703 / 746 | 714 / 724 | 675 / 784 | 1280 / 1306 |
| wd-vit-large-tagger-v3 | 448x448 | 13.1 ms | 13.3 ms | 11.2 ms | 11.2 ms | 13.5 s | 36.2 s | 669 / 682 | 713 / 742 | 667 / 682 | 1266 / 1290 |
| wd-vit-tagger-v3 | 448x448 | 4.15 ms | 5.33 ms | 3.32 ms | 3.46 ms | 9.55 s | 18.8 s | 270 / 324 | 282 / 302 | 235 / 262 | 421 / 446 |
| bisenet-face-parsing | 512x512 | 2.54 ms | 1.34 ms | 0.678 ms | 1.15 ms | 5.79 s | 12.9 s | 51 / 72 | 76 / 110 | 61 / 94 | 85 / 110 |
| bisenet-face-parsing | 1024x2048 | 3.19 ms | 2.09 ms | 1.40 ms (full-resolution logits engine) | 2.38 ms | 7.28 s | 16.2 s | 151 / 202 | 151 / 190 | 162 / 208 | 269 / 332 |
| deeplabv3-r101-d8-ade20k | 1024x2048 | 48.4 ms | 42.1 ms | 30.6 ms | 19.9 ms | 9.60 s | 25.8 s | 411 / 452 | 450 / 512 | 356 / 414 | 1764 / 1806 |
| deeplabv3plus-r101-d8-ade20k | 1024x2048 | 47.6 ms | 44.6 ms | 30.9 ms | 17.1 ms | 10.9 s | 23.3 s | 396 / 452 | 410 / 432 | 355 / 414 | 1683 / 1732 |
| dinov2-b-linear-ade20k | 1024x2048 | 32.5 ms | 35.8 ms | 49.5 ms | 18.2 ms | 10.8 s | 40.6 s | 602 / 722 | 1455 / 1504 | 608 / 722 | 3367 / 3424 |
| dinov2-l-linear-ade20k | 1024x2048 | 83.7 ms | 84.5 ms | 82.1 ms | 49.1 ms | 15.5 s | 43.8 s | 1018 / 1062 | 1870 / 1904 | 1026 / 1122 | 4257 / 4318 |
| dinov2-s-linear-ade20k | 1024x2048 | 17.4 ms | 20.7 ms | 40.3 ms | 9.49 ms | 10.6 s | 36.2 s | 479 / 516 | 1331 / 1376 | 488 / 556 | 3084 / 3130 |
| eomt-l-dinov2-ade20k | 1024x2048 | 49.9 ms | 49.4 ms | 54.3 ms | 28.0 ms | 16.5 s | 52.9 s | 1357 / 1484 | 1585 / 1624 | 961 / 1024 | 3475 / 3500 |
| eomt-l-dinov3-ade20k | 1024x2048 | 53.5 ms | 50.0 ms | 61.9 ms | 28.0 ms | 22.1 s | 57.5 s | 1355 / 1484 | 1584 / 1624 | 960 / 1044 | 3475 / 3522 |
| fcn-r101-d8-ade20k | 1024x2048 | 41.2 ms | 35.6 ms | 27.4 ms | 16.4 ms | 8.53 s | 22.1 s | 327 / 392 | 414 / 472 | 288 / 394 | 1656 / 1714 |
| hrnet-w48-fcn-ade20k | 1024x2048 | 27.3 ms | 23.9 ms | 20.9 ms | 8.99 ms | 35.7 s | 29.7 s | 333 / 368 | 421 / 448 | 268 / 406 | 1662 / 1692 |
| mask2former-swinl-ade20k | 1024x2048 | 101 ms | 94.2 ms | 55.6 ms | 33.6 ms | 101 s | 129 s | 1058 / 1220 | 1485 / 1514 | 771 / 1020 | 3051 / 3090 |
| oneformer-swinl-ade20k | 1024x2048 | 137 ms | 182 ms | 83.3 ms | 41.2 ms | 85.8 s | 140 s | 1765 / 1896 | 2372 / 2426 | 798 / 886 | 4524 / 4576 |
| pspnet-r101-d8-ade20k | 1024x2048 | 49.1 ms | 41.3 ms | 29.8 ms | 15.9 ms | 11.0 s | 45.8 s | 350 / 412 | 414 / 472 | 335 / 414 | 1859 / 1898 |
| sapiens-seg-0.3b-goliath | 1024x2048 | 133 ms | 118 ms | 156 ms | 75.9 ms | 12.5 s | 52.9 s | 1289 / 1422 | 1373 / 1462 | 1259 / 1402 | 2465 / 2526 |
| sapiens-seg-1b-goliath | 1024x2048 | 278 ms | 263 ms | 244 ms | 162 ms | 18.8 s | 84.9 s | 2889 / 3024 | 2986 / 3084 | 2861 / 3022 | 5694 / 5742 |
| sapiens2-seg-0.4b | 1024x768 | 120 ms | 95.0 ms | 291 ms | 59.0 ms | 37.8 s | 47.4 s | 1045 / 1140 | 1044 / 1142 | 989 / 1160 | 1928 / 1958 |
| sapiens2-seg-0.4b | 2048x1536 | 123 ms | 97.0 ms | 292 ms | 61.7 ms | 30.3 s | 48.9 s | 1072 / 1180 | 1069 / 1162 | 1016 / 1200 | 2252 / 2278 |
| sapiens2-seg-1b | 1024x768 | 334 ms | 282 ms | 403 ms | 169 ms | 50.5 s | 122 s | 3075 / 3166 | 3074 / 3148 | 3020 / 3168 | 5974 / 6020 |
| sapiens2-seg-1b | 2048x1536 | 337 ms | 284 ms | 405 ms | 173 ms | 44.3 s | 130 s | 3102 / 3206 | 3099 / 3186 | 3047 / 3228 | 6278 / 6340 |
| segformer-b0-ade20k | 1024x2048 | 11.7 ms | 9.27 ms | 5.51 ms | 1.70 ms | 12.3 s | 60.9 s | 248 / 276 | 336 / 356 | 137 / 198 | 1480 / 1522 |
| segformer-b2-clothes | 512x512 | 8.10 ms | 4.38 ms | 2.68 ms | 2.31 ms | 17.6 s | 63.1 s | 152 / 188 | 182 / 228 | 97 / 174 | 312 / 328 |
| segformer-b2-clothes | 1024x2048 | 8.81 ms | 4.85 ms | 3.33 ms (full-resolution logits engine) | 3.85 ms | 19.6 s | 61.4 s | 205 / 270 | 204 / 228 | 156 / 214 | 459 / 508 |
| segformer-b5-ade20k | 1024x2048 | 39.2 ms | 31.4 ms | 22.8 ms | 17.3 ms | 33.8 s | 83.9 s | 444 / 470 | 543 / 630 | 336 / 428 | 2069 / 2110 |
| segformer-b5-face-parsing | 512x512 | 21.6 ms | 14.1 ms | 6.33 ms | 5.50 ms | 34.5 s | 84.7 s | 275 / 310 | 305 / 352 | 235 / 310 | 538 / 552 |
| segformer-b5-face-parsing | 1024x2048 | 23.4 ms | 13.3 ms | 7.03 ms (full-resolution logits engine) | 9.53 ms | 37.1 s | 87.1 s | 332 / 398 | 331 / 352 | 279 / 338 | 722 / 766 |
| segnext-mscan-b-ade20k | 1024x2048 | 28.7 ms | 40.7 ms | 23.3 ms | 6.71 ms | 24.1 s | 66.3 s | 285 / 324 | 491 / 526 | 190 / 264 | 1553 / 1622 |
| segnext-mscan-l-ade20k | 1024x2048 | 43.5 ms | 63.6 ms | 32.3 ms | 11.3 ms | 34.9 s | 82.2 s | 326 / 358 | 532 / 578 | 277 / 360 | 1634 / 1694 |
| segnext-mscan-s-ade20k | 1024x2048 | 18.9 ms | 24.9 ms | 18.0 ms | 3.90 ms | 17.2 s | 56.6 s | 259 / 282 | 465 / 482 | 164 / 222 | 1493 / 1544 |
| segnext-mscan-t-ade20k | 1024x2048 | 16.1 ms | 16.6 ms | 16.0 ms | 2.84 ms | 19.1 s | 59.6 s | 241 / 278 | 446 / 480 | 110 / 158 | 1476 / 1498 |
| ben2 | 1080x1920 | 105 ms | 103 ms | 58.2 ms | 42.1 ms | 70.8 s | 140 s | 923 / 1036 | 813 / 916 | 654 / 792 | 1280 / 1326 |
| birefnet | 1080x1920 | 119 ms | 138 ms | 87.8 ms | 47.9 ms | 93.8 s | 201 s | 1035 / 1192 | 1874 / 1932 | 839 / 988 | 1753 / 1814 |
| birefnet-lite | 1080x1920 | 51.0 ms | 50.2 ms | 49.0 ms | 20.3 ms | 75.1 s | 156 s | 618 / 696 | 1469 / 1552 | 417 / 538 | 874 / 934 |
| inspyrenet | 1080x1920 | 107 ms | 85.8 ms | 51.1 ms | 33.6 ms | 70.8 s | 133 s | 1153 / 1468 | 913 / 1018 | 1041 / 1190 | 1181 / 1252 |
| inspyrenet-fast | 1080x1920 | 15.5 ms | 17.7 ms | 6.99 ms | 5.38 ms | 76.6 s | 138 s | 395 / 494 | 345 / 376 | 361 / 414 | 561 / 600 |
| isnet | 1080x1920 | 17.6 ms | 13.1 ms | 6.70 ms | 6.79 ms | 33.8 s | 34.4 s | 502 / 582 | 350 / 400 | 225 / 298 | 404 / 436 |
| isnet-general-use | 1080x1920 | 17.6 ms | 13.1 ms | 6.66 ms | 6.77 ms | 33.9 s | 32.3 s | 502 / 582 | 350 / 400 | 225 / 298 | 404 / 436 |
| matanyone | 1080x1920 | 843 ms | 635 ms | fails: unsupported: the portable matanyone path is a stateful video pipeline (memory bank updated per frame, inference_core) and exposes no single exportable module (BackendUnavailableError) | 240 ms | 35.9 s | – | 2069 / 2368 | 1363 / 3452 | 1431 / 1646 | – |
| matanyone | 100x288x512 | 1721 ms | – | 1476 ms, fp32 engine (frame and key encoder with eager video memory and alpha decoder, 100 frames) | – | – | 15.8 s | 414 / 496 | – | – | 474 / 542 |
| rmbg-2.0 | 1080x1920 | 119 ms | 110 ms | 88.1 ms | 48.0 ms | 82.9 s | 219 s | 1035 / 1192 | 1874 / 1932 | 839 / 988 | 1723 / 1784 |
| u2net | 1080x1920 | 6.61 ms | 9.09 ms | 3.07 ms | 3.20 ms | – | 36.0 s | 236 / 298 | 221 / 258 | 153 / 240 | 335 / 390 |
| u2net-human-seg | 1080x1920 | 6.62 ms | 6.18 ms | 3.08 ms | 3.23 ms | – | 34.7 s | 236 / 298 | 193 / 234 | 153 / 240 | 335 / 390 |
| u2netp | 1080x1920 | 3.98 ms | 5.73 ms | 1.87 ms | 1.95 ms | – | 26.1 s | 138 / 194 | 129 / 144 | 69 / 130 | 206 / 236 |
| vitmatte-b | 1080x1920 | 179 ms | 157 ms | 108 ms | 63.6 ms | 32.6 s | 48.8 s | 707 / 816 | 1166 / 1472 | 676 / 790 | 1233 / 1262 |
| vitmatte-s | 1080x1920 | 98.0 ms | 81.9 ms | 54.6 ms | 34.0 ms | 31.5 s | 51.3 s | 560 / 668 | 1025 / 1284 | 544 / 604 | 876 / 920 |
| anyline | 1024x1024 | 15.4 ms | 11.6 ms | 12.9 ms (full line map only; memory estimated) | 4.56 ms | 40.0 s | 29.6 s | 359 / 384 | 306 / 346 | 137 / 162 | 528 / 542 |
| anyline | 1080x1920 | 37.3 ms | 24.6 ms | 23.8 ms (full line map only; memory estimated) | 8.87 ms | – | – | 648 / 682 | 511 / 832 | 249 / 282 | unknown |
| hed | 1024x1024 | 5.98 ms | 4.81 ms | 2.57 ms | 2.96 ms | 9.37 s | 11.6 s | 120 / 146 | 137 / 166 | 107 / 126 | 170 / 178 |
| hed | 1080x1920 | 11.0 ms | 8.25 ms | 4.96 ms | 4.87 ms | 11.7 s | 13.9 s | 192 / 224 | 197 / 224 | 169 / 224 | 259 / 280 |
| lineart | 1024x1024 | 9.89 ms | 6.49 ms | 4.80 ms | 4.08 ms | 9.92 s | 10.3 s | 129 / 164 | 117 / 164 | 82 / 148 | 150 / 176 |
| lineart | 1080x1920 | 18.3 ms | 10.9 ms | 9.35 ms | 6.80 ms | 12.5 s | 11.6 s | 222 / 264 | 178 / 184 | 138 / 184 | 238 / 256 |
| lineart-anime | 1024x1024 | 3.84 ms | 2.80 ms | 1.54 ms | 1.76 ms | 10.3 s | 13.4 s | 161 / 206 | 180 / 206 | 163 / 252 | 304 / 314 |
| lineart-anime | 1080x1920 | 7.16 ms | 4.92 ms | 3.74 ms | 3.04 ms | 22.1 s | 16.6 s | 217 / 244 | 229 / 252 | 223 / 310 | 379 / 402 |
| lineart-coarse | 1024x1024 | 9.89 ms | 6.49 ms | 4.80 ms | 4.07 ms | 9.66 s | 10.5 s | 129 / 164 | 117 / 164 | 82 / 148 | 150 / 176 |
| lineart-coarse | 1080x1920 | 18.2 ms | 10.8 ms | 9.34 ms | 6.84 ms | 12.9 s | 11.2 s | 222 / 264 | 178 / 184 | 138 / 184 | 238 / 256 |
| mlsd | 1024x1024 | 7.77 ms | 4.61 ms | 5.75 ms, fp32 engine (standalone CNN with eager resize and line decoding) | 2.01 ms | 11.4 s | – | 75 / 110 | 101 / 130 | 71 / 112 | 295 / 310 |
| mlsd | 1080x1920 | 8.58 ms | 5.18 ms | 8.56 ms, fp32 engine (standalone CNN with eager resize, line decoding and drawing) | 2.96 ms | 12.2 s | 17.8 s | 132 / 190 | 159 / 208 | 128 / 236 | 320 / 322 |
| pidinet | 1024x1024 | 6.58 ms | 5.66 ms | 4.50 ms | 4.09 ms | 12.4 s | 20.4 s | 188 / 228 | 166 / 190 | 149 / 190 | 187 / 200 |
| pidinet | 1080x1920 | 13.0 ms | 10.6 ms | 9.04 ms | 7.48 ms | 16.1 s | 22.6 s | 330 / 392 | 216 / 246 | 258 / 290 | 307 / 312 |
| teed | 1024x1024 | 2.48 ms | 1.10 ms | 0.799 ms | 0.817 ms | 9.06 s | 12.5 s | 68 / 88 | 71 / 104 | 35 / 68 | 106 / 120 |
| teed | 1080x1920 | 3.95 ms | 1.58 ms | 1.95 ms | 1.28 ms | 13.7 s | 13.7 s | 122 / 146 | 103 / 146 | 68 / 132 | 180 / 186 |
| clipseg | 1024x1024 | 4.66 ms | 3.22 ms | 1.76 ms (segmentation network on a normalized 352x352 image and precomputed text embedding only) | 2.24 ms | – | – | 328 / 356 | 353 / 382 | 336 / 382 | unknown |
| edgetam | 1024x1024 | 9.35 ms | 6.16 ms | 2.27 ms (image encoder only) | 3.29 ms | 16.9 s | 43.6 s | 123 / 162 | 139 / 162 | 163 / 270 | 165 / 190 |
| efficientvit-sam-l0 | 1024x1024 | 11.3 ms | 6.44 ms | 5.56 ms, fp32 engine (image encoder only) | 2.76 ms | 25.2 s | 19.9 s | 156 / 190 | 188 / 228 | 157 / 256 | 404 / 428 |
| efficientvit-sam-l1 | 1024x1024 | 14.2 ms | 11.3 ms | 7.30 ms, fp32 engine (image encoder only) | 3.29 ms | 24.8 s | 22.0 s | 180 / 214 | 212 / 252 | 182 / 280 | 517 / 578 |
| efficientvit-sam-l2 | 1024x1024 | 17.0 ms | 10.8 ms | 9.65 ms, fp32 engine (image encoder only) | 3.98 ms | 26.1 s | 24.1 s | 206 / 240 | 238 / 278 | 208 / 306 | 633 / 690 |
| efficientvit-sam-xl0 | 1024x1024 | 16.8 ms | 14.2 ms | 22.7 ms, fp32 engine (image encoder only) | 7.98 ms | 24.0 s | 29.8 s | 421 / 506 | 397 / 424 | 372 / 468 | 1288 / 1328 |
| efficientvit-sam-xl1 | 1024x1024 | 26.7 ms | 22.9 ms | 38.4 ms, fp32 engine (image encoder only) | 12.3 ms | 26.7 s | 36.6 s | 586 / 656 | 562 / 616 | 538 / 680 | 1894 / 1960 |
| insid3-vitl16 | 1024x1024 | 244 ms | 235 ms | 64.1 ms (image encoder only) | 139 ms | 17.2 s | 42.1 s | 986 / 1106 | 985 / 1206 | 986 / 1106 | 1339 / 1508 |
| mobile-sam | 1024x1024 | 9.54 ms | 6.22 ms | 4.99 ms (image encoder only) | 4.07 ms | 25.5 s | 60.9 s | 163 / 210 | 203 / 232 | 167 / 272 | 219 / 252 |
| sam-hq-vit-b | 1024x1024 | 46.1 ms | 39.4 ms | 28.0 ms (image encoder only) | 22.6 ms | 32.8 s | 39.0 s | 363 / 422 | 372 / 422 | 394 / 524 | 609 / 642 |
| sam-hq-vit-h | 1024x1024 | 209 ms | 187 ms | 125 ms (image encoder only) | 107 ms | 42.3 s | 69.1 s | 1468 / 1506 | 1476 / 1526 | 1518 / 1688 | 2790 / 2818 |
| sam-hq-vit-l | 1024x1024 | 112 ms | 97.0 ms | 68.3 ms (image encoder only) | 55.2 ms | 32.9 s | 53.3 s | 818 / 882 | 822 / 902 | 838 / 986 | 1482 / 1538 |
| sam-vit-b | 1024x1024 | 44.0 ms | 40.9 ms | 27.3 ms (image encoder only) | 20.7 ms | 14.5 s | 36.4 s | 353 / 400 | 362 / 400 | 373 / 442 | 545 / 582 |
| sam-vit-h | 1024x1024 | 207 ms | 188 ms | 124 ms (image encoder only) | 105 ms | 42.6 s | 69.7 s | 1452 / 1504 | 1436 / 1484 | 1494 / 1606 | 2744 / 2784 |
| sam-vit-l | 1024x1024 | 110 ms | 97.2 ms | 67.5 ms (image encoder only) | 53.1 ms | 32.9 s | 53.4 s | 805 / 862 | 793 / 862 | 817 / 904 | 1453 / 1520 |
| sam2.1-hiera-base-plus | 1024x1024 | 31.3 ms | 26.4 ms | 16.7 ms (image encoder only) | 15.9 ms | 28.3 s | 43.7 s | 400 / 444 | 365 / 404 | 380 / 450 | 588 / 620 |
| sam2.1-hiera-large | 1024x1024 | 67.5 ms | 59.5 ms | 38.1 ms (image encoder only) | 35.8 ms | 38.9 s | 55.3 s | 730 / 748 | 678 / 748 | 700 / 776 | 1212 / 1232 |
| sam2.1-hiera-small | 1024x1024 | 18.0 ms | 14.9 ms | 9.93 ms (image encoder only) | 9.48 ms | 24.5 s | 40.2 s | 305 / 346 | 283 / 326 | 290 / 352 | 429 / 452 |
| sam2.1-hiera-tiny | 1024x1024 | 15.9 ms | 14.2 ms | 8.56 ms (image encoder only) | 8.41 ms | 13.4 s | 34.1 s | 292 / 342 | 270 / 322 | 277 / 348 | 414 / 446 |
| sam3 | 1024x1024 | 160 ms | 167 ms | 89.5 ms (image encoder only) | 86.2 ms | 66.6 s | 54.2 s | 1815 / 1864 | 1863 / 1944 | 1952 / 2046 | 2926 / 2944 |
| sam3.1 | 1024x1024 | 159 ms | 158 ms | 90.2 ms (image encoder only) | 86.1 ms | 39.1 s | 119 s | 1815 / 1864 | 1863 / 1924 | 1952 / 2046 | 1142 / 1144 |
| cellpose-sam | 383x512 | 166 ms | 144 ms | fails: unsupported: torch.export stops at a data-dependent tensor comparison (DataDependentOutputException: aten.equal.default) in the network graph | 78.3 ms | 199 s | – | 800 / 854 | 803 / 832 | 735 / 798 | – |
| cellpose-sam | 2048x2048 | 2493 ms | 2319 ms | 55.4 ms (one batch of 256x256 tiles only) | 1244 ms | 500 s | 39.1 s | 1029 / 1098 | 1443 / 1572 | 940 / 1044 | 1372 / 1384 |
| deepforest-bird | 800x1344 | 21.8 ms | 14.0 ms | 6.95 ms (network only, before box decoding and NMS) | 8.35 ms | 14.6 s | 23.5 s | 222 / 278 | 163 / 250 | 179 / 220 | 174 / 194 |
| deepforest-tree | 800x1344 | 22.3 ms | 14.3 ms | 6.99 ms (network only, before box decoding and NMS) | 8.84 ms | 16.0 s | 23.4 s | 222 / 278 | 163 / 250 | 173 / 198 | 174 / 194 |
| deim-l-coco | 800x1344 | 15.9 ms | 7.99 ms | 3.39 ms | 3.57 ms | 49.8 s | 58.1 s | 143 / 172 | 175 / 198 | 142 / 176 | 229 / 266 |
| deim-m-coco | 800x1344 | 13.2 ms | 6.73 ms | 2.54 ms | 2.70 ms | 39.1 s | 58.2 s | 116 / 142 | 149 / 166 | 112 / 144 | 204 / 232 |
| deim-n-coco | 800x1344 | 9.85 ms | 5.44 ms | 1.10 ms | 1.37 ms | 28.0 s | 65.6 s | 67 / 96 | 101 / 118 | 61 / 98 | 104 / 128 |
| deim-s-coco | 800x1344 | 10.9 ms | 5.63 ms | 1.68 ms | 1.94 ms | 31.3 s | 57.5 s | 96 / 110 | 131 / 152 | 95 / 132 | 163 / 176 |
| deim-x-coco | 800x1344 | 18.4 ms | 11.0 ms | 5.10 ms | 5.46 ms | 48.8 s | 66.5 s | 218 / 238 | 245 / 284 | 212 / 242 | 352 / 394 |
| detr-r101-coco | 800x1344 | 18.4 ms | 14.7 ms | 6.60 ms | 7.38 ms | 17.7 s | 35.0 s | 307 / 350 | 272 / 330 | 246 / 290 | 377 / 440 |
| detr-r50-coco | 800x1344 | 12.1 ms | 9.27 ms | 4.40 ms | 5.18 ms | 21.7 s | 33.4 s | 270 / 312 | 233 / 292 | 210 / 252 | 318 / 350 |
| dfine-l-coco | 800x1344 | 16.1 ms | 7.91 ms | 3.19 ms | 3.56 ms | 45.7 s | 58.7 s | 143 / 174 | 175 / 198 | 142 / 176 | 219 / 256 |
| dfine-m-coco | 800x1344 | 13.3 ms | 6.79 ms | 2.49 ms | 2.70 ms | 36.4 s | 54.6 s | 116 / 142 | 149 / 166 | 112 / 144 | 204 / 232 |
| dfine-n-coco | 800x1344 | 9.88 ms | 5.43 ms | 1.08 ms | 1.36 ms | 26.7 s | 64.4 s | 67 / 96 | 101 / 118 | 61 / 98 | 104 / 128 |
| dfine-s-coco | 800x1344 | 10.8 ms | 5.63 ms | 1.65 ms | 1.90 ms | 31.2 s | 51.4 s | 96 / 110 | 131 / 152 | 95 / 132 | 147 / 160 |
| dfine-x-coco | 800x1344 | 18.1 ms | 11.0 ms | 5.64 ms | 5.44 ms | 47.7 s | 107 s | 218 / 238 | 245 / 284 | 212 / 242 | 342 / 374 |
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 22.0 ms | 18.9 ms | 5.35 ms (backbone + FPN only) | 11.1 ms | 26.0 s | 15.6 s | 331 / 382 | 413 / 438 | 281 / 342 | 439 / 494 |
| grounding-dino-base | 800x1344 | 117 ms | 131 ms | 159 ms, fp32 engine (fixed 80-class text prompt) | 36.7 ms | 98.4 s | 130 s | 801 / 966 | 2669 / 2800 | 717 / 844 | 1153 / 1160 |
| grounding-dino-base | 320x320 | – | – | 17.6 ms, fp32 engine (fixed 80-class text prompt) | – | – | 119 s | – | – | – | 609 / 628 |
| grounding-dino-tiny | 800x1344 | 94.6 ms | 111 ms | 116 ms, fp32 engine (fixed 80-class text prompt) | 26.8 ms | 72.5 s | 104 s | 657 / 770 | 2550 / 2664 | 562 / 698 | 883 / 888 |
| grounding-dino-tiny | 320x320 | 60.2 ms | – | 13.6 ms, fp32 engine (network with fixed COCO prompts, standalone build) | 17.4 ms | – | – | 538 / 650 | – | 479 / 592 | 387 / 406 |
| llmdet-base | 800x1344 | 117 ms | 98.7 ms | 95.0 ms | 37.0 ms | 145 s | 166 s | 802 / 966 | 1304 / 1344 | 719 / 846 | 1339 / 1372 |
| llmdet-large | 800x1344 | 410 ms | 358 ms | 376 ms | 113 ms | 174 s | 183 s | 1788 / 2112 | 3285 / 3488 | 1408 / 1674 | 2915 / 2964 |
| llmdet-tiny | 800x1344 | 94.7 ms | 80.1 ms | 82.4 ms | 27.0 ms | 151 s | 164 s | 658 / 790 | 1186 / 1226 | 560 / 694 | 1113 / 1166 |
| lw-detr-large-coco | 800x1344 | 9.61 ms | 5.62 ms | 3.45 ms | 3.66 ms | 29.6 s | 56.0 s | 200 / 230 | 195 / 208 | 185 / 238 | 270 / 296 |
| lw-detr-medium-coco | 800x1344 | 8.59 ms | 3.74 ms | 2.30 ms | 2.56 ms | 22.4 s | 63.3 s | 123 / 136 | 147 / 174 | 122 / 166 | 185 / 212 |
| lw-detr-small-coco | 800x1344 | 8.44 ms | 3.63 ms | 1.36 ms | 1.92 ms | 23.0 s | 63.1 s | 85 / 118 | 116 / 134 | 90 / 120 | 121 / 130 |
| lw-detr-tiny-coco | 800x1344 | 6.93 ms | 2.98 ms | 0.999 ms | 1.53 ms | 21.6 s | 60.3 s | 80 / 92 | 112 / 130 | 85 / 114 | 116 / 128 |
| lw-detr-xlarge-coco | 800x1344 | 12.1 ms | 10.7 ms | 6.58 ms | 7.02 ms | 30.5 s | 57.5 s | 340 / 360 | 339 / 358 | 327 / 404 | 544 / 566 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 23.4 ms | 21.5 ms | 5.34 ms (backbone + FPN only) | 12.3 ms | 29.3 s | 18.3 s | 342 / 402 | 333 / 358 | 286 / 342 | 444 / 496 |
| mm-grounding-dino-base | 800x1344 | 117 ms | 132 ms | 158 ms, fp32 engine (fixed 80-class text prompt) | 36.8 ms | 105 s | 125 s | 802 / 966 | 2669 / 2800 | 719 / 846 | 1153 / 1160 |
| mm-grounding-dino-base | 320x320 | – | – | 17.7 ms, fp32 engine (fixed 80-class text prompt) | – | – | 134 s | – | – | – | 641 / 662 |
| mm-grounding-dino-large | 800x1344 | 411 ms | 359 ms | 378 ms | 113 ms | 175 s | 185 s | 1788 / 2112 | 3285 / 3488 | 1408 / 1674 | 2915 / 2964 |
| mm-grounding-dino-tiny | 800x1344 | 94.6 ms | 111 ms | 116 ms, fp32 engine (fixed 80-class text prompt) | 26.8 ms | 71.2 s | 104 s | 658 / 770 | 2555 / 2666 | 564 / 698 | 883 / 890 |
| mm-grounding-dino-tiny | 320x320 | 60.3 ms | – | 13.8 ms, fp32 engine (network with fixed COCO prompts, standalone build) | 17.5 ms | – | – | 539 / 652 | – | 480 / 594 | 387 / 408 |
| owlv2-b16 | 800x1344 | 31.1 ms | 28.5 ms | 18.4 ms | 18.0 ms | 10.6 s | 25.9 s | 423 / 446 | 487 / 530 | 425 / 466 | 655 / 726 |
| owlv2-l14 | 800x1344 | 156 ms | 141 ms | 95.9 ms | 87.7 ms | 12.4 s | 33.8 s | 1027 / 1062 | 1190 / 1242 | 1029 / 1062 | 1786 / 1820 |
| rf-detr-l-coco | 800x1344 | 8.51 ms | 5.32 ms | 2.87 ms | 3.20 ms | 28.7 s | 65.7 s | 129 / 156 | 164 / 182 | 135 / 180 | 203 / 222 |
| rf-detr-m-coco | 800x1344 | 8.64 ms | 4.92 ms | 2.10 ms | 2.35 ms | 27.8 s | 55.3 s | 120 / 142 | 156 / 166 | 132 / 182 | 194 / 216 |
| rf-detr-n-coco | 800x1344 | 7.62 ms | 4.58 ms | 1.15 ms | 1.51 ms | 25.8 s | 60.1 s | 105 / 130 | 141 / 156 | 123 / 174 | 179 / 208 |
| rf-detr-s-coco | 800x1344 | 7.99 ms | 4.56 ms | 1.83 ms | 2.08 ms | 24.4 s | 52.5 s | 114 / 136 | 150 / 162 | 128 / 178 | 188 / 214 |
| rf-detr-seg-2xl-coco | 800x1344 | 19.6 ms | 16.9 ms | 8.62 ms | 8.53 ms | 44.6 s | 69.2 s | 192 / 224 | 245 / 308 | 216 / 268 | 334 / 366 |
| rf-detr-seg-l-coco | 800x1344 | 11.7 ms | 7.08 ms | 3.30 ms | 3.50 ms | 31.5 s | 68.5 s | 143 / 160 | 190 / 208 | 165 / 222 | 218 / 234 |
| rf-detr-seg-m-coco | 800x1344 | 11.3 ms | 6.86 ms | 2.50 ms | 2.77 ms | 32.1 s | 72.4 s | 134 / 166 | 172 / 194 | 155 / 208 | 208 / 228 |
| rf-detr-seg-n-coco | 800x1344 | 9.50 ms | 6.59 ms | 1.52 ms | 1.90 ms | 31.2 s | 54.0 s | 119 / 138 | 158 / 166 | 140 / 200 | 189 / 218 |
| rf-detr-seg-s-coco | 800x1344 | 9.65 ms | 6.55 ms | 2.00 ms | 2.32 ms | 29.8 s | 63.6 s | 126 / 142 | 162 / 190 | 147 / 204 | 197 / 224 |
| rf-detr-seg-xl-coco | 800x1344 | 14.5 ms | 10.8 ms | 5.20 ms | 5.39 ms | 35.3 s | 92.5 s | 165 / 182 | 212 / 246 | 187 / 246 | 302 / 326 |
| rtdetrv2-l-coco | 800x1344 | 12.1 ms | 7.29 ms | 3.32 ms | 3.70 ms | 41.6 s | 48.3 s | 158 / 180 | 204 / 238 | 174 / 244 | 255 / 286 |
| rtdetrv2-m-coco | 800x1344 | 9.56 ms | 5.35 ms | 2.42 ms | 2.75 ms | 31.5 s | 43.7 s | 136 / 170 | 177 / 206 | 144 / 194 | 199 / 222 |
| rtdetrv2-ms-coco | 800x1344 | 9.27 ms | 5.82 ms | 2.62 ms | 2.92 ms | 28.3 s | 44.2 s | 147 / 182 | 193 / 220 | 150 / 204 | 244 / 288 |
| rtdetrv2-s-coco | 800x1344 | 7.66 ms | 4.22 ms | 1.81 ms | 2.13 ms | 37.0 s | 42.2 s | 114 / 146 | 152 / 182 | 118 / 170 | 187 / 218 |
| rtdetrv2-x-coco | 800x1344 | 14.4 ms | 10.9 ms | 5.23 ms | 5.64 ms | 44.2 s | 54.6 s | 234 / 258 | 269 / 296 | 239 / 320 | 381 / 430 |
| rtdetrv4-l-coco | 800x1344 | 16.0 ms | 7.98 ms | 3.92 ms | 3.55 ms | 56.2 s | 97.8 s | 143 / 172 | 178 / 198 | 142 / 176 | 209 / 236 |
| rtdetrv4-m-coco | 800x1344 | 13.4 ms | 6.62 ms | 2.94 ms | 2.71 ms | 49.0 s | 82.2 s | 116 / 142 | 152 / 186 | 112 / 144 | 197 / 234 |
| rtdetrv4-s-coco | 800x1344 | 10.8 ms | 5.52 ms | 2.06 ms | 1.90 ms | 44.6 s | 69.6 s | 96 / 110 | 134 / 152 | 95 / 132 | 151 / 174 |
| rtdetrv4-x-coco | 800x1344 | 18.4 ms | 11.0 ms | 5.69 ms | 5.47 ms | 58.7 s | 103 s | 218 / 238 | 248 / 284 | 212 / 242 | 342 / 374 |
| rtmdet-l-coco | 800x1344 | 9.50 ms | 10.6 ms | 3.59 ms | 4.18 ms | 17.2 s | 25.0 s | 170 / 210 | 178 / 226 | 155 / 250 | 283 / 318 |
| rtmdet-m-coco | 800x1344 | 7.54 ms | 4.78 ms | 2.39 ms | 2.82 ms | 15.7 s | 22.4 s | 92 / 112 | 115 / 130 | 81 / 212 | 156 / 212 |
| rtmdet-m-person | 800x1344 | 7.27 ms | 4.44 ms | 2.38 ms | 2.47 ms | 15.5 s | 24.8 s | 92 / 112 | 115 / 128 | 81 / 210 | 153 / 190 |
| rtmdet-nano-person | 800x1344 | 7.54 ms | 4.23 ms | 0.769 ms | 1.15 ms | 16.3 s | 22.6 s | 9 / 28 | 48 / 64 | 13 / 48 | 49 / 58 |
| rtmdet-s-coco | 800x1344 | 6.09 ms | 3.56 ms | 1.19 ms | 1.87 ms | 14.3 s | 20.1 s | 49 / 82 | 76 / 98 | 43 / 122 | 93 / 130 |
| rtmdet-tiny-coco | 800x1344 | 5.80 ms | 3.43 ms | 0.962 ms | 1.61 ms | 13.7 s | 19.3 s | 36 / 56 | 64 / 94 | 33 / 100 | 80 / 122 |
| rtmdet-x-coco | 800x1344 | 12.9 ms | 11.8 ms | 6.17 ms | 6.29 ms | 18.6 s | 27.8 s | 254 / 298 | 271 / 292 | 235 / 338 | 471 / 504 |
| tatr-detection | 800x1344 | 2.88 ms | 4.05 ms | 1.14 ms (network at 476x800 only, no resize or object decoding) | 1.71 ms | 14.9 s | 27.1 s | 119 / 142 | 150 / 176 | 110 / 140 | 86 / 104 |
| tatr-structure | 800x1344 | 4.02 ms | 4.26 ms | 1.63 ms (network at 595x1000 only, no resize or object decoding) | 2.33 ms | 15.1 s | 27.2 s | 135 / 162 | 166 / 218 | 121 / 162 | 101 / 116 |
| tatr-structure-v1.1 | 800x1344 | 4.01 ms | 4.23 ms | 1.63 ms (network at 595x1000 only, no resize or object decoding) | 2.33 ms | 15.2 s | 27.2 s | 135 / 162 | 166 / 218 | 121 / 162 | 101 / 116 |
| yolox-l | 800x1344 | 7.96 ms | 6.15 ms | 3.10 ms | 3.73 ms | 15.3 s | 21.2 s | 151 / 170 | 173 / 208 | 151 / 232 | 279 / 324 |
| yolox-m | 800x1344 | 6.18 ms | 3.70 ms | 2.03 ms | 2.12 ms | 13.4 s | 20.1 s | 87 / 112 | 111 / 132 | 90 / 194 | 152 / 194 |
| yolox-s | 800x1344 | 5.30 ms | 2.95 ms | 1.02 ms | 1.51 ms | 12.7 s | 17.2 s | 46 / 60 | 74 / 96 | 52 / 100 | 86 / 126 |
| yolox-tiny | 800x1344 | 5.20 ms | 2.87 ms | 0.561 ms | 1.10 ms | 13.1 s | 23.7 s | 22 / 56 | 58 / 94 | 27 / 118 | 62 / 90 |
| yolox-x | 800x1344 | 11.3 ms | 11.3 ms | 5.28 ms | 5.96 ms | 15.8 s | 24.1 s | 246 / 280 | 265 / 296 | 243 / 340 | 432 / 478 |
| parseq | 32x128 | 2.60 ms | 8.80 ms | 1.67 ms | 1.64 ms | 19.9 s | 114 s | 114 / 202 | 111 / 118 | 114 / 202 | 148 / 168 |
| parseq-tiny | 32x128 | 1.69 ms | 1.54 ms | 1.67 ms | 1.44 ms | 18.0 s | 102 s | 78 / 116 | 76 / 94 | 78 / 116 | 82 / 90 |
| ppocrv5-mobile | 1080x1920 | 101 ms | 115 ms | 2.68 ms (text detection network only) | 24.6 ms | 75.0 s | 156 s | 303 / 372 | 292 / 448 | 231 / 394 | 241 / 268 |
| ppocrv5-server | 1080x1920 | 241 ms | 277 ms | 25.1 ms (text detection network only) | 71.8 ms | 105 s | 40.6 s | 615 / 732 | 958 / 1132 | 475 / 672 | 1131 / 1146 |
| ppocrv6-medium | 1080x1920 | 215 ms | 230 ms | 17.4 ms (text detection network only) | 58.5 ms | 42.0 s | 66.3 s | 663 / 680 | 2876 / 2904 | 351 / 400 | 505 / 526 |
| ppocrv6-small | 1080x1920 | 78.2 ms | 143 ms | 4.49 ms (text detection network only) | 24.3 ms | 46.8 s | 54.2 s | 295 / 336 | 1377 / 1394 | 184 / 316 | 224 / 270 |
| ppocrv6-tiny | 1080x1920 | 40.5 ms | 55.0 ms | 2.00 ms (text detection network only) | 14.4 ms | 50.2 s | 46.1 s | 262 / 308 | 703 / 718 | 142 / 208 | 228 / 298 |
| dwpose-l | 1080x1920 | 7.56 ms | 5.75 ms | 3.33 ms (network on person crops only) | 3.67 ms | 14.8 s | 20.0 s | 204 / 282 | 197 / 216 | 175 / 226 | 277 / 294 |
| dwpose-l-384 | 1080x1920 | 16.1 ms | 11.9 ms | 7.46 ms (network on person crops only) | 7.20 ms | 14.9 s | 20.6 s | 300 / 380 | 253 / 296 | 234 / 340 | 347 / 370 |
| dwpose-m | 1080x1920 | 5.27 ms | 3.80 ms | 2.13 ms (network on person crops only) | 2.48 ms | 12.9 s | 18.9 s | 162 / 218 | 156 / 174 | 141 / 200 | 203 / 228 |
| dwpose-s | 1080x1920 | 3.45 ms | 2.27 ms | 1.17 ms (network on person crops only) | 1.65 ms | 11.8 s | 16.7 s | 129 / 178 | 135 / 150 | 117 / 160 | 149 / 170 |
| dwpose-t | 1080x1920 | 3.03 ms | 3.63 ms | 0.940 ms (network on person crops only) | 1.42 ms | 17.4 s | 16.1 s | 113 / 156 | 129 / 148 | 104 / 154 | 136 / 160 |
| gem-x-body | 360x640 | 76.8 ms | 78.5 ms | 37.8 ms (network on person crops only) | 39.2 ms | 29.0 s | 69.6 s | 2054 / 2086 | 1968 / 2006 | 1905 / 1988 | 3728 / 3774 |
| gem-x-body | 1080x1920 | 222 ms | 226 ms | 59.3 ms (network on person crops only) | 110 ms | 37.1 s | 61.6 s | 2177 / 2224 | 2023 / 2104 | 1951 / 1988 | 3783 / 3826 |
| hrnet-w32 | 1080x1920 | 13.6 ms | 9.94 ms | 5.18 ms (network on person crops only) | 6.07 ms | 21.1 s | 25.5 s | 203 / 300 | 178 / 214 | 154 / 214 | 216 / 254 |
| hrnet-w32-384 | 1080x1920 | 29.5 ms | 19.6 ms | 10.7 ms (network on person crops only) | 11.7 ms | 21.5 s | 26.3 s | 360 / 478 | 211 / 234 | 249 / 334 | 296 / 320 |
| hrnet-w48 | 1080x1920 | 25.7 ms | 21.2 ms | 9.46 ms (network on person crops only) | 9.92 ms | 21.3 s | 26.9 s | 270 / 366 | 245 / 282 | 221 / 284 | 346 / 388 |
| hrnet-w48-384 | 1080x1920 | 58.1 ms | 46.0 ms | 22.3 ms (network on person crops only) | 20.1 ms | 22.6 s | 28.3 s | 408 / 460 | 278 / 300 | 297 / 340 | 427 / 454 |
| mediapipe-face-landmarker | 256x256 | 2.13 ms | 2.54 ms | fails: unsupported: the ONNX export traces the 128x128 net input to a 1x1 feature map for a 2x2 kernel (RuntimeError: kernel size can't be greater than actual input size), so no engine can be built | – | 12.4 s | – | 7 / 52 | 38 / 94 | – | – |
| mediapipe-face-landmarker | 1080x1920 | 0.764 ms | 8.61 ms | 0.588 ms (network on person crops only) | – | 26.2 s | 46.3 s | 27 / 72 | 71 / 108 | – | 38 / 100 |
| mediapipe-hand-landmarker | 640x960 | 1.12 ms | 1.18 ms | fails: unsupported: torch.export of the generic tflite executor fails (Constant net.lifted_tensor_0 is mutated in the forward method), so no ONNX / engine can be built | – | 8.55 s | – | 18 / 34 | 50 / 134 | – | – |
| mediapipe-hand-landmarker | 1080x1920 | 1.15 ms | 4.89 ms | 0.263 ms (network on person crops only) | – | 23.8 s | 12.2 s | 33 / 54 | 117 / 130 | – | 108 / 138 |
| nlf-l | 360x640 | 20.7 ms | 69.5 ms | 28.2 ms (network on person crops only) | 10.3 ms | 22.8 s | 37.2 s | 317 / 352 | 686 / 724 | 339 / 408 | 1086 / 1118 |
| nlf-l | 1080x1920 | 58.9 ms | 138 ms | 32.7 ms (network on person crops only) | 28.6 ms | 15.0 s | 38.1 s | 454 / 592 | 724 / 764 | 448 / 528 | 732 / 776 |
| retinaface-mobilenet0.25 | 1080x1920 | 3.68 ms | 2.16 ms | 0.982 ms (network only) | 1.64 ms | 8.87 s | 53.5 s | 84 / 108 | 125 / 148 | 127 / 172 | 133 / 144 |
| retinaface-resnet50 | 1080x1920 | 22.6 ms | 16.5 ms | 9.10 ms (network only) | 10.2 ms | 9.56 s | 20.4 s | 301 / 382 | 374 / 444 | 274 / 324 | 451 / 462 |
| rf-detr-keypoint-preview | 1080x1920 | 12.9 ms | 7.82 ms | 4.28 ms (network on person crops only) | 4.58 ms | – | 67.2 s | 150 / 190 | 160 / 180 | 175 / 232 | 264 / 294 |
| rtmo-l | 1080x1920 | 9.84 ms | 7.07 ms | 2.90 ms (network on person crops only) | 3.63 ms | 18.9 s | 39.6 s | 208 / 246 | 192 / 224 | 179 / 238 | 277 / 306 |
| rtmo-m | 1080x1920 | 7.48 ms | 4.99 ms | 2.03 ms (network on person crops only) | 2.45 ms | 18.0 s | 39.4 s | 166 / 192 | 146 / 170 | 133 / 184 | 194 / 232 |
| rtmo-s | 1080x1920 | 6.38 ms | 6.74 ms | 1.21 ms (network on person crops only) | 1.66 ms | 21.1 s | 36.7 s | 142 / 160 | 121 / 136 | 103 / 150 | 133 / 164 |
| rtmo-t | 1080x1920 | 6.65 ms | 6.68 ms | 0.886 ms (network on person crops only) | 1.29 ms | 20.7 s | 36.8 s | 121 / 156 | 111 / 134 | 84 / 124 | 112 / 150 |
| rtmpose-l | 1080x1920 | 7.08 ms | 5.32 ms | 3.20 ms (network on person crops only) | 3.33 ms | 14.2 s | 19.4 s | 193 / 260 | 185 / 194 | 165 / 222 | 230 / 266 |
| rtmpose-l-384 | 1080x1920 | 14.9 ms | 10.7 ms | 7.08 ms (network on person crops only) | 6.59 ms | 15.0 s | 20.3 s | 289 / 316 | 242 / 274 | 223 / 302 | 297 / 322 |
| rtmpose-l-halpe26 | 1080x1920 | 7.09 ms | 5.34 ms | 3.20 ms (network on person crops only) | 3.32 ms | 14.3 s | 19.6 s | 194 / 260 | 186 / 194 | 165 / 220 | 231 / 266 |
| rtmpose-l-halpe26-384 | 1080x1920 | 14.9 ms | 10.6 ms | 7.08 ms (network on person crops only) | 6.60 ms | 15.1 s | 20.6 s | 290 / 316 | 243 / 276 | 224 / 302 | 299 / 322 |
| rtmpose-m | 1080x1920 | 4.91 ms | 3.42 ms | 2.02 ms (network on person crops only) | 2.21 ms | 12.7 s | 17.8 s | 153 / 196 | 147 / 172 | 133 / 176 | 157 / 176 |
| rtmpose-m-384 | 1080x1920 | 10.4 ms | 7.09 ms | 4.33 ms (network on person crops only) | 4.20 ms | 13.6 s | 18.6 s | 224 / 316 | 190 / 212 | 177 / 256 | 212 / 242 |
| rtmpose-m-ap10k | 1080x1920 | 6.26 ms | 4.54 ms | 2.57 ms (network on person crops only) | 2.66 ms | 13.0 s | 18.2 s | 169 / 238 | 176 / 192 | 141 / 176 | 172 / 188 |
| rtmpose-m-face6 | 1080x1920 | 6.59 ms | 4.79 ms | 2.67 ms (network on person crops only) | 2.90 ms | 12.8 s | 18.4 s | 175 / 258 | 182 / 192 | 148 / 196 | 216 / 240 |
| rtmpose-m-halpe26 | 1080x1920 | 4.92 ms | 3.44 ms | 2.02 ms (network on person crops only) | 2.18 ms | 12.9 s | 18.0 s | 154 / 196 | 148 / 172 | 133 / 176 | 160 / 180 |
| rtmpose-m-halpe26-384 | 1080x1920 | 10.4 ms | 7.12 ms | 4.34 ms (network on person crops only) | 4.18 ms | 13.7 s | 18.9 s | 225 / 316 | 190 / 212 | 178 / 256 | 212 / 238 |
| rtmpose-m-hand5 | 1080x1920 | 6.26 ms | 4.51 ms | 2.58 ms (network on person crops only) | 2.67 ms | 12.9 s | 18.3 s | 169 / 238 | 176 / 192 | 141 / 194 | 174 / 192 |
| rtmpose-s | 1080x1920 | 3.20 ms | 2.07 ms | 1.06 ms (network on person crops only) | 1.43 ms | 11.5 s | 16.5 s | 124 / 156 | 129 / 150 | 112 / 152 | 137 / 170 |
| rtmpose-s-face6 | 1080x1920 | 3.95 ms | 2.69 ms | 1.28 ms (network on person crops only) | 1.80 ms | 11.9 s | 16.9 s | 143 / 218 | 164 / 190 | 126 / 156 | 158 / 178 |
| rtmpose-s-halpe26 | 1080x1920 | 3.21 ms | 2.11 ms | 1.07 ms (network on person crops only) | 1.45 ms | 11.7 s | 16.6 s | 124 / 156 | 130 / 150 | 112 / 156 | 138 / 170 |
| rtmpose-t | 1080x1920 | 2.78 ms | 4.07 ms | 0.866 ms (network on person crops only) | 1.24 ms | 16.4 s | 15.9 s | 109 / 152 | 125 / 148 | 100 / 152 | 127 / 164 |
| rtmpose-t-face6 | 1080x1920 | 3.42 ms | 2.23 ms | 1.04 ms (network on person crops only) | 1.57 ms | 11.5 s | – | 127 / 194 | 159 / 168 | 116 / 154 | 83 / 106 |
| rtmpose-t-halpe26 | 1080x1920 | 2.80 ms | 1.94 ms | 0.871 ms (network on person crops only) | 1.24 ms | 13.5 s | 17.2 s | 109 / 154 | 125 / 128 | 101 / 132 | 128 / 164 |
| rtmpose-x-halpe26-384 | 1080x1920 | 26.3 ms | 21.1 ms | 13.3 ms (network on person crops only) | 12.2 ms | 17.4 s | 23.0 s | 369 / 440 | 262 / 298 | 285 / 400 | 430 / 456 |
| rtmw-l | 1080x1920 | 15.2 ms | 9.34 ms | 5.17 ms (network on person crops only) | 6.03 ms | 18.8 s | 24.9 s | 256 / 328 | 242 / 264 | 221 / 294 | 354 / 396 |
| rtmw-l-384 | 1080x1920 | 31.5 ms | 19.5 ms | 11.2 ms (network on person crops only) | 11.4 ms | 19.8 s | 26.8 s | 371 / 488 | 298 / 344 | 280 / 392 | 424 / 452 |
| rtmw-m | 1080x1920 | 10.8 ms | 6.23 ms | 3.34 ms (network on person crops only) | 3.94 ms | 18.7 s | 23.1 s | 181 / 226 | 183 / 202 | 168 / 230 | 231 / 256 |
| rtmw-x | 1080x1920 | 24.1 ms | 15.3 ms | 8.47 ms (network on person crops only) | 9.38 ms | 20.4 s | 27.0 s | 335 / 410 | 320 / 328 | 291 / 376 | 497 / 514 |
| rtmw-x-384 | 1080x1920 | 50.5 ms | 35.8 ms | 19.3 ms (network on person crops only) | 19.5 ms | 31.1 s | 29.8 s | 466 / 632 | 361 / 388 | 366 / 474 | 581 / 624 |
| sam-3d-body-dinov3-h | 512x512 | 285 ms | 329 ms (image encoder compiled; decoders eager) | 29.6 ms (image encoder on the body crop only; decoders, hand crops and MHR outside) | 110 ms | 21.5 s | 43.7 s | 2241 / 2278 | 2864 / 2896 | 2106 / 2350 | 4456 / 4486 |
| sapiens2-pose-0.4b | 335x500 | 126 ms | 103 ms | 61.5 ms (network on person crops only) | 59.9 ms | 31.8 s | 58.9 s | 1095 / 1160 | 1034 / 1082 | 957 / 1060 | 2005 / 2052 |
| sapiens2-pose-1b | 335x500 | 351 ms | 300 ms | 184 ms (network on person crops only) | 177 ms | 45.6 s | 123 s | 3229 / 3326 | 3168 / 3246 | 3094 / 3226 | 6246 / 6272 |
| vitpose-base | 1080x1920 | 17.4 ms | 16.4 ms | 8.88 ms (network on person crops only) | 9.18 ms | 10.5 s | 35.8 s | 299 / 322 | 597 / 622 | 256 / 282 | 473 / 516 |
| vitpose-base-simple | 1080x1920 | 17.6 ms | 16.0 ms | 9.36 ms (network on person crops only) | 8.60 ms | 11.8 s | 35.0 s | 312 / 342 | 590 / 622 | 281 / 304 | 499 / 550 |
| vitpose-plus-base | 1080x1920 | 17.4 ms | 16.4 ms | 8.87 ms (network on person crops only) | 9.15 ms | 10.6 s | 35.0 s | 299 / 322 | 597 / 622 | 265 / 304 | 473 / 516 |
| vitpose-plus-huge | 1080x1920 | 102 ms | 92.9 ms | 58.7 ms (network on person crops only) | 55.7 ms | 21.2 s | 47.3 s | 1382 / 1424 | 1641 / 1682 | 1335 / 1364 | 2595 / 2654 |
| vitpose-plus-large | 1080x1920 | 52.3 ms | 46.9 ms | 29.3 ms (network on person crops only) | 28.1 ms | 17.9 s | 39.0 s | 736 / 762 | 1014 / 1062 | 691 / 722 | 1312 / 1338 |
| vitpose-plus-small | 1080x1920 | 7.37 ms | 5.58 ms | 3.39 ms (network on person crops only) | 3.76 ms | – | – | 172 / 238 | 180 / 212 | 120 / 158 | unknown |
| yunet-n | 1080x1920 | 2.91 ms | 1.79 ms | 0.794 ms (network only) | 1.47 ms | 8.40 s | 12.1 s | 96 / 126 | 124 / 144 | 103 / 148 | 119 / 150 |
| yunet-s | 1080x1920 | 2.60 ms | 1.65 ms | 0.680 ms (network only) | 1.35 ms | 7.92 s | 13.4 s | 96 / 124 | 124 / 144 | 103 / 146 | 114 / 146 |
| bioclip | 224x224 | 2.26 ms | 2.47 ms | 1.13 ms (image to final tokens, no pooling) | 1.32 ms | 6.53 s | 23.7 s | 235 / 270 | 247 / 372 | 172 / 210 | 199 / 200 |
| bioclip-2 | 224x224 | 6.09 ms | 6.28 ms | 4.18 ms (image to final tokens, no pooling) | 3.86 ms | 9.01 s | 31.9 s | 654 / 688 | 659 / 756 | 591 / 628 | 622 / 642 |
| c-radio-v3-b | 224x224 | 2.27 ms | 7.33 ms | 1.19 ms | 1.31 ms | 8.29 s | 37.4 s | 234 / 308 | 278 / 306 | 216 / 246 | 427 / 454 |
| c-radio-v3-g | 224x224 | 14.8 ms | 25.5 ms | 10.3 ms | 10.5 ms | 16.5 s | 57.1 s | 2263 / 2308 | 2329 / 2368 | 2267 / 2290 | 4483 / 4530 |
| c-radio-v3-h | 224x224 | 9.05 ms | 18.1 ms | 6.62 ms | 6.75 ms | 14.7 s | 44.7 s | 1286 / 1348 | 1350 / 1386 | 1289 / 1308 | 2558 / 2586 |
| c-radio-v3-l | 224x224 | 4.80 ms | 11.8 ms | 3.06 ms | 3.08 ms | 11.3 s | 41.8 s | 651 / 688 | 710 / 746 | 647 / 686 | 1297 / 1350 |
| c-radio-v4-h | 224x224 | 9.07 ms | 17.9 ms | 6.64 ms | 6.72 ms | 12.9 s | 51.2 s | 1286 / 1348 | 1351 / 1388 | 1289 / 1308 | 2558 / 2586 |
| c-radio-v4-so400m | 224x224 | 6.33 ms | 14.2 ms | 3.75 ms | 3.98 ms | 11.5 s | 49.0 s | 861 / 910 | 927 / 966 | 864 / 888 | 1695 / 1740 |
| clip-b16-laion2b | 224x224 | 2.26 ms | 2.41 ms | 1.12 ms | 1.32 ms | 6.49 s | 24.3 s | 235 / 270 | 237 / 266 | 172 / 210 | 394 / 422 |
| clip-b16-openai | 224x224 | 2.31 ms | 2.39 ms | 1.11 ms | 1.31 ms | 6.37 s | 14.6 s | 236 / 270 | 237 / 266 | 172 / 230 | 394 / 422 |
| clip-h14-378-dfn5b | 224x224 | 11.6 ms | 11.8 ms | 7.85 ms | 7.92 ms | 13.6 s | 58.9 s | 1285 / 1330 | 1290 / 1328 | 1221 / 1270 | 2468 / 2510 |
| clip-h14-dfn5b | 224x224 | 11.6 ms | 11.5 ms | 7.76 ms | 7.87 ms | 13.0 s | 36.3 s | 1284 / 1330 | 1289 / 1310 | 1219 / 1272 | 2465 / 2490 |
| clip-h14-laion2b | 224x224 | 11.4 ms | 11.6 ms | 7.84 ms | 7.94 ms | 14.3 s | 40.6 s | 1282 / 1310 | 1289 / 1310 | 1219 / 1252 | 2467 / 2492 |
| clip-l14-336-openai | 224x224 | 6.27 ms | 6.36 ms | 4.25 ms | 3.90 ms | 10.7 s | 33.1 s | 656 / 688 | 658 / 686 | 591 / 648 | 1235 / 1264 |
| clip-l14-datacompxl | 224x224 | 6.11 ms | 6.24 ms | 4.19 ms | 3.89 ms | 10.5 s | 32.1 s | 654 / 688 | 658 / 686 | 591 / 628 | 1232 / 1282 |
| clip-l14-dfn2b | 224x224 | 6.26 ms | 6.16 ms | 4.14 ms | 3.91 ms | 11.4 s | 26.6 s | 656 / 688 | 658 / 686 | 591 / 628 | 1230 / 1280 |
| clip-l14-laion2b | 224x224 | 6.11 ms | 6.19 ms | 4.19 ms | 3.88 ms | 10.4 s | 32.0 s | 654 / 688 | 658 / 686 | 591 / 628 | 1232 / 1282 |
| clip-l14-openai | 224x224 | 6.28 ms | 6.17 ms | 4.14 ms | 3.89 ms | 10.2 s | 23.0 s | 656 / 688 | 658 / 686 | 591 / 628 | 1230 / 1280 |
| convnext_base.fb_in22k | 224x224 | 5.93 ms | 3.21 ms | 1.51 ms | 1.55 ms | 10.2 s | 29.9 s | 209 / 214 | 321 / 334 | 174 / 214 | 480 / 494 |
| convnext_large.fb_in22k | 224x224 | 5.96 ms | 3.34 ms | 2.50 ms | 2.52 ms | 9.87 s | 46.7 s | 420 / 430 | 639 / 650 | 383 / 430 | 983 / 1006 |
| convnext_small.fb_in22k | 224x224 | 6.16 ms | 3.36 ms | 1.16 ms | 1.35 ms | 9.51 s | 35.1 s | 134 / 150 | 210 / 230 | 100 / 150 | 277 / 292 |
| convnext_tiny.fb_in22k | 224x224 | 3.45 ms | 2.08 ms | 0.726 ms | 0.882 ms | 12.0 s | 33.9 s | 93 / 108 | 148 / 170 | 59 / 108 | 183 / 200 |
| dinov2-vitb14 | 224x224 | 2.27 ms | 2.20 ms | 1.30 ms | 1.45 ms | 9.52 s | 25.2 s | 237 / 268 | 240 / 266 | 175 / 228 | 367 / 384 |
| dinov2-vitb14-reg | 224x224 | 2.34 ms | 2.30 ms | 1.33 ms | 1.46 ms | 6.12 s | 29.2 s | 237 / 268 | 240 / 246 | 178 / 228 | 399 / 402 |
| dinov2-vitg14 | 224x224 | 18.9 ms | 18.3 ms | 12.0 ms | 12.3 ms | 19.0 s | 46.5 s | 2248 / 2288 | 2267 / 2290 | 2186 / 2250 | 4392 / 4410 |
| dinov2-vitg14-reg | 224x224 | 18.9 ms | 18.3 ms | 12.0 ms | 12.3 ms | 15.4 s | 56.9 s | 2217 / 2228 | 2267 / 2290 | 2191 / 2250 | 4400 / 4418 |
| dinov2-vitl14 | 224x224 | 6.24 ms | 6.03 ms | 4.25 ms | 3.88 ms | 13.2 s | 33.5 s | 654 / 688 | 661 / 666 | 594 / 628 | 1235 / 1262 |
| dinov2-vitl14-reg | 224x224 | 6.31 ms | 6.17 ms | 4.27 ms | 3.89 ms | 9.55 s | 42.0 s | 655 / 688 | 661 / 666 | 597 / 628 | 1237 / 1242 |
| dinov2-vits14 | 224x224 | 1.33 ms | 2.02 ms | 0.601 ms | 0.847 ms | 9.99 s | 22.9 s | 111 / 140 | 111 / 140 | 48 / 80 | 141 / 160 |
| dinov2-vits14-reg | 224x224 | 1.37 ms | 2.19 ms | 0.614 ms | 0.845 ms | 6.11 s | 32.1 s | 111 / 140 | 111 / 118 | 49 / 80 | 145 / 164 |
| dinov3-convnext-base | 224x224 | 5.54 ms | 3.41 ms | 1.45 ms | 1.55 ms | 11.4 s | 29.6 s | 208 / 232 | 241 / 252 | 175 / 214 | 400 / 430 |
| dinov3-convnext-large | 224x224 | 5.63 ms | 4.30 ms | 2.50 ms | 2.52 ms | 11.3 s | 30.0 s | 419 / 430 | 459 / 470 | 385 / 432 | 804 / 824 |
| dinov3-convnext-small | 224x224 | 5.50 ms | 3.41 ms | 1.17 ms | 1.35 ms | 10.6 s | 25.9 s | 133 / 148 | 165 / 188 | 101 / 152 | 232 / 252 |
| dinov3-convnext-tiny | 224x224 | 3.15 ms | 1.96 ms | 0.681 ms | 0.878 ms | 7.76 s | 22.8 s | 92 / 108 | 123 / 148 | 59 / 110 | 126 / 158 |
| dinov3-vitb16 | 224x224 | 2.47 ms | 2.85 ms | 1.14 ms | 1.35 ms | 16.4 s | 25.0 s | 233 / 248 | 236 / 244 | 167 / 210 | 393 / 480 |
| dinov3-vith16plus | 224x224 | 12.6 ms | 13.6 ms | 7.86 ms | 8.39 ms | 29.7 s | 99.2 s | 1679 / 1730 | 1699 / 1726 | 1609 / 1648 | 3280 / 3628 |
| dinov3-vitl16 | 224x224 | 5.24 ms | 6.88 ms | 2.98 ms | 3.19 ms | 25.9 s | 34.4 s | 649 / 688 | 655 / 666 | 583 / 628 | 1226 / 1418 |
| dinov3-vits16 | 224x224 | 1.20 ms | 3.24 ms | 0.564 ms | 0.821 ms | 13.2 s | 25.0 s | 109 / 128 | 109 / 124 | 44 / 68 | 107 / 120 |
| pe-core-b16-224 | 224x224 | 2.58 ms | 2.50 ms | 1.17 ms | 1.41 ms | 8.71 s | 25.8 s | 251 / 288 | 251 / 286 | 218 / 248 | 409 / 460 |
| pe-core-g14-448 | 224x224 | 26.3 ms | 24.5 ms | 15.0 ms | 17.2 ms | 29.9 s | 106 s | 3672 / 3712 | 3667 / 3690 | 3639 / 3652 | 7189 / 7230 |
| pe-core-l14-336 | 224x224 | 6.80 ms | 6.53 ms | 4.34 ms | 4.07 ms | 13.9 s | 50.1 s | 681 / 708 | 683 / 706 | 648 / 672 | 1260 / 1286 |
| pe-core-s16-384 | 224x224 | 1.30 ms | 2.39 ms | 0.581 ms | 0.853 ms | 8.75 s | 36.7 s | 114 / 144 | 113 / 122 | 82 / 124 | 145 / 166 |
| pe-core-t16-384 | 224x224 | 0.922 ms | 2.29 ms | 0.432 ms | 0.630 ms | 8.89 s | 36.1 s | 79 / 98 | 78 / 96 | 47 / 58 | 79 / 88 |
| pe-spatial-b16-512 | 224x224 | 2.52 ms | 2.67 ms | 1.20 ms | 1.34 ms | 8.67 s | 35.1 s | 237 / 268 | 237 / 266 | 176 / 208 | 397 / 422 |
| pe-spatial-g14-448 | 224x224 | 26.3 ms | 24.3 ms | 14.9 ms | 17.0 ms | 28.3 s | 126 s | 3615 / 3652 | 3608 / 3630 | 3552 / 3632 | 7136 / 7156 |
| pe-spatial-l14-448 | 224x224 | 6.71 ms | 6.59 ms | 4.35 ms | 3.99 ms | 13.7 s | 53.4 s | 656 / 688 | 658 / 686 | 594 / 632 | 1235 / 1284 |
| pe-spatial-s16-512 | 224x224 | 1.25 ms | 2.67 ms | 0.580 ms | 0.827 ms | 8.67 s | 35.3 s | 111 / 122 | 110 / 120 | 48 / 62 | 142 / 144 |
| pe-spatial-t16-512 | 224x224 | 0.907 ms | 2.12 ms | 0.426 ms | 0.611 ms | 8.45 s | 33.1 s | 78 / 96 | 77 / 96 | 15 / 18 | 78 / 88 |
| siglip2-b16-256 | 224x224 | 2.33 ms | 2.53 ms | 1.13 ms | 1.38 ms | 6.89 s | 24.3 s | 248 / 288 | 250 / 266 | 217 / 250 | 407 / 440 |
| siglip2-b16-512 | 224x224 | 2.33 ms | 2.75 ms | 1.14 ms | 1.38 ms | 6.85 s | 24.3 s | 249 / 288 | 251 / 286 | 218 / 250 | 408 / 460 |
| siglip2-g16-256 | 224x224 | 14.8 ms | 15.3 ms | 9.99 ms | 10.7 ms | 17.9 s | 51.2 s | 2294 / 2330 | 2307 / 2348 | 2264 / 2290 | 4441 / 4474 |
| siglip2-g16-384 | 224x224 | 14.8 ms | 16.9 ms | 10.2 ms | 10.7 ms | 19.3 s | 54.1 s | 2295 / 2330 | 2308 / 2348 | 2265 / 2290 | 4442 / 4474 |
| siglip2-l16-256 | 224x224 | 4.83 ms | 5.15 ms | 2.93 ms | 3.16 ms | 10.8 s | 31.7 s | 675 / 708 | 679 / 708 | 644 / 670 | 1253 / 1282 |
| siglip2-l16-512 | 224x224 | 4.83 ms | 5.38 ms | 2.91 ms | 3.17 ms | 11.1 s | 28.2 s | 676 / 708 | 681 / 706 | 645 / 670 | 1252 / 1278 |
| siglip2-so400m14-224 | 224x224 | 6.51 ms | 6.71 ms | 3.77 ms | 4.13 ms | 12.3 s | 34.7 s | 891 / 910 | 887 / 908 | 859 / 890 | 1659 / 1674 |
| siglip2-so400m14-378 | 224x224 | 6.51 ms | 6.98 ms | 3.79 ms | 4.15 ms | 12.2 s | 32.4 s | 892 / 928 | 888 / 926 | 860 / 890 | 1660 / 1712 |
| siglip2-so400m16-256 | 224x224 | 6.43 ms | 6.62 ms | 3.60 ms | 4.08 ms | 12.9 s | 30.0 s | 889 / 930 | 894 / 908 | 858 / 890 | 1657 / 1672 |
| siglip2-so400m16-512 | 224x224 | 6.41 ms | 7.02 ms | 3.61 ms | 4.08 ms | 13.2 s | 29.8 s | 891 / 930 | 896 / 928 | 860 / 890 | 1658 / 1712 |
| tipsv2-b14 | 224x224 | 2.23 ms | 2.18 ms | 1.33 ms | 1.41 ms | 9.18 s | 41.5 s | 235 / 268 | 239 / 266 | 175 / 206 | 398 / 422 |
| tipsv2-l14 | 224x224 | 6.24 ms | 6.04 ms | 4.28 ms | 3.87 ms | 12.4 s | 47.9 s | 653 / 686 | 659 / 666 | 593 / 626 | 1236 / 1264 |
| vjepa2-vitg-fpc64-256 | 224x224 | 15.3 ms | 13.7 ms | 9.40 ms | 9.68 ms | 19.3 s | 74.3 s | 2006 / 2030 | 2017 / 2026 | 2001 / 2028 | 3931 / 3950 |
| vjepa2-vitl-fpc64-256 | 224x224 | 5.27 ms | 4.83 ms | 2.98 ms | 3.15 ms | 12.1 s | 37.1 s | 652 / 668 | 656 / 666 | 649 / 668 | 1228 / 1238 |
| bioclip-2-text | 480x640 | 7.35 ms | 6.52 ms | 3.99 ms (image tower with preprocessing, no text inputs) | 3.98 ms | 14.6 s | 42.8 s | 858 / 868 | 905 / 926 | 860 / 910 | 622 / 640 |
| bioclip-text | 480x640 | 4.19 ms | 3.07 ms | 1.10 ms (image tower with preprocessing, no text inputs) | 1.43 ms | 10.8 s | 29.9 s | 328 / 350 | 368 / 384 | 330 / 374 | 206 / 224 |
| boq-dinov2 | 480x640 | 4.70 ms | 3.89 ms | 2.73 ms | 2.47 ms | 11.8 s | 46.4 s | 231 / 254 | 269 / 274 | 259 / 294 | 426 / 434 |
| clip-b16-openai-text | 480x640 | 4.47 ms | 3.07 ms | 1.10 ms | 1.42 ms | 8.72 s | 19.8 s | 328 / 350 | 360 / 370 | 298 / 354 | 526 / 548 |
| clip-b32-openai-text | 480x640 | 4.49 ms | 3.27 ms | 0.814 ms | 1.11 ms | 8.64 s | 19.4 s | 331 / 350 | 361 / 368 | 339 / 372 | 529 / 548 |
| clip-l14-openai-text | 480x640 | 7.91 ms | 6.42 ms | 3.99 ms | 3.97 ms | 12.8 s | 33.0 s | 859 / 868 | 896 / 906 | 828 / 890 | 1476 / 1484 |
| lvface-b | 480x640 | 6.60 ms | 3.79 ms | 1.24 ms | 1.52 ms | 10.0 s | 20.2 s | 254 / 276 | 286 / 296 | 223 / 238 | 480 / 498 |
| lvface-l | 480x640 | 6.96 ms | 4.28 ms | 2.00 ms | 2.31 ms | 10.2 s | 23.9 s | 526 / 546 | 558 / 566 | 495 / 508 | 1043 / 1058 |
| lvface-s | 480x640 | 3.64 ms | 2.22 ms | 0.756 ms | 1.03 ms | 7.17 s | 15.1 s | 182 / 210 | 214 / 230 | 151 / 172 | 344 / 368 |
| lvface-t | 480x640 | 3.51 ms | 2.05 ms | 0.371 ms | 0.671 ms | 6.99 s | 13.7 s | 73 / 100 | 105 / 120 | 41 / 62 | 140 / 164 |
| megaloc | 480x640 | 5.39 ms | 4.27 ms | 3.21 ms | 3.11 ms | 13.2 s | 51.1 s | 483 / 488 | 518 / 530 | 514 / 550 | 937 / 964 |
| siglip2-b16-256-text | 480x640 | 4.97 ms | 3.23 ms | 1.15 ms | 1.48 ms | 8.60 s | 41.8 s | 383 / 406 | 787 / 804 | 386 / 430 | 958 / 966 |
| siglip2-l16-256-text | 480x640 | 8.36 ms | 5.31 ms | 2.96 ms | 3.31 ms | 11.9 s | 45.4 s | 1224 / 1248 | 1754 / 1766 | 1227 / 1272 | 2346 / 2368 |
| anycalib-pinhole | 1080x1920 | 41.1 ms | 25.5 ms | 12.0 ms | 6.79 ms | 16.5 s | 116 s | 705 / 742 | 719 / 756 | 674 / 730 | 778 / 780 |
| anycalib-pinhole | 480x640 | 41.1 ms | – | 12.4 ms | – | – | 118 s | 686 / 712 | – | – | 750 / 768 |
| geocalib-pinhole | 1080x1920 | 53.9 ms | 73.1 ms | 74.5 ms, fp32 engine (standalone FP32 field predictor only) | 8.91 ms | 28.4 s | 29.1 s | 299 / 340 | 246 / 300 | 235 / 312 | 540 / 556 |
| geocalib-pinhole | 1920x1440 | 54.9 ms | – | 109 ms, fp32 engine (field predictor only, standalone build) | – | – | 42.9 s | 263 / 316 | – | – | 540 / 558 |
| anysplat | 336x518 | 491 ms | 427 ms | 314 ms | 269 ms | 80.3 s | 215 s | 4045 / 5094 | 4137 / 4694 | 3630 / 3812 | 7629 / 7674 |
| anysplat | 8x512x640 | 629 ms | 560 ms | 405 ms (full exported module, 8 views) | 343 ms | 106 s | 193 s | 4372 / 4596 | 5212 / 5392 | 3955 / 4154 | 5013 / 5022 |
| depthsplat-small-re10k | 336x518 | 82.7 ms | 82.2 ms | 86.4 ms | 28.7 ms | 80.0 s | 224 s | 764 / 846 | 5432 / 5526 | 517 / 608 | 3148 / 3194 |
| depthsplat-small-re10k | 8x512x640 | 116 ms | 95.7 ms | 39.6 ms (full exported module, 8 views) | 39.1 ms | 95.2 s | 196 s | 969 / 1126 | 723 / 816 | 723 / 1114 | 1224 / 1234 |
| lingbot-map | 480x640 | 725 ms | 657 ms | 489 ms | 386 ms | 71.0 s | 181 s | 3826 / 3948 | 3339 / 3468 | 3393 / 3690 | 6280 / 6338 |
| lingbot-map | 8x512x640 | 782 ms | 717 ms | 531 ms (full exported module, 8 views) | 419 ms | 56.4 s | 168 s | 3909 / 3990 | 3385 / 3508 | 3477 / 3830 | 3696 / 3708 |
| loopmap | 8x512x640 | 2562 ms | 2055 ms | 2544 ms, fp32 engine (standalone FP32 depth decoder only) | 1202 ms | 137 s | 22.1 s | 3493 / 3610 | 3546 / 3870 | 2585 / 2712 | 3860 / 3974 |
| mapanything-apache | 336x518 | 646 ms | 596 ms | 367 ms | 368 ms | 46.2 s | 137 s | 3252 / 3632 | 3347 / 3792 | 3142 / 3512 | 6220 / 6248 |
| mapanything-apache | 8x512x640 | 738 ms | 684 ms | 421 ms (full exported module, 8 views) | 424 ms | 38.9 s | 120 s | 3488 / 3930 | 3610 / 4190 | 3366 / 3888 | 4333 / 4352 |
| mvsanywhere | 448x672 | 92.5 ms | 70.8 ms | 75.4 ms (standalone build) | 27.4 ms | 153 s | 217 s | 712 / 948 | 818 / 860 | 620 / 746 | 1581 / 1658 |
| mvsanywhere | 8x512x640 | 114 ms | 85.9 ms | 90.1 ms (full exported module, 8 views) | 33.9 ms | 141 s | 193 s | 764 / 924 | 851 / 900 | 654 / 766 | 1745 / 1754 |
| mvsplat-re10k | 336x518 | 101 ms | 115 ms | 106 ms | 39.7 ms | 102 s | 241 s | 945 / 1050 | 2762 / 2810 | 538 / 712 | 4953 / 4972 |
| mvsplat-re10k | 8x512x640 | 143 ms | 146 ms | 61.2 ms (full exported module, 8 views) | 54.7 ms | 102 s | 204 s | 1221 / 1430 | 2768 / 2810 | 692 / 934 | 2952 / 2964 |
| patchmatchnet | 1536x1024 | 200 ms | 175 ms | 51.0 ms | 19.0 ms | 29.4 s | 82.1 s | 994 / 1184 | 1798 / 1888 | 558 / 624 | 1073 / 1106 |
| patchmatchnet | 8x512x640 | 45.6 ms | 39.2 ms | 13.1 ms (full exported module, 8 views) | 7.29 ms | 36.5 s | 128 s | 280 / 350 | 478 / 534 | 212 / 268 | 317 / 326 |
| pi3 | 336x518 | 820 ms | 752 ms | – | 444 ms | 55.6 s | – | 2209 / 2276 | 2205 / 2334 | 2159 / 2214 | – |
| pi3 | 8x512x640 | 825 ms | 766 ms | 558 ms (RGB tensor to depth, confidence, points and camera outputs, 8 views) | 445 ms | 48.9 s | 146 s | 2224 / 2296 | 2220 / 2314 | 2177 / 2234 | 2244 / 2266 |
| pi3 | 8x336x518 | 822 ms | – | 556 ms (RGB tensor to depth, confidence, points and camera outputs, 8 views) | – | – | 141 s | 2209 / 2276 | – | – | 2168 / 2188 |
| pi3x | 8x512x640 | 1335 ms | 1056 ms | 1030 ms, bf16 engine (RGB tensor to depth, confidence, points and camera outputs, 8 views) | 542 ms | 106 s | 308 s | 5000 / 5134 | 5019 / 5814 | 3183 / 3382 | 3792 / 3814 |
| resplat-base-re10k | 480x640 | 2376 ms | 7098 ms (standalone Gaussian initialization and recurrent refinement heads, eager rendering and geometry) | fails: unsupported: the full model cannot be exported (the Gaussian pruning in the renderer reads data-dependent counts with .tolist(), torch.export raises GuardOnDataDependentSymNode) | 659 ms | 12.6 s | – | 3766 / 5432 | 4656 / 7630 | 2809 / 3384 | – |
| resplat-base-re10k | 8x512x640 | 2449 ms | 1798 ms | 2392 ms (standalone Gaussian initialization and refinement heads only) | 719 ms | 171 s | 29.0 s | 4041 / 5034 | 4770 / 5494 | 3004 / 3604 | 5381 / 6860 |
| resplat-base-re10k | 256x256 | – | – | 1028 ms (Gaussian initialization and refinement heads with eager depth and rendering) | – | – | – | – | – | – | 2173 / 2988 |
| resplat-small-dl3dv | 480x640 | 782 ms | 1538 ms | public API unavailable | 164 ms | 243 s | – | 1103 / 1238 | 4995 / 5138 | 974 / 1106 | – |
| resplat-small-dl3dv | 8x512x640 | 882 ms | 500 ms | 904 ms (standalone Gaussian initialization and refinement heads only) | 184 ms | 152 s | 33.8 s | 1195 / 1340 | 1059 / 1158 | 1053 / 1208 | 1412 / 1560 |
| resplat-small-dl3dv | 256x448 | 627 ms | – | 1362 ms (Gaussian initialization and refinement heads with eager depth and rendering) | – | – | – | 896 / 1002 | – | – | 1367 / 1800 |
| triposr | 512x512 | 360 ms | 279 ms | 43.1 ms (triplane generation only) | 74.6 ms | 46.9 s | 74.5 s | 1603 / 1786 | 1768 / 1844 | 1025 / 1086 | 1810 / 1834 |
| vggt-1b | 336x518 | 635 ms | 557 ms | 424 ms | 338 ms | 74.3 s | 199 s | 3494 / 3796 | 3611 / 3856 | 3076 / 3392 | 6421 / 6472 |
| vggt-1b | 8x512x640 | 839 ms | 753 ms | 564 ms (full exported module, 8 views) | 452 ms | 70.1 s | 188 s | 3719 / 4132 | 3852 / 4170 | 3299 / 3612 | 3984 / 3996 |
| vggt-omega-1b-512 | 336x518 | 697 ms | 589 ms | 377 ms | 367 ms | 65.7 s | 187 s | 3054 / 3230 | 3082 / 3154 | 2576 / 2650 | 5657 / 5766 |
| vggt-omega-1b-512 | 8x512x640 | 700 ms | 598 ms | 382 ms (full exported module, 8 views) | 369 ms | 64.6 s | 197 s | 3070 / 3232 | 3097 / 3150 | 2591 / 2710 | 3048 / 3060 |
| flowformer-small-chairs | 1080x1920 | 2301 ms | 3498 ms | 2123 ms, fp32 engine | 493 ms | 104 s | 271 s | 967 / 1096 | 10137 / 10216 | 347 / 424 | 12488 / 12488 |
| flowformer-small-chairs | 375x1242 | 390 ms | 250 ms | 197 ms, fp32 engine | 92.7 ms | 98.7 s | 180 s | 529 / 636 | 2438 / 3196 | 221 / 266 | 1080 / 1086 |
| flowformer-small-sintel | 1080x1920 | 2300 ms | 3500 ms | 2122 ms, fp32 engine | 493 ms | 103 s | 271 s | 967 / 1096 | 10137 / 10216 | 347 / 424 | 12488 / 12488 |
| flowformer-small-sintel | 375x1242 | 390 ms | 250 ms | 196 ms, fp32 engine | 92.5 ms | 98.9 s | 180 s | 529 / 636 | 2438 / 3196 | 221 / 266 | 1080 / 1086 |
| flowformer-small-things | 1080x1920 | 2301 ms | 3501 ms | 2123 ms, fp32 engine | 493 ms | 104 s | 270 s | 967 / 1096 | 10137 / 10216 | 347 / 424 | 12488 / 12488 |
| flowformer-small-things | 375x1242 | 390 ms | 250 ms | 197 ms, fp32 engine | 92.6 ms | 99.3 s | 182 s | 529 / 636 | 2438 / 3196 | 221 / 266 | 1080 / 1086 |
| flowseek-t | 1080x1920 | 376 ms | 258 ms | 168 ms | 86.7 ms | 54.2 s | 107 s | 5964 / 6094 | 6126 / 6212 | 734 / 894 | 11328 / 11350 |
| flowseek-t-things | 1080x1920 | 376 ms | 258 ms | 168 ms | 86.6 ms | 54.6 s | 102 s | 5964 / 6094 | 6126 / 6212 | 734 / 894 | 11330 / 11352 |
| flowseek-t-things-notartan | 1080x1920 | 376 ms | 258 ms | 168 ms | 86.7 ms | 54.3 s | 97.5 s | 5964 / 6094 | 6126 / 6212 | 734 / 894 | 11328 / 11350 |
| gmflow-scale1-mixdata | 1080x1920 | 455 ms | 373 ms | 190 ms | 94.8 ms | 26.7 s | 63.7 s | 1956 / 2040 | 2289 / 2500 | 545 / 618 | 3490 / 3490 |
| gmflow-scale1-mixdata | 1088x1920 | – | – | 187 ms (fixed 1088x1920 source pair) | – | – | 67.3 s | – | – | – | 4333 / 4390 |
| gmflow-scale1-things | 1080x1920 | 455 ms | 375 ms | 191 ms | 94.9 ms | 31.4 s | 68.8 s | 1956 / 2040 | 2289 / 2480 | 545 / 618 | 3490 / 3490 |
| gmflow-scale1-things | 1088x1920 | – | – | 187 ms (fixed 1088x1920 source pair) | – | – | 69.3 s | – | – | – | 4333 / 4390 |
| gmflow-scale2-mixdata | 1080x1920 | 895 ms | 765 ms | 426 ms | 227 ms | 46.6 s | 114 s | 2882 / 3084 | 10865 / 10904 | 1135 / 1364 | 7078 / 7078 |
| gmflow-scale2-mixdata | 384x1248 | 109 ms | – | 212 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.6 s | 498 / 560 | – | – | 1616 / 2560 |
| gmflow-scale2-regrefine6-kitti | 1080x1920 | 1363 ms | 1116 ms | 840 ms | 292 ms | 58.4 s | 186 s | 3020 / 3192 | 10875 / 10972 | 1140 / 1372 | 7080 / 7080 |
| gmflow-scale2-regrefine6-kitti | 384x1248 | 203 ms | – | 351 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.1 s | 537 / 626 | – | – | 1660 / 2526 |
| gmflow-scale2-regrefine6-mixdata | 1080x1920 | 1363 ms | 1116 ms | 840 ms | 292 ms | 58.9 s | 188 s | 3020 / 3192 | 10875 / 10972 | 1140 / 1372 | 7080 / 7080 |
| gmflow-scale2-regrefine6-mixdata | 384x1248 | 203 ms | – | 349 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.6 s | 537 / 626 | – | – | 1660 / 2526 |
| gmflow-scale2-regrefine6-sintelft | 1080x1920 | 1363 ms | 1116 ms | 840 ms | 292 ms | 58.5 s | 187 s | 3020 / 3192 | 10875 / 10972 | 1140 / 1372 | 7080 / 7080 |
| gmflow-scale2-regrefine6-sintelft | 384x1248 | 203 ms | – | 350 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 14.5 s | 537 / 626 | – | – | 1660 / 2526 |
| gmflow-scale2-regrefine6-things | 1080x1920 | 1363 ms | 1116 ms | 840 ms | 292 ms | 58.2 s | 186 s | 3020 / 3192 | 10875 / 10972 | 1139 / 1370 | 7080 / 7080 |
| gmflow-scale2-regrefine6-things | 384x1248 | 203 ms | – | 350 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.7 s | 537 / 626 | – | – | 1660 / 2526 |
| gmflow-scale2-sintel | 1080x1920 | 895 ms | 765 ms | 426 ms | 227 ms | 46.6 s | 116 s | 2882 / 3084 | 10865 / 10904 | 1135 / 1364 | 7078 / 7078 |
| gmflow-scale2-sintel | 384x1248 | 109 ms | – | 212 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 12.7 s | 498 / 560 | – | – | 1616 / 2560 |
| gmflow-scale2-things | 1080x1920 | 895 ms | 765 ms | 425 ms | 227 ms | 46.7 s | 113 s | 2882 / 3084 | 10865 / 10904 | 1135 / 1364 | 7078 / 7078 |
| gmflow-scale2-things | 384x1248 | 109 ms | – | 212 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.6 s | 498 / 560 | – | – | 1616 / 2560 |
| megaflow | 1080x1920 | 1003 ms | 917 ms | 677 ms | 373 ms | 102 s | 214 s | 2664 / 2868 | 2611 / 2886 | 2603 / 2806 | 9265 / 9300 |
| memflow | 1080x1920 | 955 ms | 1642 ms | 780 ms | 275 ms | 78.9 s | 264 s | 6032 / 6164 | 6813 / 6946 | 1607 / 1758 | 12698 / 12698 |
| memflow | 384x1248 | 142 ms | – | 178 ms, fp32 engine (full fixed-shape flow network, standalone trace export and build) | – | – | 99.3 s | 496 / 542 | – | – | 1171 / 1176 |
| memflow-kitti | 1080x1920 | 955 ms | 1644 ms | 780 ms | 275 ms | 72.6 s | 265 s | 6032 / 6144 | 6813 / 6946 | 1607 / 1758 | 12698 / 12698 |
| memflow-kitti | 384x1248 | 142 ms | – | 135 ms (full fixed-shape flow network, standalone engine build) | – | – | 330 s | 488 / 544 | – | – | 859 / 864 |
| memflow-sintel | 1080x1920 | 955 ms | 1640 ms | 780 ms | 275 ms | 76.0 s | 266 s | 6032 / 6164 | 6813 / 6946 | 1607 / 1760 | 12698 / 12698 |
| memflow-sintel | 384x1248 | 142 ms | – | 137 ms (full fixed-shape flow network, standalone trace export and build) | – | – | 140 s | 496 / 542 | – | – | 887 / 892 |
| memfof | 1080x1920 | 356 ms | 291 ms | 160 ms | 171 ms | 50.5 s | 110 s | 1464 / 1636 | 2452 / 2666 | 613 / 756 | 2070 / 2132 |
| memfof-kitti | 375x1242 | 313 ms | 258 ms | fails: unsupported: engine build needs more than the 16 GB of this GPU (CUDA OOM in the builder) | 153 ms | 48.7 s | – | 1224 / 1356 | 2041 / 2226 | 524 / 654 | – |
| memfof-kitti | 1080x1920 | 2205 ms | 1951 ms (full flow inference with expandable CUDA segments) | 961 ms | 851 ms | 57.8 s | 271 s | 13971 / 14294 | 14294 / 14654 | 3277 / 3578 | 11454 / 11454 |
| memfof-kitti | 384x1248 | 321 ms | – | 1335 ms, fp32 engine (ResNet encoders with eager correlation, flow update and upsampling) | – | – | 32.0 s | 1265 / 1396 | – | – | 4252 / 5692 |
| memfof-sintel | 1080x1920 | 2206 ms | 1949 ms | 960 ms | 852 ms | 62.2 s | 271 s | 13971 / 14294 | 14294 / 14636 | 3277 / 3578 | 11454 / 11454 |
| memfof-sintel | 375x1242 | 313 ms | 258 ms | – | 153 ms | 45.0 s | – | 1224 / 1356 | 2041 / 2226 | 524 / 654 | – |
| memfof-sintel | 384x1248 | 321 ms | – | 1334 ms, fp32 engine (ResNet encoders with eager correlation, flow update and upsampling) | – | – | 31.6 s | 1265 / 1396 | – | – | 4252 / 5692 |
| memfof-spring | 1080x1920 | 356 ms | 310 ms | 161 ms | 172 ms | 44.3 s | 91.0 s | 1464 / 1634 | 2452 / 2666 | 613 / 714 | 2108 / 2162 |
| memfof-spring | 1088x1920 | – | – | 160 ms (fixed 1088x1920 source pair) | – | – | 95.8 s | – | – | – | 2070 / 2112 |
| neuflow-v2 | 1080x1920 | 63.2 ms | 91.4 ms | 65.0 ms | 30.8 ms | 28.5 s | 104 s | 2309 / 2336 | 4529 / 4558 | 350 / 378 | 8710 / 8748 |
| neuflow-v2-sintel | 1080x1920 | 63.1 ms | 91.4 ms | 64.9 ms | 30.2 ms | 28.5 s | 102 s | 2309 / 2336 | 4529 / 4558 | 350 / 378 | 8710 / 8748 |
| neuflow-v2-things | 1080x1920 | 63.1 ms | 91.5 ms | 65.0 ms | 30.5 ms | 28.8 s | 104 s | 2309 / 2336 | 4529 / 4558 | 350 / 378 | 8710 / 8748 |
| raft-large | 1080x1920 | 278 ms | 195 ms | 155 ms | 56.3 ms | 41.3 s | 149 s | 5768 / 5860 | 5886 / 5924 | 328 / 372 | 12672 / 12672 |
| raft-large | 384x1248 | 45.2 ms | – | 58.9 ms, fp32 engine | – | – | 147 s | 432 / 518 | – | – | 873 / 918 |
| raft-large-kitti | 1080x1920 | 278 ms | 195 ms | 155 ms | 56.2 ms | 39.3 s | 150 s | 5768 / 5860 | 5886 / 5924 | 328 / 372 | 12672 / 12672 |
| raft-large-kitti | 384x1248 | 45.2 ms | – | 19.8 ms | – | – | 173 s | 432 / 518 | – | – | 845 / 856 |
| raft-large-things | 1080x1920 | 277 ms | 195 ms | 156 ms | 56.3 ms | 39.4 s | 152 s | 5768 / 5860 | 5886 / 5924 | 328 / 372 | 12672 / 12672 |
| raft-large-things | 384x1248 | 45.1 ms | – | 59.0 ms, fp32 engine | – | – | 161 s | 432 / 518 | – | – | 873 / 918 |
| raft-small | 1080x1920 | 138 ms | 110 ms | 98.1 ms | 22.7 ms | 37.0 s | 122 s | 5648 / 5688 | 5704 / 5728 | 208 / 224 | 12416 / 12416 |
| raft-small | 384x1248 | 19.8 ms | – | 20.7 ms, fp32 engine | – | – | 178 s | 392 / 428 | – | – | 803 / 820 |
| recover-cx | 1080x1920 | 103 ms | 89.9 ms | 47.5 ms | 47.4 ms | 13.9 s | 41.6 s | 733 / 892 | 504 / 572 | 560 / 612 | 603 / 632 |
| recover-mn | 1080x1920 | 44.6 ms | 32.2 ms | 21.2 ms | 18.2 ms | 14.4 s | 56.9 s | 545 / 616 | 365 / 416 | 282 / 316 | 425 / 466 |
| recover-rn | 1080x1920 | 63.0 ms | 48.8 ms | 28.9 ms | 27.6 ms | 9.34 s | 34.1 s | 554 / 592 | 375 / 432 | 394 / 452 | 419 / 466 |
| sea-raft-m | 1080x1920 | 247 ms | 191 ms | 132 ms | 58.8 ms | 34.3 s | 70.0 s | 5792 / 5876 | 5869 / 5920 | 355 / 374 | 11110 / 11130 |
| sea-raft-m-kitti | 1080x1920 | 247 ms | 191 ms | 132 ms | 58.8 ms | 34.9 s | 69.7 s | 5792 / 5876 | 5869 / 5920 | 355 / 374 | 11110 / 11130 |
| sea-raft-m-spring | 1080x1920 | 41.4 ms | 35.7 ms | 20.9 ms | 15.6 ms | 24.1 s | 53.5 s | 548 / 578 | 624 / 642 | 153 / 198 | 960 / 1008 |
| sea-raft-m-spring | 544x960 | – | – | 4.43 ms (fixed 544x960 source pair with the checkpoint's internal half resize) | – | – | 47.1 s | – | – | – | 291 / 318 |
| sea-raft-m-things | 1080x1920 | 247 ms | 192 ms | 132 ms | 58.7 ms | 34.9 s | 73.6 s | 5792 / 5876 | 5869 / 5920 | 355 / 374 | 11110 / 11130 |
| sea-raft-s | 1080x1920 | 195 ms | 150 ms | 108 ms | 36.9 ms | 35.4 s | 68.0 s | 5772 / 5874 | 5828 / 5876 | 335 / 352 | 11043 / 11078 |
| sea-raft-s-kitti | 1080x1920 | 195 ms | 150 ms | 108 ms | 36.8 ms | 31.8 s | 67.3 s | 5772 / 5874 | 5828 / 5876 | 335 / 352 | 11043 / 11078 |
| sea-raft-s-spring | 1080x1920 | 29.3 ms | 25.1 ms | 15.0 ms | 9.95 ms | 18.7 s | 45.6 s | 527 / 556 | 582 / 596 | 132 / 176 | 909 / 954 |
| sea-raft-s-spring | 544x960 | – | – | 3.01 ms (fixed 544x960 source pair with the checkpoint's internal half resize) | – | – | 38.8 s | – | – | – | 215 / 278 |
| waft-a1 | 1080x1920 | 742 ms | 610 ms | 343 ms | 324 ms | 84.7 s | 166 s | 1880 / 2056 | 3479 / 3638 | 1144 / 1324 | 1625 / 1672 |
| waft-a1-kitti | 1080x1920 | 742 ms | 610 ms | 343 ms | 324 ms | 84.1 s | 168 s | 1880 / 2056 | 3479 / 3758 | 1144 / 1324 | 1625 / 1672 |
| waft-a1-sintel | 1080x1920 | 743 ms | 610 ms | 343 ms | 324 ms | 84.7 s | 166 s | 1880 / 2056 | 3479 / 3578 | 1144 / 1324 | 1625 / 1672 |
| aliked-flexglue | 768x1024 | 121 ms | 96.1 ms | 328 ms, fp32 engine (dense descriptor with eager ALIKED and matching) | 52.1 ms | 78.8 s | 22.3 s | 1457 / 1546 | 1762 / 1826 | 465 / 568 | 2225 / 2410 |
| aliked-lightglue | 768x1024 | 39.6 ms | 29.5 ms | 65.2 ms, fp32 engine (standalone ALIKED encoder with eager keypoint selection and LightGlue) | 6.82 ms | 30.8 s | 26.4 s | 1300 / 1406 | 1653 / 1680 | 233 / 260 | 1520 / 1652 |
| dedode-v2-b | 768x1024 | 236 ms | 164 ms | 494 ms, fp32 engine (FP32 public builder probe) | 79.1 ms | 50.5 s | 67.8 s | 1010 / 1212 | 1893 / 2434 | 531 / 568 | 3354 / 3378 |
| dedode-v2-g | 768x1024 | 381 ms | 330 ms | 1197 ms, fp32 engine (FP32 descriptor and bilinear sampling with eager detector, keypoint order and matching) | 164 ms | 86.4 s | 71.7 s | 1610 / 2134 | 2881 / 3316 | 1121 / 1148 | 5282 / 6458 |
| disk-lightglue | 768x1024 | 116 ms | 113 ms | public API unavailable | 27.6 ms | 21.4 s | – | 1950 / 2400 | 1375 / 1502 | 542 / 596 | – |
| loftr-indoor | 768x1024 | 110 ms | 71.0 ms | 199 ms, fp32 engine (ResNetFPN with eager coarse and fine matching) | 42.9 ms | 30.2 s | 26.4 s | 740 / 944 | 634 / 684 | 561 / 786 | 2218 / 2962 |
| loftr-outdoor | 768x1024 | 110 ms | 176 ms | 199 ms, fp32 engine (ResNetFPN with eager coarse and fine matching) | 42.6 ms | 33.3 s | 26.2 s | 733 / 944 | 1149 / 1232 | 557 / 706 | 2206 / 2958 |
| loma-b | 768x1024 | 309 ms | 287 ms | 326 ms, bf16 engine (standalone build) | 141 ms | 143 s | 176 s | 1542 / 1818 | 2870 / 3258 | 1041 / 1130 | 1986 / 2010 |
| loma-b128 | 768x1024 | 150 ms | 124 ms | 144 ms, bf16 engine | 55.3 ms | 86.5 s | 103 s | 878 / 964 | 1398 / 1800 | 382 / 468 | 1062 / 1066 |
| loma-b64 | 768x1024 | 129 ms | 102 ms | 109 ms, bf16 engine | 47.8 ms | 86.6 s | 102 s | 854 / 942 | 1230 / 1356 | 361 / 444 | 1010 / 1034 |
| loma-g | 768x1024 | 358 ms | 331 ms | 366 ms, bf16 engine | 174 ms | 131 s | 171 s | 2219 / 2506 | 3547 / 3890 | 1379 / 1466 | 2298 / 2322 |
| loma-l | 768x1024 | 319 ms | 298 ms | 336 ms, bf16 engine (standalone build) | 149 ms | 134 s | 157 s | 1678 / 1972 | 3006 / 3194 | 1109 / 1200 | 2042 / 2066 |
| loma-r | 768x1024 | 308 ms | 287 ms | 326 ms, bf16 engine | 141 ms | 142 s | 175 s | 1542 / 1818 | 2870 / 3256 | 1041 / 1128 | 1986 / 2010 |
| romav1 | 768x1024 | 378 ms | 247 ms | public API unavailable | 110 ms | 698 s | – | 1395 / 1538 | 1348 / 1476 | 1266 / 1358 | – |
| romav2 | 768x1024 | 532 ms | 723 ms | 353 ms | 168 ms | 360 s | 185 s | 1990 / 2394 | 3030 / 3144 | 1455 / 1636 | 6694 / 6740 |
| xfeat | 768x1024 | 15.9 ms | 5.65 ms | 5.50 ms, fp32 engine (standalone image CNN, eager keypoint selection and matching) | 4.49 ms | 30.8 s | 11.8 s | 296 / 354 | 186 / 212 | 107 / 174 | 268 / 416 |
| xfeat-lighterglue | 768x1024 | 28.9 ms | 16.2 ms | public API unavailable | 13.4 ms | 39.7 s | – | 300 / 338 | 262 / 278 | 153 / 202 | – |
| alltracker | 480x854 | 399 ms | 284 ms | 228 ms (standalone 16-frame refinement windows only) | 115 ms | 105 s | 52.5 s | 853 / 956 | 1273 / 1358 | 770 / 796 | 1658 / 1922 |
| alltracker | 16x256x256 | 412 ms | – | fails: unsupported: torch.export stops at the data-dependent loop over the unique query start frames (alltracker/model.py:205, queries[:, 0].long().unique().tolist(), GuardOnDataDependentSymNode) | – | – | – | 1438 / 2512 | – | – | – |
| alltracker-tiny | 480x854 | 338 ms | 229 ms | 168 ms (standalone 16-frame refinement windows only) | 96.9 ms | 103 s | 51.2 s | 816 / 976 | 1198 / 1338 | 733 / 756 | 1743 / 1834 |
| alltracker-tiny | 16x256x256 | 302 ms | – | fails: unsupported: torch.export stops at the data-dependent loop over the unique query start frames (alltracker/model.py:205, queries[:, 0].long().unique().tolist(), GuardOnDataDependentSymNode) | – | – | – | 1364 / 2548 | – | – | – |
| bootstapir | 480x854 | 226 ms | 183 ms | 99.4 ms (24 frames with 256 queries) | 69.6 ms | 207 s | 248 s | 499 / 578 | 758 / 832 | 435 / 498 | 905 / 908 |
| cotracker3-offline | 480x854 | 159 ms | 135 ms | 163 ms (24 frames with 256 queries) | 72.9 ms | 36.5 s | 193 s | 755 / 862 | 755 / 902 | 578 / 644 | 871 / 874 |
| cotracker3-online | 480x854 | 179 ms | 159 ms | 181 ms (24 frames with 256 queries) | 82.8 ms | 37.7 s | 410 s | 755 / 886 | 701 / 846 | 577 / 646 | 877 / 880 |
| cotracker3-online | 8x256x256 | 97.2 ms | – | 50.3 ms, fp32 engine (fixed eight-frame graph with 16 queries) | – | – | 117 s | 936 / 1298 | – | – | 456 / 472 |
| cotracker3-online | 24x256x256 | 280 ms | – | fails: unsupported: torch.export stops at the data-dependent branch on newly entering points (cotracker/model.py:330, if enter.any(), GuardOnDataDependentSymNode) | – | – | – | 2381 / 2694 | – | – | – |
| locotrack-b | 480x854 | 165 ms | 78.1 ms | 65.8 ms (24 frames with 256 queries) | 48.0 ms | – | 170 s | 513 / 584 | 830 / 916 | 398 / 476 | 849 / 882 |
| locotrack-b | 8x480x854 | 27.2 ms | 9.16 ms (fixed 8-frame, 16-query tensor module) | 6.12 ms (fixed 8-frame, 16-query tensor module) | 17.4 ms | 48.8 s | – | 241 / 278 | 262 / 336 | 232 / 290 | 233 / 242 |
| locotrack-s | 480x854 | 140 ms | 68.8 ms | 49.8 ms (24 frames with 256 queries) | 35.9 ms | – | 159 s | 507 / 584 | 698 / 760 | 386 / 502 | 714 / 762 |
| locotrack-s | 8x480x854 | 25.3 ms | 8.84 ms (fixed 8-frame, 16-query tensor module) | 5.66 ms (fixed 8-frame, 16-query tensor module) | 15.5 ms | 46.7 s | 51.4 s | 229 / 280 | 247 / 316 | 220 / 286 | 251 / 256 |
| tapir | 480x854 | 175 ms | 131 ms | 75.1 ms (24 frames with 256 queries) | 48.7 ms | 169 s | 209 s | 454 / 518 | 630 / 752 | 390 / 458 | 655 / 658 |
| tapnext | 480x854 | 519 ms | 398 ms | 251 ms (24 frames with 256 queries) | 242 ms | 40.5 s | 3056 s | 1028 / 1072 | 1164 / 1272 | 772 / 794 | 1025 / 1028 |
| tapnext-pp | 480x854 | 519 ms | 395 ms | 251 ms (24 frames with 256 queries) | 242 ms | 34.1 s | 2960 s | 1028 / 1072 | 1164 / 1272 | 772 / 794 | 1025 / 1028 |
| track-on-r | 480x854 | 1094 ms | 1066 ms | 1091 ms (standalone position and visibility head only) | 203 ms | 66.0 s | 14.6 s | 1022 / 1150 | 1340 / 1454 | 499 / 562 | 1122 / 1302 |
| track-on-r | 16x256x256 | 1086 ms | – | fails: unsupported: torch.export stops at the data-dependent query start frames in track (track_on/model.py:117) | – | – | – | 1607 / 1930 | – | – | – |
| track-on2 | 480x854 | 1102 ms | 1075 ms | 1088 ms (standalone position and visibility head only) | 200 ms | 60.0 s | 14.6 s | 1022 / 1150 | 1340 / 1454 | 499 / 562 | 1122 / 1302 |
| track-on2 | 16x256x256 | 1092 ms | – | 961 ms, fp32 engine (eight-frame encoder chunks with eager recurrent decoder, 16-frame clip) | – | – | 46.3 s | 1607 / 1930 | – | – | 1979 / 2288 |
| ema-vfi | 1080x1920 | 225 ms | 165 ms | 124 ms | 122 ms | 90.6 s | 90.9 s | 1673 / 2084 | 3325 / 3542 | 1559 / 1804 | 1719 / 1786 |
| ema-vfi-small | 1080x1920 | 85.9 ms | 59.6 ms | 43.7 ms | 45.7 ms | 78.5 s | 67.6 s | 1018 / 1254 | 1809 / 1890 | 994 / 1134 | 1018 / 1110 |
| ema-vfi-small-t | 1080x1920 | 85.8 ms | 59.8 ms | 43.4 ms | 45.6 ms | 77.9 s | 68.8 s | 1018 / 1254 | 1809 / 1890 | 994 / 1134 | 1018 / 1110 |
| ema-vfi-t | 1080x1920 | 225 ms | 165 ms | 125 ms | 122 ms | 84.6 s | 91.5 s | 1673 / 2084 | 3325 / 3702 | 1559 / 1804 | 1719 / 1766 |
| film | 1080x1920 | 381 ms | 332 ms | 189 ms | 160 ms | 41.1 s | 203 s | 2397 / 2720 | 2666 / 3192 | 1826 / 2332 | 2658 / 2658 |
| gimm-vfi-r | 1080x1920 | 2512 ms | 1498 ms | public API unavailable | 747 ms | 307 s | – | 4414 / 5138 | 12051 / 12880 | 3195 / 3374 | – |
| gimm-vfi-r | 480x854 | 384 ms | – | fails: unsupported: the TensorRT 11 ONNX parser rejects the node_scatter_add operator (ScatterElements with reduction add) in the flow warping | 138 ms | – | – | 1317 / 1474 | – | 1183 / 1290 | – |
| gimm-vfi-r-p | 1080x1920 | 2512 ms | 1498 ms | fails: unsupported: the exported graph has a scatter_add node (reduction) that the TensorRT 11 ONNX parser rejects (same limit as gimm-vfi-r) | 749 ms | 307 s | – | 4414 / 5138 | 12051 / 12880 | 3195 / 3372 | – |
| gimm-vfi-r-p | 480x854 | 384 ms | – | 1190 ms, fp32 engine (RAFT feature and context encoders with eager flow update and synthesis) | 138 ms | – | 16.9 s | 1317 / 1474 | – | 1183 / 1290 | 3592 / 6000 |
| rife-4.25 | 1080x1920 | 23.0 ms | 44.9 ms | 17.6 ms | 6.23 ms | 36.1 s | 56.3 s | 589 / 676 | 1094 / 1234 | 386 / 414 | 696 / 714 |
| rife-4.25-lite | 1080x1920 | 18.6 ms | 42.3 ms | 14.1 ms | 5.09 ms | 34.9 s | 49.5 s | 573 / 636 | 1061 / 1374 | 385 / 438 | 696 / 714 |
| rife-4.26 | 1080x1920 | 23.0 ms | 44.5 ms | 17.6 ms | 6.24 ms | 34.9 s | 54.9 s | 589 / 676 | 1094 / 1234 | 386 / 414 | 696 / 714 |
| big-lama | 512x512 | 26.1 ms | 23.4 ms | 33.9 ms | 10.8 ms | 25.9 s | 110 s | 219 / 262 | 312 / 342 | 217 / 264 | 386 / 406 |
| codeformer | 512x512 | 48.9 ms | 30.8 ms | 16.3 ms | 16.1 ms | 34.1 s | 64.8 s | 512 / 638 | 407 / 458 | 418 / 544 | 593 / 642 |
| dat-2-x4 | 512x512 | 1017 ms | 964 ms | 921 ms | 387 ms | 44.3 s | 206 s | 1189 / 1698 | 2546 / 2598 | 971 / 1250 | 9001 / 9048 |
| dat-light-x4 | 512x512 | 217 ms | 158 ms | 136 ms | 60.6 ms | 36.7 s | 74.8 s | 397 / 432 | 1385 / 1412 | 336 / 414 | 4144 / 4192 |
| dat-x4 | 512x512 | 1184 ms | 1063 ms | 1001 ms | 443 ms | 43.1 s | 191 s | 1286 / 1706 | 2552 / 2606 | 997 / 1276 | 9010 / 9056 |
| drct-l-x4 | 512x512 | 1554 ms | 1210 ms | 1412 ms | 735 ms | 67.2 s | 236 s | 1692 / 1992 | 2005 / 2410 | 758 / 968 | 2031 / 2060 |
| drct-l-x4 | 256x256 | 379 ms | – | 289 ms | – | – | 222 s | 643 / 694 | – | – | 559 / 560 |
| drct-x4 | 512x512 | 797 ms | 618 ms | 731 ms | 377 ms | 40.5 s | 187 s | 1624 / 1928 | 1938 / 2348 | 642 / 816 | 9684 / 9728 |
| gfpgan-v1.4 | 512x512 | 20.4 ms | 12.5 ms | 15.8 ms | 8.87 ms | 27.3 s | 115 s | 429 / 466 | 360 / 428 | 336 / 410 | 609 / 644 |
| hat-s-x4 | 512x512 | 862 ms | 750 ms | 604 ms | 277 ms | 41.9 s | 97.1 s | 1177 / 1510 | 2352 / 3068 | 717 / 732 | 1915 / 1940 |
| hat-s-x4 | 256x256 | 208 ms | – | 141 ms | – | – | 89.1 s | 361 / 510 | – | – | 533 / 534 |
| hat-x4 | 512x512 | 1185 ms | 1185 ms | 962 ms | 398 ms | 53.4 s | 93.3 s | 1380 / 1732 | 1811 / 2750 | 949 / 982 | 2515 / 2540 |
| hat-x4 | 256x256 | 280 ms | – | 217 ms | – | – | 92.0 s | 428 / 512 | – | – | 681 / 682 |
| nafnet-gopro | 512x512 | 60.0 ms | 37.3 ms | 52.6 ms | 15.5 ms | 46.2 s | 66.5 s | 439 / 472 | 422 / 470 | 281 / 352 | 722 / 734 |
| nafnet-sidd | 512x512 | 60.3 ms | 32.3 ms | 24.5 ms | 17.7 ms | 36.9 s | 33.8 s | 563 / 610 | 450 / 488 | 405 / 470 | 650 / 668 |
| real-hat-gan-x4 | 512x512 | 1185 ms | 1185 ms | 961 ms | 398 ms | 54.3 s | 92.6 s | 1380 / 1732 | 1811 / 2750 | 949 / 980 | 2515 / 2540 |
| real-hat-gan-x4 | 256x256 | 280 ms | – | 217 ms | – | – | 98.7 s | 428 / 512 | – | – | 681 / 682 |
| realesr-general-x4v3 | 512x512 | 29.9 ms | 22.6 ms | 11.9 ms | 11.8 ms | 3.89 s | 15.3 s | 80 / 124 | 125 / 144 | 77 / 84 | 220 / 228 |
| realesrgan-x2plus | 512x512 | 97.3 ms | 85.2 ms | 59.7 ms | 44.4 ms | 33.2 s | 40.3 s | 184 / 214 | 323 / 394 | 172 / 194 | 476 / 500 |
| realesrgan-x4plus | 512x512 | 472 ms | 354 ms | 273 ms | 177 ms | 29.9 s | 55.2 s | 292 / 354 | 1091 / 1394 | 293 / 314 | 1546 / 1594 |
| realesrgan-x4plus-anime-6b | 512x512 | 157 ms | 114 ms | 83.1 ms | 56.2 ms | 10.0 s | 36.7 s | 269 / 330 | 1068 / 1370 | 269 / 290 | 1505 / 1552 |
| realplksr-nomoswebphoto-x4 | 512x512 | 183 ms | 154 ms | 247 ms | 85.0 ms | 15.2 s | 26.2 s | 179 / 216 | 179 / 196 | 147 / 156 | 358 / 366 |
| restormer-deblur | 512x512 | 182 ms | 143 ms | 162 ms | 76.2 ms | 44.1 s | 58.3 s | 724 / 740 | 660 / 778 | 607 / 682 | 757 / 774 |
| restormer-derain | 512x512 | 182 ms | 144 ms | 162 ms | 76.4 ms | 41.5 s | 55.3 s | 724 / 740 | 660 / 778 | 607 / 682 | 757 / 774 |
| restormer-sidd | 512x512 | 181 ms | 142 ms | 162 ms | 76.2 ms | 35.5 s | 59.7 s | 724 / 740 | 660 / 778 | 607 / 682 | 757 / 774 |
| seedvr2-3b | 512x512 | 2180 ms | 1941 ms | 2280 ms, bf16 engine (BF16 VAE encoder and decoder with the host-streamed transformer in PyTorch) | 939 ms | 238 s | – | 3441 / 4212 | 5237 / 8144 | 1895 / 2208 | 9068 / 9284 |
| seedvr2-3b | 64x64 | – | – | 46.8 ms, bf16 engine | – | – | 324 s | – | – | – | 7662 / 7664 |
| seedvr2-7b | 512x512 | 2645 ms | 2471 ms (VAE only, standalone compile) | 2696 ms, bf16 engine (BF16 VAE encoder and decoder with the host-streamed transformer in PyTorch) | 1404 ms | 52.2 s | 271 s | 3703 / 3814 | 5522 / 9042 | 2157 / 2590 | 9369 / 9860 |
| span-x2 | 512x512 | 18.1 ms | 13.1 ms | 8.16 ms | 5.36 ms | 5.78 s | 13.0 s | 487 / 502 | 204 / 222 | 173 / 182 | 223 / 228 |
| span-x4 | 512x512 | 19.0 ms | 13.8 ms | 8.50 ms | 5.78 ms | 7.48 s | 12.8 s | 487 / 502 | 204 / 222 | 173 / 182 | 259 / 268 |
| swin2sr-x2 | 512x512 | 844 ms | 482 ms | 547 ms | 239 ms | 43.7 s | 112 s | 1459 / 1636 | 1308 / 1516 | 547 / 692 | 4941 / 4997 |
| swin2sr-x4 | 512x512 | 874 ms | 496 ms | 556 ms | 249 ms | 45.8 s | 113 s | 1459 / 1736 | 1308 / 1556 | 1166 / 1594 | 5410 / 5470 |
| swin2sr-x4-real | 512x512 | 882 ms | 508 ms | 562 ms | 250 ms | 41.7 s | 128 s | 1459 / 1636 | 1308 / 1556 | 547 / 754 | 5409 / 5468 |
| swinir-l-x4-real | 512x512 | 1072 ms | 1426 ms | 1118 ms | 478 ms | 68.1 s | 193 s | 1600 / 1914 | 2153 / 2876 | 716 / 832 | 9182 / 9282 |
| swinir-m-x2 | 512x512 | 655 ms | 781 ms | 719 ms | 226 ms | 60.3 s | 102 s | 1191 / 1336 | 1683 / 1796 | 530 / 658 | 5088 / 5144 |
| swinir-m-x4 | 512x512 | 679 ms | 795 ms | 727 ms | 236 ms | 61.8 s | 104 s | 1191 / 1336 | 1684 / 1796 | 531 / 660 | 5525 / 5604 |
| swinir-m-x4-real | 512x512 | 691 ms | 807 ms | 733 ms | 237 ms | 59.6 s | 109 s | 1191 / 1336 | 1683 / 1796 | 531 / 660 | 5427 / 5506 |
| uvdoc | 512x512 | 4.96 ms | 1.98 ms | 0.846 ms | 1.26 ms | 8.84 s | 19.4 s | 35 / 60 | 61 / 80 | 37 / 66 | 70 / 82 |
| nnfoundation-cnn | 200x200 | 220 ms | 170 ms | 255 ms (encoder on a normalized, padded volume only; memory estimated) | 159 ms | 19.8 s | 49.0 s | 2092 / 2652 | 5067 / 5110 | 2092 / 2652 | 3374 / 3398 |
| nnfoundation-vit | 192x192 | 1730 ms | 1440 ms | 7024 ms, fp32 engine (standalone encoder, fixed 192³, TF32 disabled) | 940 ms | 69.5 s | 127 s | 1474 / 1544 | 1406 / 1484 | 1387 / 1424 | 8452 / 8452 |
| nninteractive | 200x200 | 196 ms | 162 ms | fails: unsupported: the TensorRT export accepts only prepared 192x192x192 network patches (sliding-window inference runs in eager code around them), so the table size 200x200 has no whole-model engine | 100 ms | 18.0 s | – | 2018 / 2352 | 3643 / 3832 | 1518 / 1532 | – |
| nninteractive | 192x192 | 204 ms | – | 262 ms (U-Net on one prepared 8-channel, 192³ patch only; memory estimated) | – | – | 58.0 s | 2145 / 2608 | – | – | 2738 / 2740 |
| totalsegmentator-total | 200x200 | 1795 ms | 1504 ms (compiled patch network inside the full sliding-window call) | 1582 ms (five nnU-Net patch networks with eager volume processing) | 773 ms | 28.6 s | 152 s | 1246 / 1362 | 1712 / 2004 | 1064 / 1182 | 6646 / 7136 |
| totalsegmentator-total-3mm | 200x200 | 49.8 ms | 52.7 ms (compiled patch network inside the full sliding-window call) | 74.4 ms (patch network, standalone build) | 18.6 ms | 8.63 s | 31.3 s | 636 / 690 | 901 / 1030 | 528 / 648 | 2909 / 2970 |
| totalsegmentator-total-6mm | 200x200 | 16.0 ms | 8.00 ms (compiled patch network inside the full sliding-window call) | 26.3 ms, fp32 engine (one fixed FP32 patch engine, eager volume processing) | 11.4 ms | 7.58 s | 17.3 s | 201 / 286 | 220 / 252 | 200 / 286 | 810.0 process |
| totalsegmentator-v3-total | 200x200 | 2054 ms | 1500 ms (compiled patch network inside the full sliding-window call) | 2326 ms (five fixed nnU-Net patch engines with eager full-volume processing) | 1434 ms | 27.4 s | 89.8 s | 1851 / 2650 | 1712 / 2004 | 1194 / 1606 | 3032.0 process |
| totalsegmentator-v3-total-3mm | 200x200 | 87.2 ms | 52.3 ms (compiled patch network inside the full sliding-window call) | 205 ms, fp32 engine (one fixed nnU-Net patch engine with eager full-volume preprocessing and labels) | 40.1 ms | 8.59 s | 31.9 s | 904 / 1404 | 901 / 1030 | 900 / 1376 | 3122.0 process |
| totalsegmentator-v3-total-6mm | 200x200 | 16.9 ms | 8.02 ms (compiled patch network inside the full sliding-window call) | 26.3 ms, fp32 engine (one fixed FP32 patch engine, eager volume processing) | 12.7 ms | 7.46 s | 16.3 s | 201 / 286 | 220 / 252 | 200 / 286 | 810.0 process |
| totalsegmentator-v3-total-single | 200x200 | 2351 ms | 1916 ms | fails: unsupported: the portable network is a sliding-window nnU-Net run (no single exportable module) | 1567 ms | 31.3 s | – | 6089 / 8990 | 6388 / 7396 | 3213 / 3406 | – |
| totalsegmentator-v3-total-small | 200x200 | 3398 ms | 2100 ms (compiled patch network inside the full sliding-window call) | 4478 ms (five fixed nnU-Net patch engines with eager full-volume processing) | 1634 ms | 74.1 s | 165 s | 1624 / 3174 | 1759 / 2144 | 1093 / 1872 | 3764.0 process |
| totalsegmentator-v3-total-small-3mm | 200x200 | 91.4 ms | 46.0 ms (compiled patch network inside the full sliding-window call) | 111 ms, fp32 engine (one fixed FP32 patch engine, eager volume processing) | 30.2 ms | 19.7 s | 34.2 s | 1054 / 1218 | 1054 / 1130 | 1050 / 1218 | 2238.0 process |
<!-- compile:end -->

## Original code

The original columns are the authors' code with the same checkpoint and settings, in fp16 where the code supports it and
the output stays finite, else fp32 (marked `(fp32)`). Original fp32 is the same code at its default fp32 precision,
where that differs. The kernels speed-up is against the faster of original fp16 and fp32. Notes per row are on the model
pages. A dash means not measured or no runnable original. Where kernels was not timed at the original's size, the
overview shows the speed-up against portable instead.

## Many photos of one scene

Time of a warm call and peak reserved GPU memory of `kernels`, weights included, for 8 to 96 photos of 480x640 (RTX 5060 Ti
16 GB, 2026-12-26). The time grows faster than the number of photos, since every photo attends to all others.
`loopmap` repeats its refinement until it settles, at most 32 rounds, which the 96 photos reach; `max_steps` lowers the limit.
`lingbot-map` keeps a cache of the last `window` = 64 photos.

| model | 8 photos | 24 | 48 | 96 |
|---|---|---|---|---|
| `vggt-1b` | 0.4 s / 4.0 GB | 1.8 s / 4.3 GB | 5.2 s / 5.3 GB | 16.7 s / 6.1 GB |
| `vggt-omega-1b-512` | 0.4 s / 2.7 GB | 1.5 s / 3.7 GB | 4.3 s / 5.0 GB | 13.9 s / 7.6 GB |
| `pi3` | 0.4 s / 2.3 GB | 1.9 s / 3.0 GB | 5.6 s / 4.2 GB | 18.6 s / 6.4 GB |
| `loopmap` | 0.8 s / 2.7 GB | 8.5 s / 3.4 GB | 20.5 s / 4.6 GB | 91.4 s / 6.9 GB |
| `lingbot-map` | 0.4 s / 4.7 GB | 1.4 s / 6.4 GB | 3.9 s / 8.7 GB | 11.1 s / 11.1 GB |
| `da3-large-1.1-multiview` | 0.1 s / 1.5 GB | 0.6 s / 2.2 GB | 1.6 s / 3.3 GB | 5.1 s / 6.0 GB |
| `mapanything-apache` | 0.4 s / 4.0 GB | 1.4 s / 4.8 GB | 3.7 s / 5.5 GB | 10.5 s / 8.5 GB |

## Fixed-size speed and peak memory, all models

Every model, `portable` and `kernels`, on a synthetic input of the size in the column header, median of 10 warm runs
(3 for calls over 2 s). Cells: median ms / peak allocated MiB / peak reserved MiB, weights included. OOM = out of memory
on the 16 GB GPU. Fixed-input models (classification, DINO features) run only at their native size: see their speed table above. The 12 MP column probes the largest size
that fits. Depth-anything-v2, midas-dpt-beit-large-512 and zoedepth-nk resize to their working resolution: time depends on the aspect ratio, not the input pixels (12 MP is 4:3, so it is faster than 1080p at 16:9). Measured 2026-10/11 on main at the time; the fixed-input table and the GREAT-IGEV and IGEV++ rows are from 2026-11-03, and the other columns have not been re-measured since.

Rows at the end of the table (added 2026-12-04, RTX 5060 Ti) were measured only at 480x640 and 1080x1920 (`-` = not run). The rows of the models `mode="auto"` had kept on `portable` were re-measured 2026-12-09 (default torch threads and allocator, `--fresh mode`; segformer-b0-ade20k at all four sizes, the others at 480x640 and 1080x1920); their other cells are older. The segmentation rows at 1080x1920 and 12 MP are from 2026-12-26.

<!-- sizes:begin (tools/bench_sizes.py docs) -->
Cells: median ms / peak allocated MiB / peak reserved MiB (incl. weights). OOM = out of memory; SKIPPED =
a smaller size already failed; TIMEOUT = the call did not finish in a 170 s GPU-lock step; - = not run (the
size is outside the model's range).

| model | mode | 480x640 | 720x1280 | 1080x1920 | 12 MP 3000x4000 |
|---|---|---|---|---|---|
| aanet-plus-sceneflow | portable | 58.4 ms / 1109 / 1292 | 170.2 ms / 3400 / 3858 | 389.0 ms / 7214 / 8226 | SKIPPED |
| aanet-plus-sceneflow | kernels | 28.8 ms / 178 / 244 | 53.9 ms / 501 / 696 | 128.5 ms / 1049 / 1430 | 793.2 ms / 5752 / 8230 |
| aanet-sceneflow | portable | 40.1 ms / 300 / 340 | 94.2 ms / 781 / 830 | 231.2 ms / 1711 / 1820 | 1591.3 ms / 9603 / 12836 |
| aanet-sceneflow | kernels | 25.9 ms / 148 / 196 | 59.2 ms / 344 / 602 | 152.4 ms / 728 / 1252 | 967.9 ms / 3967 / 6854 |
| bridgedepth-rvc-pretrain | portable | 76.7 ms / 1727 / 1798 | 247.2 ms / 2359 / 2628 | 676.5 ms / 3562 / 4102 | 7918.7 ms (n=3) / 13620 / 14590 |
| bridgedepth-rvc-pretrain | kernels | 62.2 ms / 1147 / 1266 | 200.9 ms / 1764 / 2096 | 534.7 ms / 2939 / 3514 | 5573.1 ms (n=3) / 12950 / 13592 |
| bridgedepth-sf | portable | 73.2 ms / 1676 / 1748 | 242.8 ms / 2308 / 2560 | 668.4 ms / 3511 / 4032 | 7849.6 ms (n=3) / 13569 / 14540 |
| bridgedepth-sf | kernels | 59.1 ms / 1096 / 1214 | 196.3 ms / 1714 / 2044 | 526.9 ms / 2888 / 3462 | 5498.6 ms (n=3) / 12898 / 13540 |
| c-fast-foundationstereo | portable | 64.6 ms / 600 / 784 | 193.1 ms / 1626 / 2144 | 464.9 ms / 3485 / 4540 | OOM |
| c-fast-foundationstereo | kernels | 38.5 ms / 306 / 386 | 85.9 ms / 762 / 960 | 182.0 ms / 1582 / 2060 | 1072.8 ms / 8699 / 11372 |
| c-foundationstereo-s | portable | 681.8 ms / 2075 / 3130 | 2218.0 ms (n=3) / 4355 / 6278 | 4704.5 ms (n=3) / 8457 / 12000 | SKIPPED |
| c-foundationstereo-s | kernels | 291.3 ms / 1262 / 1430 | 838.6 ms / 2380 / 3312 | 1826.4 ms / 4137 / 6164 | SKIPPED |
| fast-foundationstereo | portable | 64.6 ms / 600 / 784 | 193.1 ms / 1626 / 2144 | 464.8 ms / 3485 / 4540 | OOM |
| fast-foundationstereo | kernels | 38.7 ms / 306 / 386 | 85.8 ms / 762 / 960 | 181.9 ms / 1582 / 2060 | 1073.0 ms / 8699 / 11372 |
| cas-gwcnet-c-sceneflow | portable | 61.3 ms / 465 / 738 | 195.5 ms / 1386 / 2160 | 452.8 ms / 3046 / 4720 | OOM |
| cas-gwcnet-c-sceneflow | kernels | 44.8 ms / 442 / 568 | 135.5 ms / 1242 / 1586 | 316.1 ms / 2692 / 3408 | OOM |
| cas-gwcnet-gc-sceneflow | portable | 86.7 ms / 533 / 1166 | 281.6 ms / 1588 / 3308 | 647.4 ms / 3494 / 7262 | OOM |
| cas-gwcnet-gc-sceneflow | kernels | 66.9 ms / 510 / 956 | 213.7 ms / 1449 / 2606 | 493.8 ms / 3147 / 5634 | OOM |
| cfnet-sceneflow | portable | 73.6 ms / 1070 / 1588 | 284.0 ms / 2640 / 4342 | 758.8 ms / 4508 / 5956 | OOM |
| cfnet-sceneflow | kernels | 59.3 ms / 1118 / 1618 | 229.9 ms / 2778 / 4362 | 634.1 ms / 4801 / 5976 | OOM |
| crestereo-eth3d | portable | 142.5 ms / 214 / 284 | 427.8 ms / 556 / 740 | 1022.9 ms / 1172 / 1568 | 6466.7 ms (n=3) / 6508 / 8990 |
| crestereo-eth3d | kernels | 61.8 ms / 216 / 292 | 145.2 ms / 552 / 792 | 311.2 ms / 1162 / 1638 | 1767.7 ms / 6427 / 9362 |
| defom-stereo-vitl-sceneflow | portable | 263.9 ms / 2070 / 2368 | 860.4 ms / 3248 / 4044 | 2169.2 ms (n=3) / 5378 / 7082 | OOM |
| defom-stereo-vitl-sceneflow | kernels | 120.5 ms / 1357 / 1702 | 376.5 ms / 2275 / 3190 | 936.5 ms / 2991 / 3578 | 5950.0 ms (n=3) / 11923 / 15526 |
| dlnr-middlebury | portable | 81.8 ms / 623 / 774 | 235.4 ms / 1651 / 2134 | 548.9 ms / 3617 / 4726 | OOM |
| dlnr-middlebury | kernels | 52.8 ms / 372 / 470 | 126.7 ms / 815 / 1070 | 297.2 ms / 1617 / 1958 | 1775.1 ms / 8572 / 12080 |
| dlnr-sceneflow | portable | 81.8 ms / 623 / 774 | 235.2 ms / 1651 / 2134 | 549.1 ms / 3617 / 4726 | OOM |
| dlnr-sceneflow | kernels | 52.9 ms / 372 / 470 | 126.8 ms / 815 / 1070 | 297.4 ms / 1617 / 1958 | 1775.1 ms / 8572 / 12080 |
| fast-acvnet-generalization | portable | 13.9 ms / 137 / 208 | 31.1 ms / 402 / 664 | 78.3 ms / 890 / 1418 | 492.1 ms / 5077 / 8074 |
| fast-acvnet-generalization | kernels | 6.8 ms / 169 / 582 | 22.0 ms / 435 / 608 | 55.7 ms / 954 / 1372 | 357.3 ms / 5445 / 7618 |
| fast-acvnet-kitti12 | portable | 14.0 ms / 137 / 208 | 31.1 ms / 402 / 664 | 78.2 ms / 890 / 1418 | 492.4 ms / 5077 / 8074 |
| fast-acvnet-kitti12 | kernels | 6.8 ms / 169 / 582 | 22.0 ms / 435 / 608 | 55.6 ms / 954 / 1372 | 357.3 ms / 5445 / 7618 |
| fast-acvnet-kitti15 | portable | 13.9 ms / 137 / 208 | 31.1 ms / 402 / 664 | 78.2 ms / 890 / 1418 | 492.4 ms / 5077 / 8074 |
| fast-acvnet-kitti15 | kernels | 6.8 ms / 169 / 582 | 22.0 ms / 435 / 608 | 55.6 ms / 954 / 1372 | 357.3 ms / 5445 / 7618 |
| fast-acvnet-plus-generalization | portable | 14.3 ms / 136 / 208 | 38.0 ms / 401 / 664 | 99.4 ms / 887 / 1418 | 623.6 ms / 5054 / 8076 |
| fast-acvnet-plus-generalization | kernels | 7.8 ms / 169 / 546 | 25.3 ms / 457 / 598 | 66.2 ms / 1006 / 1226 | 422.5 ms / 5743 / 7342 |
| fast-acvnet-plus-kitti12 | portable | 14.4 ms / 136 / 208 | 38.0 ms / 401 / 664 | 99.4 ms / 887 / 1418 | 623.3 ms / 5054 / 8076 |
| fast-acvnet-plus-kitti12 | kernels | 7.7 ms / 169 / 546 | 25.3 ms / 457 / 598 | 66.2 ms / 1006 / 1226 | 422.4 ms / 5743 / 7342 |
| foundationstereo-vit-l | portable | 577.7 ms / 1654 / 2216 | 1846.4 ms / 2676 / 3370 | 3776.7 ms (n=3) / 3570 / 5048 | OOM |
| foundationstereo-vit-l | kernels | 320.0 ms / 1296 / 1642 | 961.0 ms / 2232 / 2800 | 1788.5 ms / 3254 / 4506 | 9521.9 ms (n=3) / 12653 / 14398 |
| foundationstereo-vit-s | portable | 481.4 ms / 1042 / 1352 | 1508.2 ms / 2047 / 2678 | 3424.1 ms (n=3) / 2900 / 4592 | OOM |
| foundationstereo-vit-s | kernels | 245.6 ms / 685 / 862 | 687.1 ms / 1604 / 2008 | 1499.8 ms / 2585 / 3440 | 8960.9 ms (n=3) / 12058 / 13800 |
| gwcnet-g-sceneflow | portable | 69.2 ms / 418 / 586 | 219.1 ms / 1254 / 1776 | 502.0 ms / 2764 / 3874 | 2911.8 ms (n=3) / 13647 / 15104 |
| gwcnet-g-sceneflow | kernels | 50.9 ms / 393 / 526 | 156.0 ms / 1112 / 1590 | 358.5 ms / 2412 / 3464 | OOM |
| gwcnet-gc-sceneflow | portable | 71.2 ms / 418 / 442 | 224.5 ms / 1255 / 1688 | 514.1 ms / 2766 / 3680 | 2981.7 ms (n=3) / 13924 / 14002 |
| gwcnet-gc-sceneflow | kernels | 54.9 ms / 394 / 468 | 167.5 ms / 1114 / 1534 | 385.9 ms / 2415 / 3300 | OOM |
| hitnet-eth3d | portable | 18.1 ms / 221 / 336 | 40.2 ms / 659 / 1004 | 92.6 ms / 1134 / 2438 | 579.4 ms / 6558 / 11110 |
| hitnet-eth3d | kernels | 5.2 ms / 140 / 470 | 14.5 ms / 392 / 482 | 30.8 ms / 836 / 1004 | 181.7 ms / 4814 / 5758 |
| hitnet-middlebury-d400 | portable | 35.8 ms / 602 / 838 | 108.8 ms / 1067 / 2222 | 251.7 ms / 2392 / 3814 | OOM |
| hitnet-middlebury-d400 | kernels | 11.7 ms / 266 / 966 | 33.1 ms / 759 / 978 | 74.2 ms / 1695 / 2248 | 426.2 ms / 9604 / 12664 |
| igev-stereo-eth3d | portable | 148.4 ms / 280 / 352 | 442.8 ms / 768 / 1034 | 1089.2 ms / 1689 / 2272 | 6940.4 ms (n=3) / 10547 / 14300 |
| igev-stereo-eth3d | kernels | 70.2 ms / 263 / 372 | 177.6 ms / 698 / 1000 | 391.1 ms / 1506 / 2044 | 2328.3 ms (n=3) / 6315 / 8190 |
| igev-stereo-kitti12 | portable | 148.6 ms / 280 / 352 | 442.9 ms / 768 / 1034 | 1089.5 ms / 1689 / 2272 | 6944.6 ms (n=3) / 10547 / 14300 |
| igev-stereo-kitti12 | kernels | 70.1 ms / 263 / 372 | 177.7 ms / 698 / 1000 | 391.5 ms / 1506 / 2044 | 2330.4 ms (n=3) / 6315 / 8190 |
| igev-stereo-kitti15 | portable | 148.3 ms / 280 / 352 | 442.9 ms / 768 / 1034 | 1089.7 ms / 1689 / 2272 | 6944.1 ms (n=3) / 10547 / 14300 |
| igev-stereo-kitti15 | kernels | 70.3 ms / 263 / 372 | 177.8 ms / 698 / 1000 | 391.3 ms / 1506 / 2044 | 2330.4 ms (n=3) / 6315 / 8190 |
| igev-stereo-middlebury | portable | 148.4 ms / 280 / 352 | 442.4 ms / 768 / 1034 | 1089.3 ms / 1689 / 2272 | 6939.3 ms (n=3) / 10547 / 14300 |
| igev-stereo-middlebury | kernels | 70.2 ms / 263 / 372 | 177.9 ms / 698 / 1000 | 391.5 ms / 1506 / 2044 | 2328.7 ms (n=3) / 6315 / 8190 |
| igev-stereo-sceneflow | portable | 148.6 ms / 280 / 352 | 442.9 ms / 768 / 1034 | 1089.8 ms / 1689 / 2272 | 6943.4 ms (n=3) / 10547 / 14300 |
| igev-stereo-sceneflow | kernels | 70.2 ms / 263 / 372 | 178.2 ms / 698 / 1000 | 392.0 ms / 1506 / 2044 | 2334.4 ms (n=3) / 6315 / 8190 |
| las2-h | portable | 29.8 ms / 269 / 328 | 69.1 ms / 668 / 904 | 174.8 ms / 1386 / 2168 | 1408.7 ms / 8708 / 12018 |
| las2-h | kernels | 10.2 ms / 218 / 596 | 28.5 ms / 604 / 1636 | 73.6 ms / 1344 / 1648 | 512.5 ms / 9695 / 12606 |
| las2-l | portable | 25.5 ms / 286 / 328 | 51.1 ms / 653 / 700 | 110.1 ms / 1317 / 1404 | 824.0 ms / 7201 / 7598 |
| las2-l | kernels | 6.6 ms / 129 / 270 | 16.8 ms / 241 / 676 | 38.6 ms / 422 / 588 | 254.6 ms / 2174 / 2896 |
| las2-m | portable | 18.9 ms / 219 / 252 | 35.4 ms / 586 / 648 | 73.9 ms / 1249 / 1358 | 602.8 ms / 7135 / 7584 |
| las2-m | kernels | 4.0 ms / 96 / 258 | 9.2 ms / 187 / 618 | 21.5 ms / 346 / 516 | 146.5 ms / 1870 / 2684 |
| las2-s | portable | 16.1 ms / 202 / 234 | 31.0 ms / 569 / 632 | 64.4 ms / 1232 / 1342 | 532.1 ms / 7119 / 7566 |
| las2-s | kernels | 3.0 ms / 88 / 246 | 6.9 ms / 179 / 602 | 16.6 ms / 338 / 500 | 109.3 ms / 1859 / 2598 |
| mocha-v1-sceneflow | portable | 231.1 ms / 500 / 662 | 628.3 ms / 1078 / 1438 | 1484.8 ms / 2164 / 2688 | 10361.4 ms (n=3) / 12466 / 15520 |
| mocha-v1-sceneflow | kernels | 135.4 ms / 495 / 694 | 317.0 ms / 1055 / 1338 | 718.5 ms / 2092 / 2484 | 4396.8 ms (n=3) / 11664 / 14958 |
| mocha-v2-sceneflow | portable | 227.0 ms / 500 / 662 | 613.9 ms / 1078 / 1438 | 1451.9 ms / 2164 / 2688 | 10135.5 ms (n=3) / 12464 / 15164 |
| mocha-v2-sceneflow | kernels | 133.6 ms / 494 / 654 | 312.9 ms / 1054 / 1456 | 709.3 ms / 2091 / 2482 | 4316.6 ms (n=3) / 11664 / 14404 |
| monster-mix-all | portable | 284.1 ms / 1089 / 1184 | 894.5 ms / 1732 / 2154 | 2291.3 ms (n=3) / 2935 / 3668 | OOM |
| monster-mix-all | kernels | 127.2 ms / 1112 / 1250 | 379.5 ms / 1752 / 2288 | 956.8 ms / 2939 / 3460 | OOM |
| monster-sceneflow | portable | 284.1 ms / 1089 / 1184 | 894.5 ms / 1732 / 2154 | 2290.9 ms (n=3) / 2935 / 3668 | OOM |
| monster-sceneflow | kernels | 127.1 ms / 1112 / 1250 | 379.4 ms / 1752 / 2288 | 956.9 ms / 2939 / 3460 | OOM |
| monster-plusplus-mix-all | portable | 294.3 ms / 1138 / 1246 | 928.8 ms / 1880 / 2318 | 2370.0 ms (n=3) / 3269 / 3812 | OOM |
| monster-plusplus-mix-all | kernels | 132.9 ms / 1130 / 1270 | 396.3 ms / 1804 / 2344 | 998.1 ms / 3051 / 3724 | OOM |
| nmrf-sceneflow | portable | 35.9 ms / 390 / 454 | 124.3 ms / 953 / 1094 | 315.1 ms / 2040 / 2402 | 2021.2 ms (n=3) / 11263 / 13666 |
| nmrf-sceneflow | kernels | 31.7 ms / 247 / 298 | 112.1 ms / 626 / 800 | 286.8 ms / 1356 / 1814 | 1834.3 ms / 7543 / 10866 |
| psmnet-sceneflow | portable | 69.0 ms / 426 / 606 | 206.2 ms / 1256 / 1780 | 479.2 ms / 2834 / 3966 | OOM |
| psmnet-sceneflow | kernels | 49.6 ms / 415 / 518 | 140.3 ms / 1108 / 1414 | 329.2 ms / 2459 / 3104 | OOM |
| raft-stereo-eth3d | portable | 143.6 ms / 320 / 376 | 433.7 ms / 864 / 1058 | 1036.0 ms / 1852 / 2258 | 6289.1 ms (n=3) / 10406 / 12814 |
| raft-stereo-eth3d | kernels | 57.8 ms / 201 / 214 | 166.5 ms / 569 / 590 | 370.4 ms / 1233 / 1264 | 2138.5 ms (n=3) / 7295 / 7436 |
| raft-stereo-middlebury | portable | 143.7 ms / 320 / 376 | 433.7 ms / 864 / 1058 | 1035.8 ms / 1852 / 2258 | 6287.7 ms (n=3) / 10406 / 12814 |
| raft-stereo-middlebury | kernels | 57.8 ms / 201 / 214 | 165.9 ms / 569 / 590 | 370.5 ms / 1233 / 1264 | 2139.9 ms (n=3) / 7295 / 7436 |
| raft-stereo-sceneflow | portable | 143.7 ms / 320 / 376 | 433.6 ms / 864 / 1058 | 1035.8 ms / 1852 / 2258 | 6286.9 ms (n=3) / 10406 / 12814 |
| raft-stereo-sceneflow | kernels | 57.6 ms / 201 / 214 | 166.0 ms / 569 / 590 | 370.4 ms / 1233 / 1264 | 2138.4 ms (n=3) / 7295 / 7436 |
| rt-monster-plusplus-mix-all | portable | 31.2 ms / 609 / 720 | 67.1 ms / 1625 / 1968 | 168.0 ms / 3478 / 4148 | OOM |
| rt-monster-plusplus-mix-all | kernels | 18.3 ms / 630 / 1934 | 57.5 ms / 1660 / 1998 | 140.1 ms / 3545 / 4188 | OOM |
| s2m2-l | portable | 182.7 ms / 1304 / 1460 | 618.6 ms / 2499 / 2956 | 1459.4 ms / 4660 / 5680 | OOM |
| s2m2-l | kernels | 83.3 ms / 719 / 782 | 228.8 ms / 988 / 1224 | 534.8 ms / 1530 / 2250 | 4189.4 ms (n=3) / 6355 / 9246 |
| s2m2-m | portable | 114.5 ms / 780 / 904 | 402.5 ms / 1690 / 1954 | 973.5 ms / 3330 / 3896 | OOM |
| s2m2-m | kernels | 55.3 ms / 395 / 492 | 153.2 ms / 655 / 940 | 355.5 ms / 1119 / 1760 | 2793.3 ms (n=3) / 5151 / 7876 |
| s2m2-s | portable | 56.0 ms / 456 / 536 | 202.3 ms / 1141 / 1450 | 511.1 ms / 2427 / 3054 | OOM |
| s2m2-s | kernels | 32.7 ms / 212 / 294 | 70.2 ms / 452 / 692 | 161.9 ms / 887 / 1534 | 1203.3 ms / 4637 / 7166 |
| s2m2-xl | portable | 338.0 ms / 2476 / 2710 | 1112.0 ms / 4248 / 4842 | 2594.0 ms (n=3) / 7447 / 8684 | SKIPPED |
| s2m2-xl | kernels | 140.8 ms / 1441 / 1644 | 414.8 ms / 1748 / 2040 | 956.5 ms / 2493 / 3446 | 6933.0 ms (n=3) / 9200 / 11578 |
| selective-igev-eth3d-finetune | portable | 190.5 ms / 282 / 362 | 575.3 ms / 769 / 1036 | 1420.2 ms / 1690 / 2030 | 8918.7 ms (n=3) / 10549 / 14320 |
| selective-igev-eth3d-finetune | kernels | 82.5 ms / 260 / 368 | 212.8 ms / 693 / 1010 | 472.5 ms / 1502 / 2046 | 2806.7 ms (n=3) / 6928 / 8800 |
| selective-igev-eth3d-train | portable | 190.5 ms / 282 / 362 | 575.3 ms / 769 / 1036 | 1420.4 ms / 1690 / 2030 | 8919.8 ms (n=3) / 10549 / 14320 |
| selective-igev-eth3d-train | kernels | 82.4 ms / 260 / 368 | 212.8 ms / 693 / 1010 | 472.6 ms / 1502 / 2046 | 2807.0 ms (n=3) / 6928 / 8800 |
| selective-igev-kitti12 | portable | 190.6 ms / 282 / 362 | 575.3 ms / 769 / 1036 | 1420.5 ms / 1690 / 2030 | 8917.7 ms (n=3) / 10549 / 14320 |
| selective-igev-kitti12 | kernels | 82.3 ms / 260 / 368 | 212.9 ms / 693 / 1010 | 471.9 ms / 1502 / 2046 | 2803.4 ms (n=3) / 6928 / 8800 |
| selective-igev-kitti15 | portable | 190.6 ms / 282 / 362 | 575.3 ms / 769 / 1036 | 1420.8 ms / 1690 / 2030 | 8918.8 ms (n=3) / 10549 / 14320 |
| selective-igev-kitti15 | kernels | 82.5 ms / 260 / 368 | 212.8 ms / 693 / 1010 | 471.9 ms / 1502 / 2046 | 2803.9 ms (n=3) / 6928 / 8800 |
| selective-igev-middlebury-finetune | portable | 190.6 ms / 282 / 362 | 575.6 ms / 769 / 1036 | 1420.8 ms / 1690 / 2030 | 8923.1 ms (n=3) / 10549 / 14320 |
| selective-igev-middlebury-finetune | kernels | 82.3 ms / 260 / 368 | 212.6 ms / 693 / 1010 | 472.1 ms / 1502 / 2046 | 2804.4 ms (n=3) / 6928 / 8800 |
| waft-stereo-b | portable | SKIPPED | SKIPPED | SKIPPED | SKIPPED |
| waft-stereo-b | kernels | 62.9 ms / 676 / 908 | 214.9 ms / 1310 / 1880 | 607.1 ms / 2523 / 3712 | OOM |
| waft-stereo-s | portable | 83.4 ms / 941 / 1146 | 357.7 ms / 2165 / 3356 | 1234.1 ms / 5368 / 8448 | SKIPPED |
| waft-stereo-s | kernels | 54.4 ms / 381 / 516 | 148.0 ms / 760 / 1120 | 441.0 ms / 1473 / 2150 | 6423.1 ms (n=3) / 7556 / 11364 |
| da3-giant-1.1 | portable | 112.6 ms / 5032 / 5332 | 90.1 ms / 4930 / 5150 | 90.3 ms / 4943 / 5150 | 118.5 ms / 5206 / 5524 |
| da3-giant-1.1 | kernels | 49.5 ms / 2630 / 3032 | 36.0 ms / 2562 / 2854 | 36.7 ms / 2575 / 2886 | 54.5 ms / 3011 / 3386 |
| da3-large-1.1 | portable | 45.6 ms / 1733 / 1992 | 37.8 ms / 1639 / 1814 | 38.8 ms / 1651 / 1826 | 51.5 ms / 1938 / 2214 |
| da3-large-1.1 | kernels | 18.3 ms / 967 / 1218 | 14.2 ms / 901 / 1068 | 14.8 ms / 914 / 1108 | 24.1 ms / 1354 / 1608 |
| da3metric-large | portable | 32.3 ms / 1542 / 1652 | 25.4 ms / 1488 / 1576 | 26.0 ms / 1502 / 1600 | 38.1 ms / 1896 / 2184 |
| da3metric-large | kernels | 15.7 ms / 805 / 880 | 12.1 ms / 782 / 838 | 12.8 ms / 795 / 858 | 21.5 ms / 1266 / 1570 |
| da3mono-large | portable | 32.2 ms / 1542 / 1652 | 25.2 ms / 1488 / 1576 | 25.9 ms / 1502 / 1600 | 38.0 ms / 1896 / 2184 |
| da3mono-large | kernels | 15.6 ms / 805 / 880 | 12.0 ms / 782 / 838 | 12.6 ms / 795 / 858 | 21.3 ms / 1266 / 1570 |
| da3nested-giant-large-1.1 | portable | 145.3 ms / 6309 / 6624 | 114.9 ms / 6206 / 6432 | 115.5 ms / 6218 / 6440 | 151.5 ms / 6482 / 6810 |
| da3nested-giant-large-1.1 | kernels | 65.6 ms / 3276 / 3658 | 48.0 ms / 3206 / 3490 | 48.7 ms / 3220 / 3528 | 71.2 ms / 3658 / 4168 |
| depth-anything-v2-b | portable | 18.8 ms / 643 / 776 | 26.2 ms / 733 / 876 | 26.3 ms / 745 / 908 | 20.0 ms / 787 / 924 |
| depth-anything-v2-b | kernels | 9.5 ms / 325 / 408 | 13.6 ms / 376 / 466 | 13.7 ms / 390 / 486 | 10.7 ms / 606 / 622 |
| depth-anything-v2-l | portable | 55.9 ms / 1752 / 1946 | 78.6 ms / 1915 / 2170 | 78.8 ms / 1928 / 2180 | 57.1 ms / 1885 / 2216 |
| depth-anything-v2-l | kernels | 28.3 ms / 875 / 1000 | 38.7 ms / 965 / 1104 | 38.8 ms / 977 / 1112 | 29.3 ms / 1058 / 1174 |
| depth-anything-v2-s | portable | 8.1 ms / 262 / 326 | 10.9 ms / 314 / 376 | 11.0 ms / 329 / 422 | 9.5 ms / 509 / 536 |
| depth-anything-v2-s | kernels | 4.0 ms / 129 / 166 | 5.7 ms / 164 / 218 | 5.8 ms / 177 / 214 | 5.1 ms / 462 / 480 |
| depth-pro | portable | 558.6 ms / 3317 / 4044 | 558.7 ms / 3323 / 4080 | 559.0 ms / 3337 / 4084 | 562.3 ms / 3451 / 4120 |
| depth-pro | kernels | 272.9 ms / 3621 / 4372 | 272.1 ms / 3628 / 4388 | 271.8 ms / 3641 / 4386 | 274.9 ms / 3754 / 4500 |
| marigold-depth-v1-1 | portable | 455.3 ms / 2898 / 3650 | 351.7 ms / 2648 / 3306 | 351.8 ms / 2661 / 3378 | 458.1 ms / 3033 / 3844 |
| marigold-depth-v1-1 | kernels | 433.0 ms / 2636 / 3464 | 324.3 ms / 2452 / 3070 | 324.9 ms / 2465 / 3142 | 435.6 ms / 2770 / 3552 |
| metric3d-vit-large | portable | 207.0 ms / 2219 / 2422 | 207.0 ms / 2228 / 2440 | 207.3 ms / 2242 / 2428 | 211.9 ms / 2401 / 2926 |
| metric3d-vit-large | kernels | 158.4 ms / 1471 / 1796 | 158.4 ms / 1478 / 1812 | 158.8 ms / 1492 / 1822 | 162.9 ms / 1616 / 2022 |
| midas-dpt-beit-large-512 | portable | 79.3 ms / 1729 / 1880 | 141.1 ms / 1870 / 2052 | 141.2 ms / 1883 / 2080 | 81.6 ms / 1863 / 1990 |
| midas-dpt-beit-large-512 | kernels | 52.1 ms / 922 / 1048 | 96.0 ms / 1012 / 1220 | 96.0 ms / 1025 / 1280 | 53.1 ms / 1077 / 1178 |
| moge-2-vitl-normal | portable | 175.5 ms / 2275 / 2508 | 178.8 ms / 2286 / 2518 | 179.2 ms / 2299 / 2528 | 191.5 ms / 2410 / 2562 |
| moge-2-vitl-normal | kernels | 74.3 ms / 1435 / 1572 | 77.5 ms / 1444 / 1588 | 76.0 ms / 1459 / 1644 | 90.5 ms / 1755 / 2174 |
| moge-2-vits-normal | portable | 88.6 ms / 1123 / 1418 | 85.4 ms / 1132 / 1392 | 86.7 ms / 1146 / 1446 | 98.6 ms / 1257 / 1464 |
| moge-2-vits-normal | kernels | 33.9 ms / 818 / 970 | 33.1 ms / 826 / 976 | 31.0 ms / 839 / 1010 | 46.9 ms / 1144 / 1566 |
| moge-3-vitl | portable | 657.4 ms / 2580 / 3070 | 633.4 ms / 2577 / 2792 | 620.0 ms / 2588 / 2804 | 655.1 ms / 2701 / 3066 |
| moge-3-vitl | kernels | 386.2 ms / 1570 / 1836 | 374.2 ms / 1557 / 1840 | 362.3 ms / 1566 / 1890 | 390.6 ms / 1838 / 2300 |
| unidepth-v2-vitl14 | portable | 61.2 ms / 1993 / 2266 | 130.9 ms / 2561 / 3154 | 131.1 ms / 2575 / 3150 | 134.4 ms / 2674 / 3266 |
| unidepth-v2-vitl14 | kernels | 32.5 ms / 1011 / 1110 | 69.1 ms / 1214 / 1378 | 69.4 ms / 1227 / 1430 | 72.6 ms / 1334 / 1706 |
| unik3d-vitl | portable | 115.1 ms / 2101 / 2474 | 124.2 ms / 2153 / 2570 | 124.8 ms / 2166 / 2582 | 128.7 ms / 2271 / 2486 |
| unik3d-vitl | kernels | 57.9 ms / 1076 / 1202 | 62.6 ms / 1101 / 1272 | 63.2 ms / 1115 / 1240 | 65.9 ms / 1226 / 1512 |
| zoedepth-nk | portable | 107.5 ms / 1857 / 1966 | 147.2 ms / 2046 / 2184 | 147.6 ms / 2107 / 2220 | 113.0 ms / 2451 / 2658 |
| zoedepth-nk | kernels | 74.9 ms / 1548 / 1802 | 105.6 ms / 1847 / 2138 | 106.2 ms / 1907 / 2230 | 80.3 ms / 2142 / 2486 |
| deeplabv3-r101-d8-ade20k | portable | 30.7 ms / 356 / 594 | 40.5 ms / 378 / 686 | 43.8 ms / 388 / 628 | 86.9 ms / 2115 / 2330 |
| deeplabv3-r101-d8-ade20k | kernels | 13.2 ms / 283 / 320 | 18.0 ms / 327 / 388 | 17.8 ms / 340 / 460 | 13.6 ms / 580 / 706 |
| deeplabv3plus-r101-d8-ade20k | portable | 29.6 ms / 314 / 578 | 39.8 ms / 357 / 678 | 43.1 ms / 371 / 608 | 85.9 ms / 2074 / 2346 |
| deeplabv3plus-r101-d8-ade20k | kernels | 11.3 ms / 269 / 306 | 15.4 ms / 324 / 394 | 15.3 ms / 336 / 414 | 11.9 ms / 534 / 598 |
| fcn-r101-d8-ade20k | portable | 25.8 ms / 321 / 530 | 34.0 ms / 342 / 634 | 37.3 ms / 323 / 556 | 82.0 ms / 2079 / 2294 |
| fcn-r101-d8-ade20k | kernels | 10.9 ms / 229 / 284 | 14.8 ms / 264 / 330 | 14.7 ms / 278 / 402 | 11.4 ms / 545 / 648 |
| hrnet-w48-fcn-ade20k | portable | 21.7 ms / 324 / 508 | 23.9 ms / 346 / 598 | 27.2 ms / 327 / 500 | 77.3 ms / 2082 / 2334 |
| hrnet-w48-fcn-ade20k | kernels | 6.3 ms / 210 / 298 | 8.6 ms / 251 / 480 | 8.7 ms / 255 / 372 | 7.0 ms / 552 / 748 |
| pspnet-r101-d8-ade20k | portable | 28.5 ms / 320 / 576 | 40.8 ms / 340 / 642 | 44.1 ms / 331 / 564 | 84.8 ms / 2079 / 2332 |
| pspnet-r101-d8-ade20k | kernels | 10.6 ms / 259 / 324 | 14.3 ms / 306 / 350 | 14.2 ms / 319 / 426 | 11.0 ms / 543 / 600 |
| dinov2-b-linear-ade20k | portable | 18.7 ms / 464 / 588 | 29.4 ms / 582 / 770 | 32.9 ms / 596 / 820 | 76.4 ms / 2257 / 2488 |
| dinov2-b-linear-ade20k | kernels | 12.0 ms / 471 / 628 | 18.1 ms / 590 / 780 | 18.6 ms / 603 / 834 | 17.4 ms / 628 / 940 |
| dinov2-l-linear-ade20k | portable | 52.5 ms / 872 / 1074 | 81.0 ms / 990 / 1252 | 84.7 ms / 1004 / 1264 | 110.0 ms / 2665 / 2964 |
| dinov2-l-linear-ade20k | kernels | 32.0 ms / 880 / 1054 | 49.0 ms / 998 / 1214 | 49.8 ms / 1011 / 1230 | 37.4 ms / 1036 / 1284 |
| dinov2-s-linear-ade20k | portable | 8.7 ms / 335 / 382 | 14.3 ms / 454 / 526 | 17.8 ms / 467 / 562 | 66.8 ms / 2128 / 2374 |
| dinov2-s-linear-ade20k | kernels | 6.2 ms / 342 / 424 | 9.3 ms / 463 / 550 | 9.9 ms / 476 / 582 | 11.5 ms / 494 / 714 |
| eomt-l-dinov2-ade20k | portable | 44.9 ms / 1289 / 1606 | 46.6 ms / 1314 / 1650 | 49.9 ms / 1340 / 1656 | 103.5 ms / 3071 / 3280 |
| eomt-l-dinov2-ade20k | kernels | 27.6 ms / 894 / 1126 | 27.8 ms / 934 / 1170 | 29.5 ms / 948 / 1182 | 33.5 ms / 1052 / 1212 |
| eomt-l-dinov3-ade20k | portable | 48.8 ms / 1288 / 1608 | 50.4 ms / 1312 / 1646 | 54.0 ms / 1338 / 1658 | 107.4 ms / 3069 / 3280 |
| eomt-l-dinov3-ade20k | kernels | 27.6 ms / 892 / 1126 | 27.9 ms / 933 / 1170 | 28.4 ms / 946 / 1182 | 33.6 ms / 1050 / 1212 |
| mask2former-swinl-ade20k | portable | 67.1 ms / 897 / 1298 | 87.3 ms / 1017 / 1540 | 90.5 ms / 1022 / 1542 | 128.1 ms / 2702 / 2940 |
| mask2former-swinl-ade20k | kernels | 22.6 ms / 683 / 856 | 29.3 ms / 779 / 1150 | 29.7 ms / 759 / 982 | 28.4 ms / 905 / 1114 |
| oneformer-swinl-ade20k | portable | 83.1 ms / 1012 / 1260 | 113.7 ms / 1223 / 1662 | 124.0 ms / 1762 / 2266 | 219.7 ms / 6675 / 7048 |
| oneformer-swinl-ade20k | kernels | 24.5 ms / 728 / 792 | 33.3 ms / 826 / 1144 | 36.8 ms / 805 / 928 | 142.3 ms / 6622 / 6940 |
| sapiens-seg-0.3b-goliath | portable | 132.1 ms / 1270 / 1598 | 132.1 ms / 1276 / 1622 | 132.8 ms / 1290 / 1608 | 144.7 ms / 1404 / 1710 |
| sapiens-seg-0.3b-goliath | kernels | 76.2 ms / 1272 / 1580 | 76.3 ms / 1279 / 1604 | 76.0 ms / 1292 / 1590 | 76.6 ms / 1406 / 1716 |
| sapiens-seg-1b-goliath | portable | 277.2 ms / 2871 / 3358 | 277.2 ms / 2878 / 3374 | 277.9 ms / 2892 / 3390 | 289.8 ms / 3006 / 3358 |
| sapiens-seg-1b-goliath | kernels | 162.4 ms / 2875 / 3278 | 162.7 ms / 2882 / 3290 | 162.2 ms / 2896 / 3330 | 162.8 ms / 3010 / 3392 |
| segformer-b0-ade20k | portable | 5.7 ms / 238 / 288 | 7.9 ms / 260 / 320 | 11.3 ms / 242 / 284 | 61.9 ms / 1997 / 2232 |
| segformer-b0-ade20k | kernels | 1.2 ms / 104 / 140 | 1.5 ms / 130 / 212 | 1.6 ms / 134 / 168 | 2.2 ms / 468 / 534 |
| segformer-b5-ade20k | portable | 26.2 ms / 473 / 668 | 32.2 ms / 478 / 722 | 35.7 ms / 437 / 620 | 84.7 ms / 2175 / 2432 |
| segformer-b5-ade20k | kernels | 11.3 ms / 309 / 424 | 15.1 ms / 326 / 588 | 15.0 ms / 356 / 466 | 12.2 ms / 630 / 838 |
| sam-vit-b | portable | 48.6 ms / 367 / 482 | 48.6 ms / 374 / 482 | 49.0 ms / 387 / 484 | - |
| sam-vit-b | kernels | 37.3 ms / 364 / 424 | 37.4 ms / 370 / 404 | 38.1 ms / 384 / 432 | - |
| sam-vit-h | portable | 216.1 ms / 1490 / 1882 | 215.4 ms / 1496 / 1902 | 215.7 ms / 1510 / 1916 | - |
| sam-vit-h | kernels | 143.6 ms / 1459 / 1712 | 144.4 ms / 1466 / 1704 | 145.1 ms / 1479 / 1714 | - |
| sam-vit-l | portable | 117.2 ms / 814 / 1052 | 116.5 ms / 820 / 1060 | 117.5 ms / 834 / 1048 | - |
| sam-vit-l | kernels | 82.0 ms / 812 / 930 | 81.6 ms / 818 / 946 | 83.2 ms / 833 / 922 | - |
| sam2.1-hiera-base-plus | portable | 32.0 ms / 395 / 540 | 31.9 ms / 402 / 558 | 32.1 ms / 415 / 568 | - |
| sam2.1-hiera-base-plus | kernels | 25.1 ms / 408 / 472 | 25.1 ms / 415 / 490 | 25.3 ms / 428 / 472 | - |
| sam2.1-hiera-large | portable | 68.2 ms / 724 / 936 | 68.6 ms / 732 / 948 | 68.3 ms / 745 / 954 | - |
| sam2.1-hiera-large | kernels | 48.7 ms / 742 / 824 | 48.7 ms / 750 / 836 | 49.0 ms / 763 / 842 | - |
| sam2.1-hiera-small | portable | 18.7 ms / 298 / 420 | 19.1 ms / 305 / 422 | 18.9 ms / 319 / 426 | - |
| sam2.1-hiera-small | kernels | 15.4 ms / 310 / 356 | 15.5 ms / 317 / 358 | 15.6 ms / 331 / 346 | - |
| sam2.1-hiera-tiny | portable | 16.7 ms / 285 / 410 | 16.6 ms / 292 / 410 | 16.8 ms / 305 / 426 | - |
| sam2.1-hiera-tiny | kernels | 13.8 ms / 296 / 346 | 13.8 ms / 304 / 346 | 14.0 ms / 317 / 346 | - |
| sam3 | portable | 179.8 ms / 1928 / 2196 | 181.5 ms / 1935 / 2208 | 182.6 ms / 1948 / 2192 | - |
| sam3 | kernels | 116.3 ms / 2052 / 2460 | 116.5 ms / 2059 / 2420 | 116.9 ms / 2072 / 2490 | - |
| detr-r101-coco | portable | 14.4 ms / 278 / 332 | 17.6 ms / 307 / 356 | 18.3 ms / 320 / 416 | 23.8 ms / 636 / 676 |
| detr-r101-coco | kernels | 10.5 ms / 228 / 278 | 13.0 ms / 248 / 294 | 13.3 ms / 262 / 354 | 19.8 ms / 637 / 678 |
| detr-r50-coco | portable | 9.5 ms / 241 / 296 | 11.6 ms / 270 / 320 | 12.2 ms / 283 / 380 | 18.7 ms / 599 / 640 |
| detr-r50-coco | kernels | 7.7 ms / 191 / 240 | 8.9 ms / 211 / 256 | 9.8 ms / 225 / 316 | 16.7 ms / 600 / 640 |
| faster-rcnn-r50-fpn-3x-coco | portable | 18.5 ms / 309 / 420 | 21.5 ms / 338 / 426 | 22.2 ms / 352 / 454 | 27.2 ms / 602 / 734 |
| faster-rcnn-r50-fpn-3x-coco | kernels | 16.1 ms / 310 / 422 | 18.7 ms / 339 / 460 | 18.4 ms / 353 / 488 | 24.6 ms / 602 / 736 |
| mask-rcnn-r50-fpn-3x-coco | portable | 18.1 ms / 314 / 422 | 23.1 ms / 348 / 440 | 25.1 ms / 413 / 536 | 27.1 ms / 607 / 736 |
| mask-rcnn-r50-fpn-3x-coco | kernels | 15.6 ms / 315 / 422 | 19.6 ms / 349 / 472 | 22.3 ms / 414 / 568 | 24.6 ms / 607 / 736 |
| rtdetrv2-l-coco | portable | 24.1 ms / 171 / 202 | 15.4 ms / 176 / 204 | 13.2 ms / 204 / 226 | 18.2 ms / 574 / 698 |
| rtdetrv2-l-coco | kernels | 6.4 ms / 205 / 328 | 6.5 ms / 213 / 338 | 7.1 ms / 240 / 338 | 16.4 ms / 610 / 758 |
| rtdetrv2-m-coco | portable | 9.4 ms / 147 / 178 | 11.9 ms / 155 / 202 | 12.8 ms / 181 / 216 | 16.1 ms / 552 / 688 |
| rtdetrv2-m-coco | kernels | 5.1 ms / 182 / 312 | 5.3 ms / 189 / 324 | 5.8 ms / 216 / 336 | 15.1 ms / 586 / 752 |
| rtdetrv2-ms-coco | portable | 9.9 ms / 160 / 190 | 9.5 ms / 166 / 200 | 9.7 ms / 193 / 228 | 16.6 ms / 563 / 700 |
| rtdetrv2-ms-coco | kernels | 5.3 ms / 195 / 314 | 5.4 ms / 202 / 326 | 6.0 ms / 229 / 338 | 15.2 ms / 600 / 760 |
| rtdetrv2-s-coco | portable | 7.7 ms / 128 / 154 | 17.8 ms / 135 / 164 | 10.2 ms / 160 / 192 | 14.8 ms / 530 / 664 |
| rtdetrv2-s-coco | kernels | 4.0 ms / 161 / 288 | 4.1 ms / 168 / 300 | 4.7 ms / 194 / 312 | 14.0 ms / 564 / 728 |
| rtdetrv2-x-coco | portable | 15.4 ms / 237 / 264 | 23.5 ms / 244 / 274 | 18.4 ms / 266 / 302 | 22.8 ms / 636 / 774 |
| rtdetrv2-x-coco | kernels | 9.0 ms / 272 / 390 | 9.2 ms / 279 / 402 | 9.8 ms / 302 / 414 | 19.0 ms / 673 / 836 |
| dinov2-vitb14 | portable | 10.3 ms / 231 / 242 | 39.8 ms / 295 / 342 | 137.6 ms / 417 / 442 | 3232.4 ms (n=3) / 1460 / 1562 |
| dinov2-vitb14 | kernels | 7.5 ms / 243 / 262 | 28.0 ms / 324 / 362 | 94.7 ms / 480 / 542 | 2147.8 ms (n=3) / 1821 / 2002 |
| dinov2-vitb14-reg | portable | 10.1 ms / 238 / 254 | 39.9 ms / 303 / 368 | 140.2 ms / 423 / 544 | 3244.0 ms (n=3) / 1467 / 2244 |
| dinov2-vitb14-reg | kernels | 7.6 ms / 254 / 374 | 28.1 ms / 337 / 452 | 94.7 ms / 492 / 704 | 2147.6 ms (n=3) / 1833 / 2404 |
| dinov2-vitg14 | portable | 101.5 ms / 2273 / 2304 | 375.9 ms / 2410 / 2464 | 1169.8 ms / 2673 / 2764 | 23035.0 ms (n=3) / 4929 / 5404 |
| dinov2-vitg14 | kernels | 69.7 ms / 2296 / 2322 | 257.4 ms / 2469 / 2522 | 797.8 ms / 2801 / 2924 | 15248.1 ms (n=3) / 5650 / 6264 |
| dinov2-vitg14-reg | portable | 101.8 ms / 2294 / 2454 | 377.1 ms / 2432 / 2656 | 1184.7 ms / 2694 / 2984 | 23131.1 ms (n=3) / 4951 / 6020 |
| dinov2-vitg14-reg | kernels | 70.3 ms / 2298 / 2634 | 257.6 ms / 2472 / 2864 | 802.9 ms / 2803 / 3352 | 15244.2 ms (n=3) / 5654 / 6720 |
| dinov2-vitl14 | portable | 29.8 ms / 656 / 682 | 118.1 ms / 736 / 782 | 395.5 ms / 889 / 902 | 8770.0 ms (n=3) / 2205 / 2482 |
| dinov2-vitl14 | kernels | 19.6 ms / 671 / 702 | 77.1 ms / 775 / 802 | 252.1 ms / 974 / 1042 | 5331.0 ms (n=3) / 2686 / 2862 |
| dinov3-convnext-base | portable | 8.3 ms / 253 / 290 | 22.8 ms / 357 / 410 | 55.2 ms / 565 / 650 | 323.2 ms / 2310 / 2670 |
| dinov3-convnext-base | kernels | 6.5 ms / 279 / 360 | 15.1 ms / 372 / 572 | 33.5 ms / 502 / 548 | 190.9 ms / 1914 / 2048 |
| dinov3-convnext-large | portable | 14.8 ms / 484 / 510 | 42.5 ms / 633 / 766 | 99.9 ms / 932 / 1048 | 587.2 ms / 3435 / 4008 |
| dinov3-convnext-large | kernels | 11.0 ms / 505 / 642 | 26.7 ms / 635 / 950 | 61.0 ms / 837 / 926 | 357.8 ms / 2887 / 2946 |
| dinov3-convnext-small | portable | 5.9 ms / 169 / 188 | 15.6 ms / 250 / 266 | 37.9 ms / 413 / 486 | 220.9 ms / 1778 / 2106 |
| dinov3-convnext-small | kernels | 4.5 ms / 197 / 276 | 10.6 ms / 272 / 410 | 23.3 ms / 366 / 406 | 133.7 ms / 1474 / 1526 |
| dinov3-convnext-tiny | portable | 3.6 ms / 127 / 148 | 9.8 ms / 209 / 226 | 23.9 ms / 372 / 446 | 136.6 ms / 1737 / 2066 |
| dinov3-convnext-tiny | kernels | 2.7 ms / 156 / 236 | 6.5 ms / 231 / 368 | 14.6 ms / 324 / 366 | 82.1 ms / 1433 / 1484 |
| dinov3-vitb16 | portable | 8.8 ms / 224 / 242 | 31.6 ms / 281 / 304 | 102.4 ms / 389 / 464 | 2039.3 ms (n=3) / 1308 / 1502 |
| dinov3-vitb16 | kernels | 5.3 ms / 233 / 326 | 19.4 ms / 297 / 324 | 64.4 ms / 424 / 462 | 1322.5 ms / 1515 / 1702 |
| dinov3-vith16plus | portable | 60.7 ms / 1689 / 1724 | 218.8 ms / 1795 / 1846 | 636.2 ms / 1996 / 2106 | 10005.0 ms (n=3) / 3712 / 3944 |
| dinov3-vith16plus | kernels | 38.6 ms / 1690 / 1786 | 138.3 ms / 1789 / 1806 | 393.4 ms / 1984 / 2024 | 6021.9 ms (n=3) / 3643 / 3804 |
| dinov3-vitl16 | portable | 25.9 ms / 645 / 662 | 95.3 ms / 715 / 764 | 298.3 ms / 847 / 924 | 5549.3 ms (n=3) / 1975 / 2142 |
| dinov3-vitl16 | kernels | 15.6 ms / 656 / 726 | 54.9 ms / 738 / 764 | 174.5 ms / 899 / 922 | 3262.4 ms (n=3) / 2274 / 2402 |
| dinov3-vits16 | portable | 4.8 ms / 92 / 104 | 12.9 ms / 130 / 158 | 44.4 ms / 201 / 238 | 990.9 ms / 807 / 1036 |
| dinov3-vits16 | kernels | 2.3 ms / 97 / 168 | 8.6 ms / 145 / 242 | 29.7 ms / 213 / 236 | 644.8 ms / 876 / 1076 |
| fast-acvnet-plus-kitti15 | portable | 14.3 ms / 136 / 208 | 38.0 ms / 401 / 664 | 99.4 ms / 887 / 1418 | 623.7 ms / 5054 / 8076 |
| fast-acvnet-plus-kitti15 | kernels | 7.8 ms / 169 / 546 | 25.3 ms / 457 / 598 | 66.2 ms / 1006 / 1226 | 422.8 ms / 5743 / 7342 |
| fast-acvnet-plus-sceneflow | portable | 14.3 ms / 136 / 208 | 38.0 ms / 401 / 664 | 99.4 ms / 887 / 1418 | 623.7 ms / 5054 / 8076 |
| fast-acvnet-plus-sceneflow | kernels | 7.8 ms / 169 / 546 | 25.3 ms / 457 / 598 | 66.1 ms / 1006 / 1226 | 422.7 ms / 5743 / 7342 |
| fast-acvnet-sceneflow | portable | 14.0 ms / 137 / 208 | 31.1 ms / 402 / 664 | 78.2 ms / 890 / 1418 | 492.4 ms / 5077 / 8074 |
| fast-acvnet-sceneflow | kernels | 6.8 ms / 169 / 582 | 22.0 ms / 435 / 608 | 55.6 ms / 954 / 1372 | 357.6 ms / 5445 / 7618 |
| selective-igev-middlebury-train | portable | 190.7 ms / 282 / 362 | 575.4 ms / 769 / 1036 | 1420.5 ms / 1690 / 2030 | 8921.4 ms (n=3) / 10549 / 14320 |
| selective-igev-middlebury-train | kernels | 82.5 ms / 260 / 368 | 213.1 ms / 693 / 1010 | 472.4 ms / 1502 / 2046 | 2804.8 ms (n=3) / 6928 / 8800 |
| selective-igev-sceneflow | portable | 190.6 ms / 282 / 362 | 575.4 ms / 769 / 1036 | 1420.3 ms / 1690 / 2030 | 8917.6 ms (n=3) / 10549 / 14320 |
| selective-igev-sceneflow | kernels | 82.5 ms / 260 / 368 | 213.5 ms / 693 / 1010 | 473.3 ms / 1502 / 2046 | 2808.4 ms (n=3) / 6928 / 8800 |
| dinov2-vitl14-reg | portable | 30.1 ms / 656 / 682 | 118.2 ms / 736 / 782 | 396.1 ms / 889 / 982 | 8778.1 ms (n=3) / 2205 / 2622 |
| dinov2-vitl14-reg | kernels | 19.6 ms / 671 / 702 | 77.1 ms / 775 / 802 | 252.5 ms / 974 / 1042 | 5326.8 ms (n=3) / 2686 / 2982 |
| dinov2-vits14 | portable | 4.3 ms / 95 / 116 | 16.8 ms / 133 / 176 | 61.4 ms / 207 / 256 | 1574.5 ms / 843 / 976 |
| dinov2-vits14 | kernels | 3.3 ms / 100 / 116 | 12.0 ms / 148 / 176 | 39.0 ms / 239 / 276 | 957.1 ms / 1023 / 1116 |
| dinov2-vits14-reg | portable | 4.3 ms / 96 / 108 | 16.9 ms / 135 / 164 | 61.3 ms / 210 / 248 | 1582.1 ms / 846 / 1240 |
| dinov2-vits14-reg | kernels | 3.3 ms / 106 / 148 | 12.0 ms / 153 / 176 | 39.0 ms / 244 / 308 | 960.9 ms / 1029 / 1344 |
| vggt-1b | portable | 793.4 ms / 3868 / 5308 | 561.3 ms / 3710 / 4930 | 566.5 ms / 3920 / 5178 | 849.5 ms / 8219 / 10306 |
| vggt-1b | kernels | 559.0 ms / 3880 / 5474 | 398.6 ms / 3721 / 5156 | 404.0 ms / 3931 / 5390 | 615.0 ms / 8232 / 10518 |
| vggt-omega-1b-512 | portable | 722.8 ms / 3449 / 3866 | 723.2 ms / 3559 / 4038 | 725.7 ms / 3771 / 4366 | 757.0 ms / 5594 / 6894 |
| vggt-omega-1b-512 | kernels | 461.8 ms / 3449 / 3796 | 461.1 ms / 3560 / 3968 | 463.9 ms / 3771 / 4332 | 493.0 ms / 5594 / 6894 |
| mapanything-apache | portable | 680.9 ms / 3914 / 5848 | 493.1 ms / 3635 / 5196 | 498.1 ms / 3846 / 5442 | 734.6 ms / 7240 / 9442 |
| mapanything-apache | kernels | 569.7 ms / 3914 / 5846 | 415.3 ms / 3635 / 5196 | 419.9 ms / 3846 / 5442 | 622.3 ms / 7240 / 9440 |
| mvsanywhere | portable | 107.5 ms / 969 / 1500 | 75.8 ms / 954 / 1398 | 77.4 ms / 1166 / 1756 | 124.0 ms / 3110 / 4342 |
| mvsanywhere | kernels | 40.6 ms / 769 / 1006 | 31.0 ms / 838 / 1068 | 32.5 ms / 1049 / 1414 | 57.1 ms / 2908 / 4006 |
| patchmatchnet | portable | 43.1 ms / 439 / 522 | 154.4 ms / 1242 / 1534 | 408.6 ms / 2753 / 3346 | OOM |
| patchmatchnet | kernels | 9.2 ms / 253 / 328 | 24.4 ms / 693 / 942 | 56.7 ms / 1520 / 2016 | 378.6 ms / 8628 / 11332 |
| great-igev-eth3d | portable | 206.7 ms / 681 / 1030 | 627.7 ms / 1216 / 2262 | 1532.6 ms / 1688 / 2780 | 13067.4 ms (n=3) / 11364 / 15106 |
| great-igev-eth3d | kernels | 99.0 ms / 385 / 476 | 241.2 ms / 1041 / 1338 | 544.2 ms / 1506 / 2354 | 3753.5 ms (n=3) / 11736 / 15500 |
| great-igev-kitti | portable | 217.1 ms / 681 / 1030 | 628.2 ms / 1216 / 2262 | 1532.7 ms / 1688 / 2780 | 13065.3 ms (n=3) / 11364 / 15106 |
| great-igev-kitti | kernels | 93.2 ms / 385 / 476 | 240.9 ms / 1041 / 1338 | 544.6 ms / 1506 / 2356 | 3755.4 ms (n=3) / 11736 / 15500 |
| great-igev-middlebury | portable | 328.5 ms / 1082 / 1888 | 1025.5 ms / 1344 / 2262 | 2554.0 ms (n=3) / 2549 / 4266 | OOM |
| great-igev-middlebury | kernels | 131.4 ms / 942 / 1258 | 356.0 ms / 1279 / 1906 | 804.4 ms / 1825 / 2656 | 6324.4 ms (n=3) / 11920 / 15500 |
| great-igev-sceneflow | portable | 200.9 ms / 681 / 1030 | 624.1 ms / 1216 / 2262 | 1531.8 ms / 1688 / 2780 | 13071.3 ms (n=3) / 11364 / 15106 |
| great-igev-sceneflow | kernels | 93.5 ms / 385 / 476 | 241.1 ms / 1041 / 1338 | 545.3 ms / 1506 / 2354 | 3759.3 ms (n=3) / 11736 / 15500 |
| igev-plusplus-eth3d | portable | 201.5 ms / 354 / 614 | 606.5 ms / 987 / 1662 | 1534.8 ms / 2172 / 3496 | OOM |
| igev-plusplus-eth3d | kernels | 88.7 ms / 357 / 1092 | 241.2 ms / 830 / 1210 | 534.3 ms / 1799 / 2464 | 3135.8 ms (n=3) / 8419 / 9752 |
| igev-plusplus-kitti12 | portable | 201.4 ms / 354 / 614 | 607.2 ms / 987 / 1662 | 1535.8 ms / 2172 / 3496 | OOM |
| igev-plusplus-kitti12 | kernels | 89.1 ms / 357 / 1092 | 244.8 ms / 830 / 1210 | 535.9 ms / 1799 / 2464 | 3143.3 ms (n=3) / 8419 / 9750 |
| igev-plusplus-kitti15 | portable | 202.7 ms / 354 / 614 | 606.9 ms / 987 / 1662 | 1535.8 ms / 2172 / 3496 | OOM |
| igev-plusplus-kitti15 | kernels | 88.7 ms / 357 / 1092 | 240.2 ms / 830 / 1210 | 534.9 ms / 1799 / 2464 | 3141.8 ms (n=3) / 8419 / 9752 |
| igev-plusplus-middlebury | portable | 201.2 ms / 354 / 612 | 606.8 ms / 987 / 1662 | 1535.6 ms / 2172 / 3496 | OOM |
| igev-plusplus-middlebury | kernels | 88.7 ms / 357 / 1092 | 240.5 ms / 830 / 1210 | 535.0 ms / 1799 / 2464 | 3140.6 ms (n=3) / 8419 / 9752 |
| igev-plusplus-sceneflow | portable | 201.0 ms / 354 / 612 | 606.2 ms / 987 / 1662 | 1534.9 ms / 2172 / 3496 | OOM |
| igev-plusplus-sceneflow | kernels | 88.6 ms / 357 / 1092 | 240.6 ms / 830 / 1210 | 535.4 ms / 1799 / 2464 | 3143.9 ms (n=3) / 8419 / 9752 |
| aliked-flexglue | portable | 123.6 ms / 1452 / 1554 | - | 117.0 ms / 1272 / 1320 | - |
| aliked-flexglue | kernels | 114.1 ms / 539 / 1004 | - | 108.9 ms / 522 / 766 | - |
| aliked-lightglue | portable | 47.5 ms / 1291 / 1454 | - | 34.7 ms / 1030 / 1124 | - |
| aliked-lightglue | kernels | 29.7 ms / 401 / 506 | - | 23.4 ms / 351 / 410 | - |
| any2full-b | portable | 23.3 ms / 520 / 640 | - | 32.6 ms / 606 / 762 | - |
| any2full-b | kernels | 15.4 ms / 408 / 520 | - | 21.3 ms / 462 / 566 | - |
| any2full-l | portable | 59.0 ms / 1134 / 1286 | - | 83.0 ms / 1262 / 1456 | - |
| any2full-l | kernels | 36.9 ms / 1004 / 1202 | - | 50.3 ms / 1092 / 1308 | - |
| any2full-s | portable | 12.1 ms / 250 / 298 | - | 14.6 ms / 318 / 358 | - |
| any2full-s | kernels | 9.4 ms / 157 / 232 | - | 10.4 ms / 195 / 276 | - |
| anycalib-pinhole | portable | 28.9 ms / 693 / 704 | - | 28.8 ms / 723 / 746 | - |
| anycalib-pinhole | kernels | 27.6 ms / 692 / 718 | - | 27.7 ms / 725 / 768 | - |
| ben2 | portable | 108.5 ms / 1157 / 1814 | - | 108.9 ms / 1177 / 1822 | - |
| ben2 | kernels | 70.4 ms / 937 / 1092 | - | 70.6 ms / 958 / 1124 | - |
| big-lama | portable | 32.2 ms / 238 / 314 | - | 213.1 ms / 988 / 1328 | - |
| big-lama | kernels | 29.1 ms / 238 / 316 | - | 169.4 ms / 988 / 1328 | - |
| birefnet | portable | 119.0 ms / 989 / 1260 | - | 119.2 ms / 1009 / 1260 | - |
| birefnet | kernels | 83.3 ms / 1055 / 1280 | - | 83.5 ms / 1075 / 1292 | - |
| birefnet-lite | portable | 50.8 ms / 563 / 756 | - | 50.9 ms / 584 / 792 | - |
| birefnet-lite | kernels | 36.8 ms / 589 / 664 | - | 37.0 ms / 608 / 688 | - |
| clip-b16-laion2b | portable | 7.2 ms / 245 / 336 | - | 91.8 ms / 458 / 564 | - |
| clip-b16-laion2b | kernels | 5.6 ms / 239 / 256 | - | 77.0 ms / 399 / 412 | - |
| clip-b16-openai | portable | 7.5 ms / 252 / 336 | - | 99.6 ms / 506 / 612 | - |
| clip-b16-openai | kernels | 5.6 ms / 240 / 256 | - | 76.8 ms / 399 / 412 | - |
| clip-h14-dfn5b | portable | 62.1 ms / 1350 / 1614 | - | 851.2 ms / 1842 / 2208 | - |
| clip-h14-dfn5b | kernels | 41.9 ms / 1308 / 1434 | - | 672.7 ms / 1631 / 1788 | - |
| clip-h14-laion2b | portable | 58.6 ms / 1334 / 1598 | - | 808.2 ms / 1738 / 2104 | - |
| clip-h14-laion2b | kernels | 42.2 ms / 1307 / 1436 | - | 674.8 ms / 1630 / 1790 | - |
| clip-l14-datacompxl | portable | 29.3 ms / 676 / 768 | - | 395.6 ms / 1004 / 1152 | - |
| clip-l14-datacompxl | kernels | 21.1 ms / 670 / 690 | - | 328.1 ms / 931 / 994 | - |
| clip-l14-dfn2b | portable | 31.2 ms / 689 / 782 | - | 421.9 ms / 1087 / 1236 | - |
| clip-l14-dfn2b | kernels | 20.9 ms / 671 / 690 | - | 327.1 ms / 931 / 994 | - |
| clip-l14-laion2b | portable | 29.3 ms / 676 / 768 | - | 395.4 ms / 1004 / 1152 | - |
| clip-l14-laion2b | kernels | 21.0 ms / 670 / 690 | - | 327.6 ms / 931 / 994 | - |
| clip-l14-openai | portable | 31.1 ms / 689 / 782 | - | 421.8 ms / 1087 / 1236 | - |
| clip-l14-openai | kernels | 20.9 ms / 671 / 690 | - | 327.1 ms / 931 / 994 | - |
| codeformer | portable | - | - | input error | - |
| codeformer | kernels | - | - | input error | - |
| convnext_base.fb_in22k | portable | 7.1 ms / 258 / 324 | - | 45.7 ms / 599 / 828 | - |
| convnext_base.fb_in22k | kernels | 5.6 ms / 243 / 266 | - | 31.1 ms / 475 / 640 | - |
| convnext_large.fb_in22k | portable | 11.9 ms / 496 / 562 | - | 79.3 ms / 987 / 1244 | - |
| convnext_large.fb_in22k | kernels | 9.1 ms / 468 / 524 | - | 59.1 ms / 796 / 884 | - |
| convnext_small.fb_in22k | portable | 5.8 ms / 181 / 242 | - | 32.3 ms / 446 / 648 | - |
| convnext_small.fb_in22k | kernels | 4.3 ms / 164 / 178 | - | 22.9 ms / 349 / 428 | - |
| convnext_tiny.fb_in22k | portable | 3.4 ms / 135 / 162 | - | 20.9 ms / 401 / 568 | - |
| convnext_tiny.fb_in22k | kernels | 2.4 ms / 119 / 136 | - | 15.1 ms / 304 / 386 | - |
| dat-2-x4 | portable | 1195.4 ms / 1374 / 2992 | - | 8932.5 ms (n=3) / 9523 / 12132 | - |
| dat-2-x4 | kernels | 832.2 ms / 1167 / 1190 | - | 6170.4 ms (n=3) / 7280 / 9468 | - |
| dat-light-x4 | portable | 256.0 ms / 460 / 712 | - | 1792.9 ms / 3481 / 4566 | - |
| dat-light-x4 | kernels | 124.2 ms / 420 / 498 | - | 884.1 ms / 2476 / 3234 | - |
| dat-x4 | portable | 1429.8 ms / 1488 / 3370 | - | 10303.9 ms (n=3) / 9530 / 14562 | - |
| dat-x4 | kernels | 1019.7 ms / 1174 / 1516 | - | 7443.2 ms (n=3) / 7287 / 9476 | - |
| dedode-v2-b | portable | 236.1 ms / 1152 / 2282 | - | 236.1 ms / 1193 / 2308 | - |
| dedode-v2-b | kernels | 159.7 ms / 965 / 1470 | - | 159.7 ms / 1006 / 1560 | - |
| dedode-v2-g | portable | 380.1 ms / 1754 / 2954 | - | 380.0 ms / 1794 / 3012 | - |
| dedode-v2-g | kernels | 303.1 ms / 1556 / 2148 | - | 303.3 ms / 1596 / 2314 | - |
| deim-l-coco | portable | 16.5 ms / 145 / 172 | - | 16.6 ms / 187 / 242 | - |
| deim-l-coco | kernels | 12.2 ms / 144 / 160 | - | 12.2 ms / 170 / 198 | - |
| deim-m-coco | portable | 13.5 ms / 119 / 134 | - | 14.2 ms / 165 / 186 | - |
| deim-m-coco | kernels | 13.5 ms / 120 / 136 | - | 13.5 ms / 145 / 166 | - |
| deim-n-coco | portable | 10.2 ms / 68 / 82 | - | 10.4 ms / 134 / 144 | - |
| deim-n-coco | kernels | 7.9 ms / 62 / 88 | - | 7.8 ms / 112 / 118 | - |
| deim-s-coco | portable | 11.3 ms / 97 / 116 | - | 11.4 ms / 147 / 156 | - |
| deim-s-coco | kernels | 8.8 ms / 95 / 122 | - | 8.6 ms / 126 / 152 | - |
| deim-x-coco | portable | 18.7 ms / 221 / 254 | - | 19.0 ms / 248 / 294 | - |
| deim-x-coco | kernels | 13.7 ms / 216 / 236 | - | 13.7 ms / 241 / 266 | - |
| depthfm-v1 | portable | 910.8 ms / 4428 / 6978 | - | 7564.5 ms (n=3) / 6020 / 8156 | - |
| depthfm-v1 | kernels | 354.6 ms / 3669 / 3954 | - | 3406.3 ms (n=3) / 4311 / 5106 | - |
| dfine-l-coco | portable | 16.2 ms / 145 / 172 | - | 16.4 ms / 187 / 242 | - |
| dfine-l-coco | kernels | 12.4 ms / 144 / 160 | - | 12.2 ms / 170 / 198 | - |
| dfine-m-coco | portable | 13.6 ms / 119 / 134 | - | 13.8 ms / 165 / 186 | - |
| dfine-m-coco | kernels | 10.4 ms / 112 / 134 | - | 10.3 ms / 144 / 166 | - |
| dfine-n-coco | portable | 10.1 ms / 68 / 82 | - | 10.4 ms / 134 / 144 | - |
| dfine-n-coco | kernels | 10.0 ms / 69 / 82 | - | 9.8 ms / 94 / 120 | - |
| dfine-s-coco | portable | 11.4 ms / 97 / 116 | - | 11.6 ms / 147 / 156 | - |
| dfine-s-coco | kernels | 8.7 ms / 95 / 122 | - | 8.5 ms / 126 / 152 | - |
| dfine-x-coco | portable | 18.9 ms / 221 / 254 | - | 19.1 ms / 248 / 294 | - |
| dfine-x-coco | kernels | 13.7 ms / 216 / 236 | - | 13.5 ms / 241 / 266 | - |
| disk-lightglue | portable | 116.2 ms / 1942 / 2654 | - | 90.4 ms / 1518 / 2052 | - |
| disk-lightglue | kernels | 45.0 ms / 726 / 844 | - | 37.2 ms / 608 / 834 | - |
| drct-l-x4 | portable | 1807.2 ms / 1957 / 4234 | - | OOM | - |
| drct-l-x4 | kernels | 1378.6 ms / 1824 / 3444 | - | 7979.5 ms (n=3) / 3800 / 4552 | - |
| drct-x4 | portable | 927.3 ms / 1890 / 4150 | - | OOM | - |
| drct-x4 | kernels | 708.2 ms / 1781 / 3400 | - | 4137.0 ms (n=3) / 3757 / 4508 | - |
| dwpose-l | portable | 6.7 ms / 134 / 166 | - | 7.7 ms / 206 / 274 | - |
| dwpose-l | kernels | 4.0 ms / 145 / 218 | - | 4.9 ms / 190 / 292 | - |
| dwpose-l-384 | portable | 6.6 ms / 172 / 228 | - | 16.2 ms / 303 / 440 | - |
| dwpose-l-384 | kernels | 5.0 ms / 171 / 238 | - | 9.5 ms / 265 / 444 | - |
| dwpose-m | portable | 5.7 ms / 98 / 120 | - | 5.6 ms / 164 / 222 | - |
| dwpose-m | kernels | 3.5 ms / 106 / 130 | - | 3.6 ms / 155 / 230 | - |
| dwpose-s | portable | 4.8 ms / 71 / 104 | - | 4.8 ms / 130 / 176 | - |
| dwpose-s | kernels | 3.0 ms / 79 / 102 | - | 3.0 ms / 129 / 174 | - |
| dwpose-t | portable | 4.5 ms / 62 / 84 | - | 4.5 ms / 113 / 156 | - |
| dwpose-t | kernels | 2.8 ms / 70 / 104 | - | 2.8 ms / 116 / 154 | - |
| geocalib-pinhole | portable | 47.9 ms / 251 / 294 | - | 52.7 ms / 321 / 366 | - |
| geocalib-pinhole | kernels | 48.5 ms / 219 / 276 | - | 51.0 ms / 282 / 328 | - |
| gfpgan-v1.4 | portable | - | - | input error | - |
| gfpgan-v1.4 | kernels | - | - | input error | - |
| grounding-dino-base | portable | 102.4 ms / 1020 / 1320 | - | 114.8 ms / 1101 / 1486 | - |
| grounding-dino-base | kernels | 83.4 ms / 1020 / 1318 | - | 93.1 ms / 1101 / 1484 | - |
| hat-s-x4 | portable | 982.5 ms / 1364 / 2792 | - | 6649.5 ms (n=3) / 8757 / 14180 | - |
| hat-s-x4 | kernels | 694.7 ms / 944 / 1658 | - | 4733.1 ms (n=3) / 2604 / 2816 | - |
| hat-x4 | portable | 1414.0 ms / 1599 / 3278 | - | 9934.9 ms (n=3) / 10217 / 13588 | - |
| hat-x4 | kernels | 963.9 ms / 1207 / 1576 | - | 6588.8 ms (n=3) / 3806 / 5070 | - |
| hrnet-w32 | portable | 17.7 ms / 99 / 142 | - | 16.7 ms / 196 / 248 | - |
| hrnet-w32 | kernels | 9.4 ms / 101 / 132 | - | 9.5 ms / 162 / 206 | - |
| hrnet-w32-384 | portable | 17.0 ms / 147 / 188 | - | 29.6 ms / 342 / 396 | - |
| hrnet-w32-384 | kernels | 9.1 ms / 151 / 218 | - | 16.7 ms / 262 / 388 | - |
| hrnet-w48 | portable | 17.8 ms / 165 / 208 | - | 25.9 ms / 262 / 312 | - |
| hrnet-w48 | kernels | 9.4 ms / 167 / 204 | - | 14.7 ms / 227 / 274 | - |
| hrnet-w48-384 | portable | 18.7 ms / 213 / 262 | - | 58.4 ms / 408 / 512 | - |
| hrnet-w48-384 | kernels | 16.5 ms / 215 / 258 | - | 31.0 ms / 327 / 426 | - |
| insid3-vitl16 | portable | 243.5 ms / 968 / 1776 | - | 245.4 ms / 1001 / 1776 | - |
| insid3-vitl16 | kernels | 142.7 ms / 968 / 1776 | - | 144.0 ms / 1001 / 1776 | - |
| inspyrenet | portable | 107.4 ms / 1139 / 1852 | - | 107.5 ms / 1159 / 1898 | - |
| inspyrenet | kernels | 53.7 ms / 1054 / 1530 | - | 53.7 ms / 1075 / 1528 | - |
| inspyrenet-fast | portable | 39.7 ms / 349 / 474 | - | 38.9 ms / 369 / 524 | - |
| inspyrenet-fast | kernels | 27.9 ms / 350 / 422 | - | 28.7 ms / 369 / 458 | - |
| isnet | portable | 17.4 ms / 479 / 498 | - | 17.6 ms / 500 / 514 | - |
| isnet | kernels | 11.9 ms / 472 / 508 | - | 12.1 ms / 492 / 536 | - |
| isnet-general-use | portable | 17.4 ms / 479 / 498 | - | 17.6 ms / 500 / 514 | - |
| isnet-general-use | kernels | 11.9 ms / 472 / 508 | - | 12.1 ms / 492 / 538 | - |
| lingbot-depth | portable | 283.8 ms / 1502 / 1804 | - | 284.2 ms / 1524 / 1766 | - |
| lingbot-depth | kernels | 164.9 ms / 1231 / 1344 | - | 165.3 ms / 1253 / 1364 | - |
| lingbot-depth-dc | portable | 283.9 ms / 1502 / 1804 | - | 284.1 ms / 1524 / 1766 | - |
| lingbot-depth-dc | kernels | 164.8 ms / 1231 / 1344 | - | 165.2 ms / 1253 / 1364 | - |
| llmdet-base | portable | 102.2 ms / 1021 / 1322 | - | 114.7 ms / 1103 / 1486 | - |
| llmdet-base | kernels | 83.7 ms / 1021 / 1320 | - | 93.1 ms / 1103 / 1486 | - |
| llmdet-large | portable | 363.3 ms / 2190 / 3144 | - | 410.8 ms / 2433 / 3504 | - |
| llmdet-large | kernels | 276.5 ms / 2190 / 3142 | - | 310.8 ms / 2433 / 3504 | - |
| llmdet-tiny | portable | 83.3 ms / 901 / 1188 | - | 95.2 ms / 986 / 1280 | - |
| llmdet-tiny | kernels | 64.7 ms / 902 / 1188 | - | 74.0 ms / 986 / 1280 | - |
| loftr-indoor | portable | 84.3 ms / 656 / 1374 | - | 79.7 ms / 600 / 892 | - |
| loftr-indoor | kernels | 60.3 ms / 523 / 954 | - | 63.0 ms / 600 / 770 | - |
| loftr-outdoor | portable | 109.7 ms / 723 / 1376 | - | 79.2 ms / 591 / 892 | - |
| loftr-outdoor | kernels | 85.8 ms / 723 / 956 | - | 62.5 ms / 591 / 770 | - |
| loma-b | portable | 308.1 ms / 1535 / 2430 | - | 291.7 ms / 1575 / 2310 | - |
| loma-b | kernels | 260.2 ms / 1128 / 1510 | - | 246.1 ms / 1169 / 1668 | - |
| loma-b128 | portable | 149.5 ms / 868 / 1232 | - | 132.8 ms / 733 / 1160 | - |
| loma-b128 | kernels | 112.8 ms / 472 / 708 | - | 98.5 ms / 499 / 864 | - |
| loma-b64 | portable | 128.7 ms / 845 / 1190 | - | 112.4 ms / 708 / 984 | - |
| loma-b64 | kernels | 102.2 ms / 459 / 686 | - | 88.0 ms / 457 / 766 | - |
| loma-g | portable | 357.8 ms / 2213 / 3106 | - | 341.5 ms / 2253 / 2966 | - |
| loma-g | kernels | 306.0 ms / 1468 / 1842 | - | 292.1 ms / 1510 / 1916 | - |
| loma-l | portable | 318.6 ms / 1674 / 2562 | - | 302.1 ms / 1715 / 2424 | - |
| loma-l | kernels | 270.5 ms / 1197 / 1578 | - | 256.7 ms / 1238 / 1752 | - |
| loma-r | portable | 308.1 ms / 1535 / 2430 | - | 291.6 ms / 1575 / 2310 | - |
| loma-r | kernels | 260.0 ms / 1128 / 1510 | - | 246.1 ms / 1169 / 1664 | - |
| lotus-normal-d-v1-1 | portable | 299.7 ms / 2733 / 3228 | - | 226.3 ms / 2539 / 2964 | - |
| lotus-normal-d-v1-1 | kernels | 128.8 ms / 2482 / 3028 | - | 96.6 ms / 2283 / 2432 | - |
| lotus-normal-g-v1-1 | portable | 299.9 ms / 2733 / 3228 | - | 226.4 ms / 2539 / 2964 | - |
| lotus-normal-g-v1-1 | kernels | 128.7 ms / 2482 / 3028 | - | 96.8 ms / 2283 / 2432 | - |
| lw-detr-large-coco | portable | 10.1 ms / 203 / 230 | - | 10.1 ms / 229 / 262 | - |
| lw-detr-large-coco | kernels | 10.4 ms / 190 / 224 | - | 10.4 ms / 218 / 246 | - |
| lw-detr-medium-coco | portable | 8.7 ms / 126 / 150 | - | 8.7 ms / 165 / 180 | - |
| lw-detr-medium-coco | kernels | 9.0 ms / 126 / 150 | - | 8.9 ms / 165 / 182 | - |
| lw-detr-small-coco | portable | 8.9 ms / 85 / 112 | - | 8.9 ms / 138 / 162 | - |
| lw-detr-small-coco | kernels | 9.0 ms / 85 / 112 | - | 9.0 ms / 138 / 162 | - |
| lw-detr-tiny-coco | portable | 7.4 ms / 78 / 106 | - | 7.4 ms / 133 / 160 | - |
| lw-detr-tiny-coco | kernels | 7.5 ms / 78 / 106 | - | 7.5 ms / 133 / 160 | - |
| lw-detr-xlarge-coco | portable | 12.1 ms / 349 / 386 | - | 12.4 ms / 375 / 398 | - |
| lw-detr-xlarge-coco | kernels | 10.6 ms / 337 / 370 | - | 10.7 ms / 363 / 382 | - |
| marigold-normals-lcm-v0-1 | portable | 300.0 ms / 2734 / 3222 | - | 226.1 ms / 2538 / 2958 | - |
| marigold-normals-lcm-v0-1 | kernels | 128.9 ms / 2485 / 3002 | - | 96.8 ms / 2286 / 2406 | - |
| matanyone | portable | 159.8 ms / 453 / 558 | - | 844.3 ms / 2083 / 2712 | - |
| matanyone | kernels | 153.7 ms / 362 / 408 | - | 601.5 ms / 1480 / 1600 | - |
| mm-grounding-dino-base | portable | 102.0 ms / 1021 / 1322 | - | 114.4 ms / 1103 / 1486 | - |
| mm-grounding-dino-base | kernels | 83.4 ms / 1021 / 1320 | - | 93.1 ms / 1103 / 1486 | - |
| mm-grounding-dino-large | portable | 363.4 ms / 2190 / 3144 | - | 411.4 ms / 2433 / 3504 | - |
| mm-grounding-dino-large | kernels | 276.5 ms / 2190 / 3142 | - | 310.8 ms / 2433 / 3504 | - |
| nafnet-sidd | portable | 72.7 ms / 628 / 704 | - | 568.8 ms / 2951 / 3384 | - |
| nafnet-sidd | kernels | 26.6 ms / 476 / 552 | - | 192.9 ms / 1421 / 1756 | - |
| omni-dc | portable | 167.4 ms / 1644 / 2578 | - | 780.4 ms / 4978 / 9354 | - |
| omni-dc | kernels | 125.1 ms / 1647 / 2406 | - | 729.2 ms / 4880 / 6606 | - |
| owlv2-b16 | portable | 30.3 ms / 417 / 458 | - | 31.8 ms / 451 / 528 | - |
| owlv2-b16 | kernels | 23.1 ms / 416 / 472 | - | 24.9 ms / 451 / 568 | - |
| owlv2-l14 | portable | 155.0 ms / 1026 / 1184 | - | 156.8 ms / 1050 / 1190 | - |
| owlv2-l14 | kernels | 109.0 ms / 1026 / 1168 | - | 110.8 ms / 1051 / 1170 | - |
| pe-core-b16-224 | portable | 8.5 ms / 267 / 356 | - | 110.6 ms / 526 / 634 | - |
| pe-core-b16-224 | kernels | 5.9 ms / 257 / 274 | - | 78.8 ms / 463 / 528 | - |
| real-hat-gan-x4 | portable | 1413.3 ms / 1599 / 3278 | - | 9934.1 ms (n=3) / 10217 / 13588 | - |
| real-hat-gan-x4 | kernels | 964.3 ms / 1207 / 1576 | - | 6589.9 ms (n=3) / 3806 / 5070 | - |
| realesr-general-x4v3 | portable | 34.2 ms / 146 / 246 | - | 224.0 ms / 976 / 1534 | - |
| realesr-general-x4v3 | kernels | 15.0 ms / 146 / 246 | - | 101.2 ms / 976 / 1534 | - |
| realesrgan-x2plus | portable | 115.5 ms / 206 / 436 | - | 968.5 ms / 576 / 998 | - |
| realesrgan-x2plus | kernels | 62.0 ms / 193 / 402 | - | 424.2 ms / 576 / 614 | - |
| realesrgan-x4plus | portable | 560.0 ms / 339 / 588 | - | 4032.4 ms (n=3) / 2096 / 3658 | - |
| realesrgan-x4plus | kernels | 252.2 ms / 339 / 358 | - | 1693.0 ms / 2096 / 2134 | - |
| realesrgan-x4plus-anime-6b | portable | 185.4 ms / 316 / 564 | - | 1357.3 ms / 2072 / 3634 | - |
| realesrgan-x4plus-anime-6b | kernels | 83.7 ms / 315 / 334 | - | 578.1 ms / 2073 / 2110 | - |
| realplksr-nomoswebphoto-x4 | portable | 214.3 ms / 209 / 302 | - | 1440.0 ms / 1317 / 1866 | - |
| realplksr-nomoswebphoto-x4 | kernels | 128.0 ms / 209 / 302 | - | 854.0 ms / 1317 / 1866 | - |
| restormer-derain | portable | 215.3 ms / 832 / 1188 | - | 1543.2 ms / 5089 / 6550 | - |
| restormer-derain | kernels | 117.5 ms / 827 / 1264 | - | 833.2 ms / 3946 / 5662 | - |
| restormer-sidd | portable | 214.2 ms / 832 / 1180 | - | 1547.2 ms / 5089 / 7500 | - |
| restormer-sidd | kernels | 117.6 ms / 827 / 1264 | - | 833.1 ms / 3946 / 5662 | - |
| retinaface-mobilenet0.25 | portable | 3.6 ms / 15 / 28 | - | 3.6 ms / 86 / 118 | - |
| retinaface-mobilenet0.25 | kernels | 3.0 ms / 18 / 28 | - | 3.0 ms / 106 / 130 | - |
| retinaface-resnet50 | portable | 5.0 ms / 198 / 224 | - | 23.9 ms / 413 / 466 | - |
| retinaface-resnet50 | kernels | 3.2 ms / 195 / 224 | - | 11.2 ms / 386 / 482 | - |
| rf-detr-keypoint-preview | portable | 15.4 ms / 157 / 200 | - | 15.4 ms / 182 / 212 | - |
| rf-detr-keypoint-preview | kernels | 15.9 ms / 157 / 200 | - | 15.9 ms / 182 / 212 | - |
| rf-detr-l-coco | portable | 10.5 ms / 140 / 158 | - | 10.4 ms / 170 / 188 | - |
| rf-detr-l-coco | kernels | 10.3 ms / 140 / 160 | - | 10.3 ms / 170 / 192 | - |
| rf-detr-m-coco | portable | 10.5 ms / 126 / 150 | - | 10.5 ms / 168 / 202 | - |
| rf-detr-m-coco | kernels | 10.3 ms / 126 / 154 | - | 10.3 ms / 168 / 206 | - |
| rf-detr-n-coco | portable | 9.7 ms / 106 / 114 | - | 9.6 ms / 131 / 186 | - |
| rf-detr-n-coco | kernels | 9.1 ms / 106 / 116 | - | 9.2 ms / 131 / 186 | - |
| rf-detr-s-coco | portable | 9.8 ms / 117 / 144 | - | 9.8 ms / 165 / 196 | - |
| rf-detr-s-coco | kernels | 9.7 ms / 117 / 148 | - | 9.7 ms / 165 / 198 | - |
| rf-detr-seg-2xl-coco | portable | 20.4 ms / 199 / 360 | - | 20.3 ms / 224 / 384 | - |
| rf-detr-seg-2xl-coco | kernels | 16.0 ms / 199 / 364 | - | 16.0 ms / 223 / 386 | - |
| rf-detr-seg-l-coco | portable | 13.9 ms / 140 / 160 | - | 13.9 ms / 166 / 192 | - |
| rf-detr-seg-l-coco | kernels | 12.3 ms / 140 / 162 | - | 12.4 ms / 165 / 194 | - |
| rf-detr-seg-m-coco | portable | 13.5 ms / 131 / 152 | - | 13.6 ms / 156 / 204 | - |
| rf-detr-seg-m-coco | kernels | 12.7 ms / 131 / 156 | - | 12.6 ms / 156 / 206 | - |
| rf-detr-seg-n-coco | portable | 11.7 ms / 115 / 140 | - | 11.7 ms / 140 / 192 | - |
| rf-detr-seg-n-coco | kernels | 11.1 ms / 115 / 142 | - | 11.3 ms / 140 / 194 | - |
| rf-detr-seg-s-coco | portable | 11.5 ms / 122 / 152 | - | 11.5 ms / 169 / 202 | - |
| rf-detr-seg-s-coco | kernels | 10.9 ms / 122 / 156 | - | 10.9 ms / 169 / 206 | - |
| rf-detr-seg-xl-coco | portable | 16.9 ms / 167 / 220 | - | 16.9 ms / 193 / 254 | - |
| rf-detr-seg-xl-coco | kernels | 14.1 ms / 167 / 236 | - | 14.2 ms / 194 / 254 | - |
| rmbg-2.0 | portable | 119.0 ms / 989 / 1260 | - | 119.2 ms / 1009 / 1260 | - |
| rmbg-2.0 | kernels | 83.3 ms / 1055 / 1280 | - | 83.5 ms / 1075 / 1292 | - |
| romav1 | portable | 377.7 ms / 1598 / 1884 | - | 371.6 ms / 1638 / 1936 | - |
| romav1 | kernels | 201.9 ms / 1601 / 1888 | - | 202.7 ms / 1641 / 1940 | - |
| romav2 | portable | 544.4 ms / 1993 / 3370 | - | 546.3 ms / 2034 / 3404 | - |
| romav2 | kernels | 343.6 ms / 1592 / 2524 | - | 344.4 ms / 1632 / 2558 | - |
| rtdetrv4-l-coco | portable | 16.5 ms / 145 / 172 | - | 16.6 ms / 187 / 242 | - |
| rtdetrv4-l-coco | kernels | 12.5 ms / 144 / 160 | - | 12.3 ms / 170 / 198 | - |
| rtdetrv4-m-coco | portable | 13.8 ms / 119 / 134 | - | 14.0 ms / 165 / 186 | - |
| rtdetrv4-m-coco | kernels | 10.3 ms / 112 / 134 | - | 10.2 ms / 144 / 166 | - |
| rtdetrv4-s-coco | portable | 11.3 ms / 97 / 116 | - | 11.5 ms / 147 / 158 | - |
| rtdetrv4-s-coco | kernels | 8.7 ms / 95 / 122 | - | 8.5 ms / 126 / 152 | - |
| rtdetrv4-x-coco | portable | 18.5 ms / 221 / 254 | - | 18.7 ms / 248 / 294 | - |
| rtdetrv4-x-coco | kernels | 13.6 ms / 216 / 236 | - | 13.4 ms / 241 / 268 | - |
| rtmdet-l-coco | portable | 9.2 ms / 171 / 218 | - | 9.4 ms / 183 / 228 | - |
| rtmdet-l-coco | kernels | 5.7 ms / 156 / 306 | - | 5.9 ms / 189 / 376 | - |
| rtmdet-m-coco | portable | 7.3 ms / 91 / 112 | - | 7.5 ms / 124 / 144 | - |
| rtmdet-m-coco | kernels | 4.7 ms / 74 / 158 | - | 4.9 ms / 125 / 230 | - |
| rtmdet-m-person | portable | 7.3 ms / 90 / 112 | - | 7.6 ms / 124 / 144 | - |
| rtmdet-m-person | kernels | 4.8 ms / 74 / 158 | - | 5.1 ms / 125 / 230 | - |
| rtmdet-nano-person | portable | 7.3 ms / 13 / 28 | - | 7.4 ms / 74 / 80 | - |
| rtmdet-nano-person | kernels | 4.8 ms / 13 / 30 | - | 5.0 ms / 74 / 82 | - |
| rtmdet-s-coco | portable | 5.9 ms / 47 / 62 | - | 6.0 ms / 91 / 112 | - |
| rtmdet-s-coco | kernels | 3.9 ms / 38 / 80 | - | 4.2 ms / 93 / 152 | - |
| rtmdet-tiny-coco | portable | 5.5 ms / 34 / 56 | - | 5.8 ms / 83 / 108 | - |
| rtmdet-tiny-coco | kernels | 3.7 ms / 25 / 46 | - | 4.3 ms / 83 / 118 | - |
| rtmdet-x-coco | portable | 12.6 ms / 257 / 290 | - | 12.9 ms / 271 / 304 | - |
| rtmdet-x-coco | kernels | 7.9 ms / 240 / 396 | - | 8.1 ms / 279 / 468 | - |
| rtmo-l | portable | 9.8 ms / 169 / 192 | - | 9.9 ms / 211 / 242 | - |
| rtmo-l | kernels | 7.9 ms / 164 / 194 | - | 7.9 ms / 184 / 232 | - |
| rtmo-m | portable | 7.4 ms / 116 / 144 | - | 7.3 ms / 168 / 192 | - |
| rtmo-m | kernels | 6.2 ms / 115 / 148 | - | 6.3 ms / 135 / 200 | - |
| rtmo-s | portable | 7.4 ms / 85 / 112 | - | 6.4 ms / 142 / 176 | - |
| rtmo-s | kernels | 6.5 ms / 86 / 112 | - | 5.6 ms / 107 / 144 | - |
| rtmo-t | portable | 7.4 ms / 63 / 88 | - | 6.5 ms / 122 / 140 | - |
| rtmo-t | kernels | 6.6 ms / 73 / 88 | - | 5.7 ms / 86 / 138 | - |
| rtmpose-l | portable | 6.6 ms / 123 / 148 | - | 7.2 ms / 195 / 284 | - |
| rtmpose-l | kernels | 4.1 ms / 134 / 178 | - | 4.4 ms / 178 / 256 | - |
| rtmpose-l-384 | portable | 6.5 ms / 160 / 196 | - | 14.9 ms / 292 / 422 | - |
| rtmpose-l-384 | kernels | 4.6 ms / 160 / 208 | - | 8.3 ms / 253 / 404 | - |
| rtmpose-l-halpe26 | portable | 6.5 ms / 126 / 148 | - | 7.2 ms / 196 / 284 | - |
| rtmpose-l-halpe26 | kernels | 4.0 ms / 134 / 218 | - | 4.4 ms / 179 / 294 | - |
| rtmpose-l-halpe26-384 | portable | 6.5 ms / 161 / 196 | - | 14.9 ms / 293 / 422 | - |
| rtmpose-l-halpe26-384 | kernels | 4.6 ms / 161 / 224 | - | 8.3 ms / 254 / 444 | - |
| rtmpose-m | portable | 5.7 ms / 90 / 120 | - | 5.6 ms / 155 / 220 | - |
| rtmpose-m | kernels | 3.4 ms / 98 / 128 | - | 3.5 ms / 146 / 228 | - |
| rtmpose-m-384 | portable | 5.7 ms / 124 / 162 | - | 10.5 ms / 225 / 280 | - |
| rtmpose-m-384 | kernels | 3.5 ms / 127 / 184 | - | 6.3 ms / 203 / 300 | - |
| rtmpose-m-ap10k | portable | 5.7 ms / 100 / 126 | - | 6.3 ms / 170 / 234 | - |
| rtmpose-m-ap10k | kernels | 3.5 ms / 108 / 146 | - | 3.9 ms / 159 / 234 | - |
| rtmpose-m-face6 | portable | 5.7 ms / 105 / 146 | - | 6.7 ms / 177 / 256 | - |
| rtmpose-m-face6 | kernels | 3.5 ms / 116 / 154 | - | 4.2 ms / 165 / 236 | - |
| rtmpose-m-halpe26 | portable | 5.6 ms / 91 / 108 | - | 5.7 ms / 156 / 220 | - |
| rtmpose-m-halpe26 | kernels | 3.5 ms / 99 / 130 | - | 3.5 ms / 148 / 210 | - |
| rtmpose-m-halpe26-384 | portable | 5.8 ms / 124 / 188 | - | 10.5 ms / 226 / 280 | - |
| rtmpose-m-halpe26-384 | kernels | 3.5 ms / 129 / 184 | - | 6.3 ms / 205 / 300 | - |
| rtmpose-m-hand5 | portable | 5.7 ms / 100 / 126 | - | 6.3 ms / 170 / 234 | - |
| rtmpose-m-hand5 | kernels | 3.5 ms / 109 / 146 | - | 3.9 ms / 159 / 234 | - |
| rtmpose-s | portable | 4.8 ms / 66 / 86 | - | 4.8 ms / 124 / 162 | - |
| rtmpose-s | kernels | 3.0 ms / 74 / 98 | - | 3.0 ms / 123 / 158 | - |
| rtmpose-s-face6 | portable | 4.9 ms / 77 / 94 | - | 4.8 ms / 146 / 196 | - |
| rtmpose-s-face6 | kernels | 3.0 ms / 87 / 116 | - | 3.0 ms / 143 / 216 | - |
| rtmpose-s-halpe26 | portable | 4.8 ms / 66 / 86 | - | 4.8 ms / 125 / 162 | - |
| rtmpose-s-halpe26 | kernels | 3.0 ms / 74 / 100 | - | 3.0 ms / 123 / 164 | - |
| rtmpose-t | portable | 4.5 ms / 58 / 84 | - | 4.5 ms / 109 / 134 | - |
| rtmpose-t | kernels | 2.8 ms / 65 / 84 | - | 2.8 ms / 111 / 154 | - |
| rtmpose-t-face6 | portable | 4.5 ms / 66 / 84 | - | 4.5 ms / 128 / 160 | - |
| rtmpose-t-face6 | kernels | 2.8 ms / 77 / 104 | - | 2.8 ms / 131 / 182 | - |
| rtmpose-t-halpe26 | portable | 4.4 ms / 58 / 84 | - | 4.4 ms / 110 / 134 | - |
| rtmpose-t-halpe26 | kernels | 2.8 ms / 65 / 84 | - | 2.8 ms / 112 / 154 | - |
| rtmpose-x-halpe26-384 | portable | 9.7 ms / 209 / 278 | - | 26.4 ms / 374 / 532 | - |
| rtmpose-x-halpe26-384 | kernels | 8.1 ms / 210 / 302 | - | 15.7 ms / 315 / 518 | - |
| rtmw-l | portable | 11.4 ms / 177 / 210 | - | 15.3 ms / 258 / 322 | - |
| rtmw-l | kernels | 6.3 ms / 190 / 262 | - | 8.8 ms / 236 / 338 | - |
| rtmw-l-384 | portable | 12.3 ms / 215 / 280 | - | 31.6 ms / 374 / 622 | - |
| rtmw-l-384 | kernels | 9.2 ms / 218 / 288 | - | 17.5 ms / 311 / 510 | - |
| rtmw-m | portable | 9.7 ms / 120 / 140 | - | 10.9 ms / 182 / 260 | - |
| rtmw-m | kernels | 5.4 ms / 132 / 194 | - | 6.4 ms / 181 / 274 | - |
| rtmw-x | portable | 12.7 ms / 248 / 300 | - | 23.9 ms / 338 / 416 | - |
| rtmw-x | kernels | 7.9 ms / 264 / 362 | - | 13.2 ms / 306 / 436 | - |
| rtmw-x-384 | portable | 19.1 ms / 293 / 354 | - | 50.4 ms / 469 / 692 | - |
| rtmw-x-384 | kernels | 19.3 ms / 310 / 402 | - | 36.5 ms / 430 / 616 | - |
| sam-3d-body-dinov3-h | portable | 3716.8 ms (n=3) / 4930 / 5244 | - | 10925.8 ms (n=3) / 5367 / 5664 | - |
| sam-3d-body-dinov3-h | kernels | 495.0 ms / 2970 / 3074 | - | 1437.7 ms / 3351 / 3530 | - |
| sapiens2-pose-0.4b | portable | 666.3 ms / 1782 / 2880 | - | 1941.9 ms / 2421 / 4272 | - |
| sapiens2-pose-0.4b | kernels | 289.2 ms / 1511 / 2094 | - | 867.1 ms / 2007 / 2938 | - |
| sapiens2-pose-1b | portable | 1836.4 ms / 4228 / 5310 | - | 5468.5 ms (n=3) / 5084 / 7092 | - |
| sapiens2-pose-1b | kernels | 855.0 ms / 3839 / 4636 | - | 2557.5 ms (n=3) / 4479 / 6064 | - |
| seedvr2-3b | portable | 2561.2 ms (n=3) / 3739 / 7712 | - | 21326.3 ms (n=3) / 14257 / 15444 | - |
| seedvr2-3b | kernels | 1589.4 ms / 3247 / 4942 | - | 16040.0 ms (n=3) / 12507 / 14790 | - |
| seedvr2-7b | portable | 2986.1 ms (n=3) / 4001 / 7712 | - | OOM | - |
| seedvr2-7b | kernels | 2015.3 ms (n=3) / 3508 / 5304 | - | 18964.3 ms (n=3) / 14535 / 14776 | - |
| siglip2-so400m14-224 | portable | 41.6 ms / 929 / 1090 | - | 627.2 ms / 1287 / 1514 | - |
| siglip2-so400m14-224 | kernels | 31.9 ms / 920 / 954 | - | 536.8 ms / 1242 / 1286 | - |
| span-x2 | portable | 20.4 ms / 570 / 676 | - | 146.9 ms / 3849 / 4254 | - |
| span-x2 | kernels | 10.1 ms / 273 / 306 | - | 66.3 ms / 1843 / 1880 | - |
| span-x4 | portable | 21.5 ms / 570 / 676 | - | 153.3 ms / 3849 / 4254 | - |
| span-x4 | kernels | 11.0 ms / 316 / 346 | - | 72.2 ms / 2127 / 2164 | - |
| stablenormal-turbo | portable | 319.2 ms / 3413 / 3924 | - | 241.7 ms / 3218 / 3642 | - |
| stablenormal-turbo | kernels | 139.4 ms / 3168 / 3722 | - | 104.7 ms / 2969 / 3126 | - |
| swin2sr-x2 | portable | 986.9 ms / 1697 / 2002 | - | 6947.8 ms (n=3) / 10872 / 12932 | - |
| swin2sr-x2 | kernels | 572.2 ms / 1357 / 1796 | - | 3645.4 ms (n=3) / 4503 / 5740 | - |
| swin2sr-x4 | portable | 1015.5 ms / 1698 / 3238 | - | 7139.4 ms (n=3) / 10873 / 12932 | - |
| swin2sr-x4 | kernels | 598.0 ms / 1421 / 3032 | - | 3840.1 ms (n=3) / 8794 / 13936 | - |
| swin2sr-x4-real | portable | 1033.5 ms / 1697 / 2002 | - | 7304.3 ms (n=3) / 10872 / 12932 | - |
| swin2sr-x4-real | kernels | 610.2 ms / 1357 / 1796 | - | 3940.2 ms (n=3) / 4503 / 4714 | - |
| swinir-l-x4-real | portable | 1256.8 ms / 1854 / 2252 | - | 8412.4 ms (n=3) / 11713 / 14148 | - |
| swinir-l-x4-real | kernels | 941.8 ms / 1854 / 2252 | - | 6438.7 ms (n=3) / 4989 / 5208 | - |
| swinir-m-x2 | portable | 763.1 ms / 1382 / 1688 | - | 5206.6 ms (n=3) / 8794 / 10638 | - |
| swinir-m-x2 | kernels | 496.2 ms / 1382 / 1688 | - | 3330.1 ms (n=3) / 4503 / 4724 | - |
| swinir-m-x4 | portable | 794.0 ms / 1382 / 2924 | - | 5395.6 ms (n=3) / 8796 / 14736 | - |
| swinir-m-x4 | kernels | 519.1 ms / 1382 / 1688 | - | 3519.2 ms (n=3) / 4504 / 4724 | - |
| swinir-m-x4-real | portable | 810.0 ms / 1382 / 1688 | - | 5562.1 ms (n=3) / 8794 / 10638 | - |
| swinir-m-x4-real | kernels | 535.6 ms / 1382 / 1688 | - | 3637.5 ms (n=3) / 4503 / 4724 | - |
| tipsv2-b14 | portable | 10.0 ms / 236 / 254 | - | 139.3 ms / 422 / 536 | - |
| tipsv2-b14 | kernels | 7.0 ms / 206 / 222 | - | 87.4 ms / 392 / 474 | - |
| tipsv2-l14 | portable | 29.9 ms / 659 / 688 | - | 399.1 ms / 891 / 1042 | - |
| tipsv2-l14 | kernels | 19.1 ms / 664 / 674 | - | 239.4 ms / 914 / 990 | - |
| u2net | portable | 8.8 ms / 220 / 246 | - | 8.8 ms / 240 / 278 | - |
| u2net | kernels | 8.3 ms / 140 / 178 | - | 8.4 ms / 161 / 236 | - |
| u2net-human-seg | portable | 8.7 ms / 220 / 246 | - | 8.8 ms / 240 / 278 | - |
| u2net-human-seg | kernels | 8.2 ms / 140 / 176 | - | 8.3 ms / 161 / 234 | - |
| u2netp | portable | 8.5 ms / 118 / 148 | - | 8.5 ms / 139 / 180 | - |
| u2netp | kernels | 8.3 ms / 52 / 90 | - | 8.4 ms / 75 / 108 | - |
| uvdoc | portable | 5.0 ms / 35 / 62 | - | 5.3 ms / 99 / 118 | - |
| uvdoc | kernels | 2.8 ms / 37 / 62 | - | 3.1 ms / 87 / 94 | - |
| vitmatte-b | portable | 16.4 ms / 391 / 486 | - | 178.1 ms / 715 / 1240 | - |
| vitmatte-b | kernels | 11.4 ms / 353 / 446 | - | 83.6 ms / 731 / 1134 | - |
| vitmatte-s | portable | 13.4 ms / 247 / 362 | - | 97.8 ms / 564 / 898 | - |
| vitmatte-s | kernels | 11.2 ms / 212 / 322 | - | 50.2 ms / 595 / 860 | - |
| vitpose-base | portable | 7.2 ms / 238 / 256 | - | 17.8 ms / 305 / 424 | - |
| vitpose-base | kernels | 6.6 ms / 254 / 286 | - | 11.8 ms / 281 / 352 | - |
| vitpose-base-simple | portable | 7.2 ms / 239 / 280 | - | 17.9 ms / 320 / 390 | - |
| vitpose-base-simple | kernels | 6.7 ms / 259 / 292 | - | 12.0 ms / 302 / 364 | - |
| vitpose-plus-base | portable | 7.2 ms / 238 / 256 | - | 17.8 ms / 305 / 424 | - |
| vitpose-plus-base | kernels | 6.6 ms / 254 / 286 | - | 11.8 ms / 281 / 352 | - |
| vitpose-plus-huge | portable | 34.7 ms / 1289 / 1428 | - | 101.3 ms / 1383 / 1574 | - |
| vitpose-plus-huge | kernels | 32.7 ms / 1307 / 1442 | - | 62.5 ms / 1352 / 1536 | - |
| vitpose-plus-large | portable | 18.7 ms / 657 / 678 | - | 51.8 ms / 736 / 828 | - |
| vitpose-plus-large | kernels | 17.4 ms / 674 / 706 | - | 33.0 ms / 707 / 774 | - |
| vitpose-plus-small | portable | 5.1 ms / 103 / 132 | - | 7.8 ms / 166 / 218 | - |
| vitpose-plus-small | kernels | 4.9 ms / 122 / 140 | - | 6.0 ms / 147 / 208 | - |
| vjepa2-vitg-fpc64-256 | portable | 69.1 ms / 2042 / 2208 | - | 787.5 ms / 2421 / 2624 | - |
| vjepa2-vitg-fpc64-256 | kernels | 61.8 ms / 2019 / 2188 | - | 586.3 ms / 2258 / 2460 | - |
| vjepa2-vitl-fpc64-256 | portable | 23.9 ms / 664 / 696 | - | 290.0 ms / 951 / 1024 | - |
| vjepa2-vitl-fpc64-256 | kernels | 20.1 ms / 648 / 676 | - | 204.9 ms / 838 / 912 | - |
| xfeat | portable | 8.1 ms / 111 / 148 | - | 16.6 ms / 189 / 256 | - |
| xfeat | kernels | no kernels | - | no kernels | - |
| xfeat-lighterglue | portable | 21.9 ms / 455 / 502 | - | 29.7 ms / 454 / 548 | - |
| xfeat-lighterglue | kernels | no kernels | - | no kernels | - |
| yolox-l | portable | 7.7 ms / 155 / 180 | - | 7.9 ms / 177 / 202 | - |
| yolox-l | kernels | 4.9 ms / 149 / 262 | - | 5.1 ms / 181 / 334 | - |
| yolox-m | portable | 5.9 ms / 85 / 112 | - | 6.1 ms / 121 / 144 | - |
| yolox-m | kernels | 3.9 ms / 76 / 162 | - | 4.1 ms / 121 / 232 | - |
| yolox-s | portable | 4.8 ms / 44 / 62 | - | 5.3 ms / 89 / 112 | - |
| yolox-s | kernels | 3.2 ms / 39 / 74 | - | 3.8 ms / 89 / 146 | - |
| yolox-tiny | portable | 4.9 ms / 20 / 36 | - | 5.4 ms / 82 / 108 | - |
| yolox-tiny | kernels | 3.4 ms / 20 / 46 | - | 3.8 ms / 82 / 118 | - |
| yolox-x | portable | 11.1 ms / 248 / 272 | - | 11.3 ms / 264 / 308 | - |
| yolox-x | kernels | 6.9 ms / 238 / 392 | - | 7.1 ms / 270 / 462 | - |
| yunet-n | portable | 2.7 ms / 14 / 24 | - | 2.9 ms / 96 / 110 | - |
| yunet-n | kernels | 1.4 ms / 12 / 24 | - | 1.5 ms / 80 / 94 | - |
| yunet-s | portable | 2.5 ms / 14 / 24 | - | 2.6 ms / 96 / 110 | - |
| yunet-s | kernels | 1.3 ms / 12 / 24 | - | 1.4 ms / 80 / 94 | - |

| flowformer-small-chairs | portable | 184.5 ms / 727 / 1054 | - | 3953.2 ms (n=3) / 8783 / 11020 | - |
| flowformer-small-chairs | kernels | 85.2 ms / 190 / 284 | - | 1362.7 ms / 1212 / 1754 | - |
| flowseek-t-things | portable | 54.2 ms / 411 / 602 | - | 410.2 ms / 6051 / 6418 | - |
| flowseek-t-things | kernels | 39.8 ms / 332 / 500 | - | 170.5 ms / 1107 / 1402 | - |
| gmflow-scale1-mixdata | portable | 20.2 ms / 185 / 218 | - | 442.1 ms / 1957 / 2530 | - |
| gmflow-scale1-mixdata | kernels | 12.4 ms / 254 / 348 | - | 203.9 ms / 580 / 746 | - |
| megaflow | portable | 709.2 ms / 2306 / 2818 | - | 1111.9 ms / 2632 / 3070 | - |
| megaflow | kernels | 433.6 ms / 2318 / 2512 | - | 700.4 ms / 2642 / 3086 | - |
| memflow-sintel | portable | 93.1 ms / 269 / 300 | - | 964.0 ms / 5988 / 6218 | - |
| memflow-sintel | kernels | 91.1 ms / 215 / 288 | - | 530.4 ms / 1779 / 2220 | - |
| memfof | portable | 52.0 ms / 415 / 498 | - | 365.3 ms / 1570 / 1956 | - |
| memfof | kernels | 35.0 ms / 253 / 288 | - | 240.0 ms / 755 / 960 | - |
| neuflow-v2-sintel | portable | 13.9 ms / 138 / 180 | - | 67.7 ms / 2330 / 2682 | - |
| neuflow-v2-sintel | kernels | 11.1 ms / 105 / 136 | - | 54.9 ms / 491 / 646 | - |
| raft-small | portable | 24.5 ms / 193 / 244 | - | 140.4 ms / 5604 / 5876 | - |
| raft-small | kernels | 9.9 ms / 31 / 46 | - | 36.5 ms / 198 / 220 | - |
| recover-rn | portable | 8.9 ms / 135 / 176 | - | 62.6 ms / 594 / 864 | - |
| recover-rn | kernels | 5.9 ms / 77 / 104 | - | 37.1 ms / 398 / 550 | - |
| sea-raft-s-spring | portable | 12.3 ms / 103 / 134 | - | 32.4 ms / 547 / 712 | - |
| sea-raft-s-spring | kernels | 3.9 ms / 33 / 58 | - | 16.0 ms / 128 / 144 | - |
| waft-a1-sintel | portable | 80.7 ms / 536 / 714 | - | 741.3 ms / 1837 / 2916 | - |
| waft-a1-sintel | kernels | 40.7 ms / 346 / 464 | - | 389.6 ms / 1419 / 2270 | - |
| ema-vfi-small-t | portable | 13.1 ms / 193 / 296 | - | 86.6 ms / 1019 / 1880 | - |
| ema-vfi-small-t | kernels | 8.8 ms / 203 / 266 | - | 49.3 ms / 1003 / 1614 | - |
| film | portable | 57.3 ms / 457 / 736 | - | 382.0 ms / 2401 / 4094 | - |
| film | kernels | 31.1 ms / 447 / 710 | - | 200.6 ms / 1966 / 3452 | - |
| gimm-vfi-r | portable | 289.0 ms / 1008 / 1526 | - | 2508.9 ms (n=3) / 5396 / 6142 | - |
| gimm-vfi-r | kernels | 174.8 ms / 1031 / 1340 | - | 1261.2 ms / 3476 / 5334 | - |
| rife-4.25-lite | portable | 5.8 ms / 96 / 114 | - | 19.4 ms / 576 / 646 | - |
| rife-4.25-lite | kernels | 7.5 ms / 94 / 112 | - | 15.9 ms / 564 / 648 | - |
| anysplat | portable | 589.6 ms / 4238 / 5346 | - | 422.6 ms / 4030 / 5074 | - |
| anysplat | kernels | 370.7 ms / 4246 / 5344 | - | 273.0 ms / 4035 / 5076 | - |
| depthsplat-small-re10k | portable | 146.3 ms / 907 / 1520 | - | 105.5 ms / 878 / 1330 | - |
| depthsplat-small-re10k | kernels | 104.7 ms / 642 / 1124 | - | 74.5 ms / 679 / 1106 | - |
| lingbot-map | portable | 733.4 ms / 3902 / 5222 | - | 514.0 ms / 3758 / 4868 | - |
| lingbot-map | kernels | 457.4 ms / 3879 / 5222 | - | 320.8 ms / 3743 / 4874 | - |
| mvsplat-re10k | portable | 211.0 ms / 1109 / 1938 | - | 152.6 ms / 1015 / 1692 | - |
| mvsplat-re10k | kernels | 152.7 ms / 1109 / 1938 | - | 109.0 ms / 1015 / 1690 | - |
| pi3 | portable | 810.0 ms / 2221 / 2428 | - | 839.4 ms / 2477 / 3002 | - |
| pi3 | kernels | 505.1 ms / 2230 / 2328 | - | 531.0 ms / 2485 / 2832 | - |
| resplat-small-dl3dv | portable | 1673.4 ms / 1111 / 1928 | - | 1190.6 ms / 1090 / 1740 | - |
| resplat-small-dl3dv | kernels | 299.9 ms / 1101 / 2084 | - | 239.3 ms / 1081 / 1938 | - |
| triposr | portable | 359.3 ms / 1627 / 1908 | - | 360.0 ms / 1647 / 1918 | - |
| triposr | kernels | 86.8 ms / 1043 / 1204 | - | 87.5 ms / 1076 / 1214 | - |
| alltracker | portable | 400.5 ms / 858 / 1632 | - | 405.1 ms / 1344 / 2244 | - |
| alltracker | kernels | 228.9 ms / 973 / 1372 | - | 233.0 ms / 1458 / 2004 | - |
| cotracker3-offline | portable | 158.9 ms / 728 / 1004 | - | 163.1 ms / 1213 / 1416 | - |
| cotracker3-offline | kernels | 131.5 ms / 638 / 958 | - | 135.7 ms / 1123 / 1286 | - |
| locotrack-s | portable | 141.6 ms / 496 / 642 | - | 148.5 ms / 1025 / 1638 | - |
| locotrack-s | kernels | 49.8 ms / 365 / 592 | - | 56.9 ms / 1023 / 1470 | - |
| tapir | portable | 174.6 ms / 427 / 636 | - | 181.4 ms / 1055 / 1536 | - |
| tapir | kernels | 132.2 ms / 428 / 636 | - | 140.0 ms / 1055 / 1536 | - |
| tapnext | portable | 519.6 ms / 1046 / 1102 | - | 524.7 ms / 1531 / 1604 | - |
| tapnext | kernels | 325.7 ms / 776 / 830 | - | 329.1 ms / 1261 / 1312 | - |
| track-on-r | portable | 1093.8 ms / 996 / 1234 | - | 1103.9 ms / 1642 / 1920 | - |
| track-on-r | kernels | 800.0 ms / 878 / 1122 | - | 813.5 ms / 1364 / 1630 | - |
| bisenet-face-parsing | portable | 2.6 ms / 54 / 84 | 2.8 ms / 87 / 122 | 3.2 ms / 151 / 200 | 12.0 ms / 552 / 604 |
| bisenet-face-parsing | kernels | 1.2 ms / 66 / 106 | 1.3 ms / 98 / 144 | 1.7 ms / 164 / 210 | 9.9 ms / 564 / 626 |
| sapiens2-seg-0.4b | portable | 120.2 ms / 1042 / 1252 | 120.7 ms / 1048 / 1270 | 121.1 ms / 1061 / 1338 | 136.5 ms / 1461 / 1558 |
| sapiens2-seg-0.4b | kernels | 59.6 ms / 1017 / 1208 | 59.8 ms / 1023 / 1232 | 60.6 ms / 1037 / 1360 | 73.4 ms / 1464 / 1640 |
| sapiens2-seg-1b | portable | 333.9 ms / 3070 / 3414 | 334.0 ms / 3077 / 3400 | 334.7 ms / 3090 / 3534 | 350.4 ms / 3491 / 3660 |
| sapiens2-seg-1b | kernels | 170.8 ms / 3048 / 3454 | 171.3 ms / 3055 / 3474 | 171.7 ms / 3068 / 3624 | 184.5 ms / 3496 / 3866 |
| segformer-b2-clothes | portable | 8.3 ms / 154 / 188 | 8.5 ms / 161 / 236 | 8.8 ms / 205 / 268 | 16.4 ms / 611 / 698 |
| segformer-b2-clothes | kernels | 2.3 ms / 130 / 188 | 2.4 ms / 92 / 182 | 2.4 ms / 160 / 218 | 3.1 ms / 474 / 578 |
| segformer-b5-face-parsing | portable | 22.1 ms / 277 / 312 | 22.2 ms / 283 / 362 | 22.5 ms / 331 / 396 | 30.2 ms / 733 / 776 |
| segformer-b5-face-parsing | kernels | 5.5 ms / 267 / 328 | 5.6 ms / 229 / 320 | 5.7 ms / 298 / 356 | 7.0 ms / 612 / 714 |
| segnext-mscan-b-ade20k | portable | 16.7 ms / 283 / 376 | 23.3 ms / 301 / 412 | 26.6 ms / 282 / 348 | 72.9 ms / 2038 / 2286 |
| segnext-mscan-b-ade20k | kernels | 4.9 ms / 145 / 206 | 6.2 ms / 208 / 336 | 6.3 ms / 185 / 262 | 5.6 ms / 504 / 642 |
| segnext-mscan-l-ade20k | portable | 27.1 ms / 324 / 452 | 36.7 ms / 342 / 482 | 40.0 ms / 322 / 430 | 83.4 ms / 2080 / 2340 |
| segnext-mscan-l-ade20k | kernels | 8.1 ms / 218 / 280 | 10.4 ms / 290 / 440 | 10.5 ms / 269 / 320 | 8.9 ms / 546 / 702 |
| segnext-mscan-s-ade20k | portable | 10.0 ms / 257 / 354 | 14.3 ms / 275 / 390 | 17.6 ms / 256 / 326 | 66.4 ms / 2012 / 2264 |
| segnext-mscan-s-ade20k | kernels | 2.8 ms / 119 / 182 | 3.7 ms / 181 / 314 | 3.7 ms / 159 / 222 | 3.5 ms / 480 / 596 |
| segnext-mscan-t-ade20k | portable | 10.7 ms / 237 / 294 | 12.6 ms / 255 / 318 | 15.9 ms / 239 / 286 | 66.9 ms / 1992 / 2236 |
| segnext-mscan-t-ade20k | kernels | 2.3 ms / 77 / 128 | 2.7 ms / 128 / 214 | 2.8 ms / 112 / 158 | 2.9 ms / 459 / 540 |

<!-- sizes:end -->

Volume models (added 2026-12-04, RTX 5060 Ti), cube side 128 and 256 voxels, median ms / peak allocated MiB / peak reserved MiB:

| model | mode | 128^3 | 256^3 |
|---|---|---|---|
| nnfoundation-cnn | portable | 45.7 ms / 613 / 872 | 433.2 ms / 3653 / 4612 |
| nnfoundation-cnn | kernels | 37.8 ms / 613 / 872 | 379.5 ms / 3653 / 4612 |
| nninteractive | portable | 210.9 ms / 1896 / 2348 | 212.4 ms / 2217 / 2638 |
| nninteractive | kernels | 179.9 ms / 1868 / 2348 | 181.4 ms / 2189 / 2610 |
| totalsegmentator-v3-total-6mm | portable | 19.0 ms / 232 / 356 | 101.7 ms / 974 / 1188 |
| totalsegmentator-v3-total-6mm | kernels | 10.4 ms / 213 / 286 | 34.4 ms / 283 / 410 |

