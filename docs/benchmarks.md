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

- [Apple M1 Pro 16 GB](devices/apple-m1-pro-16gb.md) (mps): 638 models, 2438 rows, measured 2026-11-06 to 2026-12-18.
- [Apple M1 Pro 16 GB (MLX, fp16)](devices/apple-m1-pro-mlx-16gb.md) (mlx): 638 models, 1953 rows, measured 2026-11-19 to 2026-12-18.
- [NVIDIA L4](devices/l4-22gb.md) (cuda): 577 models, 1154 rows, measured 2026-11-07 to 2026-11-29.
- [NVIDIA L40S](devices/l40s-44gb.md) (cuda): 577 models, 1154 rows, measured 2026-11-07 to 2026-11-30.
- [NVIDIA A10](devices/a10-22gb.md) (cuda): 577 models, 1154 rows, measured 2026-11-07 to 2026-11-30.
- [NVIDIA A100-SXM4-40GB](devices/a100-sxm4-40gb.md) (cuda): 116 models, 232 rows, measured 2026-11-07 to 2026-11-08.
- [NVIDIA RTX PRO 6000](devices/rtx-pro-6000-96gb.md) (cuda): 173 models, 346 rows, measured 2026-11-08 to 2026-11-08.
- [Jetson Orin Nano Super 8 GB](devices/jetson-orin-nano-super-8gb.md) (cuda): 628 models, 1253 rows, measured 2026-12-13 to 2026-12-20.

### Across devices

Each task at its standard input (the overview's). A cell is the fastest validated fastforks mode on that device (`portable` or `kernels`, time and dtype), or why there is none; a row needs a survey device measured at that input. Cells compare only rows of the same input and protocol (`warm-median`: median of warm, synchronised calls after warm-up (at least 5; 2 for calls over 2 s on surveys)); no speed-up is derived across devices, as the modes and dtypes differ. – = not measured at this input.

#### Stereo, 994x1482

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`aanet-plus-sceneflow`](models/stereo.md#aanet) | 88.9 ms · kernels fp16 | 818 ms · kernels fp16 | 680 ms · portable fp16 | 111 ms · kernels fp16 | 46.0 ms · kernels fp16 | 97.6 ms · kernels fp16 | 50.8 ms · kernels fp16 | 22.1 ms · kernels fp16 | 453 ms · kernels fp16 |
| [`aanet-sceneflow`](models/stereo.md#aanet) | 101 ms · kernels fp16 | 631 ms · kernels fp16 | 503 ms · portable fp16 | 140 ms · kernels fp16 | 44.7 ms · kernels fp16 | 105 ms · kernels fp16 | 49.6 ms · kernels fp16 | 20.9 ms · kernels fp16 | 356 ms · kernels fp16 |
| [`bridgedepth-rvc-pretrain`](models/stereo.md#bridgedepth) | 354 ms · kernels fp16 | 3756 ms · kernels fp16 | 3022 ms · portable fp16 | 449 ms · kernels fp16 | 120 ms · kernels fp16 | 336 ms · kernels fp16 | 143 ms · kernels fp16 | 68.8 ms · kernels fp16 | 2499 ms · kernels fp16 |
| [`bridgedepth-sf`](models/stereo.md#bridgedepth) | 348 ms · kernels fp16 | 3603 ms · kernels fp16 | 3088 ms · portable fp16 | 430 ms · kernels fp16 | 122 ms · kernels fp16 | 333 ms · kernels fp16 | 141 ms · kernels fp16 | 68.8 ms · kernels fp16 | 2279 ms · kernels fp16 |
| [`c-fast-foundationstereo`](models/stereo.md#c_foundationstereo) | 135 ms · kernels fp16 | 2472 ms · portable fp16 | 2486 ms · portable fp16 | 208 ms · kernels fp16 | 72.2 ms · kernels fp16 | 169 ms · kernels fp16 | 85.1 ms · kernels fp16 | 37.3 ms · kernels fp16 | 1197 ms · kernels fp16 |
| [`c-foundationstereo-s`](models/stereo.md#c_foundationstereo) | – | 23526 ms · portable fp16 | 16249 ms · portable fp16 | 1908 ms · kernels fp16 | 551 ms · kernels fp16 | 1537 ms · kernels fp16 | 668 ms · kernels fp16 | 319 ms · kernels fp16 | 12997 ms · kernels fp16 |
| [`cas-gwcnet-c-sceneflow`](models/stereo.md#cas_gwcnet) | 225 ms · kernels fp16 | 2232 ms · portable fp16 | 2039 ms · portable fp16 | 273 ms · kernels fp16 | 74.5 ms · kernels fp16 | 193 ms · kernels fp16 | 87.9 ms · kernels fp16 | 46.7 ms · kernels fp16 | 1065 ms · kernels fp16 |
| [`cas-gwcnet-gc-sceneflow`](models/stereo.md#cas_gwcnet) | 358 ms · kernels fp16 | 2731 ms · portable fp16 | 2557 ms · portable fp16 | 500 ms · kernels fp16 | 159 ms · kernels fp16 | 345 ms · kernels fp16 | 136 ms · kernels fp16 | 78.8 ms · kernels fp16 | 1281 ms · kernels fp16 |
| [`cfnet-sceneflow`](models/stereo.md#cfnet) | – | 2206 ms · kernels fp16 | 2085 ms · portable fp16 | 484 ms · kernels fp16 | 152 ms · kernels fp16 | 432 ms · kernels fp16 | 145 ms · kernels fp16 | 76.4 ms · kernels fp16 | 1113 ms · kernels fp16 |
| [`crestereo-eth3d`](models/stereo.md#crestereo) | 229 ms · kernels fp16 | 3330 ms · kernels fp16 | 2843 ms · kernels fp16 | 318 ms · kernels fp16 | 102 ms · kernels fp16 | 255 ms · kernels fp16 | 108 ms · kernels fp16 | 60.9 ms · kernels fp16 | 1705 ms · kernels fp16 |
| [`defom-stereo-vitl-sceneflow`](models/stereo.md#defom_stereo) | 659 ms · kernels fp16 | 8224 ms · kernels fp16 | 7907 ms · portable fp16 | 921 ms · kernels fp16 | 271 ms · kernels fp16 | 689 ms · kernels fp16 | 248 ms · kernels fp16 | 146 ms · kernels fp16 | 4626 ms · kernels fp16 |
| [`dlnr-middlebury`](models/stereo.md#dlnr) | 214 ms · kernels fp16 | 2143 ms · portable fp16 | 1694 ms · portable fp16 | 317 ms · kernels fp16 | 95.0 ms · kernels fp16 | 223 ms · kernels fp16 | – | 48.6 ms · kernels fp16 | 1571 ms · kernels fp16 |
| [`dlnr-sceneflow`](models/stereo.md#dlnr) | 214 ms · kernels fp16 | 2195 ms · portable fp16 | 1692 ms · portable fp16 | 293 ms · kernels fp16 | 94.6 ms · kernels fp16 | 224 ms · kernels fp16 | 95.4 ms · kernels fp16 | 48.6 ms · kernels fp16 | 1571 ms · kernels fp16 |
| [`fast-acvnet-generalization`](models/stereo.md#fast_acvnet) | – | 410 ms · portable fp16 | 348 ms · portable fp16 | 51.7 ms · kernels fp16 | 19.2 ms · kernels fp16 | 43.6 ms · kernels fp16 | 21.5 ms · kernels fp16 | 9.33 ms · kernels fp16 | 250 ms · kernels fp16 |
| [`fast-acvnet-kitti12`](models/stereo.md#fast_acvnet) | – | 397 ms · portable fp16 | 343 ms · portable fp16 | 50.9 ms · kernels fp16 | 17.5 ms · kernels fp16 | 42.3 ms · kernels fp16 | – | 9.58 ms · kernels fp16 | 250 ms · kernels fp16 |
| [`fast-acvnet-kitti15`](models/stereo.md#fast_acvnet) | – | 397 ms · portable fp16 | 344 ms · portable fp16 | 51.1 ms · kernels fp16 | 18.2 ms · kernels fp16 | 42.2 ms · kernels fp16 | – | 9.34 ms · kernels fp16 | 250 ms · kernels fp16 |
| [`fast-acvnet-plus-generalization`](models/stereo.md#fast_acvnet) | – | 409 ms · portable fp16 | 425 ms · portable fp16 | 61.2 ms · kernels fp16 | 19.2 ms · kernels fp16 | 49.1 ms · kernels fp16 | – | 11.7 ms · kernels fp16 | 227 ms · kernels fp16 |
| [`fast-acvnet-plus-kitti12`](models/stereo.md#fast_acvnet) | – | 405 ms · portable fp16 | 422 ms · portable fp16 | 61.3 ms · kernels fp16 | 19.9 ms · kernels fp16 | 49.4 ms · kernels fp16 | – | 11.5 ms · kernels fp16 | 228 ms · kernels fp16 |
| [`fast-acvnet-plus-kitti15`](models/stereo.md#fast_acvnet) | – | 428 ms · portable fp16 | 428 ms · portable fp16 | 61.8 ms · kernels fp16 | 19.3 ms · kernels fp16 | 49.5 ms · kernels fp16 | – | 11.6 ms · kernels fp16 | 228 ms · kernels fp16 |
| [`fast-acvnet-plus-sceneflow`](models/stereo.md#fast_acvnet) | – | 401 ms · portable fp16 | 420 ms · portable fp16 | 62.8 ms · kernels fp16 | 20.3 ms · kernels fp16 | 51.2 ms · kernels fp16 | 28.7 ms · kernels fp16 | 11.8 ms · kernels fp16 | 228 ms · kernels fp16 |
| [`fast-acvnet-sceneflow`](models/stereo.md#fast_acvnet) | – | 396 ms · portable fp16 | 379 ms · portable fp16 | 51.6 ms · kernels fp16 | 17.5 ms · kernels fp16 | 42.1 ms · kernels fp16 | – | 9.55 ms · kernels fp16 | 250 ms · kernels fp16 |
| [`fast-foundationstereo`](models/stereo.md#c_foundationstereo) | 135 ms · kernels fp16 | 2477 ms · portable fp16 | 2472 ms · portable fp16 | 201 ms · kernels fp16 | 70.2 ms · kernels fp16 | 170 ms · kernels fp16 | 85.3 ms · kernels fp16 | 36.8 ms · kernels fp16 | 1197 ms · kernels fp16 |
| [`foundationstereo-vit-l`](models/stereo.md#foundationstereo) | 1513 ms · kernels fp16 | 24480 ms · kernels fp16 | 19337 ms · portable fp16 | 2035 ms · kernels fp16 | 605 ms · kernels fp16 | 1674 ms · kernels fp16 | 680 ms · kernels fp16 | 337 ms · kernels fp16 | 15201 ms · kernels fp16 |
| [`foundationstereo-vit-s`](models/stereo.md#foundationstereo) | 1120 ms · kernels fp16 | 19059 ms · portable fp16 | 14885 ms · portable fp16 | 1713 ms · kernels fp16 | 487 ms · kernels fp16 | 1369 ms · kernels fp16 | 561 ms · kernels fp16 | 270 ms · kernels fp16 | 11839 ms · kernels fp16 |
| [`great-igev-eth3d`](models/stereo.md#great_igev) | 393 ms · kernels fp16 | 9113 ms · portable fp32 | 4749 ms · portable fp16 | 591 ms · kernels fp16 | 177 ms · kernels fp16 | 474 ms · kernels fp16 | – | 97.2 ms · kernels fp16 | 3138 ms · kernels fp16 |
| [`great-igev-kitti`](models/stereo.md#great_igev) | 393 ms · kernels fp16 | 9634 ms · kernels fp16 | 4743 ms · portable fp16 | 600 ms · kernels fp16 | 177 ms · kernels fp16 | 473 ms · kernels fp16 | – | 97.4 ms · kernels fp16 | 3124 ms · kernels fp16 |
| [`great-igev-middlebury`](models/stereo.md#great_igev) | 579 ms · kernels fp16 | 15640 ms · portable fp32 | 8934 ms · portable fp16 | 852 ms · kernels fp16 | 247 ms · kernels fp16 | 716 ms · kernels fp16 | – | 143 ms · kernels fp16 | 4451 ms · kernels fp16 |
| [`great-igev-sceneflow`](models/stereo.md#great_igev) | 393 ms · kernels fp16 | 9090 ms · portable fp16 | 4740 ms · portable fp16 | 579 ms · kernels fp16 | 176 ms · kernels fp16 | 477 ms · kernels fp16 | 196 ms · kernels fp16 | 98.3 ms · kernels fp16 | 3208 ms · kernels fp16 |
| [`gwcnet-g-sceneflow`](models/stereo.md#gwcnet) | 238 ms · kernels fp16 | 2378 ms · portable fp16 | 1524 ms · portable fp16 | 296 ms · kernels fp16 | 88.5 ms · kernels fp16 | 199 ms · kernels fp16 | – | 50.5 ms · kernels fp16 | 948 ms · kernels fp16 |
| [`gwcnet-gc-sceneflow`](models/stereo.md#gwcnet) | 257 ms · kernels fp16 | 2759 ms · portable fp16 | 1773 ms · portable fp16 | 342 ms · kernels fp16 | 109 ms · kernels fp16 | 244 ms · kernels fp16 | 97.7 ms · kernels fp16 | 56.7 ms · kernels fp16 | 1026 ms · kernels fp16 |
| [`hitnet-eth3d`](models/stereo.md#hitnet) | – | 144 ms · kernels fp16 | 130 ms · portable fp16 | 31.4 ms · kernels fp16 | 11.0 ms · kernels fp16 | 28.3 ms · kernels fp16 | 16.9 ms · kernels fp16 | 6.22 ms · kernels fp16 | 187 ms · kernels fp16 |
| [`hitnet-middlebury-d400`](models/stereo.md#hitnet) | – | 459 ms · kernels fp16 | 436 ms · portable fp16 | 260 ms · portable fp16 | 85.7 ms · portable fp16 | 162 ms · portable fp16 | – | 14.3 ms · kernels fp16 | 397 ms · kernels fp16 |
| [`igev-plusplus-eth3d`](models/stereo.md#igev_plusplus) | – | 6139 ms · kernels fp16 | 5446 ms · portable fp16 | 559 ms · kernels fp16 | 173 ms · kernels fp16 | 457 ms · kernels fp16 | – | 104 ms · kernels fp16 | 3109 ms · kernels fp16 |
| [`igev-plusplus-kitti12`](models/stereo.md#igev_plusplus) | – | 5582 ms · kernels fp16 | 5475 ms · portable fp16 | 569 ms · kernels fp16 | 175 ms · kernels fp16 | 460 ms · kernels fp16 | – | 104 ms · kernels fp16 | 3107 ms · kernels fp16 |
| [`igev-plusplus-kitti15`](models/stereo.md#igev_plusplus) | – | 6125 ms · kernels fp16 | 5692 ms · portable fp16 | 569 ms · kernels fp16 | 178 ms · kernels fp16 | 462 ms · kernels fp16 | – | 104 ms · kernels fp16 | 3122 ms · kernels fp16 |
| [`igev-plusplus-middlebury`](models/stereo.md#igev_plusplus) | – | 5571 ms · kernels fp16 | 5641 ms · portable fp16 | 565 ms · kernels fp16 | 174 ms · kernels fp16 | 461 ms · kernels fp16 | – | 104 ms · kernels fp16 | 3098 ms · kernels fp16 |
| [`igev-plusplus-sceneflow`](models/stereo.md#igev_plusplus) | – | 6135 ms · kernels fp16 | 5421 ms · kernels fp16 | 547 ms · kernels fp16 | 177 ms · kernels fp16 | 463 ms · kernels fp16 | 186 ms · kernels fp16 | 104 ms · kernels fp16 | 3186 ms · kernels fp16 |
| [`igev-stereo-eth3d`](models/stereo.md#igev_stereo) | 288 ms · kernels fp16 | 3998 ms · kernels fp16 | 3323 ms · portable fp16 | 439 ms · kernels fp16 | 130 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.6 ms · kernels fp16 | 2205 ms · kernels fp16 |
| [`igev-stereo-kitti12`](models/stereo.md#igev_stereo) | 288 ms · kernels fp16 | 4006 ms · kernels fp16 | 3319 ms · portable fp16 | 438 ms · kernels fp16 | 129 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.2 ms · kernels fp16 | 2215 ms · kernels fp16 |
| [`igev-stereo-kitti15`](models/stereo.md#igev_stereo) | 288 ms · kernels fp16 | 4008 ms · kernels fp16 | 3277 ms · portable fp16 | 444 ms · kernels fp16 | 130 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.3 ms · kernels fp16 | 2215 ms · kernels fp16 |
| [`igev-stereo-middlebury`](models/stereo.md#igev_stereo) | 288 ms · kernels fp16 | 4007 ms · kernels fp16 | 3284 ms · portable fp16 | 435 ms · kernels fp16 | 130 ms · kernels fp16 | 336 ms · kernels fp16 | – | 72.6 ms · kernels fp16 | 2215 ms · kernels fp16 |
| [`igev-stereo-sceneflow`](models/stereo.md#igev_stereo) | 288 ms · kernels fp16 | 4001 ms · kernels fp16 | 3328 ms · portable fp16 | 430 ms · kernels fp16 | 134 ms · kernels fp16 | 349 ms · kernels fp16 | 137 ms · kernels fp16 | 72.6 ms · kernels fp16 | 2292 ms · kernels fp16 |
| [`las2-h`](models/stereo.md#las2) | – | 588 ms · portable fp16 | 451 ms · portable fp16 | 77.0 ms · kernels fp16 | 36.3 ms · kernels fp16 | 65.1 ms · kernels fp16 | 38.3 ms · kernels fp16 | 15.5 ms · kernels fp16 | 436 ms · kernels fp16 |
| [`las2-l`](models/stereo.md#las2) | 29.9 ms · kernels fp16 | 426 ms · portable fp16 | 277 ms · portable fp16 | 39.2 ms · kernels fp16 | 10.7 ms · kernels fp16 | 35.0 ms · kernels fp16 | – | 8.96 ms · kernels fp16 | 255 ms · kernels fp16 |
| [`las2-m`](models/stereo.md#las2) | 18.3 ms · kernels fp16 | 232 ms · portable fp16 | 160 ms · portable fp16 | 20.5 ms · kernels fp16 | 6.26 ms · kernels fp16 | 20.4 ms · kernels fp16 | – | 6.91 ms · kernels fp16 | 136 ms · kernels fp16 |
| [`las2-s`](models/stereo.md#las2) | – | 123 ms · kernels fp16 | 119 ms · portable fp16 | 23.0 ms · kernels fp16 | 15.3 ms · kernels fp16 | 16.9 ms · kernels fp16 | 15.7 ms · kernels fp16 | 4.99 ms · kernels fp16 | 107 ms · kernels fp16 |
| [`mocha-v1-sceneflow`](models/stereo.md#mocha_stereo) | 455 ms · kernels fp16 | 6693 ms · kernels fp16 | 5064 ms · portable fp16 | 631 ms · kernels fp16 | 224 ms · kernels fp16 | 527 ms · kernels fp16 | 227 ms · kernels fp16 | 116 ms · kernels fp16 | 3899 ms · kernels fp16 |
| [`mocha-v2-sceneflow`](models/stereo.md#mocha_stereo) | 448 ms · kernels fp16 | 6501 ms · kernels fp16 | 4964 ms · portable fp16 | 655 ms · kernels fp16 | 233 ms · kernels fp16 | 516 ms · kernels fp16 | – | 115 ms · kernels fp16 | 3790 ms · kernels fp16 |
| [`monster-mix-all`](models/stereo.md#monster) | – | 9646 ms · kernels fp16 | 8394 ms · portable fp16 | 947 ms · kernels fp16 | 285 ms · kernels fp16 | 758 ms · kernels fp16 | – | 164 ms · kernels fp16 | 4951 ms · kernels fp16 |
| [`monster-plusplus-mix-all`](models/stereo.md#monster_plusplus) | 698 ms · kernels fp16 | 10202 ms · kernels fp16 | 8824 ms · portable fp16 | 949 ms · kernels fp16 | 288 ms · kernels fp16 | 792 ms · kernels fp16 | 289 ms · kernels fp16 | 167 ms · kernels fp16 | 5043 ms · kernels fp16 |
| [`monster-sceneflow`](models/stereo.md#monster) | – | 9642 ms · kernels fp16 | 8390 ms · portable fp16 | 951 ms · kernels fp16 | 287 ms · kernels fp16 | 783 ms · kernels fp16 | 286 ms · kernels fp16 | 164 ms · kernels fp16 | 4905 ms · kernels fp16 |
| [`nmrf-sceneflow`](models/stereo.md#nmrf) | 196 ms · kernels fp16 | 1180 ms · kernels fp16 | 1121 ms · portable fp16 | 239 ms · kernels fp16 | 64.6 ms · kernels fp16 | 173 ms · kernels fp16 | 84.4 ms · kernels fp16 | 37.7 ms · kernels fp16 | 1186 ms · kernels fp16 |
| [`psmnet-sceneflow`](models/stereo.md#psmnet) | – | 2022 ms · portable fp16 | 1799 ms · portable fp16 | 290 ms · kernels fp16 | 90.6 ms · kernels fp16 | 218 ms · kernels fp16 | 91.3 ms · kernels fp16 | 48.9 ms · kernels fp16 | 980 ms · kernels fp16 |
| [`raft-stereo-eth3d`](models/stereo.md#raft_stereo) | 273 ms · kernels fp16 | 3638 ms · kernels fp16 | 2361 ms · kernels fp16 | 444 ms · kernels fp16 | 121 ms · kernels fp16 | 634 ms · portable fp16 | – | 63.6 ms · kernels fp16 | 1986 ms · kernels fp16 |
| [`raft-stereo-middlebury`](models/stereo.md#raft_stereo) | 273 ms · kernels fp16 | 3634 ms · kernels fp16 | 2370 ms · kernels fp16 | 416 ms · kernels fp16 | 121 ms · kernels fp16 | 313 ms · kernels fp16 | 110 ms · kernels fp16 | 63.6 ms · kernels fp16 | 2004 ms · kernels fp16 |
| [`raft-stereo-sceneflow`](models/stereo.md#raft_stereo) | 273 ms · kernels fp16 | 3637 ms · kernels fp16 | 2361 ms · kernels fp16 | 444 ms · kernels fp16 | 122 ms · kernels fp16 | 314 ms · kernels fp16 | – | 63.6 ms · kernels fp16 | 1985 ms · kernels fp16 |
| [`rt-monster-plusplus-mix-all`](models/stereo.md#rt_monster_plusplus) | – | 612 ms · portable fp16 | 609 ms · portable fp16 | 125 ms · kernels fp16 | 48.3 ms · portable fp16 | 105 ms · kernels fp16 | 49.4 ms · portable fp16 | 23.6 ms · kernels fp16 | 416 ms · kernels fp16 |
| [`s2m2-l`](models/stereo.md#s2m2) | 376 ms · kernels fp16 | 6590 ms · portable fp16 | 4392 ms · portable fp16 | 579 ms · kernels fp16 | 371 ms · portable fp16 | 806 ms · portable fp16 | – | 91.7 ms · kernels fp16 | 5658 ms · portable fp16 |
| [`s2m2-m`](models/stereo.md#s2m2) | 248 ms · kernels fp16 | 3620 ms · portable fp16 | 2663 ms · portable fp16 | 379 ms · kernels fp16 | 103 ms · kernels fp16 | 275 ms · kernels fp16 | – | 61.1 ms · kernels fp16 | 1954 ms · kernels fp16 |
| [`s2m2-s`](models/stereo.md#s2m2) | 113 ms · kernels fp16 | 1606 ms · portable fp16 | 1441 ms · portable fp16 | 163 ms · kernels fp16 | 56.8 ms · kernels fp16 | 137 ms · kernels fp16 | 62.4 ms · kernels fp16 | 29.0 ms · kernels fp16 | 939 ms · kernels fp16 |
| [`s2m2-xl`](models/stereo.md#s2m2) | 682 ms · kernels fp16 | 13398 ms · portable fp16 | 8179 ms · portable fp16 | 1152 ms · kernels fp16 | 310 ms · kernels fp16 | 822 ms · kernels fp16 | 312 ms · kernels fp16 | 168 ms · kernels fp16 | OOM |
| [`selective-igev-eth3d-finetune`](models/stereo.md#selective_igev) | – | 5708 ms · kernels fp16 | 3751 ms · kernels fp16 | 533 ms · kernels fp16 | 159 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.3 ms · kernels fp16 | 2681 ms · kernels fp16 |
| [`selective-igev-eth3d-train`](models/stereo.md#selective_igev) | 349 ms · kernels fp16 | 5579 ms · kernels fp16 | 3876 ms · portable fp16 | 526 ms · kernels fp16 | 161 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.3 ms · kernels fp16 | 2710 ms · kernels fp16 |
| [`selective-igev-kitti12`](models/stereo.md#selective_igev) | 349 ms · kernels fp16 | 5587 ms · kernels fp16 | 3768 ms · kernels fp16 | 529 ms · kernels fp16 | 161 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.2 ms · kernels fp16 | 2685 ms · kernels fp16 |
| [`selective-igev-kitti15`](models/stereo.md#selective_igev) | 349 ms · kernels fp16 | 5567 ms · kernels fp16 | 3775 ms · kernels fp16 | 528 ms · kernels fp16 | 161 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.1 ms · kernels fp16 | 2678 ms · kernels fp16 |
| [`selective-igev-middlebury-finetune`](models/stereo.md#selective_igev) | 349 ms · kernels fp16 | 5978 ms · kernels fp16 | 3778 ms · portable fp16 | 527 ms · kernels fp16 | 164 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.4 ms · kernels fp16 | 2701 ms · kernels fp16 |
| [`selective-igev-middlebury-train`](models/stereo.md#selective_igev) | 349 ms · kernels fp16 | 5567 ms · kernels fp16 | 3930 ms · kernels fp16 | 530 ms · kernels fp16 | 166 ms · kernels fp16 | 400 ms · kernels fp16 | – | 89.2 ms · kernels fp16 | 2705 ms · kernels fp16 |
| [`selective-igev-sceneflow`](models/stereo.md#selective_igev) | 349 ms · kernels fp16 | 5578 ms · kernels fp16 | 3770 ms · portable fp16 | 515 ms · kernels fp16 | 163 ms · kernels fp16 | 410 ms · kernels fp16 | 168 ms · kernels fp16 | 89.2 ms · kernels fp16 | 2752 ms · kernels fp16 |
| [`waft-stereo-b`](models/stereo.md#waft_stereo) | 393 ms · kernels fp16 | 11022 ms · portable fp32 | 3552 ms · portable fp16 | 574 ms · kernels fp16 | 146 ms · kernels fp16 | 422 ms · kernels fp16 | 173 ms · kernels fp16 | 85.7 ms · kernels fp16 | 2064 ms · kernels fp16 |
| [`waft-stereo-s`](models/stereo.md#waft_stereo) | 284 ms · kernels fp16 | 3236 ms · portable fp32 | 2403 ms · portable fp16 | 358 ms · kernels fp16 | 100 ms · kernels fp16 | 283 ms · kernels fp16 | 125 ms · kernels fp16 | 60.1 ms · kernels fp16 | 1474 ms · kernels fp16 |

#### Depth, 994x1482

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`any2full-b`](models/depth.md#any2full) | – | 268 ms · portable fp16 | 274 ms · portable fp16 | 24.9 ms · kernels fp16 | 8.07 ms · kernels fp16 | 21.3 ms · kernels fp16 | – | – | 148 ms · kernels fp16 |
| [`any2full-l`](models/depth.md#any2full) | – | 752 ms · portable fp16 | 746 ms · portable fp16 | 60.4 ms · kernels fp16 | 18.5 ms · kernels fp16 | 51.2 ms · kernels fp16 | – | – | 343 ms · kernels fp16 |
| [`any2full-s`](models/depth.md#any2full) | – | 118 ms · portable fp16 | 121 ms · portable fp16 | 10.4 ms · kernels fp16 | 4.39 ms · kernels fp16 | 9.61 ms · kernels fp16 | – | – | 70.2 ms · kernels fp16 |
| [`da3-giant-1.1`](models/depth.md#depth_anything_3) | 44.2 ms · kernels fp16 | 759 ms · portable fp16 | 607 ms · portable fp16 | 63.2 ms · kernels fp16 | 22.5 ms · kernels fp16 | 60.1 ms · kernels fp16 | 25.0 ms · kernels fp16 | 14.2 ms · kernels fp16 | 390 ms · kernels fp16 |
| [`da3-large-1.1`](models/depth.md#depth_anything_3) | 17.1 ms · kernels fp16 | 318 ms · portable fp16 | 261 ms · portable fp16 | 22.4 ms · kernels fp16 | 8.49 ms · kernels fp16 | 21.1 ms · kernels fp16 | – | 6.59 ms · kernels fp16 | 143 ms · kernels fp16 |
| [`da3metric-large`](models/depth.md#depth_anything_3) | 14.7 ms · kernels fp16 | 266 ms · portable fp16 | 243 ms · portable fp16 | 19.5 ms · kernels fp16 | 7.78 ms · kernels fp16 | 18.6 ms · kernels fp16 | – | 6.04 ms · kernels fp16 | 112 ms · kernels fp16 |
| [`da3mono-large`](models/depth.md#depth_anything_3) | 14.6 ms · kernels fp16 | 265 ms · portable fp16 | 242 ms · portable fp16 | 19.2 ms · kernels fp16 | 7.66 ms · kernels fp16 | 18.5 ms · kernels fp16 | 12.8 ms · kernels fp16 | 5.81 ms · kernels fp16 | 113 ms · kernels fp16 |
| [`da3nested-giant-large-1.1`](models/depth.md#depth_anything_3) | 58.2 ms · kernels fp16 | 1184 ms · portable fp16 | 884 ms · portable fp16 | 81.9 ms · kernels fp16 | 30.0 ms · kernels fp16 | 78.1 ms · kernels fp16 | – | 19.7 ms · kernels fp16 | 493 ms · kernels fp16 |
| [`depth-anything-v2-b`](models/depth.md#depth_anything_v2) | 10.5 ms · kernels fp16 | 199 ms · portable fp16 | 169 ms · kernels fp16 | 14.6 ms · kernels fp16 | 4.67 ms · kernels fp16 | 13.7 ms · kernels fp16 | – | 4.00 ms · kernels fp16 | 78.3 ms · kernels fp16 |
| [`depth-anything-v2-l`](models/depth.md#depth_anything_v2) | 31.1 ms · kernels fp16 | 579 ms · portable fp16 | 498 ms · kernels fp16 | 42.7 ms · kernels fp16 | 13.6 ms · kernels fp16 | 40.1 ms · kernels fp16 | 16.1 ms · kernels fp16 | 8.61 ms · kernels fp16 | 234 ms · kernels fp16 |
| [`depth-anything-v2-metric-hypersim-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 170 ms · kernels fp16 | 18.5 ms · portable fp16 | 6.98 ms · portable fp16 | 16.1 ms · portable fp16 | – | – | 126 ms · portable fp16 |
| [`depth-anything-v2-metric-hypersim-l`](models/depth.md#depth_anything_v2) | – | 579 ms · portable fp16 | 546 ms · portable fp16 | 45.2 ms · kernels fp16 | 14.0 ms · kernels fp16 | 39.3 ms · kernels fp16 | – | – | 235 ms · kernels fp16 |
| [`depth-anything-v2-metric-hypersim-s`](models/depth.md#depth_anything_v2) | – | 79.5 ms · portable fp16 | 68.5 ms · kernels fp16 | 10.9 ms · portable fp16 | 6.61 ms · portable fp16 | 7.91 ms · portable fp16 | – | – | 60.0 ms · portable fp16 |
| [`depth-anything-v2-metric-vkitti-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 189 ms · portable fp16 | 18.6 ms · portable fp16 | 7.04 ms · portable fp16 | 16.0 ms · portable fp16 | – | – | 126 ms · portable fp16 |
| [`depth-anything-v2-metric-vkitti-l`](models/depth.md#depth_anything_v2) | – | 578 ms · portable fp16 | 503 ms · kernels fp16 | 45.2 ms · kernels fp16 | 14.0 ms · kernels fp16 | 39.2 ms · kernels fp16 | – | – | 235 ms · kernels fp16 |
| [`depth-anything-v2-metric-vkitti-s`](models/depth.md#depth_anything_v2) | – | 79.5 ms · portable fp16 | 67.4 ms · kernels fp16 | 5.96 ms · kernels fp16 | 2.34 ms · kernels fp16 | 5.44 ms · kernels fp16 | – | – | 32.6 ms · kernels fp16 |
| [`depth-anything-v2-s`](models/depth.md#depth_anything_v2) | 4.51 ms · kernels fp16 | 80.7 ms · portable fp16 | 66.2 ms · kernels fp16 | 5.92 ms · kernels fp16 | 2.24 ms · kernels fp16 | 5.43 ms · kernels fp16 | 4.63 ms · kernels fp16 | 2.02 ms · kernels fp16 | 32.1 ms · kernels fp16 |
| [`depth-pro`](models/depth.md#depth_pro) | – | 5011 ms · portable fp16 | 4668 ms · portable fp16 | 472 ms · kernels fp16 | 133 ms · kernels fp16 | 359 ms · kernels fp16 | 119 ms · kernels fp16 | 68.9 ms · kernels fp16 | 2323 ms · kernels fp16 |
| [`depthfm-v1`](models/depth.md#depthfm) | – | OOM | 33916 ms · portable fp16 | 4921 ms · portable fp16 | 1166 ms · kernels fp16 | 3680 ms · portable fp16 | – | – | OOM |
| [`distill-any-depth-b`](models/depth.md#depth_anything_v2) | – | 199 ms · portable fp16 | 170 ms · kernels fp16 | 15.5 ms · kernels fp16 | 4.65 ms · kernels fp16 | 13.2 ms · kernels fp16 | – | – | 79.8 ms · kernels fp16 |
| [`distill-any-depth-l`](models/depth.md#depth_anything_v2) | – | 580 ms · portable fp16 | 540 ms · portable fp16 | 45.1 ms · kernels fp16 | 13.9 ms · kernels fp16 | 38.9 ms · kernels fp16 | – | – | 234 ms · kernels fp16 |
| [`distill-any-depth-s`](models/depth.md#depth_anything_v2) | – | 79.3 ms · portable fp16 | 66.9 ms · kernels fp16 | 9.70 ms · portable fp16 | 6.57 ms · portable fp16 | 7.89 ms · portable fp16 | – | – | 59.6 ms · portable fp16 |
| [`lingbot-depth`](models/depth.md#lingbot_depth) | – | 3363 ms · portable fp32 | 2751 ms · portable fp16 | 233 ms · kernels fp16 | 66.7 ms · kernels fp16 | 189 ms · kernels fp16 | – | – | 1317 ms · kernels fp16 |
| [`lingbot-depth-dc`](models/depth.md#lingbot_depth) | – | 3363 ms · portable fp32 | 2701 ms · portable fp16 | 232 ms · kernels fp16 | 65.6 ms · kernels fp16 | 190 ms · kernels fp16 | – | – | 1273 ms · kernels fp16 |
| [`lotus-normal-d-v1-1`](models/depth.md#lotus) | – | 1634 ms · portable fp16 | 1287 ms · portable fp16 | 215 ms · kernels fp16 | 61.2 ms · kernels fp16 | 153 ms · kernels fp16 | – | – | 847 ms · kernels fp16 |
| [`lotus-normal-g-v1-1`](models/depth.md#lotus) | – | 1461 ms · portable fp16 | 1375 ms · portable fp16 | 214 ms · kernels fp16 | 61.7 ms · kernels fp16 | 153 ms · kernels fp16 | – | – | 839 ms · kernels fp16 |
| [`marigold-depth-v1-1`](models/depth.md#marigold) | – | 2492 ms · portable fp16 | 2465 ms · portable fp16 | 346 ms · kernels fp16 | 128 ms · kernels fp16 | 260 ms · kernels fp16 | 177 ms · portable fp16 | 74.8 ms · kernels fp16 | 1340 ms · kernels fp16 |
| [`marigold-normals-lcm-v0-1`](models/depth.md#marigold_normals) | – | 1514 ms · portable fp16 | 1450 ms · portable fp16 | 218 ms · kernels fp16 | 62.8 ms · kernels fp16 | 158 ms · kernels fp16 | – | – | 874 ms · kernels fp16 |
| [`marigold-v2-depth`](models/depth.md#marigold_v2) | – | unsupported | 54350 ms · portable bf16 | 3675 ms · kernels bf16 | – | 2798 ms · kernels bf16 | – | – | failed |
| [`metric3d-vit-large`](models/depth.md#metric3d) | – | 1789 ms · portable fp16 | 1424 ms · portable fp16 | 193 ms · kernels fp16 | 56.9 ms · kernels fp16 | 166 ms · kernels fp16 | 61.5 ms · kernels fp16 | 38.9 ms · kernels fp16 | 781 ms · kernels fp16 |
| [`midas-dpt-beit-large-512`](models/depth.md#midas) | 63.9 ms · kernels fp16 | 635 ms · portable fp16 | 503 ms · portable fp16 | 91.5 ms · kernels fp16 | 26.8 ms · kernels fp16 | 73.1 ms · portable fp16 | 28.5 ms · kernels fp16 | 17.8 ms · portable fp16 | 437 ms · kernels fp16 |
| [`moge-2-vitb-normal`](models/depth.md#moge) | – | 494 ms · portable fp16 | 470 ms · portable fp16 | 81.2 ms · portable fp16 | 24.8 ms · portable fp16 | 112 ms · portable fp16 | – | – | 281 ms · kernels fp16 |
| [`moge-2-vitl-normal`](models/depth.md#moge) | 73.4 ms · kernels fp16 | 1150 ms · portable fp16 | 1086 ms · portable fp16 | 103 ms · kernels fp16 | 35.2 ms · kernels fp16 | 95.2 ms · kernels fp16 | – | 24.1 ms · kernels fp16 | 558 ms · kernels fp16 |
| [`moge-2-vits-normal`](models/depth.md#moge) | – | 299 ms · portable fp16 | 276 ms · portable fp16 | 44.0 ms · kernels fp16 | 18.0 ms · kernels fp16 | 35.6 ms · kernels fp16 | 22.1 ms · kernels fp16 | 11.0 ms · kernels fp16 | 207 ms · kernels fp16 |
| [`moge-3-vitl`](models/depth.md#moge) | – | 2399 ms · kernels fp32 | 2099 ms · portable fp16 | 284 ms · kernels fp16 | 93.5 ms · kernels fp16 | 276 ms · kernels fp16 | 114 ms · kernels fp16 | 61.5 ms · kernels fp16 | 1275 ms · kernels fp16 |
| [`omni-dc`](models/depth.md#omni_dc) | – | 2349 ms · portable fp32 | 1994 ms · portable fp16 | 640 ms · kernels fp16 | 198 ms · kernels fp16 | 450 ms · kernels fp16 | – | – | 2246 ms · kernels fp16 |
| [`pointdit-b-512`](models/depth.md#pointdit) | – | 337 ms · portable fp16 | 241 ms · portable fp16 | 24.5 ms · kernels fp16 | 9.40 ms · kernels fp16 | 23.0 ms · kernels fp16 | – | – | 165 ms · kernels fp16 |
| [`pointdit-l-512`](models/depth.md#pointdit) | – | 1013 ms · portable fp16 | 738 ms · portable fp16 | 77.2 ms · kernels fp16 | 27.3 ms · kernels fp16 | 69.3 ms · kernels fp16 | – | – | 491 ms · kernels fp16 |
| [`prompt-depth-anything-l`](models/depth.md#prompt_depth_anything) | – | 1143 ms · portable fp16 | 1055 ms · portable fp16 | 88.2 ms · kernels fp16 | 28.5 ms · kernels fp16 | 76.3 ms · kernels fp16 | – | – | 486 ms · kernels fp16 |
| [`prompt-depth-anything-s`](models/depth.md#prompt_depth_anything) | – | – | 151 ms · portable fp16 | 13.8 ms · kernels fp16 | 6.06 ms · kernels fp16 | 11.9 ms · kernels fp16 | – | – | 81.4 ms · kernels fp16 |
| [`stablenormal-turbo`](models/depth.md#stablenormal) | – | 1652 ms · portable fp16 | 1454 ms · portable fp16 | 229 ms · kernels fp16 | 69.0 ms · kernels fp16 | 170 ms · kernels fp16 | – | – | 939 ms · kernels fp16 |
| [`unidepth-v2-vitl14`](models/depth.md#unidepth_v2) | 66.4 ms · kernels fp16 | 1248 ms · portable fp32 | 931 ms · portable fp16 | 85.8 ms · kernels fp16 | 25.4 ms · kernels fp16 | 77.0 ms · kernels fp16 | 26.6 ms · kernels fp16 | 18.4 ms · portable fp16 | – |
| [`unik3d-vitl`](models/depth.md#unik3d) | 62.9 ms · kernels fp16 | 1122 ms · portable fp16 | 932 ms · portable fp16 | 88.9 ms · kernels fp16 | 27.7 ms · kernels fp16 | 78.4 ms · kernels fp16 | 29.8 ms · kernels fp16 | 19.1 ms · kernels fp16 | 516 ms · kernels fp16 |
| [`video-depth-anything-metric-s`](models/depth.md#video_depth_anything) | – | 780 ms · portable fp16 | 447 ms · portable fp16 | 76.2 ms · kernels fp16 | 22.1 ms · kernels fp16 | 54.0 ms · kernels fp16 | – | – | 166 ms · kernels fp16 |
| [`video-depth-anything-s`](models/depth.md#video_depth_anything) | – | 780 ms · portable fp16 | 414 ms · portable fp16 | 75.5 ms · kernels fp16 | 21.9 ms · kernels fp16 | 54.4 ms · kernels fp16 | – | – | 166 ms · kernels fp16 |
| [`zipdepth-base`](models/depth.md#zipdepth) | 2.99 ms · portable fp16 | 15.2 ms · portable fp32 | 12.4 ms · portable fp16 | – | – | – | – | – | 9.68 ms · kernels fp16 |
| [`zipdepth-base-npu`](models/depth.md#zipdepth) | 3.01 ms · portable fp16 | 15.8 ms · portable fp32 | 10.2 ms · portable fp16 | – | – | – | – | – | 8.37 ms · kernels fp16 |
| [`zoedepth-nk`](models/depth.md#zoedepth) | 88.9 ms · kernels fp16 | 778 ms · portable fp32 | 570 ms · portable fp16 | 116 ms · kernels fp16 | 32.1 ms · kernels fp16 | 92.9 ms · kernels fp16 | 41.2 ms · kernels fp16 | 19.2 ms · kernels fp16 | 332 ms · kernels fp16 |

#### Classification, 224x224

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`alexnet.tv_in1k`](models/classification.md#alexnet) | 0.660 ms · kernels fp16 | 5.93 ms · portable fp16 | 3.33 ms · portable fp16 | 1.03 ms · kernels fp16 | 0.544 ms · kernels fp16 | 0.616 ms · kernels fp16 | 0.591 ms · kernels fp16 | 0.240 ms · kernels fp16 | 3.13 ms · kernels fp16 |
| [`coatnet_0_rw_224.sw_in1k`](models/classification.md#coatnet) | – | 20.5 ms · portable fp16 | 8.50 ms · kernels fp16 | 1.98 ms · kernels fp16 | 1.28 ms · kernels fp16 | 1.71 ms · kernels fp16 | – | – | 7.02 ms · kernels fp16 |
| [`coatnet_1_rw_224.sw_in1k`](models/classification.md#coatnet) | – | 35.9 ms · portable fp32 | 13.7 ms · kernels fp16 | 2.97 ms · kernels fp16 | 2.00 ms · kernels fp16 | 2.73 ms · kernels fp16 | – | – | 11.4 ms · kernels fp16 |
| [`coatnet_2_rw_224.sw_in12k_ft_in1k`](models/classification.md#coatnet) | – | 47.5 ms · portable fp16 | 18.8 ms · kernels fp16 | 4.14 ms · kernels fp16 | 2.47 ms · kernels fp16 | 3.51 ms · kernels fp16 | – | – | 18.6 ms · kernels fp16 |
| [`coatnet_nano_rw_224.sw_in1k`](models/classification.md#coatnet) | – | 18.0 ms · portable fp16 | 6.75 ms · portable fp16 | 1.80 ms · kernels fp16 | 1.36 ms · kernels fp16 | 1.74 ms · kernels fp16 | – | – | 5.27 ms · kernels fp16 |
| [`coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k`](models/classification.md#coatnet) | – | 36.5 ms · portable fp16 | 14.1 ms · kernels fp16 | 3.16 ms · kernels fp16 | 2.17 ms · kernels fp16 | 2.92 ms · kernels fp16 | – | – | 31.9 ms · kernels fp16 |
| [`coatnet_rmlp_1_rw_224.sw_in1k`](models/classification.md#coatnet) | – | 37.2 ms · portable fp16 | 13.5 ms · kernels fp16 | 3.20 ms · kernels fp16 | 2.18 ms · kernels fp16 | 2.97 ms · kernels fp16 | – | – | 11.0 ms · kernels fp16 |
| [`coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k`](models/classification.md#coatnet) | – | 39.4 ms · portable fp16 | 18.8 ms · kernels fp16 | 4.34 ms · kernels fp16 | 2.74 ms · kernels fp16 | 3.81 ms · kernels fp16 | – | – | 43.6 ms · kernels fp16 |
| [`coatnet_rmlp_2_rw_224.sw_in1k`](models/classification.md#coatnet) | – | 38.9 ms · portable fp16 | 18.8 ms · portable fp16 | 4.35 ms · kernels fp16 | 2.70 ms · kernels fp16 | 3.81 ms · kernels fp16 | – | – | 14.8 ms · kernels fp16 |
| [`coatnet_rmlp_nano_rw_224.sw_in1k`](models/classification.md#coatnet) | – | 18.4 ms · portable fp16 | 7.06 ms · kernels fp16 | 1.99 ms · kernels fp16 | 1.43 ms · kernels fp16 | 1.90 ms · kernels fp16 | – | – | 5.66 ms · kernels fp16 |
| [`convnext_base.fb_in1k`](models/classification.md#convnext) | – | 25.8 ms · portable fp16 | 15.8 ms · portable fp16 | 2.73 ms · kernels fp16 | 1.67 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 20.3 ms · kernels fp16 |
| [`convnext_base.fb_in22k_ft_in1k`](models/classification.md#convnext) | – | 25.4 ms · portable fp16 | 15.6 ms · portable fp16 | 2.70 ms · kernels fp16 | 1.68 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 10.8 ms · kernels fp16 |
| [`convnext_base.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | – | 49.1 ms · portable fp16 | 33.6 ms · portable fp16 | 4.00 ms · kernels fp16 | 2.17 ms · kernels fp16 | 3.68 ms · kernels fp16 | – | – | 24.3 ms · kernels fp16 |
| [`convnext_large.fb_in1k`](models/classification.md#convnext) | – | 38.4 ms · portable fp16 | 27.8 ms · portable fp16 | 4.15 ms · kernels fp16 | 2.32 ms · kernels fp16 | 3.46 ms · kernels fp16 | – | – | 17.6 ms · kernels fp16 |
| [`convnext_large.fb_in22k_ft_in1k`](models/classification.md#convnext) | – | 38.5 ms · portable fp16 | 27.8 ms · kernels fp16 | 4.14 ms · kernels fp16 | 2.33 ms · kernels fp16 | 3.46 ms · kernels fp16 | – | – | 17.6 ms · kernels fp16 |
| [`convnext_large.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | – | 80.2 ms · portable fp16 | 61.0 ms · kernels fp16 | 7.32 ms · kernels fp16 | 3.15 ms · kernels fp16 | 6.32 ms · kernels fp16 | – | – | 41.8 ms · kernels fp16 |
| [`convnext_small.fb_in1k`](models/classification.md#convnext) | – | 19.0 ms · portable fp16 | 11.0 ms · portable fp16 | 2.27 ms · kernels fp16 | 1.48 ms · kernels fp16 | 2.01 ms · kernels fp16 | – | – | 8.52 ms · kernels fp16 |
| [`convnext_small.fb_in22k_ft_in1k`](models/classification.md#convnext) | – | 20.6 ms · portable fp16 | 11.9 ms · portable fp16 | 2.27 ms · kernels fp16 | 1.50 ms · kernels fp16 | 2.01 ms · kernels fp16 | – | – | 8.78 ms · kernels fp16 |
| [`convnext_small.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | – | 31.8 ms · portable fp16 | 21.9 ms · kernels fp16 | 2.99 ms · kernels fp16 | 1.86 ms · kernels fp16 | 2.92 ms · kernels fp16 | – | – | 17.6 ms · kernels fp16 |
| [`convnext_tiny.fb_in1k`](models/classification.md#convnext) | – | 12.6 ms · portable fp16 | 7.29 ms · portable fp16 | 1.54 ms · kernels fp16 | 0.972 ms · kernels fp16 | 1.27 ms · kernels fp16 | – | – | 5.64 ms · kernels fp16 |
| [`convnext_tiny.fb_in22k_ft_in1k`](models/classification.md#convnext) | – | 13.1 ms · portable fp16 | 6.71 ms · portable fp16 | 1.52 ms · kernels fp16 | 0.950 ms · kernels fp16 | 1.26 ms · kernels fp16 | – | – | 5.69 ms · kernels fp16 |
| [`convnext_tiny.fb_in22k_ft_in1k_384`](models/classification.md#convnext) | – | 20.2 ms · portable fp16 | 13.8 ms · portable fp16 | 1.98 ms · kernels fp16 | 1.16 ms · kernels fp16 | 1.78 ms · kernels fp16 | – | – | 10.8 ms · kernels fp16 |
| [`convnextv2_base.fcmae_ft_in22k_in1k`](models/classification.md#convnextv2) | 3.07 ms · kernels fp16 | 35.0 ms · portable fp16 | 18.3 ms · portable fp16 | 3.68 ms · kernels fp16 | 2.64 ms · kernels fp16 | 3.79 ms · kernels fp16 | 5.03 ms · kernels fp16 | 2.83 ms · kernels fp16 | 14.7 ms · kernels fp16 |
| [`davit_base.msft_in1k`](models/classification.md#davit) | – | 31.2 ms · portable fp16 | 19.3 ms · portable fp16 | 2.80 ms · kernels fp16 | 1.75 ms · kernels fp16 | 2.47 ms · kernels fp16 | – | – | 13.2 ms · kernels fp16 |
| [`davit_small.msft_in1k`](models/classification.md#davit) | – | 24.4 ms · portable fp16 | 14.8 ms · kernels fp16 | 2.33 ms · kernels fp16 | 1.59 ms · kernels fp16 | 2.18 ms · kernels fp16 | – | – | 10.6 ms · kernels fp16 |
| [`davit_tiny.msft_in1k`](models/classification.md#davit) | – | 14.0 ms · portable fp16 | 8.87 ms · kernels fp16 | 1.57 ms · kernels fp16 | 1.01 ms · kernels fp16 | 1.36 ms · kernels fp16 | – | – | 6.76 ms · kernels fp16 |
| [`deit_base_patch16_224.fb_in1k`](models/classification.md#deit) | 1.79 ms · kernels fp16 | 15.5 ms · portable fp16 | 16.1 ms · portable fp16 | 1.90 ms · kernels fp16 | 1.22 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.21 ms · kernels fp16 | 1.02 ms · kernels fp16 | 8.56 ms · kernels fp16 |
| [`densenet121.tv_in1k`](models/classification.md#densenet) | – | 27.7 ms · portable fp16 | 8.79 ms · portable fp16 | 1.80 ms · kernels fp16 | 1.40 ms · kernels fp16 | 1.91 ms · kernels fp16 | 2.69 ms · kernels fp16 | 1.31 ms · kernels fp16 | 5.11 ms · kernels fp16 |
| [`dinov2_vitl14_lc`](models/classification.md#dinov2_linear_cls) | 5.24 ms · kernels fp16 | 58.4 ms · portable fp16 | 56.4 ms · portable fp16 | 6.65 ms · kernels fp16 | 2.76 ms · kernels fp16 | 5.94 ms · portable fp16 | 4.71 ms · kernels fp16 | 2.22 ms · portable fp16 | 31.4 ms · portable fp16 |
| [`docling-figure-classifier-v2.5`](models/classification.md#document_figure) | 2.90 ms · kernels | 12.9 ms · portable fp32 | 3.60 ms · portable fp32 | – | – | – | – | – | 3.17 ms · kernels fp16 |
| [`efficientformer_l1.snap_dist_in1k`](models/classification.md#efficientformer) | – | 8.00 ms · portable fp16 | 4.20 ms · kernels fp16 | 1.11 ms · kernels fp16 | 0.839 ms · kernels fp16 | 0.971 ms · kernels fp16 | – | – | 2.95 ms · kernels fp16 |
| [`efficientformer_l3.snap_dist_in1k`](models/classification.md#efficientformer) | – | 15.0 ms · portable fp16 | 7.01 ms · kernels fp16 | 1.74 ms · kernels fp16 | 1.21 ms · kernels fp16 | 1.53 ms · kernels fp16 | – | – | 5.20 ms · kernels fp16 |
| [`efficientformer_l7.snap_dist_in1k`](models/classification.md#efficientformer) | – | 25.2 ms · portable fp16 | 13.5 ms · portable fp16 | 2.71 ms · kernels fp16 | 1.86 ms · kernels fp16 | 2.42 ms · kernels fp16 | – | – | 31.6 ms · kernels fp16 |
| [`efficientformerv2_l.snap_dist_in1k`](models/classification.md#efficientformerv2) | – | 28.6 ms · portable fp16 | 9.45 ms · kernels fp16 | 4.02 ms · kernels fp16 | 3.10 ms · kernels fp16 | 4.11 ms · kernels fp16 | – | – | 7.21 ms · kernels fp16 |
| [`efficientformerv2_s0.snap_dist_in1k`](models/classification.md#efficientformerv2) | – | 11.7 ms · portable fp32 | 3.86 ms · portable fp16 | 1.72 ms · kernels fp16 | 1.34 ms · kernels fp16 | 1.67 ms · kernels fp16 | – | – | 3.10 ms · kernels fp16 |
| [`efficientformerv2_s1.snap_dist_in1k`](models/classification.md#efficientformerv2) | – | 14.3 ms · portable fp16 | 4.64 ms · portable fp16 | 2.01 ms · kernels fp16 | 1.57 ms · kernels fp16 | 1.99 ms · kernels fp16 | – | – | 3.60 ms · kernels fp16 |
| [`efficientformerv2_s2.snap_dist_in1k`](models/classification.md#efficientformerv2) | – | 21.6 ms · portable fp32 | 6.71 ms · kernels fp16 | 2.86 ms · kernels fp16 | 2.30 ms · kernels fp16 | 2.98 ms · kernels fp16 | – | – | 5.11 ms · kernels fp16 |
| [`efficientnet_b0.tv_in1k`](models/classification.md#efficientnet) | 0.870 ms · kernels fp16 | 12.5 ms · portable fp16 | 4.27 ms · portable fp16 | 1.14 ms · kernels fp16 | 0.844 ms · kernels fp16 | 1.09 ms · kernels fp16 | 1.51 ms · kernels fp16 | 0.736 ms · kernels fp16 | 3.20 ms · kernels fp16 |
| [`efficientnet_b4.tv_in1k`](models/classification.md#efficientnet) | – | 41.1 ms · portable fp32 | 14.2 ms · kernels fp16 | 2.45 ms · kernels fp16 | 1.70 ms · kernels fp16 | 2.55 ms · kernels fp16 | 3.30 ms · kernels fp16 | 1.61 ms · kernels fp16 | 11.7 ms · kernels fp16 |
| [`efficientnet_v2_s.tv_in1k`](models/classification.md#efficientnetv2) | – | 34.1 ms · portable fp32 | 14.8 ms · portable fp16 | 2.43 ms · kernels fp16 | 1.74 ms · kernels fp16 | 2.47 ms · kernels fp16 | 3.29 ms · kernels fp16 | 1.62 ms · kernels fp16 | 9.48 ms · kernels fp16 |
| [`efficientvit_b2.r288_in1k`](models/classification.md#efficientvit) | – | 18.6 ms · portable fp32 | 7.80 ms · kernels fp16 | 1.55 ms · kernels fp16 | 1.01 ms · kernels fp16 | 1.40 ms · kernels fp16 | 1.89 ms · kernels fp16 | 0.926 ms · kernels fp16 | 5.72 ms · kernels fp16 |
| [`eva02_large_patch14_448.mim_m38m_ft_in22k_in1k`](models/classification.md#eva02) | – | 246 ms · portable fp16 | 190 ms · portable fp16 | 19.6 ms · kernels fp16 | 6.82 ms · kernels fp16 | 16.9 ms · kernels fp16 | 10.3 ms · kernels fp16 | 5.46 ms · kernels fp16 | 114 ms · kernels fp16 |
| [`falconsai-nsfw-vit`](models/classification.md#nsfw_vit) | – | 15.3 ms · portable fp16 | 14.1 ms · portable fp16 | 1.95 ms · kernels fp16 | 1.25 ms · kernels fp16 | 1.77 ms · kernels fp16 | – | – | 8.38 ms · kernels fp16 |
| [`fastvit_sa24.apple_dist_in1k`](models/classification.md#fastvit) | – | – | – | 1.76 ms · kernels fp16 | 1.27 ms · kernels fp16 | 1.73 ms · kernels fp16 | 2.49 ms · kernels fp16 | 1.31 ms · kernels fp16 | – |
| [`focalnet_base_lrf.ms_in1k`](models/classification.md#focalnet) | – | 42.6 ms · portable fp16 | 19.1 ms · portable fp16 | 4.72 ms · kernels fp16 | 3.26 ms · kernels fp16 | 4.13 ms · kernels fp16 | – | – | 17.2 ms · kernels fp16 |
| [`focalnet_base_srf.ms_in1k`](models/classification.md#focalnet) | – | 39.4 ms · portable fp16 | 18.1 ms · kernels fp16 | 4.28 ms · kernels fp16 | 2.88 ms · kernels fp16 | 3.86 ms · kernels fp16 | – | – | 15.0 ms · kernels fp16 |
| [`focalnet_small_lrf.ms_in1k`](models/classification.md#focalnet) | – | 33.3 ms · portable fp16 | 14.4 ms · portable fp16 | 3.97 ms · kernels fp16 | 3.05 ms · kernels fp16 | 3.77 ms · kernels fp16 | – | – | 13.4 ms · kernels fp16 |
| [`focalnet_small_srf.ms_in1k`](models/classification.md#focalnet) | – | 30.1 ms · portable fp16 | 13.7 ms · kernels fp16 | 3.52 ms · kernels fp16 | 2.65 ms · kernels fp16 | 3.32 ms · kernels fp16 | – | – | 11.9 ms · kernels fp16 |
| [`focalnet_tiny_lrf.ms_in1k`](models/classification.md#focalnet) | – | 18.4 ms · portable fp16 | 8.35 ms · portable fp16 | 2.38 ms · kernels fp16 | 1.70 ms · kernels fp16 | 2.16 ms · kernels fp16 | – | – | 8.49 ms · kernels fp16 |
| [`focalnet_tiny_srf.ms_in1k`](models/classification.md#focalnet) | – | 17.2 ms · portable fp16 | 8.54 ms · portable fp16 | 2.18 ms · kernels fp16 | 1.50 ms · kernels fp16 | 1.91 ms · kernels fp16 | – | – | 7.55 ms · kernels fp16 |
| [`hgnetv2_b0.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 6.12 ms · portable fp16 | 2.53 ms · kernels fp16 | 0.920 ms · kernels fp16 | 0.686 ms · kernels fp16 | 0.774 ms · kernels fp16 | – | – | 2.51 ms · kernels fp16 |
| [`hgnetv2_b1.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 6.39 ms · portable fp16 | 3.08 ms · kernels fp16 | 0.957 ms · kernels fp16 | 0.732 ms · kernels fp16 | 0.829 ms · kernels fp16 | – | – | 2.75 ms · kernels fp16 |
| [`hgnetv2_b2.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 9.32 ms · portable fp16 | 3.99 ms · kernels fp16 | 1.19 ms · kernels fp16 | 0.909 ms · kernels fp16 | 1.06 ms · kernels fp16 | – | – | 3.44 ms · kernels fp16 |
| [`hgnetv2_b3.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 10.5 ms · portable fp16 | 4.45 ms · kernels fp16 | 1.30 ms · kernels fp16 | 0.995 ms · kernels fp16 | 1.19 ms · kernels fp16 | – | – | 3.95 ms · kernels fp16 |
| [`hgnetv2_b4.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 11.2 ms · portable fp16 | 5.93 ms · portable fp16 | 1.23 ms · kernels fp16 | 0.891 ms · kernels fp16 | 1.09 ms · kernels fp16 | – | – | 4.07 ms · kernels fp16 |
| [`hgnetv2_b5.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 18.4 ms · portable fp16 | 9.95 ms · portable fp16 | 1.89 ms · kernels fp16 | 1.32 ms · kernels fp16 | 1.69 ms · kernels fp16 | – | – | 5.90 ms · kernels fp16 |
| [`hgnetv2_b6.ssld_stage2_ft_in1k`](models/classification.md#hgnetv2) | – | 30.8 ms · portable fp16 | 21.1 ms · portable fp16 | 2.74 ms · kernels fp16 | 1.95 ms · kernels fp16 | 2.61 ms · kernels fp16 | – | – | 11.4 ms · kernels fp16 |
| [`inception_v3.tv_in1k`](models/classification.md#inception_v3) | – | 16.5 ms · portable fp16 | 8.41 ms · kernels fp16 | 1.76 ms · kernels fp16 | 1.31 ms · kernels fp16 | 1.74 ms · kernels fp16 | 2.40 ms · kernels fp16 | 1.26 ms · kernels fp16 | 5.70 ms · kernels fp16 |
| [`mobilenet_v2.tv2_in1k`](models/classification.md#mobilenetv2) | 0.520 ms · kernels fp16 | 6.33 ms · portable fp16 | 2.37 ms · kernels fp16 | 0.695 ms · kernels fp16 | 0.506 ms · kernels fp16 | 0.580 ms · kernels fp16 | 0.768 ms · kernels fp16 | 0.346 ms · kernels fp16 | 2.19 ms · kernels fp16 |
| [`mobilenet_v3_large.tv2_in1k`](models/classification.md#mobilenetv3) | 0.630 ms · kernels fp16 | 8.23 ms · portable fp16 | 2.53 ms · kernels fp16 | 0.853 ms · kernels fp16 | 0.632 ms · kernels fp16 | 0.777 ms · kernels fp16 | 1.05 ms · kernels fp16 | 0.489 ms · kernels fp16 | 2.38 ms · kernels fp16 |
| [`mobilenetv1_100.ra4_e3600_r224_in1k`](models/classification.md#mobilenetv1) | – | 4.16 ms · portable fp16 | 3.33 ms · portable fp32 | 0.593 ms · kernels fp16 | 0.413 ms · kernels fp16 | 0.448 ms · kernels fp16 | 0.574 ms · kernels fp16 | 0.253 ms · kernels fp16 | 2.02 ms · kernels fp16 |
| [`mobilenetv4_conv_medium.e500_r256_in1k`](models/classification.md#mobilenetv4) | 0.750 ms · kernels fp16 | 9.82 ms · portable fp16 | 3.58 ms · kernels fp16 | 0.955 ms · kernels fp16 | 0.722 ms · kernels fp16 | 0.900 ms · kernels fp16 | 1.19 ms · kernels fp16 | 0.592 ms · kernels fp16 | 2.75 ms · kernels fp16 |
| [`pplcnet-doc-ori`](models/classification.md#pplcnet) | – | 4.62 ms · portable fp16 | 2.36 ms · portable fp32 | – | – | – | – | – | 1.78 ms · kernels fp16 |
| [`regnety_160.tv2_in1k`](models/classification.md#regnet) | – | 34.0 ms · portable fp16 | 18.2 ms · kernels fp16 | 2.37 ms · kernels fp16 | 1.58 ms · kernels fp16 | 2.27 ms · kernels fp16 | 2.70 ms · kernels fp16 | 1.46 ms · kernels fp16 | 10.0 ms · kernels fp16 |
| [`repvit_m0_9.dist_300e_in1k`](models/classification.md#repvit) | – | 12.5 ms · portable fp16 | 4.58 ms · portable fp16 | 1.27 ms · kernels fp16 | 0.951 ms · kernels fp16 | 1.17 ms · kernels fp16 | – | – | 2.95 ms · kernels fp16 |
| [`repvit_m0_9.dist_450e_in1k`](models/classification.md#repvit) | – | 12.4 ms · portable fp32 | 4.50 ms · portable fp16 | 1.26 ms · kernels fp16 | 0.989 ms · kernels fp16 | 1.17 ms · kernels fp16 | – | – | 2.96 ms · kernels fp16 |
| [`repvit_m1_0.dist_300e_in1k`](models/classification.md#repvit) | – | 12.4 ms · portable fp16 | 4.70 ms · portable fp16 | 1.27 ms · kernels fp16 | 0.989 ms · kernels fp16 | 1.19 ms · kernels fp16 | – | – | 3.10 ms · kernels fp16 |
| [`repvit_m1_0.dist_450e_in1k`](models/classification.md#repvit) | – | 12.7 ms · portable fp16 | 4.80 ms · portable fp16 | 1.28 ms · kernels fp16 | 0.980 ms · kernels fp16 | 1.19 ms · kernels fp16 | – | – | 3.08 ms · kernels fp16 |
| [`repvit_m1_1.dist_300e_in1k`](models/classification.md#repvit) | – | 12.2 ms · portable fp16 | 4.54 ms · portable fp16 | 1.25 ms · kernels fp16 | 0.955 ms · kernels fp16 | 1.14 ms · kernels fp16 | – | – | 3.10 ms · kernels fp16 |
| [`repvit_m1_1.dist_450e_in1k`](models/classification.md#repvit) | – | 12.0 ms · portable fp32 | 4.55 ms · portable fp16 | 1.23 ms · kernels fp16 | 0.965 ms · kernels fp16 | 1.15 ms · kernels fp16 | – | – | 3.06 ms · kernels fp16 |
| [`repvit_m1_5.dist_300e_in1k`](models/classification.md#repvit) | – | 19.9 ms · portable fp32 | 6.69 ms · portable fp16 | 1.76 ms · kernels fp16 | 1.39 ms · kernels fp16 | 1.79 ms · kernels fp16 | – | – | 4.33 ms · kernels fp16 |
| [`repvit_m1_5.dist_450e_in1k`](models/classification.md#repvit) | – | 19.6 ms · portable fp16 | 6.68 ms · portable fp16 | 1.78 ms · kernels fp16 | 1.39 ms · kernels fp16 | 1.81 ms · kernels fp16 | – | – | 4.36 ms · kernels fp16 |
| [`repvit_m2_3.dist_300e_in1k`](models/classification.md#repvit) | – | 28.1 ms · portable fp16 | 11.3 ms · portable fp16 | 2.28 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 7.17 ms · kernels fp16 |
| [`repvit_m2_3.dist_450e_in1k`](models/classification.md#repvit) | – | 27.7 ms · portable fp16 | 11.3 ms · portable fp16 | 2.30 ms · kernels fp16 | 1.76 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | – | 7.14 ms · kernels fp16 |
| [`resnet152.tv2_in1k`](models/classification.md#resnet) | – | 24.1 ms · portable fp16 | 16.4 ms · portable fp16 | 2.32 ms · kernels fp16 | 1.84 ms · kernels fp16 | 2.48 ms · kernels fp16 | 3.42 ms · kernels fp16 | 1.82 ms · kernels fp16 | 7.68 ms · kernels fp16 |
| [`resnet18.tv_in1k`](models/classification.md#resnet) | – | 6.97 ms · portable fp16 | 4.20 ms · portable fp32 | 0.718 ms · kernels fp16 | 0.519 ms · kernels fp16 | 0.609 ms · kernels fp16 | 0.797 ms · kernels fp16 | 0.370 ms · kernels fp16 | 2.29 ms · kernels fp16 |
| [`resnet50.tv2_in1k`](models/classification.md#resnet) | 0.990 ms · kernels fp16 | 10.2 ms · portable fp16 | 6.51 ms · portable fp16 | 1.27 ms · kernels fp16 | 0.865 ms · kernels fp16 | 1.07 ms · kernels fp16 | – | 0.666 ms · kernels fp16 | 3.98 ms · kernels fp16 |
| [`shufflenet_v2_x1_0.tv_in1k`](models/classification.md#shufflenetv2) | – | 7.22 ms · portable fp16 | 2.77 ms · portable fp16 | 1.13 ms · kernels fp16 | 0.874 ms · kernels fp16 | 1.22 ms · kernels fp16 | 1.63 ms · kernels fp16 | 0.811 ms · kernels fp16 | 3.15 ms · kernels fp16 |
| [`shvit_s1.in1k`](models/classification.md#shvit) | – | 10.8 ms · portable fp16 | 3.41 ms · kernels fp16 | 1.19 ms · kernels fp16 | 0.929 ms · kernels fp16 | 1.12 ms · kernels fp16 | – | – | 2.48 ms · kernels fp16 |
| [`shvit_s2.in1k`](models/classification.md#shvit) | – | 12.1 ms · portable fp32 | 3.94 ms · kernels fp16 | 1.26 ms · kernels fp16 | 0.958 ms · kernels fp16 | 1.18 ms · kernels fp16 | – | – | 2.99 ms · kernels fp16 |
| [`shvit_s3.in1k`](models/classification.md#shvit) | – | 13.0 ms · portable fp32 | 4.45 ms · kernels fp16 | 1.34 ms · kernels fp16 | 1.04 ms · kernels fp16 | 1.23 ms · kernels fp16 | – | – | 2.89 ms · kernels fp16 |
| [`squeezenet1_1.tv_in1k`](models/classification.md#squeezenet) | – | 3.73 ms · portable fp16 | 2.21 ms · portable fp32 | 0.590 ms · kernels fp16 | 0.437 ms · kernels fp16 | 0.461 ms · kernels fp16 | 0.592 ms · kernels fp16 | 0.269 ms · kernels fp16 | 1.72 ms · kernels fp16 |
| [`starnet_s1.in1k`](models/classification.md#starnet) | – | 8.50 ms · portable fp32 | 3.07 ms · portable fp16 | 1.10 ms · kernels fp16 | 0.851 ms · kernels fp16 | 0.989 ms · kernels fp16 | – | – | 2.62 ms · kernels fp16 |
| [`starnet_s2.in1k`](models/classification.md#starnet) | – | 7.52 ms · portable fp16 | 2.83 ms · portable fp16 | 1.01 ms · kernels fp16 | 0.744 ms · kernels fp16 | 0.840 ms · kernels fp16 | – | – | 2.37 ms · kernels fp16 |
| [`starnet_s3.in1k`](models/classification.md#starnet) | – | 9.31 ms · portable fp16 | 3.34 ms · portable fp16 | 1.22 ms · kernels fp16 | 0.888 ms · kernels fp16 | 1.07 ms · kernels fp16 | – | – | 2.86 ms · kernels fp16 |
| [`starnet_s4.in1k`](models/classification.md#starnet) | – | 12.4 ms · portable fp16 | 4.04 ms · portable fp16 | 1.43 ms · kernels fp16 | 1.11 ms · kernels fp16 | 1.39 ms · kernels fp16 | – | – | 3.52 ms · kernels fp16 |
| [`swin_base_patch4_window7_224.ms_in22k_ft_in1k`](models/classification.md#swin) | 2.45 ms · kernels fp16 | 25.3 ms · portable fp16 | 19.2 ms · kernels fp16 | 2.92 ms · kernels fp16 | 2.02 ms · kernels fp16 | 2.80 ms · kernels fp16 | 3.79 ms · kernels fp16 | 1.91 ms · kernels fp16 | 11.4 ms · kernels fp16 |
| [`tiny_vit_11m_224.dist_in22k_ft_in1k`](models/classification.md#tinyvit) | – | 9.45 ms · portable fp32 | 5.36 ms · kernels fp16 | 1.28 ms · kernels fp16 | 0.937 ms · kernels fp16 | 1.18 ms · kernels fp16 | – | – | 4.29 ms · kernels fp16 |
| [`tiny_vit_21m_224.dist_in22k_ft_in1k`](models/classification.md#tinyvit) | – | 11.3 ms · portable fp16 | 7.46 ms · kernels fp16 | 1.59 ms · kernels fp16 | 1.00 ms · kernels fp16 | 1.36 ms · kernels fp16 | – | – | 6.00 ms · kernels fp16 |
| [`tiny_vit_5m_224.dist_in22k_ft_in1k`](models/classification.md#tinyvit) | – | 9.68 ms · portable fp16 | 4.83 ms · portable fp16 | 1.24 ms · kernels fp16 | 0.907 ms · kernels fp16 | 1.13 ms · kernels fp16 | – | – | 3.95 ms · kernels fp16 |
| [`vgg16.tv_in1k`](models/classification.md#vgg) | 1.56 ms · kernels fp16 | 11.8 ms · portable fp16 | 9.19 ms · portable fp16 | 2.10 ms · kernels fp16 | 1.03 ms · kernels fp16 | 1.47 ms · kernels fp16 | 1.15 ms · kernels fp16 | 0.622 ms · kernels fp16 | 9.68 ms · kernels fp16 |
| [`vit_base_patch16_224.augreg2_in21k_ft_in1k`](models/classification.md#vit) | 1.78 ms · kernels fp16 | 16.2 ms · portable fp16 | 15.3 ms · portable fp16 | 1.92 ms · kernels fp16 | 1.22 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.21 ms · kernels fp16 | 1.02 ms · kernels fp16 | 8.58 ms · kernels fp16 |
| [`vit_so400m_patch14_siglip_378.webli_ft_in1k`](models/classification.md#siglip) | 12.9 ms · kernels fp16 | 196 ms · portable fp16 | 183 ms · portable fp16 | 15.8 ms · kernels fp16 | 6.99 ms · kernels fp16 | 16.0 ms · kernels fp16 | 7.96 ms · portable fp16 | 4.80 ms · portable fp16 | 105 ms · portable fp16 |

#### Segmentation, 1024x2048

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|
| [`deeplabv3-r101-d8-ade20k`](models/segmentation.md#mmseg) | 528 ms · portable fp16 | 444 ms · kernels fp16 | 27.9 ms · kernels fp16 | 8.19 ms · kernels fp16 | 23.2 ms · kernels fp16 | – | 6.03 ms · kernels fp16 | 203 ms · kernels fp16 |
| [`deeplabv3plus-r101-d8-ade20k`](models/segmentation.md#mmseg) | 430 ms · portable fp16 | 337 ms · portable fp16 | 24.9 ms · kernels fp16 | 7.55 ms · kernels fp16 | 20.8 ms · kernels fp16 | 13.0 ms · kernels fp16 | 5.21 ms · kernels fp16 | 164 ms · kernels fp16 |
| [`dinov2-b-linear-ade20k`](models/segmentation.md#dinov2_linear) | 361 ms · portable fp16 | 255 ms · portable fp16 | 29.0 ms · kernels fp16 | 9.43 ms · kernels fp16 | 22.8 ms · kernels fp16 | – | 6.86 ms · kernels fp16 | 174 ms · kernels fp16 |
| [`dinov2-l-linear-ade20k`](models/segmentation.md#dinov2_linear) | 927 ms · portable fp16 | 758 ms · portable fp16 | 81.8 ms · kernels fp16 | 22.8 ms · kernels fp16 | 67.1 ms · kernels fp16 | 22.3 ms · kernels fp16 | 13.8 ms · kernels fp16 | 432 ms · kernels fp16 |
| [`dinov2-s-linear-ade20k`](models/segmentation.md#dinov2_linear) | 195 ms · portable fp16 | 107 ms · portable fp16 | 16.6 ms · kernels fp16 | 6.60 ms · kernels fp16 | 13.1 ms · kernels fp16 | 7.64 ms · kernels fp16 | 3.90 ms · kernels fp16 | 104 ms · kernels fp16 |
| [`eomt-l-dinov2-ade20k`](models/segmentation.md#eomt) | 540 ms · portable fp16 | 467 ms · portable fp16 | 47.3 ms · kernels fp16 | 13.9 ms · kernels fp16 | 38.3 ms · kernels fp16 | 15.0 ms · kernels fp16 | 8.51 ms · kernels fp16 | 251 ms · kernels fp16 |
| [`eomt-l-dinov3-ade20k`](models/segmentation.md#eomt) | 575 ms · portable fp16 | 459 ms · portable fp16 | 54.3 ms · kernels fp16 | 15.4 ms · kernels fp16 | 44.6 ms · kernels fp16 | 17.8 ms · kernels fp16 | 9.54 ms · kernels fp16 | 301 ms · kernels fp16 |
| [`fcn-r101-d8-ade20k`](models/segmentation.md#mmseg) | 405 ms · portable fp16 | 367 ms · portable fp16 | 21.8 ms · kernels fp16 | 6.92 ms · kernels fp16 | 19.5 ms · kernels fp16 | 11.8 ms · kernels fp16 | 5.21 ms · kernels fp16 | 156 ms · kernels fp16 |
| [`hrnet-w48-fcn-ade20k`](models/segmentation.md#mmseg) | 228 ms · portable fp16 | 130 ms · kernels fp16 | 18.1 ms · kernels fp16 | 12.3 ms · kernels fp16 | 13.5 ms · kernels fp16 | – | 4.64 ms · kernels fp16 | 102 ms · kernels fp16 |
| [`mask2former-swinl-ade20k`](models/segmentation.md#mask2former) | 909 ms · portable fp32 | 594 ms · portable fp16 | 77.8 ms · kernels fp16 | 32.8 ms · kernels fp16 | 67.4 ms · kernels fp16 | 35.3 ms · kernels fp16 | 16.9 ms · kernels fp16 | 429 ms · kernels fp16 |
| [`oneformer-swinl-ade20k`](models/segmentation.md#oneformer) | 1127 ms · portable fp32 | 780 ms · portable fp16 | 134 ms · kernels fp16 | 47.2 ms · kernels fp16 | 109 ms · kernels fp16 | 58.9 ms · kernels fp16 | 31.4 ms · kernels fp16 | 596 ms · kernels fp16 |
| [`pspnet-r101-d8-ade20k`](models/segmentation.md#mmseg) | 411 ms · portable fp16 | 376 ms · kernels fp16 | 28.1 ms · kernels fp16 | 11.3 ms · kernels fp16 | 28.8 ms · kernels fp16 | – | 10.3 ms · kernels fp16 | 184 ms · kernels fp16 |
| [`sapiens-seg-0.3b-goliath`](models/segmentation.md#sapiens) | 1517 ms · portable fp16 | 1180 ms · portable fp16 | 135 ms · kernels fp16 | 39.7 ms · kernels fp16 | 97.7 ms · kernels fp16 | 34.4 ms · kernels fp16 | 24.4 ms · portable fp16 | 555 ms · kernels fp16 |
| [`sapiens-seg-1b-goliath`](models/segmentation.md#sapiens) | 3113 ms · portable fp16 | 2675 ms · portable fp16 | 305 ms · kernels fp16 | 81.4 ms · kernels fp16 | 200 ms · kernels fp16 | 67.8 ms · kernels fp16 | 45.5 ms · portable fp16 | 1271 ms · kernels fp16 |
| [`segformer-b0-ade20k`](models/segmentation.md#segformer) | 106 ms · portable fp32 | 26.3 ms · portable fp16 | 3.91 ms · kernels fp16 | 1.76 ms · kernels fp16 | 3.79 ms · kernels fp16 | 3.43 ms · kernels fp16 | 1.24 ms · kernels fp16 | 20.4 ms · kernels fp16 |
| [`segformer-b5-ade20k`](models/segmentation.md#segformer) | 375 ms · portable fp16 | 221 ms · portable fp16 | 34.5 ms · kernels fp16 | 9.82 ms · kernels fp16 | 28.5 ms · kernels fp16 | 18.3 ms · kernels fp16 | 8.22 ms · kernels fp16 | 170 ms · kernels fp16 |
| [`segnext-mscan-b-ade20k`](models/segmentation.md#segnext) | 189 ms · portable fp16 | 72.9 ms · portable fp16 | 14.2 ms · kernels fp16 | 5.14 ms · kernels fp16 | 13.4 ms · kernels fp16 | – | – | 103 ms · kernels fp16 |
| [`segnext-mscan-l-ade20k`](models/segmentation.md#segnext) | 276 ms · portable fp16 | 127 ms · kernels fp16 | 22.7 ms · kernels fp16 | 8.13 ms · kernels fp16 | 21.8 ms · kernels fp16 | – | – | 169 ms · kernels fp16 |
| [`segnext-mscan-s-ade20k`](models/segmentation.md#segnext) | 139 ms · portable fp16 | 44.3 ms · portable fp16 | 8.78 ms · kernels fp16 | 3.23 ms · kernels fp16 | 8.14 ms · kernels fp16 | – | – | 61.9 ms · kernels fp16 |
| [`segnext-mscan-t-ade20k`](models/segmentation.md#segnext) | 120 ms · portable fp16 | 35.9 ms · portable fp16 | 6.79 ms · kernels fp16 | 2.92 ms · kernels fp16 | 6.53 ms · kernels fp16 | – | – | 48.3 ms · kernels fp16 |

#### Matting, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`ben2`](models/matting.md#ben2) | 1148 ms · portable fp32 | 866 ms · portable fp16 | 107 ms · kernels fp16 | 38.5 ms · kernels fp16 | 82.6 ms · kernels fp16 | 408 ms · kernels fp16 |
| [`birefnet`](models/matting.md#birefnet) | 1152 ms · portable fp16 | 911 ms · portable fp16 | 123 ms · kernels fp16 | 35.4 ms · kernels fp16 | 94.6 ms · kernels fp16 | 506 ms · kernels fp16 |
| [`birefnet-lite`](models/matting.md#birefnet) | 419 ms · portable fp16 | 287 ms · portable fp16 | 48.4 ms · kernels fp16 | 24.0 ms · kernels fp16 | 40.3 ms · kernels fp16 | – |
| [`inspyrenet`](models/matting.md#inspyrenet) | 702 ms · portable fp16 | 622 ms · portable fp16 | 99.5 ms · kernels fp16 | 29.7 ms · kernels fp16 | 75.5 ms · kernels fp16 | 307 ms · kernels fp16 |
| [`inspyrenet-fast`](models/matting.md#inspyrenet) | 154 ms · portable fp16 | 102 ms · portable fp16 | 12.7 ms · kernels fp16 | 5.53 ms · kernels fp16 | 11.8 ms · kernels fp16 | 132 ms · kernels fp16 |
| [`isnet`](models/matting.md#isnet) | 127 ms · portable fp16 | 89.4 ms · kernels fp16 | 16.2 ms · kernels fp16 | 12.5 ms · kernels fp16 | 13.1 ms · kernels fp16 | 63.6 ms · kernels fp16 |
| [`isnet-general-use`](models/matting.md#isnet) | 130 ms · portable fp16 | 96.8 ms · kernels fp16 | 16.8 ms · kernels fp16 | 12.3 ms · kernels fp16 | 13.0 ms · kernels fp16 | 63.5 ms · kernels fp16 |
| [`matanyone`](models/matting.md#matanyone) | 3080 ms · portable fp16 | 2889 ms · portable fp16 | 819 ms · kernels fp16 | 258 ms · kernels fp16 | 590 ms · kernels fp16 | 3258 ms · kernels fp16 |
| [`rmbg-2.0`](models/matting.md#birefnet) | 1008 ms · portable fp16 | 876 ms · portable fp16 | 124 ms · kernels fp16 | 34.6 ms · kernels fp16 | 95.1 ms · kernels fp16 | 505 ms · kernels fp16 |
| [`u2net`](models/matting.md#u2net) | 79.4 ms · portable fp16 | 58.0 ms · portable fp16 | 5.70 ms · kernels fp16 | 2.99 ms · kernels fp16 | 5.74 ms · kernels fp16 | 29.3 ms · kernels fp16 |
| [`u2net-human-seg`](models/matting.md#u2net) | 75.1 ms · portable fp16 | 57.6 ms · portable fp16 | 5.59 ms · kernels fp16 | 3.02 ms · kernels fp16 | 5.83 ms · kernels fp16 | 29.4 ms · kernels fp16 |
| [`u2netp`](models/matting.md#u2net) | 50.2 ms · portable fp16 | 26.1 ms · portable fp16 | 3.32 ms · kernels fp16 | 1.99 ms · kernels fp16 | 3.40 ms · kernels fp16 | 15.9 ms · kernels fp16 |
| [`vitmatte-b`](models/matting.md#vitmatte) | 2740 ms · portable fp16 | 1077 ms · portable fp16 | 150 ms · kernels fp16 | 40.7 ms · kernels fp16 | 121 ms · kernels fp16 | 560 ms · kernels fp16 |
| [`vitmatte-s`](models/matting.md#vitmatte) | 1254 ms · portable fp16 | 543 ms · portable fp16 | 79.9 ms · kernels fp16 | 23.3 ms · kernels fp16 | 69.1 ms · kernels fp16 | 307 ms · kernels fp16 |

#### Edges, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | Jetson Orin Nano Super 8 GB |
|---|---|---|---|
| [`anyline`](models/edges.md#anyline) | 149 ms · portable fp16 | 77.0 ms · portable fp16 | 76.9 ms · kernels fp16 |
| [`hed`](models/edges.md#hed) | 78.7 ms · portable fp16 | 75.7 ms · portable fp16 | 44.8 ms · kernels fp16 |
| [`lineart`](models/edges.md#lineart) | 96.8 ms · portable fp16 | 83.4 ms · portable fp16 | 71.2 ms · kernels fp16 |
| [`lineart-anime`](models/edges.md#lineart_anime) | 79.2 ms · portable fp16 | 61.1 ms · portable fp16 | 29.9 ms · kernels fp16 |
| [`lineart-coarse`](models/edges.md#lineart) | 96.9 ms · portable fp16 | 83.5 ms · portable fp16 | 71.0 ms · kernels fp16 |
| [`mlsd`](models/edges.md#mlsd) | 57.6 ms · portable fp16 | 40.6 ms · portable fp16 | 35.3 ms · kernels fp16 |
| [`pidinet`](models/edges.md#pidinet) | 104 ms · portable fp16 | 88.9 ms · kernels fp16 | 66.2 ms · kernels fp16 |
| [`teed`](models/edges.md#teed) | 23.0 ms · portable fp16 | 14.0 ms · portable fp16 | 10.9 ms · kernels fp16 |

#### Promptable segmentation, 1024x1024

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`clipseg`](models/promptable_segmentation.md#clipseg) | – | 37.7 ms · portable fp16 | 32.3 ms · portable fp16 | 3.37 ms · kernels fp16 | 1.95 ms · kernels fp16 | 3.00 ms · kernels fp16 | – | – | 16.7 ms · kernels fp16 |
| [`edgetam`](models/promptable_segmentation.md#edgetam) | 6.94 ms · kernels | 54.7 ms · portable fp16 | 34.4 ms · portable fp16 | – | – | – | – | – | 39.6 ms · kernels fp16 |
| [`efficientvit-sam-l0`](models/promptable_segmentation.md#efficientvit_sam) | – | 51.4 ms · portable fp32 | 44.8 ms · portable fp32 | 19.0 ms · portable fp16 | 2.81 ms · kernels fp16 | 5.46 ms · kernels fp16 | – | – | 44.9 ms · kernels fp16 |
| [`efficientvit-sam-l1`](models/promptable_segmentation.md#efficientvit_sam) | – | 75.2 ms · portable fp32 | 56.4 ms · portable fp32 | 6.73 ms · kernels fp16 | 3.16 ms · kernels fp16 | 6.27 ms · kernels fp16 | – | – | 51.1 ms · kernels fp16 |
| [`efficientvit-sam-l2`](models/promptable_segmentation.md#efficientvit_sam) | – | 91.2 ms · portable fp32 | 66.3 ms · portable fp32 | 8.00 ms · kernels fp16 | 20.6 ms · portable fp16 | 7.45 ms · kernels fp16 | – | – | 58.3 ms · kernels fp16 |
| [`efficientvit-sam-xl0`](models/promptable_segmentation.md#efficientvit_sam) | – | 167 ms · portable fp32 | 109 ms · portable fp32 | 12.9 ms · kernels fp16 | 5.71 ms · kernels fp16 | 15.6 ms · portable fp16 | – | – | 97.9 ms · kernels fp16 |
| [`efficientvit-sam-xl1`](models/promptable_segmentation.md#efficientvit_sam) | – | 259 ms · portable fp32 | 207 ms · portable fp32 | 20.1 ms · kernels fp16 | 8.41 ms · kernels fp16 | 17.7 ms · kernels fp16 | – | – | 177 ms · portable fp16 |
| [`insid3-vitl16`](models/promptable_segmentation.md#insid3) | – | 2510 ms · portable fp16 | 2286 ms · portable fp16 | 211 ms · kernels fp16 | 60.4 ms · kernels fp16 | 173 ms · kernels fp16 | – | – | 1153 ms · kernels fp16 |
| [`mobile-sam`](models/promptable_segmentation.md#mobile_sam) | – | 69.9 ms · portable fp16 | 56.7 ms · portable fp16 | – | 11.4 ms · portable fp16 | 10.2 ms · portable fp16 | – | – | 65.0 ms · kernels fp16 |
| [`sam-hq-vit-b`](models/promptable_segmentation.md#sam_hq) | – | 645 ms · portable fp32 | 351 ms · portable fp16 | 38.3 ms · kernels fp16 | 13.1 ms · kernels fp16 | 35.6 ms · kernels fp16 | – | – | 301 ms · portable fp16 |
| [`sam-hq-vit-h`](models/promptable_segmentation.md#sam_hq) | – | 2347 ms · portable fp16 | 1596 ms · portable fp16 | 199 ms · kernels fp16 | 56.7 ms · kernels fp16 | 169 ms · kernels fp16 | – | – | 854 ms · kernels fp16 |
| [`sam-hq-vit-l`](models/promptable_segmentation.md#sam_hq) | – | 1292 ms · portable fp16 | 868 ms · portable fp16 | 123 ms · portable fp16 | 34.7 ms · portable fp16 | 97.4 ms · portable fp16 | – | – | 461 ms · kernels fp16 |
| [`sam-vit-b`](models/promptable_segmentation.md#sam) | 37.0 ms · kernels fp16 | 600 ms · portable fp16 | 337 ms · portable fp16 | 40.7 ms · kernels fp16 | 15.7 ms · kernels fp16 | 35.1 ms · kernels fp16 | 19.2 ms · kernels fp16 | 10.3 ms · kernels fp16 | 185 ms · kernels fp16 |
| [`sam-vit-h`](models/promptable_segmentation.md#sam) | 143 ms · kernels fp16 | 2333 ms · portable fp16 | 1623 ms · portable fp16 | 189 ms · kernels fp16 | 59.1 ms · kernels fp16 | 168 ms · kernels fp16 | 61.3 ms · kernels fp16 | 35.1 ms · kernels fp16 | 836 ms · kernels fp16 |
| [`sam-vit-l`](models/promptable_segmentation.md#sam) | 81.5 ms · kernels fp16 | 1279 ms · portable fp16 | 860 ms · portable fp16 | 102 ms · kernels fp16 | 32.5 ms · kernels fp16 | 91.4 ms · kernels fp16 | 37.5 ms · kernels fp16 | 19.6 ms · kernels fp16 | 442 ms · kernels fp16 |
| [`sam2.1-hiera-base-plus`](models/promptable_segmentation.md#sam2) | – | 394 ms · portable fp16 | 230 ms · portable fp16 | 31.7 ms · kernels fp16 | 10.3 ms · kernels fp16 | 29.1 ms · kernels fp16 | 15.8 ms · portable fp16 | 7.78 ms · portable fp16 | 147 ms · kernels fp16 |
| [`sam2.1-hiera-large`](models/promptable_segmentation.md#sam2) | – | 544 ms · portable fp16 | 516 ms · portable fp16 | 65.8 ms · kernels fp16 | 21.4 ms · kernels fp16 | 59.3 ms · kernels fp16 | 27.1 ms · portable fp16 | 13.8 ms · portable fp16 | 315 ms · kernels fp16 |
| [`sam2.1-hiera-small`](models/promptable_segmentation.md#sam2) | 15.6 ms · kernels fp16 | 148 ms · portable fp16 | 133 ms · portable fp16 | 19.7 ms · kernels fp16 | 8.64 ms · kernels fp16 | 17.5 ms · kernels fp16 | – | 5.43 ms · portable fp16 | 89.2 ms · kernels fp16 |
| [`sam2.1-hiera-tiny`](models/promptable_segmentation.md#sam2) | 13.9 ms · kernels fp16 | 129 ms · portable fp16 | 114 ms · portable fp16 | 17.6 ms · kernels fp16 | 8.14 ms · kernels fp16 | 15.6 ms · kernels fp16 | 12.0 ms · portable fp16 | 5.11 ms · kernels fp16 | 78.3 ms · kernels fp16 |
| [`sam3`](models/promptable_segmentation.md#sam3) | – | 3620 ms · portable fp32 | 1572 ms · portable fp16 | 161 ms · kernels fp16 | 48.6 ms · kernels fp16 | 136 ms · kernels fp16 | 50.8 ms · kernels fp16 | 29.5 ms · kernels fp16 | 749 ms · kernels fp16 |
| [`sam3.1`](models/promptable_segmentation.md#sam3) | – | 3803 ms · portable fp16 | 1539 ms · portable fp16 | – | – | – | – | – | 751 ms · kernels fp16 |

#### Detection, 800x1344

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`deepforest-bird`](models/detection.md#deepforest) | – | 154 ms · portable fp32 | 136 ms · portable fp16 | – | – | – | – | – | – |
| [`deepforest-tree`](models/detection.md#deepforest) | – | 156 ms · portable fp32 | 142 ms · portable fp16 | – | – | – | – | – | – |
| [`deim-l-coco`](models/detection.md#dfine) | – | 71.0 ms · portable fp16 | 45.8 ms · portable fp16 | 7.65 ms · kernels fp16 | 4.31 ms · kernels fp16 | 7.52 ms · kernels fp16 | – | – | 33.2 ms · kernels fp16 |
| [`deim-m-coco`](models/detection.md#dfine) | – | 57.3 ms · portable fp16 | 30.4 ms · portable fp16 | 5.97 ms · kernels fp16 | 3.50 ms · kernels fp16 | 6.12 ms · kernels fp16 | – | – | 25.1 ms · kernels fp16 |
| [`deim-n-coco`](models/detection.md#dfine) | – | 22.9 ms · portable fp16 | 10.9 ms · portable fp16 | 3.19 ms · kernels fp16 | 2.29 ms · kernels fp16 | 3.41 ms · kernels fp16 | – | – | 9.90 ms · kernels fp16 |
| [`deim-s-coco`](models/detection.md#dfine) | – | 40.9 ms · portable fp16 | 18.0 ms · portable fp16 | 4.41 ms · kernels fp16 | 2.90 ms · kernels fp16 | 4.74 ms · kernels fp16 | – | – | 16.2 ms · kernels fp16 |
| [`deim-x-coco`](models/detection.md#dfine) | – | 97.7 ms · portable fp16 | 80.8 ms · portable fp16 | 11.4 ms · kernels fp16 | 5.47 ms · kernels fp16 | 10.7 ms · kernels fp16 | – | – | 71.6 ms · kernels fp16 |
| [`detr-r101-coco`](models/detection.md#detr) | 13.7 ms · kernels fp16 | 153 ms · portable fp16 | 119 ms · portable fp16 | 12.8 ms · kernels fp16 | 9.91 ms · kernels fp16 | 11.6 ms · kernels fp16 | 10.6 ms · kernels fp16 | 3.52 ms · kernels fp16 | 66.8 ms · kernels fp16 |
| [`detr-r50-coco`](models/detection.md#detr) | 9.93 ms · kernels fp16 | 105 ms · portable fp16 | 75.8 ms · portable fp16 | 11.8 ms · kernels fp16 | 8.21 ms · kernels fp16 | 8.64 ms · kernels fp16 | 8.82 ms · kernels fp16 | 3.14 ms · kernels fp16 | 42.3 ms · kernels fp16 |
| [`dfine-l-coco`](models/detection.md#dfine) | – | 71.0 ms · portable fp16 | 41.3 ms · portable fp16 | 9.47 ms · kernels fp16 | 5.16 ms · kernels fp16 | 9.48 ms · kernels fp16 | 9.36 ms · kernels fp16 | 4.23 ms · kernels fp16 | 63.3 ms · kernels fp16 |
| [`dfine-m-coco`](models/detection.md#dfine) | – | 56.6 ms · portable fp16 | 31.1 ms · portable fp16 | 6.01 ms · kernels fp16 | 3.50 ms · kernels fp16 | 6.19 ms · kernels fp16 | – | 3.30 ms · kernels fp16 | 24.9 ms · kernels fp16 |
| [`dfine-n-coco`](models/detection.md#dfine) | – | 25.2 ms · portable fp16 | 10.0 ms · portable fp16 | 3.45 ms · kernels fp16 | 2.41 ms · kernels fp16 | 3.68 ms · kernels fp16 | 4.06 ms · kernels fp16 | 1.89 ms · kernels fp16 | 9.82 ms · kernels fp16 |
| [`dfine-s-coco`](models/detection.md#dfine) | – | 41.0 ms · portable fp16 | 17.0 ms · portable fp16 | 4.53 ms · kernels fp16 | 2.91 ms · kernels fp16 | 4.72 ms · kernels fp16 | – | 2.37 ms · kernels fp16 | 16.3 ms · kernels fp16 |
| [`dfine-x-coco`](models/detection.md#dfine) | – | 101 ms · portable fp16 | 71.3 ms · portable fp16 | 14.8 ms · kernels fp16 | 6.81 ms · kernels fp16 | 14.4 ms · kernels fp16 | 13.1 ms · kernels fp16 | 6.05 ms · kernels fp16 | 52.0 ms · kernels fp16 |
| [`faster-rcnn-r50-fpn-3x-coco`](models/detection.md#rcnn) | 19.5 ms · kernels fp16 | 192 ms · portable fp16 | 148 ms · portable fp16 | 19.6 ms · kernels fp16 | 10.6 ms · kernels fp16 | 18.1 ms · kernels fp16 | 13.0 ms · kernels fp16 | 5.86 ms · kernels fp16 | 122 ms · kernels fp16 |
| [`grounding-dino-base`](models/detection.md#grounding_dino) | – | 1075 ms · portable fp32 | 611 ms · portable fp16 | 130 ms · kernels fp16 | 48.5 ms · kernels fp16 | 105 ms · kernels fp16 | – | – | 428 ms · kernels fp16 |
| [`grounding-dino-tiny`](models/detection.md#grounding_dino) | – | 846 ms · portable fp32 | 391 ms · portable fp16 | 104 ms · kernels fp16 | 40.2 ms · kernels fp16 | 84.2 ms · kernels fp16 | – | – | 311 ms · kernels fp16 |
| [`llmdet-base`](models/detection.md#grounding_dino) | – | 1088 ms · portable fp32 | 631 ms · portable fp16 | – | – | – | – | – | 428 ms · kernels fp16 |
| [`llmdet-large`](models/detection.md#grounding_dino) | – | 4100 ms · portable fp32 | 1666 ms · portable fp16 | – | – | – | – | – | 1251 ms · kernels fp16 |
| [`llmdet-tiny`](models/detection.md#grounding_dino) | – | 885 ms · portable fp32 | 388 ms · portable fp16 | – | – | – | – | – | 310 ms · kernels fp16 |
| [`lw-detr-large-coco`](models/detection.md#lwdetr) | – | 72.7 ms · portable fp16 | 60.4 ms · portable fp16 | 6.25 ms · kernels fp16 | 2.98 ms · kernels fp16 | 6.31 ms · kernels fp16 | – | – | 43.9 ms · kernels fp16 |
| [`lw-detr-medium-coco`](models/detection.md#lwdetr) | – | 47.2 ms · portable fp16 | 43.7 ms · portable fp16 | 3.98 ms · kernels fp16 | 2.18 ms · kernels fp16 | 4.14 ms · kernels fp16 | – | – | 29.2 ms · kernels fp16 |
| [`lw-detr-small-coco`](models/detection.md#lwdetr) | – | 54.7 ms · portable fp16 | 31.6 ms · portable fp16 | 2.79 ms · kernels fp16 | 1.81 ms · kernels fp16 | 2.99 ms · kernels fp16 | – | – | 20.7 ms · kernels fp16 |
| [`lw-detr-tiny-coco`](models/detection.md#lwdetr) | – | 41.2 ms · portable fp16 | 23.4 ms · portable fp16 | 12.4 ms · portable fp16 | 1.52 ms · kernels fp16 | 7.75 ms · portable fp16 | – | – | 15.9 ms · kernels fp16 |
| [`lw-detr-xlarge-coco`](models/detection.md#lwdetr) | – | 130 ms · portable fp16 | 105 ms · portable fp16 | 12.0 ms · kernels fp16 | 12.6 ms · portable fp16 | 11.5 ms · kernels fp16 | – | – | 74.2 ms · kernels fp16 |
| [`mask-rcnn-r50-fpn-3x-coco`](models/detection.md#rcnn) | 21.0 ms · kernels fp16 | 203 ms · portable fp16 | 157 ms · portable fp16 | 22.1 ms · kernels fp16 | 11.8 ms · kernels fp16 | 20.1 ms · kernels fp16 | 14.7 ms · kernels fp16 | 6.55 ms · kernels fp16 | 123 ms · kernels fp16 |
| [`mm-grounding-dino-base`](models/detection.md#grounding_dino) | – | 1273 ms · portable fp32 | 627 ms · portable fp16 | 131 ms · kernels fp16 | 51.1 ms · kernels fp16 | 106 ms · kernels fp16 | – | – | 427 ms · kernels fp16 |
| [`mm-grounding-dino-large`](models/detection.md#grounding_dino) | – | 4110 ms · portable fp32 | 1660 ms · portable fp16 | – | – | – | – | – | 1251 ms · kernels fp16 |
| [`mm-grounding-dino-tiny`](models/detection.md#grounding_dino) | – | 1104 ms · portable fp32 | 384 ms · portable fp16 | 104 ms · kernels fp16 | 42.7 ms · kernels fp16 | 84.4 ms · kernels fp16 | – | – | 310 ms · kernels fp16 |
| [`owlv2-b16`](models/detection.md#owlv2) | – | 394 ms · portable fp32 | 287 ms · portable fp16 | 30.2 ms · portable fp16 | 8.97 ms · portable fp16 | 27.0 ms · portable fp16 | – | – | 159 ms · kernels fp16 |
| [`owlv2-l14`](models/detection.md#owlv2) | – | 2047 ms · portable fp32 | 1472 ms · portable fp16 | 150 ms · portable fp16 | 45.6 ms · portable fp16 | 119 ms · portable fp16 | – | – | 699 ms · kernels fp16 |
| [`rf-detr-l-coco`](models/detection.md#rfdetr) | – | 75.5 ms · portable fp16 | 54.0 ms · portable fp16 | 5.20 ms · kernels fp16 | 2.79 ms · kernels fp16 | 4.97 ms · kernels fp16 | – | – | 29.4 ms · kernels fp16 |
| [`rf-detr-m-coco`](models/detection.md#rfdetr) | – | 55.5 ms · portable fp16 | 31.9 ms · portable fp16 | 4.12 ms · kernels fp16 | 2.28 ms · kernels fp16 | 3.56 ms · kernels fp16 | – | – | 22.5 ms · kernels fp16 |
| [`rf-detr-n-coco`](models/detection.md#rfdetr) | – | 30.3 ms · portable fp16 | 16.5 ms · portable fp16 | 2.51 ms · kernels fp16 | 1.68 ms · kernels fp16 | 2.31 ms · kernels fp16 | – | – | 11.3 ms · kernels fp16 |
| [`rf-detr-s-coco`](models/detection.md#rfdetr) | – | 44.9 ms · portable fp16 | 25.4 ms · portable fp16 | 3.23 ms · kernels fp16 | 2.03 ms · kernels fp16 | 3.14 ms · kernels fp16 | – | – | 17.1 ms · kernels fp16 |
| [`rf-detr-seg-2xl-coco`](models/detection.md#rfdetr) | – | 184 ms · portable fp16 | 135 ms · portable fp16 | 30.3 ms · portable fp16 | 5.62 ms · kernels fp16 | 15.6 ms · kernels fp16 | – | – | 94.2 ms · kernels fp16 |
| [`rf-detr-seg-l-coco`](models/detection.md#rfdetr) | – | 89.2 ms · portable fp32 | 52.9 ms · portable fp16 | 6.78 ms · kernels fp16 | 3.14 ms · kernels fp16 | 6.60 ms · kernels fp16 | – | – | 36.5 ms · kernels fp16 |
| [`rf-detr-seg-m-coco`](models/detection.md#rfdetr) | – | 64.7 ms · portable fp16 | 40.3 ms · portable fp16 | 5.52 ms · kernels fp16 | 2.80 ms · kernels fp16 | 5.10 ms · kernels fp16 | – | – | 29.9 ms · kernels fp16 |
| [`rf-detr-seg-n-coco`](models/detection.md#rfdetr) | – | 41.8 ms · portable fp16 | 23.6 ms · portable fp16 | 3.42 ms · kernels fp16 | 2.17 ms · kernels fp16 | 3.16 ms · kernels fp16 | – | – | 16.2 ms · kernels fp16 |
| [`rf-detr-seg-s-coco`](models/detection.md#rfdetr) | – | 50.1 ms · portable fp16 | 31.0 ms · portable fp16 | 4.11 ms · kernels fp16 | 2.42 ms · kernels fp16 | 3.83 ms · kernels fp16 | – | – | 21.3 ms · kernels fp16 |
| [`rf-detr-seg-xl-coco`](models/detection.md#rfdetr) | – | 124 ms · portable fp16 | 86.6 ms · portable fp16 | 11.2 ms · kernels fp16 | 4.17 ms · kernels fp16 | 10.1 ms · kernels fp16 | – | – | 73.5 ms · kernels fp16 |
| [`rtdetrv2-l-coco`](models/detection.md#rtdetrv2) | – | 77.3 ms · portable fp16 | 50.4 ms · portable fp16 | 7.20 ms · kernels fp16 | 3.82 ms · kernels fp16 | 7.63 ms · kernels fp16 | 6.65 ms · kernels fp16 | 3.31 ms · kernels fp16 | 36.8 ms · kernels fp16 |
| [`rtdetrv2-m-coco`](models/detection.md#rtdetrv2) | – | 55.0 ms · portable fp16 | 37.8 ms · portable fp16 | 5.87 ms · kernels fp16 | 3.11 ms · kernels fp16 | 5.63 ms · kernels fp16 | – | 2.68 ms · kernels fp16 | 35.9 ms · kernels fp16 |
| [`rtdetrv2-ms-coco`](models/detection.md#rtdetrv2) | – | 62.7 ms · portable fp16 | 41.3 ms · portable fp16 | 5.72 ms · kernels fp16 | 3.06 ms · kernels fp16 | 6.07 ms · kernels fp16 | – | 2.57 ms · kernels fp16 | 30.7 ms · kernels fp16 |
| [`rtdetrv2-s-coco`](models/detection.md#rtdetrv2) | – | 44.0 ms · portable fp32 | 26.6 ms · portable fp16 | 4.56 ms · kernels fp16 | 2.76 ms · kernels fp16 | 4.88 ms · kernels fp16 | 4.74 ms · kernels fp16 | 2.21 ms · kernels fp16 | 29.5 ms · kernels fp16 |
| [`rtdetrv2-x-coco`](models/detection.md#rtdetrv2) | – | 109 ms · portable fp16 | 92.2 ms · portable fp16 | 10.1 ms · kernels fp16 | 4.89 ms · kernels fp16 | 10.4 ms · kernels fp16 | 8.11 ms · kernels fp16 | 4.07 ms · kernels fp16 | 57.9 ms · kernels fp16 |
| [`rtdetrv4-l-coco`](models/detection.md#dfine) | – | 71.0 ms · portable fp16 | 50.6 ms · portable fp16 | – | – | – | – | – | 33.5 ms · kernels fp16 |
| [`rtdetrv4-m-coco`](models/detection.md#dfine) | – | 57.6 ms · portable fp16 | 29.6 ms · portable fp16 | – | – | – | – | – | 25.3 ms · kernels fp16 |
| [`rtdetrv4-s-coco`](models/detection.md#dfine) | – | 40.9 ms · portable fp16 | 17.4 ms · portable fp16 | – | – | – | – | – | 16.2 ms · kernels fp16 |
| [`rtdetrv4-x-coco`](models/detection.md#dfine) | – | 98.1 ms · portable fp16 | 74.8 ms · portable fp16 | – | – | – | – | – | 53.0 ms · kernels fp16 |
| [`rtmdet-l-coco`](models/detection.md#rtmdet) | – | 75.8 ms · portable fp16 | 67.0 ms · portable fp16 | 6.82 ms · kernels fp16 | 3.64 ms · kernels fp16 | 6.46 ms · kernels fp16 | – | – | 41.9 ms · kernels fp16 |
| [`rtmdet-m-coco`](models/detection.md#rtmdet) | – | 51.4 ms · portable fp16 | 48.6 ms · portable fp16 | 5.02 ms · kernels fp16 | 3.01 ms · kernels fp16 | 4.77 ms · kernels fp16 | – | – | 28.5 ms · kernels fp16 |
| [`rtmdet-m-person`](models/detection.md#rtmdet) | – | 48.8 ms · portable fp16 | 43.7 ms · portable fp16 | 4.49 ms · kernels fp16 | 2.56 ms · kernels fp16 | 4.37 ms · kernels fp16 | – | – | 26.9 ms · kernels fp16 |
| [`rtmdet-nano-person`](models/detection.md#rtmdet) | – | 14.3 ms · portable fp16 | 6.29 ms · portable fp32 | 2.37 ms · kernels fp16 | 1.79 ms · kernels fp16 | 2.11 ms · kernels fp16 | – | – | 6.07 ms · kernels fp16 |
| [`rtmdet-s-coco`](models/detection.md#rtmdet) | – | 31.0 ms · portable fp16 | 25.1 ms · portable fp16 | 3.24 ms · kernels fp16 | 2.25 ms · kernels fp16 | 3.08 ms · kernels fp16 | – | – | 15.8 ms · kernels fp16 |
| [`rtmdet-tiny-coco`](models/detection.md#rtmdet) | – | 24.5 ms · portable fp16 | 23.1 ms · portable fp16 | 9.93 ms · portable fp16 | 7.08 ms · portable fp16 | 5.71 ms · portable fp16 | – | – | 14.9 ms · kernels fp16 |
| [`rtmdet-x-coco`](models/detection.md#rtmdet) | – | 115 ms · portable fp16 | 118 ms · portable fp16 | 12.1 ms · kernels fp16 | 5.04 ms · kernels fp16 | 10.4 ms · kernels fp16 | – | – | 73.5 ms · kernels fp16 |
| [`tatr-detection`](models/detection.md#table_transformer) | – | 29.4 ms · portable fp16 | 28.9 ms · portable fp16 | – | – | – | – | – | – |
| [`tatr-structure`](models/detection.md#table_transformer) | – | 38.4 ms · portable fp16 | 39.5 ms · portable fp16 | – | – | – | – | – | – |
| [`tatr-structure-v1.1`](models/detection.md#table_transformer) | – | 38.3 ms · portable fp16 | 39.5 ms · portable fp16 | – | – | – | – | – | – |
| [`yolox-l`](models/detection.md#yolox) | – | 79.4 ms · portable fp16 | 53.9 ms · kernels fp16 | 5.80 ms · kernels fp16 | 3.25 ms · kernels fp16 | 5.96 ms · kernels fp16 | – | – | 38.5 ms · kernels fp16 |
| [`yolox-m`](models/detection.md#yolox) | – | 44.7 ms · portable fp32 | 34.4 ms · kernels fp16 | 7.74 ms · portable fp16 | 7.97 ms · portable fp16 | 5.76 ms · portable fp16 | – | – | 23.6 ms · kernels fp16 |
| [`yolox-s`](models/detection.md#yolox) | – | 33.4 ms · portable fp32 | 16.1 ms · kernels fp16 | 2.56 ms · kernels fp16 | 1.98 ms · kernels fp16 | 2.81 ms · kernels fp16 | – | – | 13.8 ms · kernels fp16 |
| [`yolox-tiny`](models/detection.md#yolox) | – | 20.1 ms · portable fp16 | 9.10 ms · kernels fp16 | 8.79 ms · portable fp16 | 6.70 ms · portable fp16 | 4.99 ms · portable fp16 | – | – | 7.87 ms · kernels fp16 |
| [`yolox-x`](models/detection.md#yolox) | – | 123 ms · portable fp16 | 93.9 ms · kernels fp16 | 10.9 ms · kernels fp16 | 4.64 ms · kernels fp16 | 10.3 ms · portable fp16 | – | – | 64.3 ms · kernels fp16 |

#### Ocr, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`ppocrv5-mobile`](models/ocr.md#ppocrv5) | 550 ms · portable fp16 | 229 ms · portable fp16 | 109 ms · kernels fp16 | 57.4 ms · kernels fp16 | 99.8 ms · kernels fp16 | 259 ms · kernels fp16 |
| [`ppocrv5-server`](models/ocr.md#ppocrv5) | 1668 ms · portable fp16 | 1234 ms · portable fp16 | 254 ms · portable fp16 | 89.1 ms · portable fp16 | 217 ms · kernels fp16 | 728 ms · kernels fp16 |
| [`ppocrv6-medium`](models/ocr.md#ppocrv6) | 1385 ms · portable fp16 | 879 ms · portable fp16 | – | – | – | 665 ms · kernels fp16 |
| [`ppocrv6-small`](models/ocr.md#ppocrv6) | 546 ms · portable fp16 | 273 ms · portable fp16 | – | – | – | 259 ms · kernels fp16 |
| [`ppocrv6-tiny`](models/ocr.md#ppocrv6) | 288 ms · portable fp16 | 111 ms · portable fp16 | – | – | – | 109 ms · kernels fp16 |

#### Vision language, 480x640

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) |
|---|---|---|
| [`florence-2-base`](models/vision_language.md#florence2) | 361 ms · portable fp16 | 236 ms · portable fp16 |

#### Pose, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`dwpose-l`](models/pose.md#rtmpose) | 76.3 ms · portable fp16 | 62.7 ms · portable fp16 | 6.35 ms · kernels fp16 | 2.89 ms · kernels fp16 | 6.21 ms · kernels fp16 | 41.5 ms · kernels fp16 |
| [`dwpose-l-384`](models/pose.md#rtmpose) | 155 ms · kernels fp32 | 121 ms · portable fp16 | 12.9 ms · kernels fp16 | 4.50 ms · kernels fp16 | 12.2 ms · kernels fp16 | 87.3 ms · kernels fp16 |
| [`dwpose-m`](models/pose.md#rtmpose) | 49.8 ms · kernels fp32 | 42.1 ms · portable fp16 | 4.68 ms · kernels fp16 | 2.38 ms · kernels fp16 | 4.63 ms · kernels fp16 | 29.1 ms · kernels fp16 |
| [`dwpose-s`](models/pose.md#rtmpose) | 33.3 ms · portable fp16 | 24.8 ms · portable fp16 | 2.87 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.63 ms · kernels fp16 | 16.1 ms · kernels fp16 |
| [`dwpose-t`](models/pose.md#rtmpose) | 23.2 ms · kernels fp32 | 20.4 ms · portable fp16 | 2.73 ms · kernels fp16 | 1.69 ms · kernels fp16 | 2.44 ms · kernels fp16 | 15.4 ms · kernels fp16 |
| [`hrnet-w32`](models/pose.md#hrnet) | 122 ms · portable fp16 | 94.0 ms · portable fp16 | 10.9 ms · kernels fp16 | 5.06 ms · kernels fp16 | 11.2 ms · kernels fp16 | 59.7 ms · kernels fp16 |
| [`hrnet-w32-384`](models/pose.md#hrnet) | 217 ms · portable fp16 | 188 ms · portable fp16 | 23.6 ms · kernels fp16 | 8.23 ms · kernels fp16 | 21.9 ms · kernels fp16 | 130 ms · kernels fp16 |
| [`hrnet-w48`](models/pose.md#hrnet) | 198 ms · portable fp16 | 170 ms · portable fp16 | 21.0 ms · kernels fp16 | 8.12 ms · kernels fp16 | 20.2 ms · kernels fp16 | 104 ms · kernels fp16 |
| [`hrnet-w48-384`](models/pose.md#hrnet) | 369 ms · portable fp16 | 345 ms · portable fp16 | 46.6 ms · kernels fp16 | 15.6 ms · kernels fp16 | 41.7 ms · kernels fp16 | 224 ms · kernels fp16 |
| [`retinaface-mobilenet0.25`](models/pose.md#retinaface) | 14.3 ms · portable fp16 | 13.4 ms · portable fp16 | 2.50 ms · kernels fp16 | 1.15 ms · kernels fp16 | 2.50 ms · kernels fp16 | 15.9 ms · kernels fp16 |
| [`retinaface-resnet50`](models/pose.md#retinaface) | 150 ms · portable fp16 | 131 ms · portable fp16 | 28.2 ms · portable fp16 | 7.15 ms · portable fp16 | 13.1 ms · kernels fp16 | 79.1 ms · kernels fp16 |
| [`rf-detr-keypoint-preview`](models/pose.md#rfdetr_keypoint) | 148 ms · portable fp32 | 62.4 ms · portable fp16 | 7.97 ms · kernels fp16 | 3.98 ms · kernels fp16 | 8.04 ms · kernels fp16 | 46.1 ms · kernels fp16 |
| [`rtmo-l`](models/pose.md#rtmo) | 61.9 ms · portable fp16 | 62.5 ms · portable fp16 | 13.5 ms · portable fp16 | 10.8 ms · portable fp16 | 9.85 ms · portable fp16 | 39.6 ms · kernels fp16 |
| [`rtmo-m`](models/pose.md#rtmo) | 43.9 ms · portable fp16 | 41.8 ms · portable fp16 | 12.8 ms · portable fp16 | 10.1 ms · portable fp16 | – | 34.4 ms · kernels fp16 |
| [`rtmo-s`](models/pose.md#rtmo) | 31.0 ms · portable fp16 | 26.4 ms · portable fp16 | 3.83 ms · kernels fp16 | 8.59 ms · portable fp16 | 3.49 ms · kernels fp16 | 16.2 ms · kernels fp16 |
| [`rtmo-t`](models/pose.md#rtmo) | 19.9 ms · portable fp16 | 15.7 ms · portable fp16 | 12.0 ms · portable fp16 | 8.11 ms · portable fp16 | 6.36 ms · portable fp16 | – |
| [`rtmpose-l`](models/pose.md#rtmpose) | 70.0 ms · portable fp16 | 56.3 ms · portable fp16 | 5.75 ms · kernels fp16 | 2.77 ms · kernels fp16 | 5.71 ms · kernels fp16 | 39.1 ms · kernels fp16 |
| [`rtmpose-l-384`](models/pose.md#rtmpose) | 136 ms · portable fp16 | 103 ms · portable fp16 | 11.8 ms · kernels fp16 | 4.25 ms · kernels fp16 | 11.3 ms · kernels fp16 | 81.7 ms · kernels fp16 |
| [`rtmpose-l-halpe26`](models/pose.md#rtmpose) | 83.7 ms · portable fp16 | 54.1 ms · portable fp16 | 5.66 ms · kernels fp16 | 2.80 ms · kernels fp16 | 5.74 ms · kernels fp16 | 39.2 ms · kernels fp16 |
| [`rtmpose-l-halpe26-384`](models/pose.md#rtmpose) | 160 ms · portable fp16 | 103 ms · portable fp16 | 11.7 ms · kernels fp16 | 9.39 ms · portable fp16 | 11.4 ms · kernels fp16 | 81.7 ms · kernels fp16 |
| [`rtmpose-m`](models/pose.md#rtmpose) | 45.6 ms · kernels fp32 | 35.9 ms · portable fp16 | 4.20 ms · kernels fp16 | 2.28 ms · kernels fp16 | 4.28 ms · kernels fp16 | 27.0 ms · kernels fp16 |
| [`rtmpose-m-384`](models/pose.md#rtmpose) | 83.9 ms · kernels fp32 | 67.7 ms · portable fp16 | 8.73 ms · kernels fp16 | 3.41 ms · kernels fp16 | 8.49 ms · kernels fp16 | 55.4 ms · kernels fp16 |
| [`rtmpose-m-ap10k`](models/pose.md#rtmpose) | 65.8 ms · portable fp16 | 43.1 ms · portable fp16 | 5.09 ms · kernels fp16 | 2.66 ms · kernels fp16 | 5.20 ms · kernels fp16 | 34.0 ms · kernels fp16 |
| [`rtmpose-m-face6`](models/pose.md#rtmpose) | 58.3 ms · kernels fp32 | 50.0 ms · portable fp16 | 9.37 ms · portable fp16 | 2.63 ms · kernels fp16 | 8.24 ms · portable fp16 | 37.5 ms · kernels fp16 |
| [`rtmpose-m-halpe26`](models/pose.md#rtmpose) | 54.4 ms · kernels fp32 | 34.8 ms · portable fp16 | 4.20 ms · kernels fp16 | 2.31 ms · kernels fp16 | 4.27 ms · kernels fp16 | 27.0 ms · kernels fp16 |
| [`rtmpose-m-halpe26-384`](models/pose.md#rtmpose) | 100 ms · kernels fp32 | 67.9 ms · portable fp16 | 8.78 ms · kernels fp16 | 7.45 ms · portable fp16 | 8.52 ms · kernels fp16 | 85.9 ms · portable fp16 |
| [`rtmpose-m-hand5`](models/pose.md#rtmpose) | 52.6 ms · kernels fp32 | 44.0 ms · portable fp16 | 5.07 ms · kernels fp16 | 2.57 ms · kernels fp16 | 7.72 ms · portable fp16 | 34.1 ms · kernels fp16 |
| [`rtmpose-s`](models/pose.md#rtmpose) | 27.2 ms · kernels fp32 | 18.5 ms · portable fp16 | 2.62 ms · kernels fp16 | 1.64 ms · kernels fp16 | 2.33 ms · kernels fp16 | 14.0 ms · kernels fp16 |
| [`rtmpose-s-face6`](models/pose.md#rtmpose) | 32.8 ms · kernels fp32 | 27.3 ms · portable fp16 | 3.24 ms · kernels fp16 | 1.85 ms · kernels fp16 | 3.04 ms · kernels fp16 | 19.9 ms · kernels fp16 |
| [`rtmpose-s-halpe26`](models/pose.md#rtmpose) | 26.9 ms · kernels fp32 | 19.0 ms · portable fp16 | 2.55 ms · kernels fp16 | 1.65 ms · kernels fp16 | 2.38 ms · kernels fp16 | 14.3 ms · kernels fp16 |
| [`rtmpose-t`](models/pose.md#rtmpose) | 20.9 ms · kernels fp32 | 16.1 ms · portable fp16 | 7.63 ms · portable fp16 | 5.65 ms · portable fp16 | 4.49 ms · portable fp16 | 13.5 ms · kernels fp16 |
| [`rtmpose-t-face6`](models/pose.md#rtmpose) | 26.5 ms · kernels fp32 | 20.4 ms · portable fp16 | 2.95 ms · kernels fp16 | 1.77 ms · kernels fp16 | 2.77 ms · kernels fp16 | 18.7 ms · kernels fp16 |
| [`rtmpose-t-halpe26`](models/pose.md#rtmpose) | 21.7 ms · kernels fp32 | 16.1 ms · portable fp16 | 2.50 ms · kernels fp16 | 1.59 ms · kernels fp16 | 2.22 ms · kernels fp16 | 13.7 ms · kernels fp16 |
| [`rtmpose-x-halpe26-384`](models/pose.md#rtmpose) | 219 ms · portable fp16 | 165 ms · portable fp16 | 23.5 ms · kernels fp16 | 9.57 ms · portable fp16 | 20.4 ms · kernels fp16 | 201 ms · portable fp16 |
| [`rtmw-l`](models/pose.md#rtmpose) | 125 ms · portable fp16 | 108 ms · portable fp16 | 9.90 ms · kernels fp16 | 4.32 ms · kernels fp16 | 14.7 ms · portable fp16 | 64.2 ms · kernels fp16 |
| [`rtmw-l-384`](models/pose.md#rtmpose) | 259 ms · portable fp16 | 228 ms · portable fp16 | 20.2 ms · kernels fp16 | 6.98 ms · kernels fp16 | 18.4 ms · kernels fp16 | 138 ms · kernels fp16 |
| [`rtmw-m`](models/pose.md#rtmpose) | 90.0 ms · portable fp16 | 74.4 ms · portable fp16 | 7.47 ms · kernels fp16 | 3.48 ms · kernels fp16 | 6.98 ms · kernels fp16 | 43.8 ms · kernels fp16 |
| [`rtmw-x`](models/pose.md#rtmpose) | 191 ms · portable fp16 | 181 ms · portable fp16 | 17.1 ms · kernels fp16 | 6.25 ms · kernels fp16 | 14.7 ms · kernels fp16 | 167 ms · portable fp16 |
| [`rtmw-x-384`](models/pose.md#rtmpose) | 363 ms · portable fp16 | 319 ms · portable fp16 | 40.1 ms · kernels fp16 | 12.3 ms · kernels fp16 | 34.5 ms · kernels fp16 | 230 ms · kernels fp16 |
| [`vitpose-base`](models/pose.md#vitpose) | 172 ms · kernels fp16 | 151 ms · portable fp16 | 17.3 ms · kernels fp16 | 6.39 ms · portable fp16 | 14.3 ms · kernels fp16 | 86.6 ms · kernels fp16 |
| [`vitpose-base-simple`](models/pose.md#vitpose) | 160 ms · kernels fp16 | 151 ms · portable fp16 | 18.0 ms · kernels fp16 | 6.38 ms · portable fp16 | 14.6 ms · kernels fp16 | 79.6 ms · kernels fp16 |
| [`vitpose-plus-base`](models/pose.md#vitpose) | 174 ms · kernels fp16 | 151 ms · portable fp16 | 17.7 ms · kernels fp16 | 6.40 ms · portable fp16 | 14.2 ms · kernels fp16 | 85.0 ms · kernels fp16 |
| [`vitpose-plus-huge`](models/pose.md#vitpose) | 1158 ms · portable fp16 | 899 ms · portable fp16 | 91.1 ms · kernels fp16 | 30.1 ms · kernels fp16 | 82.1 ms · kernels fp16 | 450 ms · kernels fp16 |
| [`vitpose-plus-large`](models/pose.md#vitpose) | 526 ms · kernels fp16 | 455 ms · portable fp16 | 46.2 ms · kernels fp16 | 16.6 ms · kernels fp16 | 40.4 ms · kernels fp16 | 244 ms · kernels fp16 |
| [`vitpose-plus-small`](models/pose.md#vitpose) | 58.3 ms · kernels fp16 | 64.9 ms · portable fp16 | 7.62 ms · kernels fp16 | 3.57 ms · kernels fp16 | 7.38 ms · kernels fp16 | 38.0 ms · kernels fp16 |
| [`yunet-n`](models/pose.md#yunet) | 21.6 ms · portable fp16 | 13.2 ms · portable fp16 | 2.36 ms · kernels fp16 | 0.986 ms · kernels fp16 | 2.01 ms · kernels fp16 | 14.6 ms · kernels fp16 |
| [`yunet-s`](models/pose.md#yunet) | 19.4 ms · portable fp16 | 11.8 ms · portable fp16 | 1.92 ms · kernels fp16 | 0.921 ms · kernels fp16 | 1.84 ms · kernels fp16 | 12.1 ms · kernels fp16 |

#### Features, 224x224

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | NVIDIA A100-SXM4-40GB | NVIDIA RTX PRO 6000 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|---|---|
| [`bioclip`](models/features.md#bioclip) | – | 15.4 ms · portable fp16 | 14.3 ms · portable fp16 | – | – | – | – | – | 8.16 ms · kernels fp16 |
| [`bioclip-2`](models/features.md#bioclip) | – | 56.1 ms · portable fp16 | 55.1 ms · portable fp16 | – | – | – | – | – | 32.3 ms · kernels fp16 |
| [`c-radio-v3-b`](models/features.md#c_radio) | – | 18.5 ms · portable fp16 | 14.6 ms · portable fp16 | 1.83 ms · kernels fp16 | 1.14 ms · kernels fp16 | 1.57 ms · kernels fp16 | – | – | 8.48 ms · kernels fp16 |
| [`c-radio-v3-g`](models/features.md#c_radio) | – | 155 ms · portable fp16 | 160 ms · portable fp16 | 17.4 ms · portable fp16 | 5.56 ms · kernels fp16 | 13.0 ms · kernels fp16 | – | – | 71.0 ms · kernels fp16 |
| [`c-radio-v3-h`](models/features.md#c_radio) | – | 85.2 ms · portable fp16 | 88.0 ms · portable fp16 | 13.2 ms · portable fp16 | 3.62 ms · kernels fp16 | 8.80 ms · kernels fp16 | – | – | 43.5 ms · portable fp16 |
| [`c-radio-v3-l`](models/features.md#c_radio) | – | 50.1 ms · portable fp16 | 48.9 ms · portable fp16 | 5.08 ms · kernels fp16 | 2.28 ms · kernels fp16 | 3.67 ms · kernels fp16 | – | – | 22.9 ms · kernels fp16 |
| [`c-radio-v4-h`](models/features.md#c_radio) | – | 86.2 ms · portable fp16 | 88.1 ms · portable fp16 | 10.9 ms · kernels fp16 | 3.62 ms · kernels fp16 | 8.85 ms · kernels fp16 | – | – | 45.5 ms · portable fp16 |
| [`c-radio-v4-so400m`](models/features.md#c_radio) | – | 58.1 ms · portable fp16 | 61.8 ms · portable fp16 | 6.91 ms · kernels fp16 | 2.69 ms · kernels fp16 | 5.86 ms · kernels fp16 | – | – | 33.3 ms · portable fp16 |
| [`clip-b16-laion2b`](models/features.md#clip) | – | 15.5 ms · portable fp16 | 15.1 ms · portable fp16 | 1.83 ms · kernels fp16 | 1.13 ms · kernels fp16 | 1.48 ms · kernels fp16 | – | – | 8.35 ms · kernels fp16 |
| [`clip-b16-openai`](models/features.md#clip) | – | 15.9 ms · portable fp16 | 14.4 ms · portable fp16 | 1.81 ms · kernels fp16 | 1.13 ms · kernels fp16 | 1.48 ms · kernels fp16 | – | – | 8.29 ms · kernels fp16 |
| [`clip-h14-378-dfn5b`](models/features.md#clip) | – | 111 ms · portable fp16 | 110 ms · portable fp16 | 12.0 ms · kernels fp16 | 3.99 ms · kernels fp16 | 12.5 ms · portable fp16 | – | – | 55.8 ms · kernels fp16 |
| [`clip-h14-dfn5b`](models/features.md#clip) | – | 110 ms · portable fp16 | 107 ms · portable fp16 | 13.8 ms · portable fp16 | 3.98 ms · kernels fp16 | 11.2 ms · kernels fp16 | – | – | 55.3 ms · kernels fp16 |
| [`clip-h14-laion2b`](models/features.md#clip) | – | 102 ms · portable fp16 | 107 ms · portable fp16 | 12.1 ms · portable fp16 | 3.99 ms · kernels fp16 | 11.3 ms · kernels fp16 | – | – | 55.5 ms · kernels fp16 |
| [`clip-l14-336-openai`](models/features.md#clip) | – | 61.6 ms · portable fp16 | 56.8 ms · portable fp16 | 6.43 ms · kernels fp16 | 2.56 ms · kernels fp16 | 5.54 ms · kernels fp16 | – | – | 29.1 ms · kernels fp16 |
| [`clip-l14-datacompxl`](models/features.md#clip) | – | 56.0 ms · portable fp16 | 55.2 ms · portable fp16 | 6.50 ms · kernels fp16 | 2.55 ms · kernels fp16 | 5.44 ms · kernels fp16 | – | – | 31.9 ms · kernels fp16 |
| [`clip-l14-dfn2b`](models/features.md#clip) | – | 58.7 ms · portable fp16 | 58.9 ms · portable fp16 | 6.54 ms · kernels fp16 | 2.56 ms · kernels fp16 | 5.57 ms · kernels fp16 | – | – | 33.1 ms · kernels fp16 |
| [`clip-l14-laion2b`](models/features.md#clip) | – | 57.8 ms · portable fp16 | 57.2 ms · portable fp16 | 6.50 ms · kernels fp16 | 2.56 ms · kernels fp16 | 5.46 ms · portable fp16 | – | – | 30.1 ms · kernels fp16 |
| [`clip-l14-openai`](models/features.md#clip) | – | 59.4 ms · portable fp16 | 55.7 ms · portable fp16 | 6.43 ms · kernels fp16 | 2.54 ms · kernels fp16 | 5.49 ms · kernels fp16 | – | – | 30.0 ms · kernels fp16 |
| [`convnext_base.fb_in22k`](models/features.md#convnext_features) | – | 25.0 ms · portable fp16 | 14.9 ms · portable fp16 | 2.65 ms · kernels fp16 | 1.61 ms · kernels fp16 | 5.66 ms · portable fp16 | – | – | 10.6 ms · kernels fp16 |
| [`convnext_large.fb_in22k`](models/features.md#convnext_features) | – | 38.1 ms · portable fp16 | 27.0 ms · portable fp16 | 4.13 ms · kernels fp16 | 2.27 ms · kernels fp16 | 3.40 ms · kernels fp16 | – | – | 20.1 ms · kernels fp16 |
| [`convnext_small.fb_in22k`](models/features.md#convnext_features) | – | 18.7 ms · portable fp16 | 10.6 ms · portable fp16 | 2.16 ms · kernels fp16 | 1.42 ms · kernels fp16 | 1.94 ms · kernels fp16 | – | – | 8.49 ms · kernels fp16 |
| [`convnext_tiny.fb_in22k`](models/features.md#convnext_features) | – | 12.1 ms · portable fp16 | 6.91 ms · portable fp16 | 1.46 ms · kernels fp16 | 0.912 ms · kernels fp16 | 1.22 ms · kernels fp16 | – | – | 5.36 ms · kernels fp16 |
| [`dinov2-vitb14`](models/features.md#dinov2) | – | 21.9 ms · portable fp16 | 18.0 ms · portable fp16 | 2.09 ms · kernels fp16 | 1.18 ms · kernels fp16 | 1.70 ms · kernels fp16 | – | 0.985 ms · kernels fp16 | 10.7 ms · kernels fp16 |
| [`dinov2-vitb14-reg`](models/features.md#dinov2) | – | 46.4 ms · portable fp16 | 18.0 ms · portable fp16 | 2.08 ms · kernels fp16 | 1.18 ms · kernels fp16 | 1.71 ms · kernels fp16 | – | 0.987 ms · kernels fp16 | 10.6 ms · kernels fp16 |
| [`dinov2-vitg14`](models/features.md#dinov2) | – | 218 ms · portable fp16 | 197 ms · portable fp16 | 22.4 ms · kernels fp16 | 6.66 ms · kernels fp16 | 18.0 ms · kernels fp16 | 9.51 ms · kernels fp16 | 4.95 ms · kernels fp16 | 109 ms · kernels fp16 |
| [`dinov2-vitg14-reg`](models/features.md#dinov2) | 13.0 ms · kernels fp16 | 261 ms · portable fp16 | 190 ms · portable fp16 | 23.4 ms · kernels fp16 | 6.61 ms · kernels fp16 | 18.0 ms · kernels fp16 | – | 4.94 ms · kernels fp16 | 109 ms · kernels fp16 |
| [`dinov2-vitl14`](models/features.md#dinov2) | – | 58.5 ms · portable fp16 | 55.3 ms · portable fp16 | 6.34 ms · kernels fp16 | 2.39 ms · kernels fp16 | 5.34 ms · portable fp16 | 3.77 ms · kernels fp16 | 2.00 ms · kernels fp16 | 29.9 ms · kernels fp16 |
| [`dinov2-vitl14-reg`](models/features.md#dinov2) | – | 95.7 ms · portable fp16 | 59.6 ms · portable fp16 | 6.53 ms · kernels fp16 | 2.48 ms · kernels fp16 | 5.28 ms · portable fp16 | – | 2.00 ms · kernels fp16 | 30.2 ms · kernels fp16 |
| [`dinov2-vits14`](models/features.md#dinov2) | – | 11.9 ms · portable fp16 | 7.73 ms · portable fp32 | 1.05 ms · kernels fp16 | 0.721 ms · kernels fp16 | 0.996 ms · kernels fp16 | 1.40 ms · kernels fp16 | 0.645 ms · kernels fp16 | 4.71 ms · kernels fp16 |
| [`dinov2-vits14-reg`](models/features.md#dinov2) | – | 23.7 ms · portable fp16 | 6.63 ms · portable fp16 | 1.17 ms · kernels fp16 | 0.786 ms · kernels fp16 | 1.05 ms · kernels fp16 | – | 0.639 ms · kernels fp16 | 4.73 ms · kernels fp16 |
| [`dinov3-convnext-base`](models/features.md#dinov3_convnext) | – | 22.9 ms · portable fp16 | 14.7 ms · portable fp16 | 2.84 ms · kernels fp16 | 1.93 ms · kernels fp16 | 2.67 ms · kernels fp16 | – | 1.78 ms · portable fp16 | 15.0 ms · kernels fp16 |
| [`dinov3-convnext-large`](models/features.md#dinov3_convnext) | – | 36.9 ms · portable fp16 | 27.3 ms · kernels fp16 | 4.42 ms · kernels fp16 | 2.36 ms · kernels fp16 | 3.73 ms · kernels fp16 | 4.10 ms · kernels fp16 | 1.88 ms · portable fp16 | 21.4 ms · kernels fp16 |
| [`dinov3-convnext-small`](models/features.md#dinov3_convnext) | – | 19.3 ms · portable fp16 | 10.5 ms · portable fp16 | 2.38 ms · kernels fp16 | 1.73 ms · kernels fp16 | 2.33 ms · kernels fp16 | – | 1.78 ms · kernels fp16 | 12.5 ms · kernels fp16 |
| [`dinov3-convnext-tiny`](models/features.md#dinov3_convnext) | – | 10.4 ms · portable fp16 | 5.85 ms · portable fp16 | 1.46 ms · kernels fp16 | 0.965 ms · kernels fp16 | 1.34 ms · kernels fp16 | 1.79 ms · kernels fp16 | 0.973 ms · kernels fp16 | 6.25 ms · kernels fp16 |
| [`dinov3-vitb16`](models/features.md#dinov3) | – | 18.6 ms · portable fp16 | 13.8 ms · portable fp16 | 1.86 ms · kernels fp16 | 1.08 ms · kernels fp16 | 1.54 ms · kernels fp16 | – | 0.865 ms · kernels fp16 | 10.6 ms · kernels fp16 |
| [`dinov3-vith16plus`](models/features.md#dinov3) | – | 143 ms · portable fp16 | 114 ms · portable fp16 | 14.2 ms · kernels fp16 | 4.46 ms · kernels fp16 | 11.4 ms · kernels fp16 | 6.54 ms · kernels fp16 | 3.56 ms · kernels fp16 | 57.0 ms · kernels fp16 |
| [`dinov3-vitl16`](models/features.md#dinov3) | – | 61.5 ms · portable fp16 | 48.7 ms · portable fp16 | 5.22 ms · kernels fp16 | 2.27 ms · kernels fp16 | 3.76 ms · kernels fp16 | 3.64 ms · kernels fp16 | 1.99 ms · kernels fp16 | 23.0 ms · kernels fp16 |
| [`dinov3-vits16`](models/features.md#dinov3) | – | 10.4 ms · portable fp16 | 5.72 ms · portable fp16 | 1.02 ms · kernels fp16 | 0.727 ms · kernels fp16 | 1.02 ms · kernels fp16 | 1.47 ms · kernels fp16 | 0.654 ms · kernels fp16 | 3.92 ms · kernels fp16 |
| [`pe-core-b16-224`](models/features.md#perception_encoder) | – | 17.0 ms · kernels fp16 | 14.2 ms · portable fp16 | 1.91 ms · kernels fp16 | 1.20 ms · kernels fp16 | 1.59 ms · kernels fp16 | – | – | 17.6 ms · kernels fp16 |
| [`pe-core-g14-448`](models/features.md#perception_encoder) | – | 313 ms · kernels fp16 | 251 ms · portable fp16 | 29.8 ms · kernels fp16 | 9.29 ms · kernels fp16 | 20.1 ms · kernels fp16 | – | – | – |
| [`pe-core-l14-336`](models/features.md#perception_encoder) | – | 58.5 ms · kernels fp16 | 54.9 ms · portable fp16 | 6.84 ms · kernels fp16 | 2.66 ms · kernels fp16 | 5.78 ms · kernels fp16 | – | – | 32.7 ms · kernels fp16 |
| [`pe-core-s16-384`](models/features.md#perception_encoder) | – | 10.5 ms · kernels fp16 | 6.24 ms · portable fp16 | 8.55 ms · portable fp16 | 6.14 ms · portable fp16 | 5.00 ms · portable fp16 | – | – | 22.2 ms · portable fp16 |
| [`pe-core-t16-384`](models/features.md#perception_encoder) | – | 7.43 ms · portable fp32 | 3.22 ms · portable fp16 | 0.982 ms · kernels fp16 | 0.757 ms · kernels fp16 | 0.894 ms · kernels fp16 | – | – | 2.98 ms · kernels fp16 |
| [`pe-spatial-b16-512`](models/features.md#perception_encoder) | – | 15.9 ms · kernels fp16 | 14.7 ms · portable fp16 | 1.87 ms · kernels fp16 | 1.15 ms · kernels fp16 | 1.52 ms · kernels fp16 | – | – | 8.59 ms · kernels fp16 |
| [`pe-spatial-g14-448`](models/features.md#perception_encoder) | – | 376 ms · portable fp32 | 250 ms · portable fp16 | 29.7 ms · kernels fp16 | 9.13 ms · kernels fp16 | 19.6 ms · kernels fp16 | – | – | OOM |
| [`pe-spatial-l14-448`](models/features.md#perception_encoder) | – | 69.8 ms · kernels fp16 | 54.2 ms · portable fp16 | 6.57 ms · kernels fp16 | 2.61 ms · kernels fp16 | 5.55 ms · kernels fp16 | – | – | 31.8 ms · kernels fp16 |
| [`pe-spatial-s16-512`](models/features.md#perception_encoder) | – | 8.31 ms · kernels fp16 | 6.06 ms · portable fp16 | 1.16 ms · kernels fp16 | 0.839 ms · kernels fp16 | 1.05 ms · kernels fp16 | – | – | 4.36 ms · kernels fp16 |
| [`pe-spatial-t16-512`](models/features.md#perception_encoder) | – | 5.91 ms · kernels fp16 | 3.72 ms · portable fp32 | 8.24 ms · portable fp16 | 5.62 ms · portable fp16 | 4.68 ms · portable fp16 | – | – | 2.87 ms · kernels fp16 |
| [`siglip2-b16-256`](models/features.md#siglip2) | – | 15.9 ms · portable fp16 | 14.8 ms · portable fp16 | 1.92 ms · kernels fp16 | 1.18 ms · kernels fp16 | 1.55 ms · kernels fp16 | – | – | 8.42 ms · kernels fp16 |
| [`siglip2-b16-512`](models/features.md#siglip2) | – | 15.8 ms · portable fp16 | 14.7 ms · portable fp16 | 1.88 ms · kernels fp16 | 1.19 ms · kernels fp16 | 1.56 ms · kernels fp16 | – | – | 8.41 ms · kernels fp16 |
| [`siglip2-g16-256`](models/features.md#siglip2) | – | 143 ms · portable fp16 | 150 ms · portable fp16 | 17.3 ms · portable fp16 | 11.5 ms · portable fp16 | 12.4 ms · kernels fp16 | – | – | 69.1 ms · kernels fp16 |
| [`siglip2-g16-384`](models/features.md#siglip2) | – | 143 ms · portable fp16 | 159 ms · portable fp16 | 17.3 ms · portable fp16 | 13.5 ms · portable fp16 | 12.5 ms · kernels fp16 | – | – | 69.3 ms · kernels fp16 |
| [`siglip2-l16-256`](models/features.md#siglip2) | – | 45.8 ms · portable fp16 | 44.8 ms · portable fp16 | 5.28 ms · kernels fp16 | 2.35 ms · kernels fp16 | 3.73 ms · kernels fp16 | – | – | 22.7 ms · kernels fp16 |
| [`siglip2-l16-512`](models/features.md#siglip2) | – | 45.4 ms · portable fp16 | 44.3 ms · portable fp16 | 5.23 ms · kernels fp16 | 2.35 ms · kernels fp16 | 3.84 ms · kernels fp16 | – | – | 22.6 ms · kernels fp16 |
| [`siglip2-so400m14-224`](models/features.md#siglip2) | – | 70.2 ms · portable fp16 | 66.6 ms · portable fp16 | 7.13 ms · kernels fp16 | 2.80 ms · kernels fp16 | 6.21 ms · kernels fp16 | – | – | 35.6 ms · portable fp16 |
| [`siglip2-so400m14-378`](models/features.md#siglip2) | – | 68.9 ms · portable fp16 | 67.6 ms · portable fp16 | 10.4 ms · portable fp16 | 8.00 ms · portable fp16 | 6.11 ms · kernels fp16 | – | – | 35.9 ms · portable fp16 |
| [`siglip2-so400m16-256`](models/features.md#siglip2) | – | 59.8 ms · portable fp16 | 62.2 ms · portable fp16 | 6.84 ms · kernels fp16 | 2.79 ms · kernels fp16 | 5.78 ms · kernels fp16 | – | – | 32.2 ms · kernels fp16 |
| [`siglip2-so400m16-512`](models/features.md#siglip2) | – | 58.2 ms · portable fp16 | 64.7 ms · portable fp16 | 10.2 ms · portable fp16 | 8.11 ms · portable fp16 | 5.65 ms · kernels fp16 | – | – | 32.2 ms · kernels fp16 |
| [`tipsv2-b14`](models/features.md#tipsv2) | – | 24.0 ms · portable fp16 | 19.1 ms · portable fp16 | 1.99 ms · kernels fp16 | 1.14 ms · kernels fp16 | 1.67 ms · kernels fp16 | – | – | 10.8 ms · kernels fp16 |
| [`tipsv2-l14`](models/features.md#tipsv2) | – | 61.7 ms · portable fp16 | 57.8 ms · portable fp16 | 6.24 ms · kernels fp16 | 2.42 ms · kernels fp16 | 5.31 ms · portable fp16 | – | – | 30.4 ms · kernels fp16 |
| [`vjepa2-vitg-fpc64-256`](models/features.md#vjepa2) | 15.2 ms · portable | 148 ms · portable fp16 | 153 ms · portable fp16 | – | – | – | – | – | 82.8 ms · portable fp16 |
| [`vjepa2-vitl-fpc64-256`](models/features.md#vjepa2) | 9.63 ms · portable | 49.1 ms · portable fp16 | 45.3 ms · portable fp16 | – | – | – | – | – | 32.1 ms · kernels fp16 |

#### Retrieval, 480x640

| model | RTX 5060 Ti 16 GB | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|---|
| [`bioclip-2-text`](models/retrieval.md#image_text) | – | 62.0 ms · portable fp16 | 55.2 ms · portable fp16 | – | – | – | 32.7 ms · kernels fp16 |
| [`bioclip-text`](models/retrieval.md#image_text) | – | 20.4 ms · portable fp16 | 15.0 ms · portable fp16 | – | – | – | 15.3 ms · kernels fp16 |
| [`boq-dinov2`](models/retrieval.md#boq) | – | 48.2 ms · portable fp16 | 34.8 ms · portable fp16 | 7.69 ms · portable fp16 | 5.46 ms · portable fp16 | 4.75 ms · portable fp16 | 31.1 ms · portable fp16 |
| [`clip-b16-openai-text`](models/retrieval.md#image_text) | 4.35 ms · portable fp16 | 22.1 ms · portable fp16 | 14.8 ms · portable fp16 | – | – | – | 9.41 ms · kernels fp16 |
| [`clip-b32-openai-text`](models/retrieval.md#image_text) | 5.70 ms · portable fp16 | 14.9 ms · portable fp16 | 6.56 ms · portable fp16 | – | – | – | 7.48 ms · kernels fp16 |
| [`clip-l14-openai-text`](models/retrieval.md#image_text) | 7.94 ms · portable fp16 | 66.8 ms · portable fp16 | 55.3 ms · portable fp16 | – | – | – | 31.7 ms · kernels fp16 |
| [`lvface-b`](models/retrieval.md#lvface) | 6.47 ms · portable fp16 | 18.4 ms · portable fp16 | 14.2 ms · portable fp16 | – | – | – | 8.98 ms · kernels fp16 |
| [`lvface-l`](models/retrieval.md#lvface) | 6.89 ms · portable fp16 | 28.3 ms · portable fp16 | 23.9 ms · portable fp16 | – | – | – | 15.5 ms · kernels fp16 |
| [`lvface-s`](models/retrieval.md#lvface) | 4.05 ms · portable fp16 | 10.1 ms · portable fp16 | 8.88 ms · portable fp16 | – | – | – | 5.79 ms · kernels fp16 |
| [`lvface-t`](models/retrieval.md#lvface) | 3.93 ms · portable fp16 | 6.81 ms · portable fp32 | 5.89 ms · portable fp16 | – | – | – | 3.04 ms · kernels fp16 |
| [`megaloc`](models/retrieval.md#megaloc) | – | 45.2 ms · portable fp16 | 34.4 ms · portable fp16 | 8.71 ms · portable fp16 | 5.91 ms · portable fp16 | 5.40 ms · portable fp16 | 21.6 ms · kernels fp16 |
| [`siglip2-b16-256-text`](models/retrieval.md#image_text) | 4.98 ms · portable fp16 | 24.0 ms · portable fp32 | 15.4 ms · portable fp16 | – | – | – | 17.4 ms · kernels fp16 |
| [`siglip2-l16-256-text`](models/retrieval.md#image_text) | 8.30 ms · portable fp16 | 56.0 ms · portable fp16 | 46.8 ms · portable fp16 | – | – | – | 31.4 ms · kernels fp16 |

#### Calibration, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`anycalib-pinhole`](models/calibration.md#anycalib) | 266 ms · portable fp32 | 212 ms · portable fp16 | 47.7 ms · portable fp16 | 33.5 ms · portable fp16 | 27.2 ms · portable fp16 | 128 ms · kernels fp16 |
| [`geocalib-pinhole`](models/calibration.md#geocalib) | 427 ms · portable fp16 | 212 ms · portable fp16 | 76.6 ms · portable fp16 | 56.0 ms · portable fp16 | 35.0 ms · kernels fp16 | 213 ms · kernels fp16 |

#### Multiview, 8x512x640

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | Jetson Orin Nano Super 8 GB |
|---|---|---|---|
| [`loopmap`](models/multiview.md#loopmap) | 41986 ms · portable fp32 | 18673 ms · portable fp16 | – |
| [`pi3x`](models/multiview.md#pi3x) | 19972 ms · portable fp16 | 9560 ms · portable fp16 | OOM |

#### Flow, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`flowformer-small-chairs`](models/flow.md#flowformer) | 17074 ms · portable fp16 | 11873 ms · portable fp16 | 2137 ms · kernels fp32 | 658 ms · kernels fp32 | 1464 ms · kernels fp32 | 6957 ms · kernels fp32 |
| [`flowformer-small-sintel`](models/flow.md#flowformer) | 17045 ms · portable fp16 | 13111 ms · portable fp16 | 2137 ms · kernels fp32 | 661 ms · kernels fp32 | 1460 ms · kernels fp32 | 6953 ms · kernels fp32 |
| [`flowformer-small-things`](models/flow.md#flowformer) | 17023 ms · portable fp16 | 12179 ms · portable fp16 | 2127 ms · kernels fp32 | 655 ms · kernels fp32 | 1468 ms · kernels fp32 | 6963 ms · kernels fp32 |
| [`flowseek-t`](models/flow.md#flowseek) | 2756 ms · portable fp16 | 1363 ms · portable fp16 | 309 ms · kernels fp16 | 87.8 ms · kernels fp16 | 218 ms · kernels fp16 | 1249 ms · kernels fp16 |
| [`flowseek-t-things`](models/flow.md#flowseek) | 2703 ms · portable fp32 | 1360 ms · portable fp16 | 305 ms · kernels fp16 | 87.0 ms · kernels fp16 | 219 ms · kernels fp16 | 1255 ms · kernels fp16 |
| [`flowseek-t-things-notartan`](models/flow.md#flowseek) | 2694 ms · portable fp32 | 1396 ms · portable fp16 | 308 ms · kernels fp16 | 87.2 ms · kernels fp16 | 219 ms · kernels fp16 | 1250 ms · kernels fp16 |
| [`gmflow-scale1-mixdata`](models/flow.md#gmflow) | 2904 ms · portable fp16 | 1792 ms · portable fp16 | 343 ms · kernels fp16 | 101 ms · kernels fp16 | 250 ms · kernels fp16 | 1169 ms · kernels fp16 |
| [`gmflow-scale1-things`](models/flow.md#gmflow) | 2756 ms · portable fp16 | 1799 ms · portable fp16 | 347 ms · kernels fp16 | 101 ms · kernels fp16 | 250 ms · kernels fp16 | 1168 ms · kernels fp16 |
| [`gmflow-scale2-mixdata`](models/flow.md#gmflow) | 6039 ms · portable fp16 | 3496 ms · portable fp16 | 773 ms · kernels fp16 | 219 ms · kernels fp16 | 537 ms · kernels fp16 | 2202 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-kitti`](models/flow.md#gmflow) | 10998 ms · portable fp16 | 4416 ms · portable fp16 | 1156 ms · kernels fp16 | 340 ms · kernels fp16 | 816 ms · kernels fp16 | 2875 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-mixdata`](models/flow.md#gmflow) | 11156 ms · portable fp16 | 4521 ms · portable fp16 | 1154 ms · kernels fp16 | 340 ms · kernels fp16 | 816 ms · kernels fp16 | 2875 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-sintelft`](models/flow.md#gmflow) | 10867 ms · portable fp16 | 4650 ms · portable fp16 | 1154 ms · kernels fp16 | 342 ms · kernels fp16 | 818 ms · kernels fp16 | 2876 ms · kernels fp16 |
| [`gmflow-scale2-regrefine6-things`](models/flow.md#gmflow) | 11300 ms · portable fp16 | 4635 ms · portable fp16 | 1150 ms · kernels fp16 | 343 ms · kernels fp16 | 815 ms · kernels fp16 | 2874 ms · kernels fp16 |
| [`gmflow-scale2-sintel`](models/flow.md#gmflow) | 5725 ms · portable fp16 | 3614 ms · portable fp16 | 766 ms · kernels fp16 | 222 ms · kernels fp16 | 539 ms · kernels fp16 | 2202 ms · kernels fp16 |
| [`gmflow-scale2-things`](models/flow.md#gmflow) | 5982 ms · portable fp16 | 3703 ms · portable fp16 | 764 ms · kernels fp16 | 221 ms · kernels fp16 | 535 ms · kernels fp16 | 2202 ms · kernels fp16 |
| [`megaflow`](models/flow.md#megaflow) | 11141 ms · portable fp16 | 5487 ms · portable fp16 | 1055 ms · kernels fp16 | 291 ms · kernels fp16 | 900 ms · kernels fp16 | 4381 ms · kernels fp16 |
| [`memflow`](models/flow.md#memflow) | 10016 ms · portable fp32 | 5868 ms · portable fp16 | 720 ms · kernels fp16 | 198 ms · kernels fp16 | 696 ms · kernels fp16 | 4004 ms · kernels fp16 |
| [`memflow-kitti`](models/flow.md#memflow) | 9826 ms · portable fp32 | 5941 ms · portable fp16 | 710 ms · kernels fp16 | 193 ms · kernels fp16 | 691 ms · kernels fp16 | 3263 ms · kernels fp16 |
| [`memflow-sintel`](models/flow.md#memflow) | 10075 ms · portable fp32 | 5771 ms · portable fp16 | 720 ms · kernels fp16 | 194 ms · kernels fp16 | 695 ms · kernels fp16 | 3276 ms · kernels fp16 |
| [`memfof`](models/flow.md#memfof) | 2795 ms · portable fp32 | 2127 ms · portable fp16 | 384 ms · kernels fp16 | 102 ms · kernels fp16 | 294 ms · kernels fp16 | 1375 ms · kernels fp16 |
| [`memfof-kitti`](models/flow.md#memfof) | 99026 ms · portable fp32 | 14593 ms · portable fp16 | 1737 ms · kernels fp16 | 468 ms · kernels fp16 | 1279 ms · kernels fp16 | OOM |
| [`memfof-sintel`](models/flow.md#memfof) | OOM | 14251 ms · portable fp16 | 1736 ms · kernels fp16 | 475 ms · kernels fp16 | 1285 ms · kernels fp16 | 6955 ms · kernels fp16 |
| [`memfof-spring`](models/flow.md#memfof) | 2792 ms · portable fp32 | 2140 ms · portable fp16 | 384 ms · kernels fp16 | 102 ms · kernels fp16 | 295 ms · kernels fp16 | 1361 ms · kernels fp16 |
| [`neuflow-v2`](models/flow.md#neuflow_v2) | 702 ms · portable fp16 | 472 ms · portable fp16 | 61.1 ms · kernels fp16 | 17.7 ms · kernels fp16 | 57.1 ms · kernels fp16 | 341 ms · kernels fp16 |
| [`neuflow-v2-sintel`](models/flow.md#neuflow_v2) | 721 ms · portable fp16 | 427 ms · portable fp16 | 60.5 ms · kernels fp16 | 17.8 ms · kernels fp16 | 57.0 ms · kernels fp16 | 296 ms · kernels fp16 |
| [`neuflow-v2-things`](models/flow.md#neuflow_v2) | 739 ms · portable fp16 | 454 ms · portable fp16 | 61.1 ms · kernels fp16 | 17.8 ms · kernels fp16 | 57.0 ms · kernels fp16 | 297 ms · kernels fp16 |
| [`raft-large`](models/flow.md#raft) | 1351 ms · kernels fp16 | 974 ms · portable fp16 | 156 ms · kernels fp16 | 45.3 ms · kernels fp16 | 198 ms · kernels fp16 | 461 ms · kernels fp16 |
| [`raft-large-kitti`](models/flow.md#raft) | 1349 ms · kernels fp16 | 933 ms · portable fp16 | 152 ms · kernels fp16 | 45.6 ms · kernels fp16 | 197 ms · kernels fp16 | 461 ms · kernels fp16 |
| [`raft-large-things`](models/flow.md#raft) | 1348 ms · kernels fp16 | 986 ms · portable fp16 | 152 ms · kernels fp16 | 45.9 ms · kernels fp16 | 200 ms · kernels fp16 | 462 ms · kernels fp16 |
| [`raft-small`](models/flow.md#raft) | 386 ms · kernels fp16 | 334 ms · portable fp16 | 63.6 ms · kernels fp16 | 24.3 ms · kernels fp16 | 81.0 ms · kernels fp16 | 236 ms · kernels fp16 |
| [`recover-cx`](models/flow.md#recover) | 853 ms · portable fp16 | 784 ms · portable fp16 | 119 ms · kernels fp16 | 31.0 ms · kernels fp16 | 84.3 ms · kernels fp16 | 478 ms · kernels fp16 |
| [`recover-mn`](models/flow.md#recover) | 347 ms · portable fp16 | 269 ms · portable fp16 | 49.3 ms · kernels fp16 | 13.6 ms · kernels fp16 | 37.5 ms · kernels fp16 | 201 ms · kernels fp16 |
| [`recover-rn`](models/flow.md#recover) | 382 ms · portable fp16 | 370 ms · portable fp16 | 59.1 ms · kernels fp16 | 14.6 ms · kernels fp16 | 46.9 ms · kernels fp16 | 268 ms · kernels fp16 |
| [`sea-raft-m`](models/flow.md#sea_raft) | 1220 ms · kernels fp16 | 1084 ms · portable fp16 | 111 ms · kernels fp16 | 33.7 ms · kernels fp16 | 114 ms · kernels fp16 | 513 ms · kernels fp16 |
| [`sea-raft-m-kitti`](models/flow.md#sea_raft) | 1222 ms · kernels fp16 | 967 ms · portable fp16 | 119 ms · kernels fp16 | 34.0 ms · kernels fp16 | 116 ms · kernels fp16 | 513 ms · kernels fp16 |
| [`sea-raft-m-spring`](models/flow.md#sea_raft) | 340 ms · kernels fp16 | 312 ms · portable fp16 | 31.1 ms · kernels fp16 | 9.64 ms · kernels fp16 | 32.7 ms · kernels fp16 | 140 ms · kernels fp16 |
| [`sea-raft-m-things`](models/flow.md#sea_raft) | 1221 ms · kernels fp16 | 995 ms · portable fp16 | 119 ms · kernels fp16 | 33.7 ms · kernels fp16 | 116 ms · kernels fp16 | 513 ms · kernels fp16 |
| [`sea-raft-s`](models/flow.md#sea_raft) | 833 ms · kernels fp16 | 651 ms · portable fp16 | 83.5 ms · kernels fp16 | 24.1 ms · kernels fp16 | 89.5 ms · kernels fp16 | 356 ms · kernels fp16 |
| [`sea-raft-s-kitti`](models/flow.md#sea_raft) | 831 ms · kernels fp16 | 644 ms · portable fp16 | 83.7 ms · kernels fp16 | 24.2 ms · kernels fp16 | 89.2 ms · kernels fp16 | 355 ms · kernels fp16 |
| [`sea-raft-s-spring`](models/flow.md#sea_raft) | 233 ms · kernels fp16 | 201 ms · portable fp16 | 22.7 ms · kernels fp16 | 7.17 ms · kernels fp16 | 25.0 ms · kernels fp16 | 98.7 ms · kernels fp16 |
| [`waft-a1`](models/flow.md#waft) | 7168 ms · portable fp16 | 5665 ms · portable fp16 | 582 ms · kernels fp16 | 161 ms · kernels fp16 | 425 ms · kernels fp16 | 2749 ms · kernels fp16 |
| [`waft-a1-kitti`](models/flow.md#waft) | 7384 ms · portable fp16 | 5620 ms · portable fp16 | 568 ms · kernels fp16 | 162 ms · kernels fp16 | 422 ms · kernels fp16 | 2751 ms · kernels fp16 |
| [`waft-a1-sintel`](models/flow.md#waft) | 7430 ms · portable fp16 | 5681 ms · portable fp16 | 575 ms · kernels fp16 | 162 ms · kernels fp16 | 424 ms · kernels fp16 | 2752 ms · kernels fp16 |

#### Matching, 768x1024

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`aliked-flexglue`](models/matching.md#flexglue) | 1069 ms · portable fp16 | 754 ms · portable fp16 | 127 ms · kernels fp16 | 50.6 ms · kernels fp16 | 112 ms · kernels fp16 | 658 ms · kernels fp16 |
| [`aliked-lightglue`](models/matching.md#lightglue) | 206 ms · portable fp32 | 103 ms · portable fp32 | 31.6 ms · kernels fp16 | 16.9 ms · kernels fp16 | 22.4 ms · kernels fp16 | 171 ms · kernels fp16 |
| [`dedode-v2-b`](models/matching.md#dedode) | 1464 ms · portable fp32 | 1255 ms · portable fp16 | 313 ms · portable fp16 | 90.9 ms · portable fp16 | 230 ms · portable fp16 | 1812 ms · portable fp16 |
| [`dedode-v2-g`](models/matching.md#dedode) | 3367 ms · portable fp32 | 2643 ms · portable fp16 | 461 ms · portable fp16 | 127 ms · portable fp16 | 339 ms · portable fp16 | 2076 ms · kernels fp16 |
| [`disk-lightglue`](models/matching.md#lightglue) | 1986 ms · portable fp32 | 302 ms · portable fp32 | 67.0 ms · kernels fp16 | 26.5 ms · kernels fp16 | 49.6 ms · kernels fp16 | 263 ms · kernels fp16 |
| [`loftr-indoor`](models/matching.md#loftr) | 701 ms · portable fp16 | 481 ms · portable fp16 | 146 ms · portable fp16 | 45.0 ms · portable fp16 | 94.3 ms · portable fp16 | 476 ms · kernels fp16 |
| [`loftr-outdoor`](models/matching.md#loftr) | 723 ms · portable fp16 | 475 ms · portable fp16 | 123 ms · kernels fp16 | 35.7 ms · kernels fp16 | 90.6 ms · kernels fp16 | 470 ms · kernels fp16 |
| [`loma-b`](models/matching.md#loma) | 3041 ms · portable fp32 | 2423 ms · portable fp16 | 305 ms · kernels fp16 | 79.9 ms · kernels fp16 | 236 ms · kernels fp16 | 1587 ms · kernels fp16 |
| [`loma-b128`](models/matching.md#loma) | 1065 ms · portable fp32 | 912 ms · portable fp16 | 151 ms · kernels fp16 | 39.3 ms · kernels fp16 | 120 ms · kernels fp16 | 728 ms · kernels fp16 |
| [`loma-b64`](models/matching.md#loma) | 917 ms · portable fp32 | 772 ms · portable fp16 | 136 ms · kernels fp16 | 35.4 ms · kernels fp16 | 108 ms · kernels fp16 | 665 ms · kernels fp16 |
| [`loma-g`](models/matching.md#loma) | 3628 ms · portable fp32 | 2897 ms · portable fp16 | 359 ms · kernels fp16 | 89.8 ms · kernels fp16 | 278 ms · kernels fp16 | 1834 ms · kernels fp16 |
| [`loma-l`](models/matching.md#loma) | 3178 ms · portable fp32 | 2649 ms · portable fp16 | 315 ms · kernels fp16 | 81.2 ms · kernels fp16 | 247 ms · kernels fp16 | 1604 ms · kernels fp16 |
| [`loma-r`](models/matching.md#loma) | 3076 ms · portable fp32 | 2418 ms · portable fp16 | 304 ms · kernels fp16 | 79.3 ms · kernels fp16 | 235 ms · kernels fp16 | 1542 ms · kernels fp16 |
| [`romav1`](models/matching.md#romav1) | 3050 ms · portable fp32 | 1575 ms · portable fp16 | 252 ms · kernels fp16 | 68.2 ms · kernels fp16 | 212 ms · kernels fp16 | 1563 ms · kernels fp16 |
| [`romav2`](models/matching.md#romav2) | 3981 ms · kernels fp32 | 3368 ms · kernels fp16 | 397 ms · kernels bf16 | 121 ms · kernels bf16 | 331 ms · kernels bf16 | 2296 ms · kernels bf16 |
| [`xfeat`](models/matching.md#xfeat) | 41.7 ms · portable fp32 | 30.0 ms · portable fp32 | 14.2 ms · kernels fp32 | 9.65 ms · kernels fp32 | 10.4 ms · kernels fp32 | 44.5 ms · kernels fp32 |
| [`xfeat-lighterglue`](models/matching.md#xfeat) | 179 ms · portable fp32 | 154 ms · portable fp32 | 26.6 ms · kernels fp32 | 23.5 ms · kernels fp32 | 24.6 ms · kernels fp32 | 103 ms · kernels fp32 |

#### Tracking, 480x854

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`alltracker`](models/tracking.md#alltracker) | 3067 ms · portable fp16 | 1545 ms · portable fp16 | 338 ms · kernels fp16 | 83.9 ms · kernels fp16 | 342 ms · portable fp16 | 2007 ms · kernels fp16 |
| [`alltracker-tiny`](models/tracking.md#alltracker) | 2743 ms · portable fp16 | 1335 ms · portable fp16 | 407 ms · portable fp16 | 108 ms · portable fp16 | 295 ms · portable fp16 | 1847 ms · kernels fp16 |
| [`bootstapir`](models/tracking.md#tapir) | 1704 ms · portable fp32 | 1180 ms · portable fp16 | 227 ms · kernels fp16 | 88.1 ms · kernels fp16 | 191 ms · kernels fp16 | 1025 ms · kernels fp16 |
| [`cotracker3-offline`](models/tracking.md#cotracker) | 1528 ms · portable fp32 | 1113 ms · portable fp16 | 201 ms · portable fp16 | 61.2 ms · portable fp16 | 150 ms · portable fp16 | 740 ms · kernels fp16 |
| [`cotracker3-online`](models/tracking.md#cotracker) | 1829 ms · portable fp32 | 1216 ms · portable fp16 | 222 ms · portable fp16 | 111 ms · portable fp16 | 169 ms · portable fp16 | 858 ms · kernels fp16 |
| [`locotrack-b`](models/tracking.md#locotrack) | 1786 ms · portable fp32 | 767 ms · portable fp16 | 130 ms · kernels fp16 | 73.9 ms · kernels fp16 | 129 ms · kernels fp16 | 423 ms · kernels fp16 |
| [`locotrack-s`](models/tracking.md#locotrack) | 1781 ms · portable fp32 | 553 ms · portable fp16 | 103 ms · kernels fp16 | 64.0 ms · kernels fp16 | 90.9 ms · kernels fp16 | 271 ms · kernels fp16 |
| [`tapir`](models/tracking.md#tapir) | 1356 ms · portable fp32 | 973 ms · portable fp16 | 168 ms · kernels fp16 | 84.9 ms · kernels fp16 | 452 ms · portable fp16 | 849 ms · kernels fp16 |
| [`tapnext`](models/tracking.md#tapnext) | 5855 ms · portable fp32 | 3588 ms · portable fp16 | 674 ms · portable fp16 | 468 ms · portable fp16 | 599 ms · portable fp16 | 2738 ms · kernels fp16 |
| [`tapnext-pp`](models/tracking.md#tapnext) | 5610 ms · portable fp32 | 3587 ms · portable fp16 | 700 ms · portable fp16 | 477 ms · portable fp16 | 598 ms · portable fp16 | 2741 ms · kernels fp16 |
| [`track-on-r`](models/tracking.md#track_on) | 8274 ms · portable fp32 | 2696 ms · portable fp16 | 1125 ms · kernels fp16 | 340 ms · kernels fp16 | 857 ms · kernels fp16 | 6387 ms · kernels fp16 |
| [`track-on2`](models/tracking.md#track_on) | 8370 ms · portable fp32 | 2694 ms · portable fp16 | 1140 ms · kernels fp16 | 340 ms · kernels fp16 | 867 ms · kernels fp16 | 6572 ms · kernels fp16 |

#### Interpolation, 1080x1920

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`ema-vfi`](models/interpolation.md#ema_vfi) | 1981 ms · portable fp16 | 1472 ms · portable fp16 | 254 ms · kernels fp16 | 68.7 ms · kernels fp16 | 160 ms · kernels fp16 | 945 ms · kernels fp16 |
| [`ema-vfi-small`](models/interpolation.md#ema_vfi) | 556 ms · portable fp16 | 444 ms · portable fp16 | 91.4 ms · kernels fp16 | 26.1 ms · kernels fp16 | 60.2 ms · kernels fp16 | 358 ms · kernels fp16 |
| [`ema-vfi-small-t`](models/interpolation.md#ema_vfi) | 513 ms · portable fp16 | 446 ms · portable fp16 | 91.3 ms · kernels fp16 | 26.0 ms · kernels fp16 | 60.6 ms · kernels fp16 | 358 ms · kernels fp16 |
| [`ema-vfi-t`](models/interpolation.md#ema_vfi) | 2272 ms · portable fp16 | 1370 ms · portable fp16 | 249 ms · kernels fp16 | 67.9 ms · kernels fp16 | 159 ms · kernels fp16 | 946 ms · kernels fp16 |
| [`film`](models/interpolation.md#film) | 4477 ms · portable fp16 | 2728 ms · portable fp16 | 360 ms · kernels fp16 | 98.4 ms · kernels fp16 | 234 ms · kernels fp16 | 1572 ms · kernels fp16 |
| [`gimm-vfi-r`](models/interpolation.md#gimm_vfi) | 17906 ms · portable fp16 | 8653 ms · portable fp16 | 1854 ms · kernels fp16 | 572 ms · kernels fp16 | 1711 ms · kernels fp16 | 6507 ms · kernels fp16 |
| [`gimm-vfi-r-p`](models/interpolation.md#gimm_vfi) | 18002 ms · portable fp16 | 8746 ms · portable fp16 | 1858 ms · kernels fp16 | 571 ms · kernels fp16 | 1710 ms · kernels fp16 | 6467 ms · kernels fp16 |
| [`rife-4.25`](models/interpolation.md#rife) | 106 ms · portable fp16 | 80.3 ms · portable fp16 | 26.2 ms · kernels fp16 | 7.58 ms · kernels fp16 | 22.0 ms · kernels fp16 | 118 ms · kernels fp16 |
| [`rife-4.25-lite`](models/interpolation.md#rife) | 80.0 ms · portable fp16 | 72.5 ms · portable fp16 | 21.0 ms · kernels fp16 | 6.06 ms · kernels fp16 | 17.7 ms · kernels fp16 | 98.1 ms · kernels fp16 |
| [`rife-4.26`](models/interpolation.md#rife) | 103 ms · portable fp16 | 83.5 ms · portable fp16 | 26.5 ms · kernels fp16 | 7.59 ms · kernels fp16 | 22.0 ms · kernels fp16 | 118 ms · kernels fp16 |

#### Restoration, 512x512

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`big-lama`](models/restoration.md#lama) | 214 ms · portable fp16 | 202 ms · portable fp16 | 23.1 ms · kernels fp16 | 8.56 ms · kernels fp16 | 20.8 ms · kernels fp16 | 98.7 ms · kernels fp16 |
| [`codeformer`](models/restoration.md#codeformer) | 195 ms · portable fp16 | 185 ms · kernels fp16 | 36.5 ms · kernels fp16 | 10.6 ms · kernels fp16 | 35.2 ms · kernels fp16 | 141 ms · kernels fp16 |
| [`dat-2-x4`](models/restoration.md#dat) | 9404 ms · portable fp16 | 5104 ms · portable fp16 | 1374 ms · kernels fp16 | 446 ms · kernels fp16 | 837 ms · kernels fp16 | 5222 ms · kernels fp16 |
| [`dat-light-x4`](models/restoration.md#dat) | 2562 ms · portable fp16 | 975 ms · portable fp16 | 256 ms · kernels fp16 | 65.1 ms · kernels fp16 | 188 ms · kernels fp16 | 834 ms · kernels fp16 |
| [`dat-x4`](models/restoration.md#dat) | 10512 ms · portable fp16 | 5813 ms · portable fp16 | 1608 ms · kernels fp16 | 531 ms · kernels fp16 | 974 ms · kernels fp16 | 6455 ms · kernels fp16 |
| [`drct-l-x4`](models/restoration.md#drct) | 12431 ms · portable fp16 | 8000 ms · portable fp16 | 1825 ms · kernels fp16 | 516 ms · kernels fp16 | 1202 ms · kernels fp16 | 8785 ms · kernels fp16 |
| [`drct-x4`](models/restoration.md#drct) | 6277 ms · portable fp16 | 4146 ms · portable fp16 | 950 ms · kernels fp16 | 267 ms · kernels fp16 | 623 ms · kernels fp16 | 4538 ms · kernels fp16 |
| [`gfpgan-v1.4`](models/restoration.md#gfpgan) | 137 ms · portable fp16 | 118 ms · portable fp16 | 19.0 ms · kernels fp16 | 6.77 ms · kernels fp16 | 17.3 ms · kernels fp16 | 87.0 ms · kernels fp16 |
| [`hat-s-x4`](models/restoration.md#hat) | 13687 ms · portable fp16 | 6498 ms · portable fp16 | 952 ms · kernels fp16 | 277 ms · kernels fp16 | 628 ms · kernels fp16 | 4619 ms · kernels fp16 |
| [`hat-x4`](models/restoration.md#hat) | 8044 ms · portable fp16 | 7461 ms · portable fp16 | 1329 ms · kernels fp16 | 385 ms · kernels fp16 | 930 ms · kernels fp16 | 6672 ms · kernels fp16 |
| [`nafnet-gopro`](models/restoration.md#nafnet) | 368 ms · portable fp16 | 206 ms · portable fp16 | 40.1 ms · kernels fp16 | 24.7 ms · kernels fp16 | 63.9 ms · portable fp16 | 569 ms · portable fp16 |
| [`nafnet-sidd`](models/restoration.md#nafnet) | 423 ms · portable fp32 | 188 ms · portable fp16 | 33.5 ms · kernels fp16 | 20.9 ms · kernels fp16 | 26.1 ms · kernels fp16 | 189 ms · kernels fp16 |
| [`real-hat-gan-x4`](models/restoration.md#hat) | 8199 ms · portable fp16 | 7476 ms · portable fp16 | 1329 ms · kernels fp16 | 385 ms · kernels fp16 | 934 ms · kernels fp16 | 6676 ms · kernels fp16 |
| [`realesr-general-x4v3`](models/restoration.md#compact) | 132 ms · portable fp16 | 96.3 ms · kernels fp16 | 24.2 ms · kernels fp16 | 6.03 ms · kernels fp16 | 19.7 ms · kernels fp16 | 97.5 ms · kernels fp16 |
| [`realesrgan-x2plus`](models/restoration.md#realesrgan) | 557 ms · portable fp16 | 482 ms · kernels fp16 | 107 ms · kernels fp16 | 32.4 ms · portable fp16 | 101 ms · kernels fp16 | 394 ms · kernels fp16 |
| [`realesrgan-x4plus`](models/restoration.md#realesrgan) | 2066 ms · portable fp16 | 1691 ms · kernels fp16 | 599 ms · kernels fp16 | 153 ms · kernels fp16 | 390 ms · kernels fp16 | 1535 ms · kernels fp16 |
| [`realesrgan-x4plus-anime-6b`](models/restoration.md#realesrgan) | 690 ms · portable fp16 | 658 ms · kernels fp16 | 186 ms · kernels fp16 | 48.0 ms · kernels fp16 | 122 ms · kernels fp16 | 491 ms · kernels fp16 |
| [`realplksr-nomoswebphoto-x4`](models/restoration.md#realplksr) | 1092 ms · portable fp16 | 903 ms · portable fp16 | 167 ms · kernels fp16 | 41.6 ms · kernels fp16 | 113 ms · kernels fp16 | 1532 ms · kernels fp16 |
| [`restormer-deblur`](models/restoration.md#restormer) | 989 ms · portable fp32 | 552 ms · portable fp16 | 194 ms · kernels fp16 | 66.6 ms · kernels fp16 | 129 ms · kernels fp16 | 985 ms · kernels fp16 |
| [`restormer-derain`](models/restoration.md#restormer) | 988 ms · portable fp16 | 551 ms · portable fp16 | 196 ms · kernels fp16 | 66.7 ms · kernels fp16 | 130 ms · kernels fp16 | 1003 ms · kernels fp16 |
| [`restormer-sidd`](models/restoration.md#restormer) | 1112 ms · portable fp32 | 547 ms · portable fp16 | 198 ms · kernels fp16 | 66.1 ms · kernels fp16 | 129 ms · kernels fp16 | 989 ms · kernels fp16 |
| [`seedvr2-3b`](models/restoration.md#seedvr2) | unsupported | 14044 ms · portable fp16 | 1360 ms · kernels bf16 | 708 ms · kernels bf16 | 1031 ms · kernels bf16 | failed |
| [`seedvr2-7b`](models/restoration.md#seedvr2) | unsupported | 24123 ms · portable fp16 | 1985 ms · kernels bf16 | 1406 ms · kernels bf16 | 1274 ms · kernels bf16 | – |
| [`span-x2`](models/restoration.md#span) | 74.0 ms · portable fp16 | 62.7 ms · kernels fp16 | 14.9 ms · kernels fp16 | 3.97 ms · kernels fp16 | 11.8 ms · kernels fp16 | 63.3 ms · kernels fp16 |
| [`span-x4`](models/restoration.md#span) | 89.0 ms · portable fp16 | 67.3 ms · kernels fp16 | 15.7 ms · kernels fp16 | 4.17 ms · kernels fp16 | 12.3 ms · kernels fp16 | 66.6 ms · kernels fp16 |
| [`swin2sr-x2`](models/restoration.md#swin2sr) | 4607 ms · portable fp16 | 3577 ms · portable fp16 | 1000 ms · kernels fp16 | 287 ms · kernels fp16 | 634 ms · kernels fp16 | 3617 ms · kernels fp16 |
| [`swin2sr-x4`](models/restoration.md#swin2sr) | 4690 ms · portable fp16 | 3764 ms · portable fp16 | 1056 ms · kernels fp16 | 301 ms · kernels fp16 | 663 ms · kernels fp16 | 3786 ms · kernels fp16 |
| [`swin2sr-x4-real`](models/restoration.md#swin2sr) | 4751 ms · portable fp16 | 3849 ms · portable fp16 | 1023 ms · kernels fp16 | 301 ms · kernels fp16 | 670 ms · kernels fp16 | 3888 ms · kernels fp16 |
| [`swinir-l-x4-real`](models/restoration.md#swinir) | 7252 ms · portable fp16 | 6584 ms · portable fp16 | 1419 ms · kernels fp16 | 406 ms · kernels fp16 | 848 ms · kernels fp16 | 5457 ms · kernels fp16 |
| [`swinir-m-x2`](models/restoration.md#swinir) | 3674 ms · portable fp16 | 3091 ms · portable fp16 | 738 ms · kernels fp16 | 221 ms · kernels fp16 | 478 ms · kernels fp16 | 3358 ms · kernels fp16 |
| [`swinir-m-x4`](models/restoration.md#swinir) | 3748 ms · portable fp16 | 3269 ms · portable fp16 | 777 ms · kernels fp16 | 233 ms · kernels fp16 | 504 ms · kernels fp16 | 3539 ms · kernels fp16 |
| [`swinir-m-x4-real`](models/restoration.md#swinir) | 3829 ms · portable fp16 | 3382 ms · portable fp16 | 778 ms · kernels fp16 | 230 ms · kernels fp16 | 509 ms · kernels fp16 | 3630 ms · kernels fp16 |
| [`uvdoc`](models/restoration.md#uvdoc) | 28.9 ms · portable fp16 | 20.1 ms · portable fp16 | – | – | – | 8.53 ms · kernels fp16 |

#### Volume, 200x200

| model | Apple M1 Pro 16 GB | Apple M1 Pro 16 GB (MLX, fp16) | NVIDIA L4 | NVIDIA L40S | NVIDIA A10 | Jetson Orin Nano Super 8 GB |
|---|---|---|---|---|---|---|
| [`nnfoundation-cnn`](models/volume.md#nnfoundation) | 3302 ms · portable fp16 | 2214 ms · portable fp16 | 240 ms · kernels fp16 | 78.8 ms · kernels fp16 | 153 ms · kernels fp16 | 881 ms · kernels fp16 |
| [`nninteractive`](models/volume.md#nninteractive) | 3525 ms · portable fp32 | 1864 ms · portable fp16 | 207 ms · kernels fp16 | 64.7 ms · kernels fp16 | 143 ms · kernels fp16 | 839 ms · kernels fp16 |
| [`totalsegmentator-total`](models/volume.md#totalsegmentator) | 23070 ms · portable fp16 | 15212 ms · portable fp16 | 1904 ms · kernels fp16 | 616 ms · kernels fp16 | 1300 ms · kernels fp16 | 7925 ms · kernels fp16 |
| [`totalsegmentator-total-3mm`](models/volume.md#totalsegmentator) | 537 ms · portable fp16 | 495 ms · portable fp16 | 91.0 ms · kernels fp16 | 42.4 ms · kernels fp16 | 54.9 ms · kernels fp16 | 241 ms · kernels fp16 |
| [`totalsegmentator-total-6mm`](models/volume.md#totalsegmentator) | 110 ms · portable fp16 | 94.5 ms · portable fp16 | – | – | – | 44.0 ms · kernels fp16 |
| [`totalsegmentator-v3-total`](models/volume.md#totalsegmentator) | 38295 ms · portable fp16 | 13473 ms · portable fp16 | – | – | – | 7855 ms · kernels fp16 |
| [`totalsegmentator-v3-total-3mm`](models/volume.md#totalsegmentator) | 1130 ms · portable fp16 | 461 ms · portable fp16 | – | – | – | 436 ms · kernels fp16 |
| [`totalsegmentator-v3-total-6mm`](models/volume.md#totalsegmentator) | 560 ms · portable fp16 | 76.9 ms · portable fp16 | – | – | – | 243 ms · kernels fp16 |
| [`totalsegmentator-v3-total-single`](models/volume.md#totalsegmentator) | OOM | 14434 ms · portable fp16 | – | – | – | OOM |
| [`totalsegmentator-v3-total-small`](models/volume.md#totalsegmentator) | 34866 ms · portable fp16 | 28079 ms · portable fp16 | – | – | – | 13042 ms · kernels fp16 |
| [`totalsegmentator-v3-total-small-3mm`](models/volume.md#totalsegmentator) | 866 ms · portable fp16 | 375 ms · portable fp16 | – | – | – | 393 ms · kernels fp16 |
<!-- devices:end -->

## RTX 5060 Ti 16 GB (reference)

<!-- tables:begin (tools/gen_docs.py, from docs/data/speed.jsonl) -->

### Stereo, KITTI 2015, 375x1242

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| aanet-plus-sceneflow | 65.7 | 55.4 | 53.2 | 27.5 | 2.0x | 1.9x | 1139 / 1210 | 464 / 534 | 239 / 344 |
| aanet-sceneflow | 75.4 | 47.9 | 41.0 | 31.0 | 1.5x | 1.3x | 363 / 428 | 303 / 386 | 203 / 292 |
| bridgedepth-rvc-pretrain | 169 | 121 | 114 | 94.7 | 1.3x | 1.2x | 1891 / 2006 | 1910 / 2006 | 1323 / 1446 |
| bridgedepth-sf | 164 | 118 | 111 | 92.1 | 1.3x | 1.2x | 1840 / 1970 | 1859 / 1954 | 1272 / 1394 |
| c-fast-foundationstereo | 203 | 143 | 98.0 | 50.9 | 2.8x | 1.9x | 1006 / 1138 | 728 / 1174 | 438 / 554 |
| c-foundationstereo-s | 2499 | 1121 | – | – | – | – | 2781 / 3204 | – | – |
| cas-gwcnet-c-sceneflow | 195 | 115 | 96.5 | 45.9 | 2.5x | 2.1x | 917 / 990 | 536 / 838 | 388 / 550 |
| cas-gwcnet-gc-sceneflow | 250 | 161 | 129 | 54.0 | 3.0x | 2.4x | 2634 / 2772 | 701 / 1344 | 414 / 730 |
| cfnet-sceneflow | 194 | 155 | – | – | – | – | 2211 / 2584 | – | – |
| crestereo-eth3d | 636 | 480 | 209 | 83.1 | 5.8x | 2.5x | 516 / 642 | 315 / 370 | 245 / 292 |
| defom-stereo-vitl-sceneflow | 947 | 509 | 404 | 184 | 2.8x | 2.2x | 2458 / 2610 | 2394 / 2538 | 1604 / 1846 |
| dlnr-middlebury | 292 | 168 | 117 | 70.6 | 2.4x | 1.7x | 1173 / 1334 | 915 / 1082 | 371 / 422 |
| dlnr-sceneflow | 292 | 168 | 117 | 71.5 | 2.4x | 1.6x | 1173 / 1334 | 915 / 1082 | 495 / 606 |
| fast-acvnet-generalization | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-acvnet-kitti12 | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-acvnet-kitti15 | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-acvnet-plus-generalization | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-plus-kitti12 | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-plus-kitti15 | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-plus-sceneflow | 35.4 | 26.4 | – | – | – | – | 468 / 506 | – | – |
| fast-acvnet-sceneflow | 28.1 | 24.1 | – | – | – | – | 461 / 486 | – | – |
| fast-foundationstereo | 203 | 142 | 97.8 | 51.0 | 2.8x | 1.9x | 1052 / 1108 | 728 / 1174 | 438 / 554 |
| foundationstereo-vit-l | 2801 | 1272 | 911 | 474 | 2.7x | 1.9x | 3614 / 3754 | 1693 / 2574 | 1594 / 2014 |
| foundationstereo-vit-s | 2139 | 1052 | 742 | 356 | 3.0x | 2.1x | 2388 / 2484 | 1077 / 1688 | 975 / 1244 |
| great-igev-eth3d | 659 | 425 | 301 | 126 | 3.4x | 2.4x | 2831 / 3074 | 1032 / 1528 | 572 / 704 |
| great-igev-kitti | 659 | 425 | 302 | 126 | 3.4x | 2.4x | 2831 / 3074 | 1032 / 1530 | 572 / 704 |
| great-igev-middlebury | 1055 | 705 | 494 | 175 | 4.0x | 2.8x | 10728 / 10974 | 1157 / 2078 | 1064 / 1630 |
| great-igev-sceneflow | 659 | 425 | 302 | 126 | 3.4x | 2.4x | 2831 / 3074 | 1032 / 1530 | 572 / 704 |
| gwcnet-g-sceneflow | 175 | 104 | 99.9 | 40.9 | 2.5x | 2.4x | 1622 / 1734 | 536 / 762 | 383 / 568 |
| gwcnet-gc-sceneflow | 183 | 107 | 103 | 46.4 | 2.3x | 2.2x | 1867 / 1976 | 603 / 720 | 515 / 632 |
| hitnet-eth3d | 63.1 | 46.0 | – | – | – | – | 746 / – | – | – |
| hitnet-middlebury-d400 | 177 | 130 | – | – | – | – | 2124 / – | – | – |
| igev-plusplus-eth3d | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-kitti12 | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-kitti15 | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-middlebury | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-plusplus-sceneflow | 575 | 383 | – | – | – | – | 976 / 1054 | – | – |
| igev-stereo-eth3d | 449 | 279 | 213 | 92.9 | 3.0x | 2.3x | 626 / 702 | 418 / 532 | 370 / 506 |
| igev-stereo-kitti12 | 449 | 279 | 213 | 93.0 | 3.0x | 2.3x | 626 / 702 | 418 / 534 | 370 / 506 |
| igev-stereo-kitti15 | 449 | 279 | 213 | 92.9 | 3.0x | 2.3x | 626 / 702 | 418 / 534 | 370 / 506 |
| igev-stereo-middlebury | 449 | 279 | 213 | 93.0 | 3.0x | 2.3x | 626 / 702 | 418 / 534 | 370 / 506 |
| igev-stereo-sceneflow | 449 | 279 | 213 | 92.8 | 3.0x | 2.3x | 626 / 702 | 418 / 534 | 370 / 506 |
| las2-h | 51.1 | 36.4 | – | – | – | – | 352 / 386 | – | – |
| las2-l | 46.9 | 30.1 | 30.9 | 8.96 | 3.4x | 3.4x | 422 / 488 | 424 / 458 | 169 / 380 |
| las2-m | 23.9 | 20.0 | 23.2 | 5.28 | 3.8x | 4.4x | 360 / 404 | 360 / 386 | 136 / 332 |
| las2-s | 19.3 | 17.3 | – | – | – | – | 345 / 382 | – | – |
| mocha-v1-sceneflow | 648 | 451 | 319 | 165 | 2.7x | 1.9x | 1430 / 1608 | 664 / 910 | 596 / 698 |
| mocha-v2-sceneflow | 615 | 398 | 313 | 163 | 2.4x | 1.9x | 1411 / 1588 | 664 / 910 | 596 / 698 |
| monster-mix-all | 993 | 995 | – | – | – | – | 2733 / 2958 | – | – |
| monster-plusplus-mix-all | 1012 | 1009 | 432 | 195 | 5.2x | 2.2x | 2810 / 3018 | 1214 / 1420 | 1308 / 1660 |
| monster-sceneflow | 993 | 995 | – | – | – | – | 2733 / 2958 | – | – |
| nmrf-sceneflow | 122 | 78.1 | 56.9 | 44.5 | 1.8x | 1.3x | 587 / 634 | 444 / 566 | 271 / 332 |
| psmnet-sceneflow | 248 | 204 | – | – | – | – | 1950 / 1990 | – | – |
| raft-stereo-eth3d | 543 | 291 | 215 | 87.7 | 3.3x | 2.4x | 816 / 872 | 476 / 552 | 282 / 362 |
| raft-stereo-middlebury | 543 | 291 | 215 | 87.7 | 3.3x | 2.4x | 816 / 872 | 476 / 552 | 282 / 362 |
| raft-stereo-sceneflow | 543 | 291 | 215 | 87.7 | 3.3x | 2.4x | 816 / 872 | 476 / 552 | 282 / 362 |
| rt-monster-plusplus-mix-all | 91.8 | 91.3 | – | – | – | – | 1051 / 1106 | – | – |
| s2m2-l | 597 | 283 | – | 120 | 2.4x | – | 1747 / 1998 | – | 831 / 988 |
| s2m2-m | 356 | 184 | – | 78.2 | 2.4x | – | 1080 / 1284 | – | 491 / 542 |
| s2m2-s | 163 | 99.1 | 91.5 | 38.3 | 2.6x | 2.4x | 676 / 748 | 633 / 750 | 287 / 400 |
| s2m2-xl | 1063 | 529 | – | 212 | 2.5x | – | 3315 / 3484 | – | 1502 / 1614 |
| selective-igev-eth3d-finetune | 637 | 422 | – | – | – | – | 698 / 740 | – | – |
| selective-igev-eth3d-train | 637 | 422 | 278 | 111 | 3.8x | 2.5x | 698 / 740 | 419 / 548 | 366 / 506 |
| selective-igev-kitti12 | 637 | 422 | 278 | 111 | 3.8x | 2.5x | 698 / 740 | 419 / 548 | 366 / 506 |
| selective-igev-kitti15 | 637 | 422 | 279 | 111 | 3.8x | 2.5x | 698 / 740 | 419 / 548 | 366 / 506 |
| selective-igev-middlebury-finetune | 637 | 422 | 279 | 111 | 3.8x | 2.5x | 698 / 740 | 419 / 548 | 366 / 506 |
| selective-igev-middlebury-train | 637 | 422 | 279 | 111 | 3.8x | 2.5x | 698 / 740 | 419 / 548 | 366 / 506 |
| selective-igev-sceneflow | 637 | 422 | 278 | 111 | 3.8x | 2.5x | 698 / 740 | 419 / 548 | 366 / 506 |
| waft-stereo-b | 380 | 208 | 193 | 67.9 | 3.1x | 2.8x | 1674 / 1860 | 1389 / 1670 | 624 / 702 |
| waft-stereo-s | 234 | 128 | 117 | 48.7 | 2.6x | 2.4x | 1326 / 1480 | 738 / 854 | 374 / 464 |

### Stereo, Middlebury 2014 half, 994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| aanet-plus-sceneflow | 263 | 194 | 148 | 77.5 | 2.5x | 1.9x | 3652 / 3784 | 1142 / 1506 | 677 / 922 |
| aanet-sceneflow | 289 | 178 | 115 | 75.9 | 2.3x | 1.5x | 1000 / 1126 | 849 / 1076 | 539 / 866 |
| bridgedepth-rvc-pretrain | 629 | 470 | 444 | 355 | 1.3x | 1.3x | 2903 / 3200 | 2707 / 2924 | 2097 / 2322 |
| bridgedepth-sf | 616 | 460 | 438 | 350 | 1.3x | 1.3x | 2852 / 3144 | 2656 / 2872 | 2046 / 2270 |
| c-fast-foundationstereo | 741 | 527 | 330 | 135 | 3.9x | 2.4x | 2892 / 2996 | 2110 / 3414 | 1196 / 1516 |
| c-foundationstereo-s | OOM | 3874 | 3628 | – | – | – | 8338 / 12870 | 3863 / 6034 | – |
| cas-gwcnet-c-sceneflow | 656 | 389 | 327 | 153 | 2.5x | 2.1x | 2791 / 2970 | 1675 / 2578 | 1199 / 1656 |
| cas-gwcnet-gc-sceneflow | 862 | 567 | 472 | 358 | 1.6x | 1.3x | 8317 / 8730 | 2338 / 2794 | 2272 / 2514 |
| cfnet-sceneflow | 659 | 545 | – | – | – | – | 6765 / 7880 | – | – |
| crestereo-eth3d | 1980 | 1597 | 724 | 229 | 7.0x | 3.2x | 1541 / 1752 | 810 / 946 | 644 / 732 |
| defom-stereo-vitl-sceneflow | 4175 | 2816 | 1531 | 659 | 4.3x | 2.3x | 8639 / 8766 | 4362 / 4838 | 3154 / 3566 |
| dlnr-middlebury | 978 | 598 | 398 | 213 | 2.8x | 1.9x | 3004 / 3552 | 2635 / 3142 | 860 / 962 |
| dlnr-sceneflow | 978 | 598 | 398 | 214 | 2.8x | 1.9x | 3004 / 3552 | 2635 / 3142 | 1236 / 1606 |
| fast-acvnet-generalization | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-acvnet-kitti12 | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-acvnet-kitti15 | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-acvnet-plus-generalization | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-plus-kitti12 | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-plus-kitti15 | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-plus-sceneflow | 138 | 80.9 | – | – | – | – | 1441 / 1522 | – | – |
| fast-acvnet-sceneflow | 101 | 60.6 | – | – | – | – | 1421 / 1506 | – | – |
| fast-foundationstereo | 741 | 527 | 330 | 135 | 3.9x | 2.4x | 2939 / 3306 | 2110 / 3414 | 1196 / 1576 |
| foundationstereo-vit-l | 9228 | 4237 | 2989 | 1438 | 2.9x | 2.1x | 8286 / 8750 | 2426 / 3576 | 2334 / 3806 |
| foundationstereo-vit-s | 7129 | 3609 | 2511 | 1114 | 3.2x | 2.3x | 6987 / 7280 | 1806 / 3268 | 1679 / 2794 |
| great-igev-eth3d | 2252 | 1458 | 1086 | 393 | 3.7x | 2.8x | 8861 / 9206 | 1401 / 2718 | 1192 / 1564 |
| great-igev-kitti | 2252 | 1458 | 1086 | 393 | 3.7x | 2.8x | 8861 / 9206 | 1401 / 2718 | 1192 / 1564 |
| great-igev-middlebury | OOM | OOM | 1785 | 579 | – | 3.1x | – | 1875 / 2078 | 1482 / 2628 |
| great-igev-sceneflow | 2252 | 1458 | 1086 | 393 | 3.7x | 2.8x | 8861 / 9206 | 1401 / 2718 | 1192 / 1564 |
| gwcnet-g-sceneflow | 604 | 352 | 334 | 131 | 2.7x | 2.6x | 5105 / 5414 | 1622 / 2464 | 1128 / 1816 |
| gwcnet-gc-sceneflow | 632 | 365 | 353 | 257 | 1.4x | 1.4x | 5887 / 6214 | 2082 / 2402 | 1768 / 1962 |
| hitnet-eth3d | 234 | 182 | – | – | – | – | 2433 / – | – | – |
| hitnet-middlebury-d400 | 637 | 483 | – | – | – | – | 6831 / – | – | – |
| igev-plusplus-eth3d | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-kitti12 | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-kitti15 | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-middlebury | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-plusplus-sceneflow | 2012 | 1278 | – | – | – | – | 2891 / 3108 | – | – |
| igev-stereo-eth3d | 1518 | 941 | 763 | 281 | 3.4x | 2.7x | 1789 / 1936 | 1236 / 1486 | 835 / 1168 |
| igev-stereo-kitti12 | 1518 | 941 | 763 | 281 | 3.4x | 2.7x | 1789 / 1936 | 1236 / 1486 | 835 / 1168 |
| igev-stereo-kitti15 | 1518 | 941 | 763 | 281 | 3.4x | 2.7x | 1789 / 1936 | 1236 / 1486 | 835 / 1168 |
| igev-stereo-middlebury | 1518 | 941 | 763 | 281 | 3.4x | 2.7x | 1789 / 1936 | 1236 / 1486 | 835 / 1168 |
| igev-stereo-sceneflow | 1518 | 941 | 763 | 280 | 3.4x | 2.7x | 1789 / 1936 | 1236 / 1486 | 835 / 1168 |
| las2-h | 205 | 135 | – | – | – | – | 1022 / 1084 | – | – |
| las2-l | 154 | 90.8 | 80.3 | 29.9 | 3.0x | 2.7x | 1010 / 1082 | 1036 / 1098 | 397 / 600 |
| las2-m | 79.1 | 52.4 | 54.1 | 18.3 | 2.9x | 3.0x | 948 / 1000 | 972 / 1026 | 329 / 572 |
| las2-s | 62.0 | 43.5 | – | – | – | – | 933 / 978 | – | – |
| mocha-v1-sceneflow | 2148 | 1456 | 1057 | 451 | 3.2x | 2.3x | 3637 / 3982 | 1634 / 2088 | 1408 / 1676 |
| mocha-v2-sceneflow | 2054 | 1295 | 1033 | 446 | 2.9x | 2.3x | 3576 / 3982 | 1634 / 2088 | 1409 / 1674 |
| monster-mix-all | 4275 | 4277 | – | – | – | – | 6382 / 6430 | – | – |
| monster-plusplus-mix-all | 4339 | 4334 | 1634 | 635 | 6.8x | 2.6x | 6382 / 6430 | 2194 / 2620 | 1842 / 2198 |
| monster-sceneflow | 4275 | 4277 | – | – | – | – | 6382 / 6430 | – | – |
| nmrf-sceneflow | 445 | 313 | 208 | 164 | 1.9x | 1.3x | 1656 / 2054 | 1204 / 1556 | 777 / 924 |
| psmnet-sceneflow | 760 | 608 | – | – | – | – | 6015 / 6090 | – | – |
| raft-stereo-eth3d | 1775 | 1037 | 746 | 273 | 3.8x | 2.7x | 2516 / 2628 | 1388 / 1492 | 765 / 802 |
| raft-stereo-middlebury | 1775 | 1037 | 746 | 273 | 3.8x | 2.7x | 2516 / 2628 | 1388 / 1492 | 765 / 802 |
| raft-stereo-sceneflow | 1775 | 1037 | 746 | 273 | 3.8x | 2.7x | 2516 / 2628 | 1388 / 1492 | 765 / 802 |
| rt-monster-plusplus-mix-all | 252 | 251 | – | – | – | – | 2922 / 3044 | – | – |
| s2m2-l | 1934 | 1005 | – | 376 | 2.7x | – | 3248 / 4090 | – | 1249 / 1568 |
| s2m2-m | 1242 | 666 | – | 248 | 2.7x | – | 2371 / 2920 | – | 876 / 1162 |
| s2m2-s | 582 | 350 | 348 | 113 | 3.1x | 3.1x | 1759 / 1986 | 1733 / 1930 | 686 / 820 |
| s2m2-xl | 3510 | 1796 | – | 682 | 2.6x | – | 5606 / 6080 | – | 2092 / 2274 |
| selective-igev-eth3d-finetune | 2201 | 1455 | – | – | – | – | 2013 / 2152 | – | – |
| selective-igev-eth3d-train | 2201 | 1455 | 998 | 341 | 4.3x | 2.9x | 2013 / 2152 | 1238 / 1486 | 832 / 1172 |
| selective-igev-kitti12 | 2201 | 1455 | 998 | 341 | 4.3x | 2.9x | 2013 / 2152 | 1238 / 1486 | 832 / 1172 |
| selective-igev-kitti15 | 2201 | 1455 | 998 | 341 | 4.3x | 2.9x | 2013 / 2152 | 1238 / 1486 | 832 / 1172 |
| selective-igev-middlebury-finetune | 2201 | 1455 | 998 | 341 | 4.3x | 2.9x | 2013 / 2152 | 1238 / 1486 | 832 / 1172 |
| selective-igev-middlebury-train | 2201 | 1455 | 998 | 341 | 4.3x | 2.9x | 2013 / 2152 | 1238 / 1486 | 832 / 1172 |
| selective-igev-sceneflow | 2201 | 1455 | 998 | 341 | 4.3x | 2.9x | 2013 / 2152 | 1238 / 1486 | 832 / 1172 |
| waft-stereo-b | 1898 | 1140 | 1137 | 269 | 4.2x | 4.2x | 5743 / 5876 | 5775 / 5852 | 1312 / 1518 |
| waft-stereo-s | 1252 | 689 | 651 | 196 | 3.5x | 3.3x | 3314 / 3398 | 1617 / 1958 | 842 / 1050 |

### Stereo, synthetic, 994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): portable | kernels |
|---|---|---|---|---|---|---|---|
| bridgedepth-rvc-pretrain | – | – | 444 | 355 | 1.2x | 2836 / 3144 | 2226 / 2522 |
| c-fast-foundationstereo | – | – | – | 135 | – | – | 1124 / 1242 |
| c-foundationstereo-s | OOM | – | 3631 | 1300 | 2.8x | 4357 / 4950 | 2232 / 3648 |
| cas-gwcnet-gc-sceneflow | – | – | 438 | 180 | 2.4x | 2116 / 4468 | 1265 / 2250 |
| cfnet-sceneflow | – | – | 372 | 143 | 2.6x | 1822 / 2496 | 951 / 1390 |
| defom-stereo-vitl-sceneflow | – | – | 1436 | 617 | 2.3x | 3109 / 3452 | 2400 / 3696 |
| dlnr-middlebury | – | – | 399 | 215 | 1.9x | 1502 / 1976 | 851 / 982 |
| fast-acvnet-generalization | – | – | 54.1 | 36.1 | 1.5x | 691 / 1090 | 541 / 670 |
| fast-acvnet-kitti12 | – | – | 54.0 | 36.1 | 1.5x | 691 / 1090 | 541 / 670 |
| fast-acvnet-kitti15 | – | – | 54.0 | 36.1 | 1.5x | 691 / 1090 | 541 / 670 |
| fast-acvnet-plus-generalization | – | – | 63.8 | 38.6 | 1.7x | 689 / 1090 | 537 / 654 |
| fast-acvnet-plus-kitti12 | – | – | 63.8 | 38.6 | 1.7x | 689 / 1090 | 537 / 654 |
| fast-acvnet-plus-kitti15 | – | – | 63.8 | 38.6 | 1.7x | 689 / 1090 | 537 / 654 |
| fast-acvnet-plus-sceneflow | – | – | 63.8 | 38.6 | 1.7x | 689 / 1090 | 537 / 654 |
| fast-acvnet-sceneflow | – | – | 54.0 | 36.2 | 1.5x | 691 / 1090 | 541 / 670 |
| fast-foundationstereo | – | – | – | 135 | – | – | 1124 / 1242 |
| foundationstereo-vit-l | – | – | 2992 | 1432 | 2.1x | 2923 / 3136 | 2597 / 2920 |
| great-igev-eth3d | – | – | – | 393 | – | – | 1137 / 1730 |
| great-igev-kitti | – | – | – | 391 | – | – | 1137 / 1732 |
| great-igev-middlebury | OOM | OOM | 1787 | 580 | 3.1x | 1605 / 2474 | 1472 / 1642 |
| great-igev-sceneflow | – | – | – | 392 | – | – | 1137 / 1730 |
| gwcnet-gc-sceneflow | – | – | 343 | 149 | 2.3x | 1825 / 2890 | 1543 / 1956 |
| hitnet-eth3d | – | – | 67.6 | 22.8 | 3.0x | 867 / 1960 | 623 / 754 |
| hitnet-middlebury-d400 | – | – | 176 | 49.0 | 3.6x | 1701 / 3222 | 1207 / 1600 |
| igev-plusplus-eth3d | – | – | 1067 | 383 | 2.8x | 1585 / 2150 | 961 / 1510 |
| igev-plusplus-kitti12 | – | – | 1067 | 385 | 2.8x | 1585 / 2150 | 961 / 1510 |
| igev-plusplus-kitti15 | – | – | 1067 | 384 | 2.8x | 1585 / 2150 | 961 / 1510 |
| igev-plusplus-middlebury | – | – | 1067 | 384 | 2.8x | 1585 / 2150 | 961 / 1510 |
| igev-plusplus-sceneflow | – | – | 1067 | 384 | 2.8x | 1585 / 2150 | 961 / 1510 |
| las2-h | – | – | 113 | 53.6 | 2.1x | 1002 / 1046 | 872 / 960 |
| las2-l | – | – | 75.7 | 30.1 | 2.5x | 648 / 716 | 268 / 362 |
| las2-m | – | – | 37.1 | 18.1 | 2.1x | 584 / 664 | 235 / 336 |
| las2-s | – | – | 27.9 | 14.3 | 1.9x | 557 / 608 | 226 / 320 |
| monster-mix-all | – | – | 1585 | 623 | 2.5x | 1943 / 2246 | 1844 / 2200 |
| monster-plusplus-mix-all | – | – | – | 657 | – | – | 2438 / 2754 |
| monster-sceneflow | – | – | 1585 | 624 | 2.5x | 1943 / 2246 | 1844 / 2200 |
| psmnet-sceneflow | – | – | 308 | 140 | 2.2x | 1914 / 2896 | 1747 / 1960 |
| raft-stereo-eth3d | – | – | – | 275 | – | – | 722 / 738 |
| raft-stereo-middlebury | – | – | – | 274 | – | – | 722 / 758 |
| raft-stereo-sceneflow | – | – | – | 274 | – | – | 722 / 758 |
| rt-monster-plusplus-mix-all | – | – | 95.8 | 48.2 | 2.0x | 1025 / 1276 | 836 / 954 |
| s2m2-l | – | – | 1017 | – | – | 3234 / 3816 | – |
| s2m2-m | – | – | 670 | – | – | 2289 / 2766 | – |
| s2m2-xl | – | – | 1824 | – | – | 4811 / 5234 | – |
| selective-igev-eth3d-finetune | – | – | 996 | 340 | 2.9x | 1229 / 1486 | 823 / 1194 |
| waft-stereo-b | – | – | 1092 | 388 | 2.8x | 3014 / 4398 | 1664 / 1932 |
| waft-stereo-s | – | – | – | 284 | – | – | 954 / 1102 |

### Depth, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| any2full-b | 994x1482 | – | 108 | 26.8 | 17.2 | 6.3x | 1.6x | 1109 / 1160 | 538 / 596 | 442 / 550 |
| any2full-l | 994x1482 | – | 269 | 67.7 | 42.3 | 6.4x | 1.6x | 2436 / 2788 | 1178 / 1250 | 1042 / 1254 |
| any2full-s | 994x1482 | – | 47.5 | 12.4 | 8.10 | 5.9x | 1.5x | 646 / 670 | 274 / 312 | 192 / 290 |
| da3-base | 518x770 | – | – | 9.66 | 5.32 | – | 1.8x | – | 318 / 378 | 317 / 378 |
| da3-giant-1.1 | 994x1482 | – | – | 71.5 | 45.1 | – | 1.6x | – | 2634 / 2728 | 2491 / 2702 |
| da3-large-1.1 | 994x1482 | – | – | 30.0 | 16.1 | – | 1.9x | – | 988 / 1088 | 824 / 848 |
| da3-small | 518x770 | – | – | 4.83 | 2.80 | – | 1.7x | – | 144 / 208 | 145 / 208 |
| da3metric-large | 994x1482 | – | – | 24.3 | 14.4 | – | 1.7x | – | 811 / 868 | 779 / 868 |
| da3mono-large | 994x1482 | – | – | 24.1 | 14.4 | – | 1.7x | – | 814 / 868 | 782 / 868 |
| da3nested-giant-large-1.1 | 994x1482 | – | – | 92.5 | 53.7 | – | 1.7x | – | 3118 / 3194 | 3112 / 3178 |
| depth-anything-v2-b | 518x770 | 88.8 | 53.8 | 18.5 | 10.6 | 5.1x | 1.8x | 928 / 1026 | 441 / 550 | 317 / 434 |
| depth-anything-v2-l | 518x770 | 240 | 136 | 54.7 | 31.2 | 4.3x | 1.8x | 2560 / 2654 | 1013 / 1176 | 864 / 1016 |
| depth-anything-v2-metric-hypersim-b | 994x1482 | – | – | 18.9 | 10.7 | – | 1.8x | – | 454 / 550 | 330 / 444 |
| depth-anything-v2-metric-hypersim-l | 994x1482 | – | – | 54.9 | 31.5 | – | 1.7x | – | 1026 / 1180 | 875 / 1034 |
| depth-anything-v2-metric-hypersim-s | 994x1482 | – | – | 7.72 | 4.82 | – | 1.6x | – | 244 / 294 | 138 / 192 |
| depth-anything-v2-metric-vkitti-b | 994x1482 | – | – | 18.9 | 10.7 | – | 1.8x | – | 454 / 550 | 330 / 444 |
| depth-anything-v2-metric-vkitti-l | 994x1482 | – | – | 55.0 | 31.5 | – | 1.7x | – | 1026 / 1180 | 875 / 1034 |
| depth-anything-v2-metric-vkitti-s | 994x1482 | – | – | 7.72 | 4.75 | – | 1.6x | – | 244 / 294 | 138 / 192 |
| depth-anything-v2-s | 518x770 | 45.5 | 38.1 | 7.62 | 4.62 | 8.2x | 1.6x | 373 / 418 | 232 / 276 | 126 / 178 |
| depth-pro | 994x1482 | – | – | 521 | 274 | – | 1.9x | – | 3036 / 3298 | 2221 / 2504 |
| depthfm-v1 | 994x1482 | OOM | OOM | 4895 | 2167 | – | 2.3x | – | 4863 / 6420 | 3724 / 4224 |
| distill-any-depth-b | 994x1482 | – | – | 18.7 | 10.7 | – | 1.8x | – | 454 / 550 | 330 / 444 |
| distill-any-depth-l | 994x1482 | – | – | 55.0 | 31.4 | – | 1.8x | – | 1026 / 1180 | 875 / 1034 |
| distill-any-depth-s | 994x1482 | – | – | 7.72 | 4.73 | – | 1.6x | – | 244 / 294 | 138 / 192 |
| lingbot-depth | 994x1482 | – | 297 | 280 | 160 | 1.9x | 1.8x | 2267 / 2338 | 1559 / 1872 | 1243 / 1360 |
| lingbot-depth-dc | 994x1482 | – | 297 | 281 | 160 | 1.9x | 1.8x | 2267 / 2338 | 1559 / 1872 | 1243 / 1360 |
| lotus-normal-d-v1-1 | 994x1482 | – | 344 | 269 | 114 | 3.0x | 2.4x | 3835 / 3898 | 2650 / 3130 | 2446 / 2712 |
| lotus-normal-g-v1-1 | 994x1482 | – | 344 | 269 | 115 | 3.0x | 2.3x | 3836 / 3898 | 2650 / 3130 | 2446 / 2710 |
| marigold-depth-v1-1 | 994x1482 | – | – | 410 | 188 | – | 2.2x | – | 2648 / 3168 | 2448 / 2708 |
| marigold-normals-lcm-v0-1 | 994x1482 | – | 280 | 273 | 118 | 2.4x | 2.3x | 3441 / 3640 | 2665 / 3134 | 2345 / 2472 |
| marigold-normals-v1-1 | 994x1482 | – | 283 | 274 | 109 | 2.6x | 2.5x | 3441 / 3640 | 2646 / 2940 | 2220 / 2408 |
| marigold-v2-depth | 994x1482 | – | OOM | 4763 | 3805 | – | 1.3x | – | 1408 / 1838 | 1408 / 1838 |
| metric3d-vit-large | 994x1482 | – | – | 165 | 90.8 | – | 1.8x | – | 1143 / 1322 | 1260 / 1406 |
| midas-dpt-beit-large-512 | 518x770 | 399 | 320 | 75.6 | 50.2 | 6.4x | 1.5x | 2759 / 2858 | 975 / 1418 | 962 / 1106 |
| moge-2-vitb-normal | 994x1482 | – | – | 74.4 | 35.8 | – | 2.1x | – | 694 / 990 | 870 / 992 |
| moge-2-vitl-normal | 518x770 | 500 | 169 | 136 | 70.4 | 2.4x | 1.9x | 2326 / 2418 | 1121 / 1476 | 1187 / 1316 |
| moge-2-vits-normal | 994x1482 | – | – | 56.3 | 26.9 | – | 2.1x | – | 536 / 814 | 713 / 860 |
| moge-3-vitl | 994x1482 | – | – | 326 | 137 | – | 2.4x | – | 1364 / 1738 | 1176 / 1262 |
| omni-dc | 994x1482 | – | 875 | 396 | 246 | 3.6x | 1.6x | 5966 / 6732 | 2680 / 4998 | 2607 / 4052 |
| pointdit-b-512 | 994x1482 | – | – | 31.1 | 18.4 | – | 1.7x | – | 446 / 504 | 446 / 520 |
| pointdit-l-512 | 994x1482 | – | – | 94.6 | 56.3 | – | 1.7x | – | 1297 / 1430 | 1318 / 1608 |
| prompt-depth-anything-l | 994x1482 | 572 | 381 | 112 | 61.6 | – | – | 2544 / 3268 | 1091 / 1390 | 1084 / 1336 |
| prompt-depth-anything-s | 994x1482 | 81.4 | 74.2 | 17.5 | 10.7 | – | – | 592 / 878 | 306 / 408 | 248 / 418 |
| sapiens2-normal-0.4b | 2048x1536 | – | – | 152 | 79.8 | – | 1.9x | – | 1423 / 1500 | 1295 / 1520 |
| sapiens2-normal-1b | 2048x1536 | – | – | 370 | 190 | – | 1.9x | – | 3494 / 3564 | 3366 / 3526 |
| stablenormal-turbo | 994x1482 | – | 299 | 290 | 128 | 2.3x | 2.3x | 4156 / 4374 | 3345 / 3820 | 3028 / 3192 |
| unidepth-v2-vitl14 | 994x1482 | – | – | – | 62.2 | – | – | – | – | 994 / 1292 |
| unik3d-vitl | 518x770 | 123 | 123 | 99.2 | 57.6 | 2.1x | 1.7x | 3220 / 3530 | 1172 / 1492 | 957 / 1220 |
| video-depth-anything-metric-s | 994x1482 | 1812 | 1437 | 160 | 48.3 | – | 3.3x | 5609 / 8422 | 1083 / 1764 | 691 / 1086 |
| video-depth-anything-s | 994x1482 | 1814 | 1441 | 160 | 48.3 | – | 3.3x | 5609 / 8422 | 1083 / 1764 | 691 / 1086 |
| zipdepth-base | 994x1482 | – | – | – | 2.33 | – | – | – | – | 87 / 112 |
| zipdepth-base-npu | 994x1482 | – | – | – | 2.35 | – | – | – | – | 80 / 92 |
| zoedepth-nk | 994x1482 | – | – | 124 | – | – | – | – | 1843 / 1944 | – |

### Depth, Middlebury 2014 half, 994x1482

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| da3-base | – | – | 9.92 | 5.22 | – | 1.9x | – | 327 / 438 | 308 / 438 |
| da3-giant-1.1 | 410 | 227 | 81.8 | 44.2 | 5.1x | 1.9x | 8590 / 8718 | 2638 / 4608 | 2628 / 2710 |
| da3-large-1.1 | 208 | 166 | 37.4 | 17.1 | 9.7x | 2.2x | 3374 / 3472 | 992 / 1350 | 985 / 1090 |
| da3-small | – | – | 5.05 | 2.71 | – | 1.9x | – | 174 / 268 | 151 / 248 |
| da3metric-large | 128 | 85.1 | 24.1 | 14.7 | 5.8x | 1.6x | 2996 / 3050 | 815 / 1328 | 811 / 868 |
| da3mono-large | 127 | 85.2 | 23.9 | 14.6 | 5.8x | 1.6x | 2997 / 3052 | 818 / 1328 | 814 / 868 |
| da3nested-giant-large-1.1 | 533 | 308 | 108 | 58.2 | 5.3x | 1.9x | 10332 / 10402 | 3275 / 5914 | 3271 / 3378 |
| depth-anything-v2-b | 93.6 | 63.2 | 18.7 | 10.6 | 6.0x | 1.8x | 928 / 1026 | 459 / 550 | 334 / 450 |
| depth-anything-v2-l | 245 | 140 | 54.8 | 31.7 | 4.4x | 1.7x | 2560 / 2654 | 1030 / 1180 | 879 / 1034 |
| depth-anything-v2-metric-hypersim-b | 91.4 | 60.7 | – | – | – | – | 928 / 1026 | – | – |
| depth-anything-v2-metric-hypersim-l | 246 | 141 | – | – | – | – | 2560 / 2654 | – | – |
| depth-anything-v2-metric-hypersim-s | 53.0 | 43.6 | – | – | – | – | 373 / 418 | – | – |
| depth-anything-v2-metric-vkitti-b | 90.8 | 60.6 | – | – | – | – | 928 / 1026 | – | – |
| depth-anything-v2-metric-vkitti-l | 245 | 141 | – | – | – | – | 2560 / 2654 | – | – |
| depth-anything-v2-metric-vkitti-s | 46.1 | 36.0 | – | – | – | – | 373 / 418 | – | – |
| depth-anything-v2-s | 53.6 | 41.0 | 7.65 | 4.64 | 8.8x | 1.6x | 373 / 418 | 248 / 294 | 141 / 194 |
| depth-pro | 1776 | 569 | – | – | – | – | 3828 / 4294 | – | – |
| distill-any-depth-b | 90.5 | 59.8 | – | – | – | – | 928 / 1026 | – | – |
| distill-any-depth-l | 244 | 139 | – | – | – | – | 2560 / 2654 | – | – |
| distill-any-depth-s | 45.3 | 35.2 | – | – | – | – | 373 / 418 | – | – |
| marigold-depth-v1-1 | 963 | 439 | – | – | – | – | 3414 / 3580 | – | – |
| metric3d-vit-large | 629 | 438 | – | – | – | – | 3275 / 3350 | – | – |
| midas-dpt-beit-large-512 | 386 | 333 | 78.8 | 50.2 | 6.6x | 1.6x | 2759 / 2898 | 992 / 1418 | 979 / 1100 |
| moge-2-vitb-normal | 237 | 102 | – | – | – | – | 1469 / 1596 | – | – |
| moge-2-vitl-normal | 501 | 171 | 136 | 70.8 | 2.4x | 1.9x | 2339 / 2438 | 1138 / 1492 | 1316 / 1456 |
| moge-2-vits-normal | 162 | 82.6 | – | – | – | – | 1193 / 1268 | – | – |
| moge-3-vitl | 843 | 486 | – | – | – | – | 2505 / 2630 | – | – |
| pointdit-b-512 | 105 | 48.7 | – | – | – | – | 1214 / 1246 | – | – |
| pointdit-l-512 | 335 | 112 | – | – | – | – | 3953 / 4010 | – | – |
| unidepth-v2-vitl14 | 132 | 132 | 99.8 | 66.4 | 2.0x | 1.5x | 3230 / 3508 | 1208 / 1472 | 1211 / 1472 |
| unik3d-vitl | 134 | 134 | 107 | 63.0 | 2.1x | 1.7x | 3307 / 3570 | 1063 / 1152 | 994 / 1282 |
| zipdepth-base | 4.44 | 7.35 | 2.99 | – | – | – | 136 / 174 | 98 / 120 | – |
| zipdepth-base-npu | 4.37 | 7.32 | 3.01 | – | – | – | 137 / 178 | 98 / 120 | – |
| zoedepth-nk | 408 | 271 | 124 | 69.5 | 3.9x | 1.8x | 2040 / 2146 | 2037 / 2124 | 1722 / 2160 |

### Depth, COCO val2017 000000003156.jpg (one person) resized to the input size, 2048x1536

| model | time (ms): original fp32 | original | portable | peak memory (MiB, allocated / reserved): original | portable |
|---|---|---|---|---|---|
| sapiens2-normal-0.4b | 659 | 178 | 159 | 3234 / 4306 | 1432 / 1900 |
| sapiens2-normal-1b | 1753 | 440 | 374 | 9461 / 9914 | 3504 / 4156 |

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
| alexnet.tv_in1k | 224x224 | 1.17 | 1.82 | 0.970 | 0.723 | 1.6x | 1.3x | 383 / 404 | 151 / 224 | 153 / 276 |
| coatnet_0_rw_224.sw_in1k | 224x224 | 7.64 | 9.59 | 6.49 | 1.39 | 5.5x | 4.7x | 194 / 210 | 102 / 124 | 98 / 166 |
| coatnet_1_rw_224.sw_in1k | 224x224 | 12.3 | 15.7 | 10.7 | 2.12 | 5.8x | 5.0x | 277 / 294 | 132 / 158 | 136 / 258 |
| coatnet_2_rw_224.sw_in12k_ft_in1k | 224x224 | 14.6 | 15.7 | 11.9 | 3.40 | 4.3x | 3.5x | 466 / 470 | 207 / 240 | 211 / 294 |
| coatnet_nano_rw_224.sw_in1k | 224x224 | 7.88 | 10.6 | 7.23 | 1.25 | 6.3x | 5.8x | 124 / 146 | 74 / 86 | 72 / 138 |
| coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k | 224x224 | 13.9 | 18.3 | 12.3 | 2.06 | 6.7x | 6.0x | 278 / 296 | 132 / 158 | 136 / 260 |
| coatnet_rmlp_1_rw_224.sw_in1k | 224x224 | 14.0 | 18.4 | 12.4 | 2.09 | 6.7x | 6.0x | 278 / 296 | 131 / 156 | 136 / 230 |
| coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k | 224x224 | 15.3 | 18.6 | 10.5 | 3.41 | 4.5x | 3.1x | 466 / 470 | 239 / 260 | 219 / 332 |
| coatnet_rmlp_2_rw_224.sw_in1k | 224x224 | 15.3 | 18.6 | 10.6 | 2.40 | 6.4x | 4.4x | 466 / 472 | 239 / 260 | 219 / 330 |
| coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k | 384x384 | 27.9 | 17.9 | 14.0 | 4.13 | 4.3x | 3.4x | 516 / 528 | 309 / 358 | 392 / 758 |
| coatnet_rmlp_nano_rw_224.sw_in1k | 224x224 | 8.95 | 12.1 | 8.09 | 1.28 | 7.0x | 6.3x | 124 / 146 | 78 / 106 | 72 / 138 |
| convnext_base.fb_in1k | 224x224 | 7.77 | 11.2 | 5.84 | 2.00 | 3.9x | 2.9x | 541 / 566 | 211 / 234 | 208 / 236 |
| convnext_base.fb_in22k_ft_in1k | 224x224 | 7.78 | 11.3 | 5.84 | 2.01 | 3.9x | 2.9x | 541 / 566 | 211 / 234 | 208 / 236 |
| convnext_base.fb_in22k_ft_in1k_384 | 224x224 | 11.6 | 11.2 | 5.79 | 3.05 | 3.7x | 1.9x | 549 / 562 | 229 / 252 | 213 / 232 |
| convnext_large.fb_in1k | 224x224 | 10.7 | 11.5 | 5.81 | 3.28 | 3.2x | 1.8x | 1166 / 1180 | 423 / 432 | 419 / 434 |
| convnext_large.fb_in22k_ft_in1k | 224x224 | 10.7 | 11.5 | 5.88 | 3.28 | 3.2x | 1.8x | 1166 / 1180 | 423 / 432 | 419 / 434 |
| convnext_large.fb_in22k_ft_in1k_384 | 224x224 | 22.9 | 11.5 | 6.11 | 5.21 | 2.2x | 1.2x | 1177 / 1260 | 449 / 492 | 426 / 454 |
| convnext_small.fb_in1k | 224x224 | 7.44 | 11.3 | 5.97 | 1.84 | 4.1x | 3.2x | 321 / 338 | 136 / 150 | 134 / 152 |
| convnext_small.fb_in22k_ft_in1k | 224x224 | 7.51 | 11.3 | 5.84 | 1.84 | 4.1x | 3.2x | 321 / 338 | 136 / 150 | 134 / 152 |
| convnext_small.fb_in22k_ft_in1k_384 | 224x224 | 8.04 | 11.2 | 5.82 | 2.53 | 3.2x | 2.3x | 328 / 338 | 150 / 172 | 138 / 152 |
| convnext_tiny.fb_in1k | 224x224 | 4.05 | 6.14 | 3.31 | 1.15 | 3.5x | 2.9x | 198 / 216 | 94 / 110 | 92 / 110 |
| convnext_tiny.fb_in22k_ft_in1k | 224x224 | 4.11 | 6.13 | 3.34 | 1.15 | 3.6x | 2.9x | 198 / 216 | 94 / 110 | 92 / 110 |
| convnext_tiny.fb_in22k_ft_in1k_384 | 224x224 | 4.59 | 6.05 | 3.30 | 1.56 | 2.9x | 2.1x | 204 / 216 | 108 / 132 | 96 / 110 |
| convnextv2_base.fcmae_ft_in22k_in1k | 224x224 | 10.7 | 14.6 | 10.2 | 3.05 | 3.5x | 3.3x | 542 / 566 | 220 / 234 | 206 / 326 |
| davit_base.msft_in1k | 224x224 | 13.4 | 20.0 | 11.7 | 2.09 | 6.4x | 5.6x | 537 / 548 | 212 / 224 | 209 / 244 |
| davit_small.msft_in1k | 224x224 | 13.0 | 18.8 | 12.8 | 1.88 | 6.9x | 6.8x | 319 / 324 | 136 / 150 | 134 / 168 |
| davit_tiny.msft_in1k | 224x224 | 6.93 | 9.88 | 6.33 | 1.27 | 5.4x | 5.0x | 196 / 204 | 96 / 116 | 97 / 172 |
| deit_base_patch16_224.fb_in1k | 224x224 | 6.39 | 5.46 | 2.89 | 1.47 | 3.7x | 2.0x | 531 / 548 | 203 / 226 | 210 / 240 |
| densenet121.tv_in1k | 224x224 | 10.7 | 13.6 | 9.68 | 1.39 | 7.7x | 7.0x | 80 / 102 | 53 / 70 | 51 / 110 |
| dinov2_vitl14_lc | 224x224 | 22.4 | 10.8 | 5.43 | 4.88 | 2.2x | 1.1x | 1782 / 1806 | 623 / 1228 | 626 / 684 |
| docling-figure-classifier-v2.5 | 224x224 | 6.98 | 7.73 | 4.92 | 0.856 | 8.2x | 5.7x | 47 / 66 | 46 / 70 | 42 / 80 |
| efficientformer_l1.snap_dist_in1k | 224x224 | 4.87 | 6.40 | 3.72 | 0.762 | 6.4x | 4.9x | 104 / 124 | 93 / 104 | 92 / 212 |
| efficientformer_l3.snap_dist_in1k | 224x224 | 8.39 | 11.0 | 6.37 | 1.24 | 6.8x | 5.1x | 214 / 236 | 161 / 216 | 161 / 234 |
| efficientformer_l7.snap_dist_in1k | 224x224 | 12.3 | 15.9 | 9.65 | 2.00 | 6.2x | 4.8x | 505 / 522 | 300 / 324 | 309 / 374 |
| efficientformerv2_l.snap_dist_in1k | 224x224 | 19.9 | 29.0 | 17.1 | 1.90 | 10.5x | 9.0x | 186 / 198 | 93 / 144 | 100 / 178 |
| efficientformerv2_s0.snap_dist_in1k | 224x224 | 8.16 | 11.8 | 7.62 | 0.857 | 9.5x | 8.9x | 55 / 64 | 44 / 64 | 44 / 70 |
| efficientformerv2_s1.snap_dist_in1k | 224x224 | 10.1 | 14.9 | 8.91 | 0.984 | 10.3x | 9.1x | 70 / 80 | 50 / 88 | 51 / 80 |
| efficientformerv2_s2.snap_dist_in1k | 224x224 | 15.2 | 21.8 | 13.9 | 1.38 | 11.0x | 10.1x | 108 / 116 | 64 / 104 | 66 / 90 |
| efficientnet_b0.tv_in1k | 224x224 | 5.64 | 7.91 | 4.98 | 0.884 | 6.4x | 5.6x | 64 / 84 | 48 / 96 | 46 / 94 |
| efficientnet_b4.tv_in1k | 224x224 | 11.1 | 15.7 | 9.93 | 2.02 | 5.5x | 4.9x | 147 / 174 | 89 / 114 | 90 / 118 |
| efficientnet_v2_s.tv_in1k | 224x224 | 12.1 | 16.6 | 10.2 | 1.91 | 6.3x | 5.3x | 159 / 176 | 81 / 126 | 81 / 132 |
| efficientvit_b2.r288_in1k | 224x224 | 10.7 | 14.7 | 12.9 | 1.21 | 8.8x | 10.7x | 173 / 194 | 85 / 144 | 88 / 142 |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 224x224 | 83.7 | 32.1 | 18.2 | 14.1 | 2.3x | 1.3x | 1819 / 1864 | 648 / 664 | 652 / 786 |
| falconsai-nsfw-vit | 224x224 | 6.76 | 5.74 | 2.83 | 1.43 | 4.0x | 2.0x | 200 / 226 | 201 / 226 | 209 / 240 |
| fastvit_sa24.apple_dist_in1k | 256x256 | 7.10 | 10.9 | 6.36 | 1.51 | 4.7x | 4.2x | 157 / 176 | 85 / 118 | 82 / 140 |
| fastvit_t12.apple_dist_in1k | 256x256 | 3.61 | 5.66 | 3.36 | 0.884 | 4.1x | 3.8x | 77 / 84 | 55 / 66 | 54 / 88 |
| fastvit_t8.apple_dist_in1k | 256x256 | 3.07 | 4.91 | 3.44 | 0.807 | 3.8x | 4.3x | 57 / 76 | 45 / 118 | 45 / 88 |
| focalnet_base_lrf.ms_in1k | 224x224 | 18.0 | 22.1 | 15.5 | 3.29 | 5.5x | 4.7x | 546 / 560 | 212 / 234 | 219 / 302 |
| focalnet_base_srf.ms_in1k | 224x224 | 17.1 | 20.0 | 14.2 | 2.81 | 6.1x | 5.0x | 542 / 558 | 211 / 234 | 217 / 300 |
| focalnet_small_lrf.ms_in1k | 224x224 | 16.8 | 22.0 | 15.8 | 3.02 | 5.6x | 5.2x | 323 / 338 | 136 / 152 | 136 / 216 |
| focalnet_small_srf.ms_in1k | 224x224 | 15.9 | 20.1 | 14.0 | 2.54 | 6.3x | 5.5x | 320 / 336 | 136 / 152 | 134 / 212 |
| focalnet_tiny_lrf.ms_in1k | 224x224 | 8.92 | 11.4 | 8.07 | 1.83 | 4.9x | 4.4x | 199 / 208 | 95 / 118 | 92 / 154 |
| focalnet_tiny_srf.ms_in1k | 224x224 | 8.39 | 10.4 | 7.36 | 1.59 | 5.3x | 4.6x | 197 / 206 | 95 / 118 | 91 / 154 |
| hgnetv2_b0.ssld_stage2_ft_in1k | 224x224 | 4.45 | 5.89 | 3.46 | 0.650 | 6.8x | 5.3x | 68 / 72 | 48 / 70 | 46 / 84 |
| hgnetv2_b1.ssld_stage2_ft_in1k | 224x224 | 4.57 | 6.17 | 3.47 | 0.690 | 6.6x | 5.0x | 70 / 92 | 50 / 68 | 47 / 84 |
| hgnetv2_b2.ssld_stage2_ft_in1k | 224x224 | 6.25 | 7.98 | 4.55 | 0.854 | 7.3x | 5.3x | 98 / 118 | 59 / 94 | 57 / 100 |
| hgnetv2_b3.ssld_stage2_ft_in1k | 224x224 | 7.16 | 9.30 | 5.22 | 1.02 | 7.0x | 5.1x | 127 / 140 | 76 / 114 | 67 / 108 |
| hgnetv2_b4.ssld_stage2_ft_in1k | 224x224 | 7.06 | 8.41 | 4.53 | 0.955 | 7.4x | 4.7x | 147 / 166 | 82 / 116 | 73 / 126 |
| hgnetv2_b5.ssld_stage2_ft_in1k | 224x224 | 11.4 | 13.8 | 7.04 | 1.38 | 8.3x | 5.1x | 260 / 280 | 114 / 150 | 115 / 174 |
| hgnetv2_b6.ssld_stage2_ft_in1k | 224x224 | 16.5 | 17.9 | 9.44 | 2.19 | 7.5x | 4.3x | 465 / 490 | 198 / 224 | 189 / 238 |
| inception_v3.tv_in1k | 224x224 | 7.88 | 10.3 | 5.13 | 1.38 | 5.7x | 3.7x | 185 / 206 | 120 / 164 | 119 / 184 |
| mobilenet_v2.tv2_in1k | 224x224 | 3.60 | 5.14 | 2.95 | 0.555 | 6.5x | 5.3x | 54 / 72 | 43 / 70 | 42 / 64 |
| mobilenet_v3_large.tv2_in1k | 224x224 | 4.33 | 6.20 | 3.80 | 0.661 | 6.6x | 5.7x | 65 / 80 | 46 / 76 | 46 / 68 |
| mobilenetv1_100.ra4_e3600_r224_in1k | 224x224 | 2.19 | 2.96 | 1.77 | 0.487 | 4.5x | 3.6x | 58 / 74 | 44 / 70 | 43 / 64 |
| mobilenetv4_conv_medium.e500_r256_in1k | 224x224 | 5.78 | 7.77 | 3.91 | 0.752 | 7.7x | 5.2x | 90 / 106 | 54 / 86 | 55 / 76 |
| pplcnet-doc-ori | 224x224 | 2.90 | 3.21 | 2.06 | 0.476 | 6.1x ‡ | 4.3x | 62 / 62 | 38 / 48 | 38 / 62 |
| regnety_160.tv2_in1k | 224x224 | 12.1 | 12.2 | 8.08 | 1.94 | 6.2x | 4.2x | 512 / 524 | 208 / 250 | 200 / 376 |
| repvit_m0_9.dist_300e_in1k | 224x224 | 8.45 | 12.7 | 5.35 | 0.882 | 9.6x | 6.1x | 65 / 84 | 45 / 76 | 45 / 50 |
| repvit_m0_9.dist_450e_in1k | 224x224 | 8.55 | 12.6 | 5.41 | 0.876 | 9.8x | 6.2x | 65 / 84 | 45 / 76 | 45 / 50 |
| repvit_m1_0.dist_300e_in1k | 224x224 | 8.79 | 12.6 | 5.29 | 0.899 | 9.8x | 5.9x | 75 / 92 | 48 / 78 | 48 / 52 |
| repvit_m1_0.dist_450e_in1k | 224x224 | 8.80 | 12.6 | 5.44 | 0.899 | 9.8x | 6.1x | 75 / 92 | 48 / 78 | 48 / 52 |
| repvit_m1_1.dist_300e_in1k | 224x224 | 8.14 | 11.7 | 5.03 | 0.864 | 9.4x | 5.8x | 84 / 98 | 51 / 62 | 51 / 56 |
| repvit_m1_1.dist_450e_in1k | 224x224 | 8.07 | 11.7 | 4.99 | 0.859 | 9.4x | 5.8x | 84 / 98 | 51 / 62 | 51 / 56 |
| repvit_m1_5.dist_300e_in1k | 224x224 | 13.9 | 20.4 | 8.55 | 1.28 | 10.9x | 6.7x | 118 / 124 | 62 / 94 | 62 / 68 |
| repvit_m1_5.dist_450e_in1k | 224x224 | 13.9 | 20.5 | 8.71 | 1.29 | 10.8x | 6.8x | 118 / 124 | 62 / 94 | 62 / 68 |
| repvit_m2_3.dist_300e_in1k | 224x224 | 17.9 | 26.1 | 11.1 | 1.76 | 10.2x | 6.3x | 170 / 184 | 80 / 128 | 80 / 112 |
| repvit_m2_3.dist_450e_in1k | 224x224 | 18.2 | 26.1 | 10.9 | 1.76 | 10.4x | 6.2x | 170 / 184 | 80 / 128 | 80 / 112 |
| resnet152.tv2_in1k | 224x224 | 12.8 | 16.3 | 8.51 | 1.94 | 6.6x | 4.4x | 378 / 390 | 153 / 200 | 153 / 246 |
| resnet18.tv_in1k | 224x224 | 1.91 | 2.44 | 1.44 | 0.570 | 3.4x | 2.5x | 105 / 130 | 59 / 88 | 58 / 142 |
| resnet50.tv2_in1k | 224x224 | 4.74 | 5.84 | 3.15 | 0.927 | 5.1x | 3.4x | 180 / 192 | 89 / 142 | 85 / 126 |
| shufflenet_v2_x1_0.tv_in1k | 224x224 | 4.79 | 6.53 | 3.72 | 0.967 | 5.0x | 3.8x | 47 / 48 | 39 / 48 | 54 / 66 |
| shvit_s1.in1k | 224x224 | 8.41 | 11.1 | 6.75 | 0.888 | 9.5x | 7.6x | 70 / 76 | 47 / 58 | 47 / 56 |
| shvit_s2.in1k | 224x224 | 8.37 | 11.1 | 6.76 | 0.976 | 8.6x | 6.9x | 99 / 120 | 56 / 88 | 57 / 82 |
| shvit_s3.in1k | 224x224 | 9.40 | 12.5 | 8.11 | 0.995 | 9.4x | 8.1x | 115 / 134 | 62 / 112 | 62 / 88 |
| shvit_s4.in1k | 256x256 | 11.5 | 14.6 | 9.13 | 1.17 | 9.8x | 7.8x | 129 / 146 | 67 / 90 | 68 / 92 |
| squeezenet1_1.tv_in1k | 224x224 | 1.72 | 2.63 | 1.78 | 0.472 | 3.6x | 3.8x | 10 / 30 | 7 / 28 | 8 / 12 |
| starnet_s1.in1k | 224x224 | 4.57 | 7.29 | 3.88 | 0.683 | 6.7x | 5.7x | 51 / 60 | 41 / 52 | 41 / 56 |
| starnet_s2.in1k | 224x224 | 3.64 | 5.63 | 3.02 | 0.578 | 6.3x | 5.2x | 55 / 64 | 43 / 54 | 43 / 58 |
| starnet_s3.in1k | 224x224 | 4.96 | 7.67 | 4.19 | 0.715 | 6.9x | 5.9x | 67 / 76 | 47 / 60 | 47 / 64 |
| starnet_s4.in1k | 224x224 | 6.84 | 11.3 | 5.63 | 0.912 | 7.5x | 6.2x | 77 / 86 | 50 / 66 | 51 / 72 |
| swin_base_patch4_window7_224.ms_in22k_ft_in1k | 224x224 | 15.0 | 19.1 | 10.8 | 2.10 | 7.1x | 5.1x | 538 / 550 | 211 / 230 | 221 / 250 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 224x224 | 5.95 | 8.27 | 4.89 | 0.994 | 6.0x | 4.9x | 106 / 122 | 65 / 78 | 61 / 94 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 224x224 | 6.05 | 8.37 | 4.90 | 1.23 | 4.9x | 4.0x | 168 / 188 | 89 / 140 | 83 / 120 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 384x384 | 5.84 | 7.95 | 4.62 | 1.91 | 3.1x | 2.4x | 270 / 290 | 160 / 194 | 133 / 172 |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 512x512 | 11.2 | 8.13 | 4.62 | 3.34 | 2.4x | 1.4x | 525 / 570 | 313 / 332 | 257 / 278 |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 224x224 | 5.92 | 8.54 | 5.00 | 0.940 | 6.3x | 5.3x | 71 / 90 | 52 / 74 | 48 / 90 |
| vgg16.tv_in1k | 224x224 | 3.62 | 4.09 | 1.99 | 1.50 | 2.4x | 1.3x | 825 / 846 | 313 / 372 | 332 / 388 |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 224x224 | 6.33 | 5.48 | 3.02 | 1.48 | 3.7x | 2.0x | 531 / 548 | 205 / 390 | 210 / 240 |
| vit_so400m_patch14_siglip_378.webli_ft_in1k | 224x224 | 76.9 | 25.8 | 13.6 | 13.1 | 2.0x | 1.0x | 2495 / 2564 | 900 / 1052 | 889 / 916 |
| wd-convnext-tagger-v3 | 448x448 | 15.3 | 9.60 | 6.11 | 4.57 | 2.1x | 1.3x | 259 / 292 | 262 / 308 | 241 / 324 |
| wd-eva02-large-tagger-v3 | 448x448 | 84.4 | 26.6 | 18.3 | 14.1 | 1.9x | 1.3x | 668 / 684 | 685 / 886 | 687 / 826 |
| wd-vit-large-tagger-v3 | 448x448 | 76.8 | 19.9 | 13.0 | 12.8 | 1.6x | 1.0x | 662 / 682 | 671 / 756 | 669 / 676 |
| wd-vit-tagger-v3 | 448x448 | 19.0 | 5.78 | 4.08 | 4.18 | 1.4x | 1.0x | 231 / 242 | 248 / 334 | 243 / 250 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Classification, real figure (depth-fm assets/figures/sota-comparison.jpg), 1543x679

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| docling-figure-classifier-v2.5 | 6.30 | 7.17 | 4.99 | 2.91 | 2.2x | 1.7x | 67 / 78 | 67 / 94 | 67 / 94 |

### Segmentation, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| bisenet-face-parsing | 1024x2048 | 25.0 | 24.3 | 3.19 | 2.38 | 10.2x ‡ | 1.3x | 155 / 202 | 151 / 202 | 162 / 208 |
| deeplabv3-r101-d8-ade20k | 1024x2048 | 108 | 54.8 | 48.2 | 20.2 | 2.7x | 2.4x | 2031 / 2162 | 413 / 644 | 358 / 400 |
| deeplabv3plus-r101-d8-ade20k | 1024x2048 | 104 | 53.4 | 47.5 | 18.0 | 3.0x | 2.6x | 1891 / 2024 | 398 / 628 | 359 / 432 |
| dinov2-b-linear-ade20k | 1024x2048 | 115 | 40.1 | 33.8 | 19.8 | 2.0x | 1.7x | 2063 / 2426 | 623 / 808 | 630 / 822 |
| dinov2-l-linear-ade20k | 1024x2048 | 332 | 95.7 | 85.2 | 51.5 | 1.9x | 1.7x | 3308 / 3726 | 1030 / 1294 | 1038 / 1240 |
| dinov2-s-linear-ade20k | 1024x2048 | 55.8 | 24.7 | 18.8 | 11.8 | 2.1x | 1.6x | 1694 / 2046 | 493 / 558 | 496 / 550 |
| eomt-l-dinov2-ade20k | 1024x2048 | 178 | 63.7 | 51.2 | 34.9 | 1.8x | 1.5x | 3827 / 4086 | 1358 / 1678 | 960 / 1304 |
| eomt-l-dinov3-ade20k | 1024x2048 | 186 | 72.1 | 55.0 | 38.8 | 1.9x | 1.4x | 3822 / 4086 | 1356 / 1680 | 959 / 1306 |
| fcn-r101-d8-ade20k | 1024x2048 | 94.2 | 47.0 | 41.1 | 16.6 | 2.8x | 2.5x | 1925 / 2102 | 329 / 568 | 292 / 374 |
| hrnet-w48-fcn-ade20k | 1024x2048 | 48.1 | 54.8 | 27.6 | 11.2 | 4.3x | 2.5x | 1915 / 2010 | 334 / 540 | 268 / 350 |
| mask2former-swinl-ade20k | 1024x2048 | 244 | 145 | 101 | 50.2 | 2.9x | 2.0x | 3572 / 3878 | 1077 / 1656 | 926 / 1216 |
| oneformer-swinl-ade20k | 1024x2048 | 307 | 205 | 136 | 70.1 | 2.9x | 1.9x | 7395 / 7792 | 1781 / 2384 | 1687 / 1998 |
| pspnet-r101-d8-ade20k | 1024x2048 | 92.5 | 47.2 | 49.1 | 25.0 | 1.9x | 2.0x | 1922 / 2222 | 352 / 582 | 338 / 368 |
| sapiens-seg-0.3b-goliath | 1024x2048 | 466 | 173 | 133 | 83.3 | 2.1x | 1.6x | 2520 / 2724 | 1281 / 1624 | 1281 / 1600 |
| sapiens-seg-1b-goliath | 1024x2048 | 1189 | 354 | 277 | 170 | 2.1x | 1.6x | 5721 / 5906 | 2883 / 3362 | 2883 / 3286 |
| sapiens2-seg-0.4b | 2048x1536 | – | – | 123 | 62.5 | – | 2.0x | – | 1073 / 1200 | 1014 / 1218 |
| sapiens2-seg-1b | 2048x1536 | – | – | 336 | 170 | – | 2.0x | – | 3102 / 3442 | 3044 / 3480 |
| segformer-b0-ade20k | 1024x2048 | 17.2 | 17.4 | 11.8 | 2.94 | 5.9x | 4.0x | 1590 / 1766 | 248 / 278 | 121 / 170 |
| segformer-b2-clothes | 1024x2048 | 20.0 | 14.7 | 8.81 | 3.85 | 3.8x | 2.3x | 451 / 480 | 205 / 270 | 156 / 214 |
| segformer-b5-ade20k | 1024x2048 | 132 | 72.0 | 39.3 | 25.6 | 2.8x | 1.5x | 2531 / 2620 | 445 / 632 | 361 / 474 |
| segformer-b5-face-parsing | 1024x2048 | 39.9 | 37.0 | 23.4 | 9.53 | 3.9x | 2.5x | 561 / 590 | 332 / 398 | 279 / 338 |
| segnext-mscan-b-ade20k | 1024x2048 | 44.8 | 33.9 | 28.6 | 12.4 | 2.7x | 2.3x | 1727 / 1838 | 287 / 344 | 193 / 230 |
| segnext-mscan-l-ade20k | 1024x2048 | 69.7 | 52.2 | 43.3 | 20.8 | 2.5x | 2.1x | 1849 / 1894 | 328 / 430 | 279 / 312 |
| segnext-mscan-s-ade20k | 1024x2048 | 28.6 | 23.3 | 18.9 | 8.12 | 2.9x | 2.3x | 1649 / 1700 | 260 / 322 | 167 / 206 |
| segnext-mscan-t-ade20k | 1024x2048 | 21.1 | 23.8 | 16.2 | 5.82 | 3.6x | 2.8x | 1593 / 1648 | 242 / 280 | 118 / 166 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Segmentation, COCO val2017 000000003156.jpg (one person) resized to the input size, 2048x1536

| model | time (ms): original fp32 | original | portable | peak memory (MiB, allocated / reserved): original | portable |
|---|---|---|---|---|---|
| sapiens2-seg-0.4b | 479 | 137 | 122 | 2670 / 3206 | 1082 / 1264 |
| sapiens2-seg-1b | 1520 | 396 | 333 | 8766 / 9664 | 3111 / 3412 |

### Matting, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| ben2 | 201 | 109 | 54.2 | 3.7x | 2.0x | 2466 / 2772 | 1177 / 1830 | 693 / 1032 |
| birefnet | 234 | 119 | 81.8 | 2.9x | 1.5x | 1666 / 1930 | 1010 / 1284 | 1077 / 1294 |
| birefnet-hr-matting | – | 480 | 194 | – | 2.5x | – | 2605 / 2818 | 2054 / 2610 |
| birefnet-lite | 75.1 | 51.5 | 35.5 | 2.1x | 1.4x | 913 / 974 | 582 / 780 | 608 / 846 |
| birefnet-matting | – | 119 | 50.4 | – | 2.4x | – | 1035 / 1192 | 867 / 1050 |
| birefnet-portrait | – | 119 | 50.3 | – | 2.4x | – | 1035 / 1192 | 867 / 1050 |
| inspyrenet | 241 | 107 | 47.1 | 5.1x | 2.3x | 3240 / 3262 | 1159 / 1876 | 1077 / 1524 |
| inspyrenet-fast | 71.1 | 38.5 | 11.0 | 6.5x | 3.5x | 810 / 836 | 369 / 498 | 370 / 478 |
| isnet | 38.5 | 17.6 | 8.91 | 4.3x | 2.0x | 993 / 1042 | 500 / 522 | 241 / 334 |
| isnet-general-use | 38.5 | 17.6 | 8.91 | 4.3x | 2.0x | 993 / 1042 | 500 / 522 | 241 / 334 |
| matanyone | 1220 | 845 | 459 | 2.7x | 1.8x | 2978 / 3208 | 2083 / 2712 | 1421 / 1564 |
| rmbg-2.0 | 149 | 119 | 82.0 | 1.8x | 1.5x | 1672 / 1990 | 1010 / 1284 | 1077 / 1294 |
| u2net | 15.9 | 8.67 | 4.43 | 3.6x | 2.0x | 476 / 502 | 240 / 278 | 160 / 236 |
| u2net-human-seg | 16.0 | 8.77 | 4.43 | 3.6x | 2.0x | 476 / 502 | 240 / 278 | 160 / 236 |
| u2netp | 14.8 | 8.47 | 2.50 | 5.9x | 3.4x | 280 / 314 | 139 / 178 | 72 / 130 |
| vitmatte-b | 257 | 178 | 75.3 | 3.4x | 2.4x | 5070 / 5128 | 715 / 1240 | 731 / 1054 |
| vitmatte-s | 140 | 98.2 | 47.2 | 3.0x | 2.1x | 2536 / 2582 | 564 / 898 | 595 / 868 |

### Matting, YouTubeMatte youtubematte_motion/0004 (100 frames), 100x288x512

| model | time (ms): portable | peak memory (MiB, allocated / reserved): portable |
|---|---|---|
| matanyone | 1721 | 414 / 496 |

### Edges, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|
| anyline | 585 | 45.2 | 13.6 | 3.3x | 909 / 1002 | 648 / 702 | 252 / 312 |
| hed | 38.5 | 11.0 | 5.22 | 2.1x | 300 / 324 | 194 / 250 | 170 / 224 |
| lineart | 29.8 | 18.3 | 9.19 | 2.0x | 221 / 264 | 222 / 284 | 160 / 224 |
| lineart-anime | 25.2 | 7.12 | 4.71 | 1.5x | 407 / 448 | 218 / 256 | 218 / 284 |
| lineart-coarse | 30.4 | 18.3 | 9.20 | 2.0x | 221 / 264 | 222 / 284 | 160 / 224 |
| mlsd | 35.6 | 8.51 | 6.69 | 1.3x | 185 / 212 | 133 / 208 | 134 / 208 |
| pidinet | 35.9 | 13.0 | 8.78 | 1.5x | 339 / 368 | 331 / 388 | 259 / 302 |
| teed | 29.6 | 3.95 | 1.26 | 3.1x | 149 / 184 | 122 / 146 | 59 / 84 |

### Promptable segmentation, synthetic, 1024x1024

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| clipseg | – | 15.3 | 4.59 | 2.82 | 5.4x ‡ | 1.6x | 346 / 404 | 333 / 364 | 341 / 412 |
| edgetam | 22.0 | 24.7 | 9.39 | 7.22 | 3.0x ‡ | 1.3x | 351 / 470 | 123 / 164 | 123 / 150 |
| efficientvit-sam-l0 | 26.9 | 26.3 | 11.1 | 4.48 | 5.9x | 2.5x | 211 / 232 | 158 / 190 | 168 / 272 |
| efficientvit-sam-l1 | 30.1 | 29.9 | 14.4 | 5.18 | 5.8x | 2.8x | 260 / 278 | 183 / 234 | 202 / 254 |
| efficientvit-sam-l2 | 34.4 | 34.4 | 17.8 | 6.03 | 5.7x | 3.0x | 313 / 344 | 209 / 240 | 226 / 326 |
| efficientvit-sam-xl0 | 46.9 | 28.2 | 19.0 | 9.75 | 2.9x | 1.9x | 654 / 670 | 433 / 506 | 401 / 492 |
| efficientvit-sam-xl1 | 72.6 | 40.9 | 28.9 | 15.3 | 2.7x | 1.9x | 984 / 1022 | 586 / 676 | 569 / 686 |
| insid3-vitl16 | 1649 | 713 | 255 | 141 | 5.1x | 1.8x | 2148 / 2226 | 986 / 1228 | 986 / 1778 |
| mobile-sam | 30.3 | 23.5 | 10.5 | 7.07 | 3.3x | 1.5x | 207 / 286 | 171 / 190 | 203 / 314 |
| sam-hq-vit-b | 172 | 103 | 46.2 | 24.4 | 4.2x | 1.9x | 1704 / 1756 | 374 / 516 | 356 / 456 |
| sam-hq-vit-h | 738 | 311 | 209 | 125 | 2.5x | 1.7x | 4266 / 4318 | 1469 / 1746 | 1474 / 1700 |
| sam-hq-vit-l | 412 | 202 | 112 | 59.3 | 3.4x | 1.9x | 2969 / 3018 | 819 / 1074 | 794 / 894 |
| sam-vit-b | 168 | 98.2 | 44.1 | 22.2 | 4.4x | 2.0x | 1769 / 1802 | 364 / 482 | 343 / 378 |
| sam-vit-h | 734 | 306 | 207 | 122 | 2.5x | 1.7x | 5295 / 5404 | 1453 / 1692 | 1458 / 1686 |
| sam-vit-l | 406 | 197 | 110 | 56.9 | 3.5x | 1.9x | 3411 / 3464 | 806 / 980 | 781 / 860 |
| sam2.1-hiera-base-plus | 107 | 47.2 | 31.1 | 17.1 | 2.8x | 1.8x | 823 / 870 | 403 / 558 | 365 / 404 |
| sam2.1-hiera-large | 242 | 86.4 | 67.4 | 38.0 | 2.3x | 1.8x | 1656 / 1724 | 733 / 948 | 685 / 710 |
| sam2.1-hiera-small | 74.8 | 41.8 | 17.9 | 11.0 | 3.8x | 1.6x | 618 / 662 | 307 / 422 | 277 / 334 |
| sam2.1-hiera-tiny | 66.3 | 38.0 | 15.8 | 9.69 | 3.9x | 1.6x | 577 / 636 | 293 / 410 | 263 / 322 |
| sam3 | 695 | 254 | 172 | 98.7 | 2.6x | 1.7x | 2052 / 2124 | 1849 / 2030 | 1896 / 2014 |
| sam3.1 | 699 | 259 | 166 | 93.7 | 2.8x | 1.8x | 1998 / 2106 | 1822 / 1924 | 1796 / 1842 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Promptable segmentation, EdgeTAM repo notebooks/images/truck.jpg, 1200x1800

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| edgetam | 48.5 | 39.0 | 9.42 | 7.27 | 5.4x | 1.3x | 351 / 470 | 142 / 158 | 141 / 172 |

### Detection, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| cellpose-sam | 2048x2048 | – | – | 2519 | 1454 | – | 1.7x | – | 1424 / 1922 | 1418 / 1820 |
| deepforest-bird | 800x1344 | 141 | 34.7 | 21.7 | 9.75 | 3.6x | 2.2x | 402 / 536 | 224 / 328 | 174 / 220 |
| deepforest-tree | 800x1344 | 142 | 35.8 | 22.2 | 10.2 | 3.5x | 2.2x | 402 / 536 | 224 / 328 | 174 / 220 |
| deim-l-coco | 800x1344 | – | 36.1 | 16.7 | 4.55 | 7.9x ‡ | 3.7x | 264 / 322 | 158 / 192 | 146 / 194 |
| deim-m-coco | 800x1344 | – | 31.4 | 14.0 | 3.48 | 9.0x ‡ | 4.0x | 210 / 250 | 130 / 156 | 124 / 152 |
| deim-n-coco | 800x1344 | – | 24.6 | 10.5 | 1.78 | 13.8x ‡ | 5.9x | 93 / 124 | 92 / 124 | 62 / 98 |
| deim-s-coco | 800x1344 | – | 26.4 | 11.5 | 2.44 | 10.8x ‡ | 4.7x | 154 / 180 | 108 / 138 | 105 / 130 |
| deim-x-coco | 800x1344 | – | 41.3 | 19.1 | 6.85 | 6.0x ‡ | 2.8x | 462 / 502 | 232 / 260 | 216 / 280 |
| detr-r101-coco | 800x1344 | 78.9 | 80.8 | 18.6 | 8.76 | 9.0x ‡ | 2.1x | 531 / 650 | 320 / 376 | 251 / 326 |
| detr-r50-coco | 800x1344 | 55.5 | 62.0 | 12.3 | 7.00 | 7.9x ‡ | 1.8x | 459 / 558 | 283 / 340 | 214 / 290 |
| dfine-l-coco | 800x1344 | 37.1 | 44.9 | 16.8 | 4.54 | 8.2x ‡ | 3.7x | 278 / 350 | 158 / 192 | 146 / 194 |
| dfine-m-coco | 800x1344 | 30.8 | 38.2 | 13.9 | 3.47 | 8.9x ‡ | 4.0x | 209 / 256 | 130 / 156 | 124 / 152 |
| dfine-n-coco | 800x1344 | 24.3 | 29.1 | 10.6 | 1.78 | 13.7x ‡ | 6.0x | 92 / 126 | 92 / 124 | 62 / 98 |
| dfine-s-coco | 800x1344 | 25.7 | 31.9 | 11.7 | 2.44 | 10.5x ‡ | 4.8x | 152 / 184 | 108 / 138 | 105 / 130 |
| dfine-x-coco | 800x1344 | 44.9 | 54.6 | 19.0 | 6.83 | 6.6x ‡ | 2.8x | 476 / 536 | 232 / 260 | 216 / 280 |
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 83.6 | 41.4 | 21.9 | 13.3 | 3.1x | 1.6x | 626 / 708 | 347 / 428 | 346 / 392 |
| grounding-dino-base | 800x1344 | – | 230 | 118 | 94.3 | 2.4x ‡ | 1.2x | 2895 / 3094 | 1009 / 1122 | 1009 / 1122 |
| grounding-dino-tiny | 800x1344 | – | 199 | 95.1 | 72.1 | 2.8x ‡ | 1.3x | 2541 / 2716 | 865 / 926 | 865 / 926 |
| llmdet-base | 800x1344 | 342 | 228 | 126 | 103 | 2.2x ‡ | 1.2x | 2923 / 3504 | 1113 / 1564 | 1113 / 1564 |
| llmdet-large | 800x1344 | 1226 | 852 | 415 | 308 | 2.8x ‡ | 1.3x | 9382 / 11462 | 1996 / 2230 | 1996 / 2168 |
| llmdet-tiny | 800x1344 | 274 | 200 | 103 | 80.5 | 2.5x ‡ | 1.3x | 2565 / 3086 | 994 / 1324 | 994 / 1324 |
| lw-detr-large-coco | 800x1344 | – | 22.8 | 10.2 | 5.63 | 4.0x ‡ | 1.8x | 355 / 382 | 213 / 252 | 201 / 278 |
| lw-detr-medium-coco | 800x1344 | – | 23.3 | 8.90 | 3.82 | 6.1x ‡ | 2.3x | 228 / 274 | 137 / 150 | 137 / 192 |
| lw-detr-small-coco | 800x1344 | – | 19.9 | 8.85 | 2.80 | 7.1x ‡ | 3.2x | 129 / 166 | 100 / 132 | 104 / 154 |
| lw-detr-tiny-coco | 800x1344 | – | 16.4 | 7.44 | 2.20 | 7.5x ‡ | 3.4x | 114 / 132 | 95 / 120 | 100 / 144 |
| lw-detr-xlarge-coco | 800x1344 | – | 25.5 | 12.1 | 9.47 | 2.7x ‡ | 1.3x | 762 / 850 | 360 / 388 | 349 / 412 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 85.4 | 43.5 | 23.5 | 14.9 | 2.9x | 1.6x | 604 / 650 | 357 / 428 | 357 / 412 |
| mm-grounding-dino-base | 800x1344 | – | 232 | 125 | 103 | 2.3x ‡ | 1.2x | 2895 / 3094 | 1113 / 1564 | 1113 / 1564 |
| mm-grounding-dino-large | 800x1344 | 1226 | 851 | 452 | 343 | 2.5x ‡ | 1.3x | 9382 / 11462 | 2508 / 3624 | 2508 / 3624 |
| mm-grounding-dino-tiny | 800x1344 | – | 202 | 95.1 | 72.1 | 2.8x ‡ | 1.3x | 2541 / 2716 | 866 / 928 | 866 / 928 |
| owlv2-b16 | 800x1344 | – | 92.3 | 30.9 | 23.8 | 3.9x ‡ | 1.3x | 921 / 960 | 429 / 490 | 427 / 488 |
| owlv2-l14 | 800x1344 | – | 212 | 156 | 110 | 1.9x ‡ | 1.4x | 2550 / 2606 | 1037 / 1182 | 1037 / 1170 |
| rf-detr-l-coco | 800x1344 | – | 11.8 | 10.3 | 4.85 | 2.4x | 2.1x | 219 / 240 | 150 / 170 | 150 / 198 |
| rf-detr-m-coco | 800x1344 | – | 11.8 | 10.5 | 3.46 | 3.4x | 3.0x | 140 / 174 | 137 / 164 | 137 / 168 |
| rf-detr-n-coco | 800x1344 | – | 10.5 | 9.34 | 2.08 | 5.0x | 4.5x | 118 / 160 | 117 / 128 | 117 / 154 |
| rf-detr-s-coco | 800x1344 | – | 11.2 | 9.85 | 2.96 | 3.8x | 3.3x | 189 / 238 | 129 / 158 | 129 / 162 |
| rf-detr-seg-2xl-coco | 800x1344 | – | 25.6 | 19.7 | 15.5 | 1.6x | 1.3x | 287 / 352 | 210 / 380 | 210 / 400 |
| rf-detr-seg-l-coco | 800x1344 | – | 15.3 | 13.6 | 6.17 | 2.5x | 2.2x | 459 / 492 | 151 / 174 | 151 / 178 |
| rf-detr-seg-m-coco | 800x1344 | – | 14.4 | 13.2 | 5.01 | 2.9x | 2.6x | 381 / 424 | 143 / 166 | 142 / 190 |
| rf-detr-seg-n-coco | 800x1344 | – | 13.0 | 11.4 | 3.40 | 3.8x | 3.4x | 255 / 298 | 126 / 154 | 126 / 158 |
| rf-detr-seg-s-coco | 800x1344 | – | 13.0 | 11.4 | 3.96 | 3.3x | 2.9x | 327 / 382 | 133 / 164 | 133 / 170 |
| rf-detr-seg-xl-coco | 800x1344 | – | 18.7 | 16.5 | 9.85 | 1.9x | 1.7x | 182 / 248 | 178 / 234 | 178 / 236 |
| rtdetrv2-l-coco | 800x1344 | 30.3 | 38.4 | 12.8 | 4.55 | 6.7x ‡ | 2.8x | 354 / 412 | 171 / 196 | 185 / 224 |
| rtdetrv2-m-coco | 800x1344 | 17.1 | 20.9 | 10.1 | 3.23 | 5.3x ‡ | 3.1x | 254 / 270 | 149 / 184 | 154 / 210 |
| rtdetrv2-ms-coco | 800x1344 | 24.7 | 22.5 | 9.97 | 3.77 | 6.0x ‡ | 2.6x | 309 / 358 | 161 / 182 | 162 / 212 |
| rtdetrv2-s-coco | 800x1344 | 14.1 | 16.8 | 8.38 | 2.58 | 5.5x ‡ | 3.3x | 192 / 220 | 127 / 162 | 128 / 184 |
| rtdetrv2-x-coco | 800x1344 | 36.3 | 46.8 | 15.2 | 6.78 | 5.4x ‡ | 2.2x | 589 / 622 | 249 / 278 | 252 / 320 |
| rtdetrv4-l-coco | 800x1344 | 28.5 | 36.2 | 17.3 | 4.56 | 6.2x ‡ | 3.8x | 268 / 312 | 158 / 192 | 146 / 194 |
| rtdetrv4-m-coco | 800x1344 | 24.8 | 31.3 | 14.1 | 3.49 | 7.1x ‡ | 4.0x | 213 / 252 | 130 / 156 | 124 / 152 |
| rtdetrv4-s-coco | 800x1344 | 21.2 | 26.3 | 11.5 | 2.46 | 8.6x ‡ | 4.7x | 155 / 194 | 108 / 136 | 105 / 130 |
| rtdetrv4-x-coco | 800x1344 | 34.3 | 41.6 | 19.0 | 6.85 | 5.0x ‡ | 2.8x | 473 / 530 | 232 / 260 | 216 / 280 |
| rtmdet-l-coco | 800x1344 | 19.5 | 20.4 | 9.55 | 4.82 | 4.0x ‡ | 2.0x | 332 / 356 | 173 / 224 | 158 / 302 |
| rtmdet-m-coco | 800x1344 | 14.7 | 17.8 | 7.67 | 3.73 | 3.9x ‡ | 2.1x | 168 / 198 | 93 / 112 | 78 / 172 |
| rtmdet-m-person | 800x1344 | 14.1 | 16.3 | 7.29 | 3.38 | 4.2x ‡ | 2.2x | 168 / 198 | 93 / 112 | 78 / 172 |
| rtmdet-nano-person | 800x1344 | 12.9 | 16.0 | 7.45 | 1.42 | 9.1x ‡ | 5.2x | 12 / 30 | 9 / 22 | 9 / 44 |
| rtmdet-s-coco | 800x1344 | 12.1 | 14.5 | 6.08 | 2.22 | 5.4x ‡ | 2.7x | 73 / 92 | 49 / 80 | 39 / 112 |
| rtmdet-tiny-coco | 800x1344 | 10.7 | 13.8 | 5.87 | 2.12 | 5.0x ‡ | 2.8x | 48 / 64 | 36 / 50 | 29 / 80 |
| rtmdet-x-coco | 800x1344 | 32.2 | 24.2 | 12.8 | 7.90 | 3.1x ‡ | 1.6x | 585 / 604 | 258 / 288 | 237 / 300 |
| tatr-detection | 800x1344 | 23.6 | 27.7 | 2.87 | 1.74 | – | 1.6x | 215 / 282 | 109 / 170 | 99 / 146 |
| tatr-structure | 800x1344 | 33.7 | 37.7 | 4.00 | 2.48 | – | 1.6x | 252 / 334 | 117 / 194 | 104 / 154 |
| tatr-structure-v1.1 | 800x1344 | 26.9 | 31.7 | 3.99 | 2.48 | – | 1.6x | 252 / 334 | 117 / 194 | 104 / 154 |
| yolox-l | 800x1344 | – | 15.1 | 7.91 | 4.34 | 3.5x ‡ | 1.8x | 265 / 298 | 157 / 184 | 142 / 250 |
| yolox-m | 800x1344 | – | 12.4 | 6.16 | 2.99 | 4.1x ‡ | 2.1x | 142 / 160 | 88 / 112 | 79 / 176 |
| yolox-s | 800x1344 | – | 10.4 | 5.38 | 1.96 | 5.3x ‡ | 2.7x | 67 / 90 | 51 / 80 | 44 / 108 |
| yolox-tiny | 800x1344 | – | 9.79 | 5.29 | 1.47 | 6.6x ‡ | 3.6x | 32 / 58 | 24 / 50 | 25 / 80 |
| yolox-x | 800x1344 | – | 17.2 | 11.3 | 7.22 | 2.4x ‡ | 1.6x | 450 / 504 | 250 / 288 | 243 / 286 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Detection, Cellpose test images, 2048x2048

| model | time (ms): original fp32 | original | portable | peak memory (MiB, allocated / reserved): original | portable |
|---|---|---|---|---|---|
| cellpose-sam | 9313 | 5948 | 3534 | 1577 / 2939 | 6922 / 8428 |

### Ocr, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| parseq | 32x128 | 15.9 | 19.6 | 8.12 | 2.52 | 6.3x ‡ | 3.2x | 126 / 144 | 84 / 90 | 84 / 126 |
| parseq-tiny | 32x128 | 14.6 | 18.0 | 7.69 | 1.56 | 9.3x ‡ | 4.9x | 56 / 58 | 46 / 66 | 46 / 100 |
| ppocrv5-mobile | 1080x1920 | 619 | 418 | 102 | 33.8 | 12.4x | 3.0x | 393 / 1005 | 303 / 526 | 233 / 292 |
| ppocrv5-server | 1080x1920 | – | 762 (fp32) | 241 | 85.2 | 8.9x | 2.8x | 2355 / 2901 | 617 / 1004 | 474 / 654 |
| ppocrv6-medium | 1080x1920 | – | 490 | 215 | 70.7 | 6.9x | 3.0x | 516 / 950 | 665 / 958 | 351 / 402 |
| ppocrv6-small | 1080x1920 | – | 386 | 78.6 | 32.0 | 12.1x | 2.5x | 415 / 1024 | 295 / 584 | 172 / 216 |
| ppocrv6-tiny | 1080x1920 | – | 203 | 40.9 | 17.6 | 11.5x | 2.3x | 196 / 355 | 263 / 336 | 129 / 146 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Vision language, synthetic, 480x640

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| florence-2-base | 129 | 99.0 | 99.5 | 58.1 | 1.7x | 1.7x | 656 / 674 | 662 / 706 | 787 / 864 |

### Pose, synthetic, 1080x1920

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| dwpose-l | 178 | 184 | 7.66 | 4.50 | 39.6x ‡ | 1.7x | 393 / 428 | 206 / 278 | 189 / 262 |
| dwpose-l-384 | 194 | 203 | 16.2 | 9.23 | 21.0x ‡ | 1.8x | 773 / 816 | 303 / 432 | 265 / 362 |
| dwpose-m | 169 | 164 | 5.73 | 3.32 | 49.5x ‡ | 1.7x | 756 / 792 | 164 / 216 | 155 / 208 |
| dwpose-s | 173 | 180 | 4.89 | 2.03 | 85.0x ‡ | 2.4x | 806 / 848 | 130 / 156 | 112 / 202 |
| dwpose-t | 160 | 174 | 4.46 | 1.92 | 83.2x ‡ | 2.3x | 832 / 858 | 113 / 148 | 107 / 144 |
| gem-x-body | – | – | 868 | 120 | – | 7.2x | – | 3792 / 4056 | 2222 / 2356 |
| hrnet-w32 | 176 | 190 | 20.3 | 8.45 | 20.8x ‡ | 2.4x | 336 / 398 | 195 / 238 | 162 / 234 |
| hrnet-w32-384 | 216 | 190 | 39.2 | 16.0 | 11.9x ‡ | 2.4x | 653 / 760 | 341 / 414 | 262 / 384 |
| hrnet-w48 | 200 | 206 | 32.0 | 13.2 | 15.2x ‡ | 2.4x | 440 / 462 | 262 / 302 | 227 / 274 |
| hrnet-w48-384 | 276 | 245 | 70.7 | 27.8 | 8.8x ‡ | 2.5x | 1014 / 1082 | 408 / 458 | 327 / 420 |
| mediapipe-face-landmarker | – | – | 0.996 | – | – | – | – | 28 / 74 | – |
| mediapipe-hand-landmarker | – | – | 1.42 | – | – | – | – | 33 / 38 | – |
| nlf-l | – | 107 | 151 | 35.1 | 3.1x | 4.3x | 534 / 658 | 772 / 986 | 412 / 482 |
| retinaface-mobilenet0.25 | 75.9 | 77.4 | 3.64 | 1.93 | 39.3x | 1.9x | 87 / 110 | 86 / 106 | 106 / 172 |
| retinaface-resnet50 | 81.0 | 79.4 | 23.6 | 11.1 | 7.1x | 2.1x | 371 / 490 | 413 / 454 | 386 / 474 |
| rf-detr-keypoint-preview | 29.4 | 19.3 | 15.6 | 8.01 | 2.4x | 2.0x | 186 / 244 | 177 / 204 | 177 / 226 |
| rtmo-l | 17.1 | 21.4 | 10.0 | 5.78 | 3.0x ‡ | 1.7x | 800 / 824 | 211 / 242 | 182 / 220 |
| rtmo-m | 14.3 | 17.0 | 7.44 | 4.25 | 3.4x ‡ | 1.8x | 422 / 462 | 168 / 192 | 135 / 170 |
| rtmo-s | 11.4 | 15.5 | 6.72 | 2.84 | 4.0x ‡ | 2.4x | 228 / 252 | 142 / 176 | 106 / 140 |
| rtmo-t | 11.3 | 13.3 | 7.82 | 2.16 | 5.2x ‡ | 3.6x | 118 / 122 | 122 / 140 | 82 / 114 |
| rtmpose-l | 161 | 176 | 7.17 | 4.10 | 39.3x ‡ | 1.7x | 1105 / 1154 | 195 / 264 | 177 / 248 |
| rtmpose-l-384 | 192 | 171 | 14.9 | 8.09 | 21.1x ‡ | 1.8x | 366 / 410 | 292 / 414 | 253 / 368 |
| rtmpose-l-halpe26 | 180 | 164 | 7.17 | 4.10 | 40.0x ‡ | 1.7x | 529 / 572 | 196 / 264 | 178 / 248 |
| rtmpose-l-halpe26-384 | 206 | 206 | 14.9 | 8.11 | 25.4x ‡ | 1.8x | 975 / 1038 | 293 / 414 | 254 / 370 |
| rtmpose-m | 179 | 180 | 5.68 | 2.97 | 60.1x ‡ | 1.9x | 316 / 364 | 155 / 212 | 115 / 216 |
| rtmpose-m-384 | 174 | 167 | 10.6 | 5.99 | 27.9x ‡ | 1.8x | 505 / 582 | 225 / 272 | 204 / 270 |
| rtmpose-m-ap10k | 196 | 186 | 6.34 | 3.76 | 49.5x ‡ | 1.7x | 757 / 814 | 171 / 230 | 160 / 224 |
| rtmpose-m-face6 | 198 | 207 | 6.65 | 4.01 | 49.5x ‡ | 1.7x | 652 / 698 | 179 / 234 | 167 / 240 |
| rtmpose-m-halpe26 | 179 | 181 | 5.68 | 3.00 | 59.8x ‡ | 1.9x | 283 / 318 | 156 / 212 | 115 / 218 |
| rtmpose-m-halpe26-384 | 192 | 193 | 10.5 | 6.07 | 31.6x ‡ | 1.7x | 690 / 764 | 226 / 272 | 204 / 290 |
| rtmpose-m-hand5 | 192 | 195 | 6.35 | 3.77 | 50.9x ‡ | 1.7x | 425 / 472 | 171 / 230 | 160 / 224 |
| rtmpose-s | 161 | 165 | 4.87 | 1.83 | 87.7x ‡ | 2.7x | 449 / 480 | 124 / 154 | 96 / 186 |
| rtmpose-s-face6 | 258 | 237 | 4.94 | 2.27 | 104.4x ‡ | 2.2x | 504 / 540 | 144 / 204 | 120 / 232 |
| rtmpose-s-halpe26 | 172 | 173 | 4.83 | 1.83 | 94.0x ‡ | 2.6x | 162 / 200 | 125 / 154 | 97 / 188 |
| rtmpose-t | 165 | 151 | 4.55 | 1.71 | 88.2x ‡ | 2.7x | 459 / 490 | 109 / 126 | 91 / 146 |
| rtmpose-t-face6 | 188 | 204 | 4.56 | 2.19 | 85.9x ‡ | 2.1x | 424 / 464 | 130 / 160 | 113 / 196 |
| rtmpose-t-halpe26 | 181 | 172 | 4.53 | 1.71 | 100.3x ‡ | 2.6x | 103 / 144 | 110 / 126 | 92 / 146 |
| rtmpose-x-halpe26-384 | 247 | 217 | 26.4 | 15.7 | 13.8x ‡ | 1.7x | 470 / 556 | 374 / 524 | 317 / 462 |
| rtmw-l | 213 | 203 | 15.2 | 7.43 | 27.3x ‡ | 2.0x | 865 / 908 | 259 / 350 | 234 / 310 |
| rtmw-l-384 | 274 | 275 | 31.6 | 16.3 | 16.8x ‡ | 1.9x | 1094 / 1144 | 374 / 628 | 309 / 432 |
| rtmw-m | 169 | 205 | 10.9 | 5.42 | 31.2x ‡ | 2.0x | 379 / 410 | 182 / 252 | 183 / 256 |
| rtmw-x | 218 | 207 | 24.0 | 12.0 | 17.2x ‡ | 2.0x | 604 / 636 | 338 / 468 | 308 / 382 |
| rtmw-x-384 | 306 | 291 | 50.3 | 35.6 | 8.2x ‡ | 1.4x | 1874 / 1940 | 469 / 698 | 432 / 536 |
| vitpose-base | 139 | 105 | 17.4 | 11.2 | 9.4x ‡ | 1.6x | 713 / 762 | 305 / 376 | 278 / 352 |
| vitpose-base-simple | 145 | 109 | 17.6 | 11.5 | 9.5x ‡ | 1.5x | 828 / 962 | 320 / 402 | 300 / 350 |
| vitpose-plus-base | 162 | 113 | 17.4 | 11.2 | 10.1x ‡ | 1.5x | 918 / 1002 | 305 / 376 | 278 / 352 |
| vitpose-plus-huge | 610 | 242 | 101 | 62.3 | 3.9x ‡ | 1.6x | 5732 / 5846 | 1384 / 1532 | 1350 / 1502 |
| vitpose-plus-large | 331 | 165 | 51.5 | 32.6 | 5.1x ‡ | 1.6x | 2873 / 3004 | 736 / 804 | 704 / 772 |
| vitpose-plus-small | 120 | 104 | 7.38 | 5.49 | 19.0x ‡ | 1.3x | 312 / 376 | 166 / 220 | 143 / 190 |
| yunet-n | – | 6.04 | 2.90 | 1.54 | 3.9x | 1.9x | 134 / 168 | 96 / 114 | 80 / 86 |
| yunet-s | – | 5.55 | 2.63 | 1.36 | 4.1x | 1.9x | 118 / 148 | 96 / 114 | 80 / 86 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Pose, COCO val2017 000000013291.jpg, 335x500

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| sapiens2-pose-0.4b | 690 | 294 | 126 | 59.5 | 4.9x | 2.1x | 2754 / 2930 | 1095 / 1324 | 955 / 1100 |
| sapiens2-pose-1b | 1749 | 556 | 350 | 173 | 3.2x | 2.0x | 9093 / 9696 | 3230 / 3508 | 3091 / 3494 |

### Pose, camera.png (scikit-image), 512x512

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| sam-3d-body-dinov3-h | 1017 | 576 | 891 | 163 | 3.5x ‡ | 5.5x | 3492 / 3712 | 3889 / 3954 | 2194 / 2264 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Pose, face photo (mediapipe-assets portrait.jpg), 1080x1920

| model | time (ms): original | portable | peak memory (MiB, allocated / reserved): portable |
|---|---|---|---|
| mediapipe-face-landmarker | 7.86 | 3.04 | 35 / 98 |

### Pose, hand photo (mediapipe-assets woman_hands.jpg, two hands), 1080x1920

| model | time (ms): original | portable | peak memory (MiB, allocated / reserved): portable |
|---|---|---|---|
| mediapipe-hand-landmarker | 27.8 | 3.10 | 106 / 180 |

### Features, synthetic, 224x224

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| bioclip | 6.21 | 5.21 | 3.17 | 1.41 | 3.7x | 2.2x | 544 / 578 | 213 / 340 | 210 / 242 |
| bioclip-2 | 21.6 | 10.2 | 6.04 | 6.11 | 1.7x | 1.0x | 1779 / 1812 | 623 / 724 | 623 / 660 |
| c-radio-v3-b | 6.31 | 5.75 | 3.04 | 1.36 | 4.2x | 2.2x | 589 / 626 | 217 / 246 | 214 / 248 |
| c-radio-v3-g | 58.0 | 29.5 | 14.6 | 10.7 | 2.8x | 1.4x | 6672 / 6804 | 2266 / 2308 | 2263 / 2310 |
| c-radio-v3-h | 34.5 | 17.0 | 8.90 | 7.43 | 2.3x | 1.2x | 3810 / 4110 | 1289 / 1308 | 1286 / 1308 |
| c-radio-v3-l | 16.8 | 10.7 | 5.53 | 3.28 | 3.3x | 1.7x | 1838 / 1878 | 648 / 686 | 645 / 706 |
| c-radio-v4-h | – | 17.1 | 8.91 | 7.40 | 2.3x | 1.2x | 6214 / 6250 | 1286 / 1308 | 1286 / 1308 |
| c-radio-v4-so400m | – | 11.5 | 6.22 | 4.14 | 2.8x | 1.5x | 4115 / 4150 | 861 / 906 | 861 / 908 |
| clip-b16-laion2b | 6.22 | 5.29 | 3.09 | 1.36 | 3.9x | 2.3x | 544 / 580 | 202 / 226 | 203 / 230 |
| clip-b16-openai | 6.28 | 5.65 | 3.35 | 1.36 | 4.2x | 2.5x | 544 / 580 | 204 / 226 | 203 / 250 |
| clip-h14-378-dfn5b | 47.9 | 19.5 | 11.4 | 8.24 | 2.4x | 1.4x | 3722 / 4038 | 1254 / 1288 | 1251 / 1312 |
| clip-h14-dfn5b | 47.5 | 19.4 | 11.4 | 8.54 | 2.3x | 1.3x | 3720 / 4038 | 1252 / 1268 | 1250 / 1292 |
| clip-h14-laion2b | 47.2 | 19.3 | 11.2 | 8.27 | 2.3x | 1.4x | 3720 / 4032 | 1249 / 1268 | 1250 / 1272 |
| clip-l14-336-openai | 22.1 | 10.8 | 6.16 | 4.76 | 2.3x | 1.3x | 1779 / 1814 | 625 / 646 | 622 / 668 |
| clip-l14-datacompxl | 21.6 | 10.1 | 5.99 | 4.76 | 2.1x | 1.3x | 1779 / 1812 | 621 / 666 | 622 / 670 |
| clip-l14-dfn2b | 22.0 | 10.6 | 6.16 | 4.76 | 2.2x | 1.3x | 1779 / 1812 | 623 / 666 | 622 / 690 |
| clip-l14-laion2b | 21.6 | 10.1 | 5.98 | 4.76 | 2.1x | 1.3x | 1779 / 1812 | 621 / 666 | 622 / 670 |
| clip-l14-openai | 22.0 | 10.8 | 6.16 | 4.76 | 2.3x | 1.3x | 1779 / 1812 | 623 / 666 | 622 / 690 |
| convnext_base.fb_in22k | 7.68 | 11.2 | 5.80 | 1.96 | 3.9x | 3.0x | 537 / 544 | 209 / 214 | 204 / 216 |
| convnext_large.fb_in22k | 10.5 | 11.5 | 5.82 | 3.23 | 3.3x | 1.8x | 1160 / 1180 | 420 / 430 | 413 / 434 |
| convnext_small.fb_in22k | 7.51 | 11.2 | 5.92 | 1.79 | 4.2x | 3.3x | 318 / 336 | 134 / 150 | 130 / 150 |
| convnext_tiny.fb_in22k | 3.89 | 5.91 | 3.26 | 1.10 | 3.5x | 3.0x | 194 / 214 | 93 / 108 | 88 / 110 |
| dinov2-vitb14 | 6.90 | 4.50 | 2.92 | 1.59 | 2.8x | 1.8x | 530 / 548 | 205 / 226 | 215 / 240 |
| dinov2-vitb14-reg | 7.00 | 4.30 | 2.94 | 1.62 | 2.6x | 1.8x | 530 / 548 | 207 / 226 | 215 / 240 |
| dinov2-vitg14 | 86.4 | 33.9 | 18.9 | 12.5 | 2.7x | 1.5x | 6542 / 6548 | 2216 / 2230 | 2237 / 2400 |
| dinov2-vitg14-reg | 86.6 | 34.2 | 18.7 | 12.6 | 2.7x | 1.5x | 6542 / 6568 | 2217 / 2228 | 2237 / 2402 |
| dinov2-vitl14 | 22.8 | 9.80 | 6.13 | 4.71 | 2.1x | 1.3x | 1777 / 1784 | 622 / 644 | 629 / 680 |
| dinov2-vitl14-reg | 22.5 | 10.7 | 6.38 | 4.70 | 2.3x | 1.4x | 1777 / 1786 | 624 / 646 | 629 / 680 |
| dinov2-vits14 | 3.30 | 4.40 | 2.95 | 0.933 | 3.5x | 3.2x | 160 / 166 | 79 / 98 | 81 / 94 |
| dinov2-vits14-reg | 4.11 | 5.59 | 2.98 | 0.937 | 4.4x | 3.2x | 160 / 168 | 80 / 98 | 81 / 94 |
| dinov3-convnext-base | 7.38 | 6.62 | 5.71 | 2.19 | 3.0x | 2.6x | 207 / 232 | 208 / 232 | 174 / 214 |
| dinov3-convnext-large | 10.5 | 6.72 | 5.45 | 3.61 | 1.9x | 1.5x | 418 / 430 | 419 / 430 | 409 / 452 |
| dinov3-convnext-small | 5.97 | 6.62 | 5.42 | 1.98 | – | 2.7x | 133 / 168 | 134 / 150 | 100 / 132 |
| dinov3-convnext-tiny | 2.96 | 3.60 | 3.04 | 1.22 | – | 2.5x | 91 / 128 | 93 / 108 | 59 / 110 |
| dinov3-vitb16 | 6.95 | 6.72 | 4.76 | 1.35 | 5.0x | 3.5x | 200 / 206 | 200 / 206 | 167 / 194 |
| dinov3-vith16plus | 48.0 | 16.0 | 14.1 | 7.83 | 2.0x | 1.8x | 1645 / 1816 | 1646 / 1666 | 1643 / 1668 |
| dinov3-vitl16 | 19.2 | 11.2 | 10.2 | 3.12 | 3.6x | 3.3x | 617 / 640 | 616 / 626 | 615 / 640 |
| dinov3-vits16 | 6.47 | 6.45 | 5.19 | 0.863 | 7.5x | 6.0x | 76 / 118 | 76 / 84 | 45 / 50 |
| pe-core-b16-224 | 7.14 | 9.35 | 4.97 | 1.47 | 4.9x | 3.4x | 584 / 620 | 218 / 266 | 218 / 268 |
| pe-core-g14-448 | 97.7 | 52.4 | 25.7 | 17.0 | 3.1x | 1.5x | 10848 / 11330 | 3640 / 3670 | 3640 / 3696 |
| pe-core-l14-336 | 23.3 | 17.7 | 9.09 | 4.97 | 3.6x | 1.8x | 1848 / 1888 | 650 / 668 | 648 / 672 |
| pe-core-s16-384 | 7.02 | 9.28 | 4.80 | 1.05 | 6.7x | 4.6x | 171 / 180 | 83 / 102 | 83 / 96 |
| pe-core-t16-384 | 6.74 | 9.04 | 4.68 | 0.782 | 8.6x | 6.0x | 68 / 70 | 48 / 56 | 47 / 50 |
| pe-spatial-b16-512 | 7.02 | 8.79 | 4.74 | 1.40 | 5.0x | 3.4x | 544 / 580 | 207 / 226 | 204 / 248 |
| pe-spatial-g14-448 | 97.9 | 52.7 | 25.7 | 16.9 | 3.1x | 1.5x | 10688 / 11178 | 3582 / 3592 | 3583 / 3676 |
| pe-spatial-l14-448 | 23.0 | 17.2 | 8.84 | 4.87 | 3.5x | 1.8x | 1780 / 1816 | 626 / 668 | 623 / 672 |
| pe-spatial-s16-512 | 6.70 | 8.79 | 4.51 | 1.02 | 6.6x | 4.4x | 161 / 178 | 81 / 100 | 79 / 96 |
| pe-spatial-t16-512 | 6.56 | 8.73 | 4.48 | 0.771 | 8.5x | 5.8x | 66 / 68 | 49 / 56 | 46 / 50 |
| siglip2-b16-256 | 6.29 | 6.11 | 3.28 | 1.43 | 4.3x | 2.3x | 583 / 620 | 216 / 248 | 216 / 248 |
| siglip2-b16-512 | 6.32 | 5.99 | 3.31 | 1.44 | 4.2x | 2.3x | 583 / 618 | 219 / 266 | 217 / 268 |
| siglip2-g16-256 | 59.8 | 30.9 | 14.7 | 10.7 | 2.9x | 1.4x | 6733 / 6854 | 2261 / 2288 | 2262 / 2312 |
| siglip2-g16-384 | 59.9 | 31.0 | 14.7 | 10.7 | 2.9x | 1.4x | 6735 / 6854 | 2262 / 2288 | 2263 / 2312 |
| siglip2-l16-256 | 17.4 | 11.1 | 5.71 | 3.36 | 3.3x | 1.7x | 1843 / 1890 | 643 / 668 | 643 / 670 |
| siglip2-l16-512 | 17.5 | 11.1 | 5.70 | 3.35 | 3.3x | 1.7x | 1846 / 1888 | 647 / 666 | 644 / 670 |
| siglip2-so400m14-224 | 23.9 | 12.4 | 6.38 | 4.32 | 2.9x | 1.5x | 2515 / 2632 | 858 / 868 | 858 / 892 |
| siglip2-so400m14-378 | 23.9 | 12.5 | 6.38 | 4.33 | 2.9x | 1.5x | 2516 / 2632 | 861 / 908 | 860 / 912 |
| siglip2-so400m16-256 | 22.8 | 12.6 | 6.42 | 4.21 | 3.0x | 1.5x | 2515 / 2636 | 857 / 868 | 857 / 890 |
| siglip2-so400m16-512 | 22.8 | 12.4 | 6.40 | 4.21 | 2.9x | 1.5x | 2518 / 2636 | 861 / 906 | 858 / 910 |
| tipsv2-b14 | 7.03 | 7.21 | 2.93 | 1.58 | 4.5x | 1.9x | 529 / 548 | 204 / 224 | 212 / 238 |
| tipsv2-l14 | 21.9 | 14.2 | 6.15 | 5.35 | 2.7x | 1.2x | 1776 / 1786 | 621 / 624 | 625 / 658 |
| vjepa2-vitg-fpc64-256 | 104 | 107 | 15.2 | 14.2 | 7.3x | 1.1x | 4196 / 4536 | 1987 / 2142 | 1983 / 2140 |
| vjepa2-vitl-fpc64-256 | 64.6 | 82.1 | 9.63 | 5.32 | 12.2x | 1.8x | 1410 / 1428 | 717 / 746 | 618 / 658 |

### Features, DAVIS 2017 bear, 64x256x256

| model | time (ms): original fp32 | original | portable | peak memory (MiB, allocated / reserved): original | portable |
|---|---|---|---|---|---|
| vjepa2-vitg-fpc64-256 | 5089 | 1156 | 796 | 4838 / 5392 | 2801 / 3106 |
| vjepa2-vitl-fpc64-256 | 2651 | 549 | 298 | 2052 / 2282 | 1332 / 1464 |

### Retrieval, synthetic, 480x640

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| bioclip-2-text | 27.6 | 10.4 | 7.43 | 5.74 | – | 1.3x | 858 / 934 | 867 / 874 | 868 / 968 |
| bioclip-text | 9.78 | 6.99 | 4.13 | 1.86 | – | 2.2x | 329 / 382 | 335 / 352 | 331 / 396 |
| boq-dinov2 | – | 7.44 | 5.73 | 2.95 | 2.5x | 1.9x | 231 / 256 | 231 / 254 | 233 / 266 |
| clip-b16-openai-text | 7.85 | 5.07 | 4.45 | 1.85 | 2.7x | 2.4x | 330 / 380 | 335 / 352 | 331 / 396 |
| clip-b32-openai-text | 6.61 | 6.28 | 4.39 | 1.60 | 3.9x | 2.7x | 329 / 398 | 339 / 352 | 338 / 374 |
| clip-l14-openai-text | 26.3 | 8.79 | 9.43 | 5.26 | 1.7x | 1.8x | 860 / 934 | 868 / 894 | 868 / 992 |
| lvface-b | 17.1 | 17.4 | 6.44 | 1.74 | 9.8x | 3.7x | 688 / 704 | 255 / 280 | 256 / 284 |
| lvface-l | 17.4 | 18.2 | 6.98 | 2.55 | 6.8x | 2.7x | 1500 / 1510 | 540 / 560 | 541 / 582 |
| lvface-s | 8.76 | 9.18 | 3.55 | 1.13 | 7.7x | 3.1x | 472 / 486 | 182 / 194 | 183 / 198 |
| lvface-t | 8.64 | 8.65 | 3.50 | 0.712 | 12.1x | 4.9x | 146 / 160 | 73 / 90 | 73 / 92 |
| megaloc | – | 9.68 | 5.29 | 3.39 | 2.9x | 1.6x | 1347 / 1368 | 483 / 508 | 488 / 534 |
| siglip2-b16-256-text | 9.49 | 5.52 | 4.97 | 1.87 | 3.0x | 2.7x | 767 / 1164 | 773 / 794 | 772 / 838 |
| siglip2-l16-256-text | 20.8 | 9.03 | 8.53 | 3.79 | 2.4x | 2.3x | 1720 / 2220 | 1724 / 1740 | 1726 / 1842 |

### Calibration, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| anycalib-pinhole | 38.4 | 29.4 | 13.7 | 2.8x | 2.1x | 1343 / 1352 | 705 / 742 | 710 / 784 |
| geocalib-pinhole | 106 | 53.4 | 29.0 | 3.7x | 1.8x | 502 / 558 | 321 / 366 | 282 / 494 |

### Multiview, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| anysplat | 8x512x640 | 2365 | 948 | 640 | 392 | 2.4x | 1.6x | 9122 / 9656 | 4356 / 4554 | 4363 / 4574 |
| depthsplat-small-re10k | 8x512x640 | 235 | 175 | 117 | 71.6 | 2.4x | 1.6x | 7139 / 7372 | 969 / 1106 | 681 / 836 |
| lingbot-map | 8x512x640 | 3299 | 1076 | 790 | 490 | 2.2x | 1.6x | 7043 / 7594 | 3979 / 4050 | 3953 / 4110 |
| loopmap | 8x512x640 | 8977 | 2878 | 2561 | 1205 | 2.4x | 2.1x | 5544 / 5632 | 3493 / 3610 | 2585 / 2712 |
| mapanything-apache | 8x512x640 | 3344 | 2203 | 735 | 447 | 4.9x | 1.6x | 10609 / 11394 | 3486 / 3930 | 3373 / 3868 |
| mvsanywhere | 8x512x640 | 315 | 232 | 114 | 41.6 | 5.6x | 2.7x | 1561 / 1654 | 764 / 924 | 630 / 700 |
| mvsplat-re10k | 8x512x640 | 470 | 371 | 144 | 88.6 | 4.2x | 1.6x | 3711 / 3782 | 1195 / 1440 | 1169 / 1440 |
| patchmatchnet | 8x512x640 | 71.4 | 67.2 | 45.8 | 9.50 | 7.1x | 4.8x | 307 / 396 | 291 / 372 | 237 / 292 |
| pi3 | 8x512x640 | 3622 | 1019 | 820 | 513 | 2.0x | 1.6x | 5937 / 6016 | 2224 / 2274 | 2232 / 2314 |
| pi3x | 8x512x640 | 3995 | 1389 | 1334 | 546 | 2.5x | 2.4x | 9406 / 9636 | 5000 / 5134 | 3183 / 3382 |
| resplat-base-re10k | 8x512x640 | OOM | 2834 | 2419 | 1074 | 2.6x | 2.3x | 10902 / 13684 | 4457 / 5874 | 4369 / 5014 |
| resplat-small-dl3dv | 8x512x640 | 942 | 557 | 906 | 303 | 1.8x | 3.0x | 5623 / 5858 | 1195 / 1340 | 1180 / 1310 |
| triposr | 512x512 | – | – | 359 | 80.9 | – | 4.4x | – | 1626 / 1906 | 1048 / 1156 |
| vggt-1b | 8x512x640 | 3446 | 1254 | 855 | 541 | 2.3x | 1.6x | 9231 / 9818 | 3726 / 3952 | 3733 / 3972 |
| vggt-omega-1b-512 | 8x512x640 | 2680 | 914 | 697 | 384 | 2.4x | 1.8x | 7515 / 7674 | 3146 / 3312 | 2987 / 3030 |

Each depth model receives eight 512 x 640 RGB images and may resize them internally. TripoSR reconstructs a mesh from one image. LoopMap uses BF16 by default. Its FP32 control disables both upstream autocast regions.

### Multiview, TripoSR example chair, 512x512

| model | time (ms): original | portable | peak memory (MiB, allocated / reserved): original | portable |
|---|---|---|---|---|
| triposr | 1628 | 358 | 2557 / 3230 | 1656 / 1906 |

### Flow, synthetic, 1080x1920

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| flowformer-small-chairs | OOM | OOM | 4006 | 1361 | – | 2.9x | – | 8780 / 8960 | 1213 / 1786 |
| flowformer-small-sintel | OOM | OOM | 4003 | 1361 | – | 2.9x | – | 8780 / 8960 | 1213 / 1786 |
| flowformer-small-things | OOM | OOM | 4003 | 1362 | – | 2.9x | – | 8780 / 8960 | 1213 / 1786 |
| flowseek-t | 650 | 457 | 391 | 143 | 3.2x | 2.7x | 8693 / 9880 | 5964 / 6114 | 770 / 1246 |
| flowseek-t-things | 650 | 458 | 391 | 143 | 3.2x | 2.7x | 8693 / 9820 | 5964 / 6114 | 770 / 1246 |
| flowseek-t-things-notartan | 651 | 458 | 391 | 143 | 3.2x | 2.7x | 8693 / 9820 | 5964 / 6114 | 770 / 1246 |
| gmflow-scale1-mixdata | 1246 | 750 | 442 | 160 | 4.7x | 2.8x | 8360 / 8448 | 1957 / 2566 | 545 / 618 |
| gmflow-scale1-things | 1245 | 750 | 442 | 160 | 4.7x | 2.8x | 8360 / 8468 | 1957 / 2566 | 545 / 738 |
| gmflow-scale2-mixdata | 2544 | 1608 | 888 | 389 | 4.1x | 2.3x | 8425 / 8572 | 2838 / 3652 | 1249 / 1426 |
| gmflow-scale2-regrefine6-kitti | 3255 | 2188 | 1359 | 693 | 3.2x | 2.0x | 8537 / 8822 | 2976 / 3594 | 1254 / 1434 |
| gmflow-scale2-regrefine6-mixdata | 3254 | 2188 | 1360 | 693 | 3.2x | 2.0x | 8537 / 8822 | 2976 / 3594 | 1254 / 1434 |
| gmflow-scale2-regrefine6-sintelft | 3255 | 2184 | 1360 | 693 | 3.2x | 2.0x | 8537 / 8822 | 2976 / 3594 | 1254 / 1434 |
| gmflow-scale2-regrefine6-things | 3230 | 2175 | 1360 | 693 | 3.1x | 2.0x | 8537 / 8822 | 2976 / 3594 | 1252 / 1412 |
| gmflow-scale2-sintel | 2541 | 1607 | 888 | 390 | 4.1x | 2.3x | 8425 / 8552 | 2838 / 3652 | 1249 / 1426 |
| gmflow-scale2-things | 2537 | 1599 | 887 | 390 | 4.1x | 2.3x | 8425 / 8552 | 2838 / 3652 | 1249 / 1426 |
| megaflow | – | 1588 | 1022 | 610 | 2.6x | 1.7x | 8230 / 8786 | 2633 / 3050 | 2642 / 2726 |
| memflow | – | 3116 | 955 | 504 | 6.2x | 1.9x | 15061 / 15594 | 5985 / 6082 | 1779 / 2324 |
| memflow-kitti | – | 3247 | 955 | 504 | 6.4x | 1.9x | 15061 / 15594 | 5985 / 6082 | 1779 / 2324 |
| memflow-sintel | – | 3214 | 955 | 504 | 6.4x | 1.9x | 15061 / 15634 | 5985 / 6082 | 1779 / 2324 |
| memfof | – | 531 | 365 | 208 | 2.5x | 1.8x | 2003 / 2144 | 1569 / 1988 | 621 / 736 |
| memfof-kitti | OOM | OOM | 2223 | 939 | – | 2.4x | – | 14125 / 14488 | 3309 / 3496 |
| memfof-sintel | – | OOM | 2223 | 939 | – | 2.4x | – | 14125 / 14488 | 3309 / 3496 |
| memfof-spring | – | 1035 | 365 | 208 | 5.0x | 1.8x | 2340 / 2676 | 1570 / 1956 | 621 / 716 |
| neuflow-v2 | 171 | 75.6 | 72.0 | 56.9 | 1.3x | 1.3x | 4367 / 4556 | 2327 / 2398 | 491 / 678 |
| neuflow-v2-sintel | 171 | 75.7 | 71.3 | 56.5 | 1.3x | 1.3x | 4367 / 4576 | 2366 / 2398 | 491 / 678 |
| neuflow-v2-things | 172 | 75.8 | 71.4 | 56.8 | 1.3x | 1.3x | 4374 / 4720 | 2366 / 2398 | 491 / 678 |
| raft-large | 480 | 567 | 277 | 63.5 | 7.6x | 4.4x | 7164 / 10928 | 5721 / 5758 | 330 / 402 |
| raft-large-kitti | 480 | 567 | 278 | 63.2 | 7.6x | 4.4x | 7164 / 10928 | 5721 / 5758 | 330 / 402 |
| raft-large-things | 481 | 566 | 277 | 63.4 | 7.6x | 4.4x | 7164 / 10928 | 5721 / 5758 | 330 / 402 |
| raft-small | 196 | 395 | 137 | 36.5 | 5.4x | 3.8x | 7032 / 10888 | 5601 / 5648 | 208 / 220 |
| recover-cx | – | 179 | 103 | 52.4 | 3.4x | 2.0x | 1066 / 1168 | 738 / 1012 | 566 / 718 |
| recover-mn | – | 103 | 44.4 | 22.5 | 4.6x | 2.0x | 921 / 1036 | 548 / 872 | 284 / 424 |
| recover-rn | – | 130 | 62.8 | 30.7 | 4.2x | 2.0x | 950 / 1046 | 559 / 896 | 398 / 480 |
| sea-raft-m | 504 | 367 | 247 | 67.3 | 5.5x | 3.7x | 7385 / 8570 | 5792 / 5876 | 336 / 358 |
| sea-raft-m-kitti | 504 | 367 | 247 | 67.1 | 5.5x | 3.7x | 7385 / 8570 | 5792 / 5876 | 336 / 358 |
| sea-raft-m-spring | 96.1 | 56.7 | 41.3 | 21.7 | 2.6x | 1.9x | 761 / 812 | 548 / 578 | 149 / 166 |
| sea-raft-m-things | 504 | 367 | 247 | 67.2 | 5.5x | 3.7x | 7385 / 8570 | 5792 / 5876 | 336 / 358 |
| sea-raft-s | 365 | 300 | 195 | 44.0 | 6.8x | 4.4x | 7323 / 8502 | 5772 / 5874 | 314 / 336 |
| sea-raft-s-kitti | 365 | 299 | 195 | 43.9 | 6.8x | 4.4x | 7323 / 8502 | 5772 / 5874 | 314 / 336 |
| sea-raft-s-spring | 67.1 | 42.4 | 29.3 | 14.5 | 2.9x | 2.0x | 699 / 764 | 527 / 556 | 128 / 144 |
| waft-a1 | – | 1533 | 742 | 358 | 4.3x | 2.1x | 5537 / 5916 | 1837 / 2916 | 1155 / 2392 |
| waft-a1-kitti | – | 1533 | 741 | 357 | 4.3x | 2.1x | 5537 / 5936 | 1837 / 2916 | 1155 / 2392 |
| waft-a1-sintel | – | 1533 | 741 | 357 | 4.3x | 2.1x | 5537 / 5916 | 1837 / 2916 | 1155 / 2392 |

### Flow, KITTI 2015, 375x1242

| model | time (ms): portable | kernels | kernels speed-up: vs portable | peak memory (MiB, allocated / reserved): portable | kernels |
|---|---|---|---|---|---|
| raft-large | 45.7 | 21.0 | 2.2x | 411 / 486 | 85 / 112 |
| raft-large-kitti | 45.7 | 21.0 | 2.2x | 411 / 486 | 85 / 112 |
| raft-large-things | 45.7 | 21.1 | 2.2x | 411 / 486 | 85 / 112 |
| raft-small | 24.6 | 12.1 | 2.0x | 372 / 446 | 48 / 66 |

### Matching, synthetic, 768x1024

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| aliked-flexglue | – | 348 | 121 | 112 | 3.1x | 1.1x | 1801 / 1892 | 1463 / 1554 | 549 / 896 |
| aliked-lightglue | – | 41.8 | 40.6 | 35.1 | 1.2x | 1.2x | 1305 / 1364 | 1300 / 1404 | 1238 / 1324 |
| dedode-v2-b | – | 318 | 236 | 189 | 1.7x | 1.2x | 1734 / 1992 | 1160 / 1292 | 1197 / 1246 |
| dedode-v2-g | – | 666 | 379 | 332 | 2.0x | 1.1x | 2335 / 2472 | 1761 / 2114 | 1787 / 1984 |
| disk-lightglue | – | 117 | 116 | 49.2 | 2.4x | 2.4x | 1955 / 2412 | 1950 / 2400 | 736 / 778 |
| loftr-indoor | – | 242 | 110 | 61.3 | 3.9x | 1.8x | 1751 / 1910 | 740 / 1396 | 651 / 878 |
| loftr-outdoor | – | 241 | 110 | 61.2 | 3.9x | 1.8x | 1739 / 1870 | 733 / 1396 | 645 / 878 |
| loma-b | 1039 | 383 | 308 | 183 | 2.1x | 1.7x | 1853 / 3494 | 1547 / 2546 | 1139 / 1230 |
| loma-b128 | 369 | 222 | 150 | 93.8 | 2.4x | 1.6x | 962 / 1696 | 879 / 1232 | 484 / 546 |
| loma-b64 | 316 | 196 | 129 | 84.8 | 2.3x | 1.5x | 938 / 1276 | 854 / 1210 | 472 / 542 |
| loma-g | 1238 | 433 | 357 | 229 | 1.9x | 1.6x | 2529 / 4076 | 2223 / 3204 | 1477 / 1566 |
| loma-l | 1088 | 393 | 318 | 193 | 2.0x | 1.6x | 1993 / 3628 | 1685 / 2680 | 1207 / 1282 |
| loma-r | 1036 | 383 | 308 | 183 | 2.1x | 1.7x | 1853 / 3494 | 1547 / 2546 | 1139 / 1230 |
| romav1 | – | 386 | 377 | 201 | 1.9x | 1.9x | 3887 / 4094 | 1597 / 1738 | 1601 / 1738 |
| romav2 | 1412 | 741 | 550 | 327 | 2.3x | 1.7x | 9881 / 10124 | 1989 / 2476 | 1582 / 1696 |
| xfeat | – | 8.89 | 8.14 | 6.59 | 1.3x | 1.2x | 128 / 174 | 122 / 154 | 132 / 152 |
| xfeat-lighterglue | – | 23.6 | 21.8 | 19.8 | 1.2x | 1.1x | 448 / 478 | 445 / 508 | 445 / 478 |

### Tracking, synthetic, 480x854

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| alltracker | 485 | 385 | 191 | 2.5x | 2.0x | 2100 / 2318 | 885 / 998 | 842 / 936 |
| alltracker-tiny | 424 | 330 | 186 | 2.3x | 1.8x | 1995 / 2200 | 919 / 1178 | 841 / 996 |
| bootstapir | 243 | 226 | 118 | 2.1x | 1.9x | 639 / 774 | 507 / 768 | 508 / 676 |
| cotracker3-offline | 244 | 159 | 132 | 1.9x | 1.2x | 2221 / 2480 | 756 / 1014 | 666 / 1124 |
| cotracker3-online | 328 | 180 | 150 | 2.2x | 1.2x | 1659 / 1886 | 756 / 1018 | 666 / 968 |
| locotrack-b | 203 | 167 | 67.0 | 3.0x | 2.5x | 719 / 784 | 538 / 698 | 412 / 628 |
| locotrack-s | 193 | 142 | 49.8 | 3.9x | 2.8x | 706 / 812 | 526 / 682 | 393 / 604 |
| tapir | 187 | 174 | 87.7 | 2.1x | 2.0x | 498 / 574 | 456 / 668 | 457 / 578 |
| tapnext | 909 | 528 | 324 | 2.8x | 1.6x | 1721 / 1902 | 1220 / 1294 | 804 / 858 |
| tapnext-pp | 1493 | 529 | 382 | 3.9x | 1.4x | 1527 / 1718 | 1028 / 1094 | 1013 / 1074 |
| track-on-r | 2022 | 1150 | 618 | 3.3x | 1.9x | 1801 / 1928 | 1030 / 1190 | 872 / 1170 |
| track-on2 | 1953 | 1159 | 633 | 3.1x | 1.8x | 1403 / 1558 | 1030 / 1190 | 872 / 1174 |

### Tracking, Synthetic video

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| cotracker3-online | 8x256x256 | – | – | 97.2 | – | – | – | – | 936 / 1298 | – |
| locotrack-b | 8x480x854 | 42.6 | 40.4 | 27.2 | 17.4 | 2.3x | 1.6x | 279 / 334 | 241 / 278 | 232 / 290 |
| locotrack-s | 8x480x854 | 39.6 | 36.2 | 25.3 | 15.5 | 2.3x | 1.6x | 265 / 316 | 229 / 280 | 220 / 286 |

### Interpolation, synthetic, 1080x1920

| model | time (ms): original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|
| ema-vfi | 296 | 225 | 125 | 2.4x | 1.8x | 3940 / 4290 | 1681 / 3300 | 1610 / 2560 |
| ema-vfi-small | 121 | 85.8 | 47.5 | 2.6x | 1.8x | 2272 / 2384 | 1022 / 1904 | 1010 / 1638 |
| ema-vfi-small-t | 114 | 85.7 | 47.5 | 2.4x | 1.8x | 2272 / 2384 | 1022 / 1904 | 1010 / 1638 |
| ema-vfi-t | 287 | 225 | 126 | 2.3x | 1.8x | 3940 / 4290 | 1681 / 3300 | 1610 / 2560 |
| film | 464 | 412 | 181 | 2.6x | 2.3x | 2953 / 3556 | 2397 / 2702 | 1961 / 2612 |
| gimm-vfi-r | OOM | 2509 | 850 | – | 3.0x | – | 5409 / 6224 | 3330 / 4956 |
| gimm-vfi-r-p | OOM | 2510 | 851 | – | 3.0x | – | 5409 / 6224 | 3330 / 4956 |
| rife-4.25 | 24.5 | 23.4 | 18.3 | 1.3x | 1.3x | 987 / 1154 | 610 / 654 | 581 / 686 |
| rife-4.25-lite | 21.3 | 19.0 | 14.6 | 1.5x | 1.3x | 1012 / 1214 | 576 / 624 | 564 / 656 |
| rife-4.26 | 24.2 | 23.4 | 18.3 | 1.3x | 1.3x | 1004 / 1154 | 610 / 654 | 581 / 686 |

### Restoration, synthetic, 512x512

| model | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|
| big-lama | – | 38.0 | 26.0 | 19.7 | 1.9x | 1.3x | 239 / 286 | 219 / 264 | 219 / 284 |
| codeformer | – | 85.7 | 48.0 | 17.9 | 4.8x | 2.7x | 959 / 1090 | 519 / 756 | 420 / 578 |
| dat-2-x4 | – | 4880 | 1018 | 707 | 6.9x | 1.4x | 2436 / 2518 | 1188 / 2426 | 1008 / 1030 |
| dat-light-x4 | – | 2204 | 217 | 104 | 21.1x | 2.1x | 1606 / 1656 | 397 / 540 | 361 / 382 |
| dat-x4 | – | 9564 | 1184 | 867 | 11.0x | 1.4x | 2443 / 2528 | 1284 / 2704 | 1015 / 1126 |
| drct-l-x4 | – | 14651 | 1553 | 1088 | 13.5x | 1.4x | 5574 / 6926 | 1691 / 3610 | 1591 / 1694 |
| drct-x4 | – | 7492 | 797 | 560 | 13.4x | 1.4x | 3359 / 3944 | 1624 / 3546 | 1537 / 1640 |
| gfpgan-v1.4 | – | 21.9 | 20.5 | 11.4 | 1.9x | 1.8x | 563 / 670 | 432 / 546 | 335 / 418 |
| hat-s-x4 | – | 2402 | 862 | 517 | 4.6x | 1.7x | 5018 / 5644 | 1177 / 2592 | 825 / 836 |
| hat-x4 | – | 3038 | 1183 | 733 | 4.1x | 1.6x | 5318 / 6106 | 1379 / 3112 | 1055 / 1086 |
| nafnet-gopro | – | 63.7 | 59.9 | 28.3 | 2.2x | 2.1x | 484 / 612 | 440 / 506 | 312 / 344 |
| nafnet-sidd | – | 71.6 | 60.1 | 22.1 | 3.2x | 2.7x | 608 / 730 | 563 / 632 | 438 / 504 |
| real-hat-gan-x4 | – | 3038 | 1184 | 745 | 4.1x | 1.6x | 5318 / 6106 | 1379 / 3112 | 1053 / 1164 |
| realesr-general-x4v3 | – | 42.1 | 29.7 | 11.7 | 3.6x | 2.5x | 157 / 206 | 80 / 160 | 77 / 136 |
| realesrgan-x2plus | – | 128 | 97.8 | 52.8 | 2.4x | 1.9x | 592 / 656 | 184 / 270 | 184 / 298 |
| realesrgan-x4plus | – | 631 | 473 | 211 | 3.0x | 2.2x | 2266 / 2496 | 293 / 502 | 293 / 310 |
| realesrgan-x4plus-anime-6b | – | 205 | 157 | 68.0 | 3.0x | 2.3x | 2243 / 2472 | 269 / 478 | 269 / 286 |
| realplksr-nomoswebphoto-x4 | – | 267 | 182 | 109 | 2.5x | 1.7x | 244 / 320 | 179 / 260 | 179 / 260 |
| restormer-deblur | – | 234 | 182 | 97.3 | 2.4x | 1.9x | 1221 / 1418 | 724 / 1014 | 719 / 1080 |
| restormer-derain | – | 234 | 182 | 97.3 | 2.4x | 1.9x | 1221 / 1418 | 724 / 1014 | 719 / 1080 |
| restormer-sidd | – | 218 | 181 | 97.3 | 2.2x | 1.9x | 1221 / 1416 | 724 / 1008 | 719 / 1080 |
| seedvr2-3b | – | 13150 | 2178 | 1349 | 9.8x | 1.6x | 7598 / 15268 | 3471 / 6168 | 2890 / 4376 |
| seedvr2-7b | – | OOM | 2646 | 1810 | – | 1.5x | – | 3733 / 7124 | 3153 / 4698 |
| span-x2 | – | 24.6 | 17.0 | 7.12 | 3.5x | 2.4x | 611 / 648 | 487 / 550 | 173 / 190 |
| span-x4 | – | 26.9 | 17.6 | 7.59 | 3.6x | 2.3x | 611 / 648 | 487 / 550 | 173 / 190 |
| swin2sr-x2 | – | 2565 | 844 | 401 | 6.4x | 2.1x | 1488 / 1578 | 1464 / 1706 | 1178 / 1364 |
| swin2sr-x4 | – | 2922 | 869 | 425 | 6.9x | 2.0x | 1488 / 2160 | 1464 / 2766 | 1234 / 1746 |
| swin2sr-x4-real | – | 2527 | 882 | 433 | 5.8x | 2.0x | 2321 / 2660 | 1464 / 1706 | 1178 / 1366 |
| swinir-l-x4-real | – | 3709 | 1072 | 667 | 5.6x | 1.6x | 2357 / 2746 | 1602 / 1926 | 1286 / 1358 |
| swinir-m-x2 | – | 3252 | 652 | 342 | 9.5x | 1.9x | 1500 / 1818 | 1191 / 1440 | 947 / 966 |
| swinir-m-x4 | – | 3497 | 679 | 360 | 9.7x | 1.9x | 1500 / 2058 | 1192 / 2500 | 947 / 966 |
| swinir-m-x4-real | – | 2462 | 692 | 374 | 6.6x | 1.8x | 2321 / 2978 | 1191 / 1440 | 947 / 966 |
| uvdoc | 9.48 | 10.7 | 4.96 | 1.32 | 7.2x ‡ | 3.8x | 62 / 94 | 36 / 62 | 35 / 66 |

‡ The original prepares its input on the CPU (resize or crop, then the upload), as its authors' code does. fastforks does this on the GPU, from an image that is already there: part of the speed-up is this step.

### Volume, synthetic

| model | input | time (ms): original fp32 | original | portable | kernels | kernels speed-up: vs original | vs portable | peak memory (MiB, allocated / reserved): original | portable | kernels |
|---|---|---|---|---|---|---|---|---|---|---|
| nnfoundation-cnn | 200x200 | 501 | 274 | 220 | 168 | 1.6x ‡ | 1.3x | 3818 / 4628 | 2099 / 2796 | 2099 / 2796 |
| nnfoundation-vit | 192x192 | OOM | 1930 | 1725 | 942 | 2.0x ‡ | 1.8x | 3930 / 4298 | 1496 / 1888 | 1448 / 1902 |
| nninteractive | 200x200 | 705 | 460 | 196 | 116 | 4.0x | 1.7x | 4076 / 4636 | 2025 / 2442 | 1997 / 2414 |
| totalsegmentator-total | 200x200 | 4888 | 2614 | 1972 | 981 | 2.7x | 2.0x | 1902 / 2312 | 1851 / 2650 | 1194 / 1606 |
| totalsegmentator-total-3mm | 200x200 | 192 | 149 | 80.3 | 27.7 | 5.4x | 2.9x | 1000 / 1332 | 904 / 1404 | 900 / 1376 |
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
| aanet-plus-sceneflow | 0.15 (375x1242) | 0.28 (375x1242) | 0.57 (375x1242) | 0.70 (375x1242) | 0.64 (375x1242) | 0.28 (375x1242) |
| aanet-sceneflow | 0.12 (375x1242) | 0.25 (375x1242) | 0.81 (375x1242) | 0.07 (375x1242) | 0.48 (375x1242) | 0.43 (375x1242) |
| bridgedepth-rvc-pretrain | 5.87 (375x1242) | 1.17 | 1.12 | 1.36 (375x1242) | 1.06 | 1.04 |
| bridgedepth-sf | 4.86 (375x1242) | 0.97 | 1.00 | 0.12 (375x1242) | 0.84 | 0.82 |
| c-fast-foundationstereo | 0.17 (375x1242) | 0.58 (375x1242) | 0.72 (375x1242) | 0.17 (375x1242) | 1.23 (375x1242) | 0.55 (375x1242) |
| c-foundationstereo-s | 1.67 (375x1242) | 0.96 (375x1242) | 0.81 (375x1242) | 2.73 (375x1242) | 2.09 (375x1242) | 1.38 (375x1242) |
| cas-gwcnet-c-sceneflow | 0.48 (375x1242) | 0.70 (375x1242) | 1.58 (375x1242) | 0.41 (375x1242) | 0.22 (375x1242) | 0.15 (375x1242) |
| cas-gwcnet-gc-sceneflow | 0.39 | 1.10 | 0.81 | 0.64 | 0.64 | 0.40 |
| cfnet-sceneflow | 0.55 | 0.96 (375x1242) | 1.14 (375x1242) | 0.56 | 0.36 (375x1242) | 0.27 (375x1242) |
| crestereo-eth3d | 0.05 | 0.16 | 0.03† | 1.50 | 1.21 | 0.23† |
| defom-stereo-vitl-sceneflow | 4.24 | 1.20 | 2.74 (375x1242) | 2.83 | 1.73 | 0.30 (375x1242) |
| dlnr-middlebury | 0.83 (375x1242) | 0.55 | 0.79 | 1.71 (375x1242) | 1.05 | 0.57 |
| dlnr-sceneflow | 0.83 (375x1242) | 0.63 | 0.26† | 1.71 (375x1242) | 0.40† | 0.21† |
| fast-acvnet-generalization | 0.24 (375x1242) | 0.27 (375x1242) | 0.59 (375x1242) | 1.73 (375x1242) | 0.79 (375x1242) | 0.62 (375x1242) |
| fast-acvnet-kitti12 | 0.24 (375x1242) | 0.27 (375x1242) | 0.68 (375x1242) | 1.73 (375x1242) | 0.76 (375x1242) | 0.62 (375x1242) |
| fast-acvnet-kitti15 | 0.24 (375x1242) | 0.18 (375x1242) | 0.57 (375x1242) | 1.73 (375x1242) | 0.83 (375x1242) | 0.62 (375x1242) |
| fast-acvnet-plus-generalization | 0.23 (375x1242) | 0.27 (375x1242) | 0.56 (375x1242) | 0.04 (375x1242) | 0.71 (375x1242) | 0.55 (375x1242) |
| fast-acvnet-plus-kitti12 | 0.23 (375x1242) | 0.27 (375x1242) | 0.57 (375x1242) | 0.04 (375x1242) | 0.70 (375x1242) | 0.55 (375x1242) |
| fast-acvnet-plus-kitti15 | 0.23 (375x1242) | 0.27 (375x1242) | 0.66 (375x1242) | 0.04 (375x1242) | 0.69 (375x1242) | 0.55 (375x1242) |
| fast-acvnet-plus-sceneflow | 0.23 (375x1242) | 0.27 (375x1242) | 0.57 (375x1242) | 0.04 (375x1242) | 0.71 (375x1242) | 0.55 (375x1242) |
| fast-acvnet-sceneflow | 0.24 (375x1242) | 0.27 (375x1242) | 0.57 (375x1242) | 1.73 (375x1242) | 0.76 (375x1242) | 0.63 (375x1242) |
| fast-foundationstereo | 0.16 (375x1242) | 0.57 (375x1242) | 0.60 (375x1242) | 0.14 (375x1242) | 1.16 (375x1242) | 0.49 (375x1242) |
| foundationstereo-vit-l | 10.86 (375x1242) | 1.46 | 1.40 | 2.56 (375x1242) | 3.78 | 2.21 |
| foundationstereo-vit-s | 1.44 (375x1242) | 2.03 (375x1242) | 2.97 (375x1242) | 1.06 (375x1242) | 1.52 (375x1242) | 1.15 (375x1242) |
| great-igev-eth3d | 0.44 (375x1242) | 0.88 (375x1242) | 0.70 (375x1242) | 4.60 (375x1242) | 1.34 (375x1242) | 1.14 (375x1242) |
| great-igev-kitti | 0.44 (375x1242) | 0.67 (375x1242) | 0.65 (375x1242) | 4.60 (375x1242) | 1.31 (375x1242) | 0.70 (375x1242) |
| great-igev-middlebury | 0.39 (375x1242) | – | 1.02 (375x1242) | 4.59 (375x1242) | 1.79 | 0.73 (375x1242) |
| great-igev-sceneflow | 0.44 (375x1242) | 0.64 (375x1242) | 0.64 (375x1242) | 4.60 (375x1242) | 1.31 (375x1242) | 0.70 (375x1242) |
| gwcnet-g-sceneflow | 0.26 (375x1242) | 0.70 (375x1242) | 0.63 (375x1242) | 0.46 (375x1242) | 0.19 (375x1242) | 0.07 (375x1242) |
| gwcnet-gc-sceneflow | 0.29 (375x1242) | 0.53 | 0.80 | 0.12 (375x1242) | 0.47 | 0.29 |
| hitnet-eth3d | 0.31 | 0.18 (375x1242) | 0.27 (375x1242) | 2.06 | 0.45 (375x1242) | 0.28 (375x1242) |
| hitnet-middlebury-d400 | 0.57 | 0.18 (375x1242) | 0.36 (375x1242) | 3.51 | 0.48 (375x1242) | 0.23 (375x1242) |
| igev-plusplus-eth3d | 0.42 (375x1242) | 0.69 (375x1242) | 0.68 (375x1242) | 2.33 (375x1242) | 0.84 (375x1242) | 0.57 (375x1242) |
| igev-plusplus-kitti12 | 0.42 (375x1242) | 0.99 (375x1242) | 0.59 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.53 (375x1242) |
| igev-plusplus-kitti15 | 0.42 (375x1242) | 0.67 (375x1242) | 0.60 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.53 (375x1242) |
| igev-plusplus-middlebury | 0.42 (375x1242) | 0.69 (375x1242) | 0.59 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.54 (375x1242) |
| igev-plusplus-sceneflow | 0.42 (375x1242) | 0.90 (375x1242) | 0.56 (375x1242) | 2.33 (375x1242) | 0.82 (375x1242) | 0.54 (375x1242) |
| igev-stereo-eth3d | 0.32 (375x1242) | 0.61 (375x1242) | 0.54 (375x1242) | 2.56 (375x1242) | 0.71 (375x1242) | 0.52 (375x1242) |
| igev-stereo-kitti12 | 0.32 (375x1242) | 0.62 (375x1242) | 0.57 (375x1242) | 2.56 (375x1242) | 0.71 (375x1242) | 0.52 (375x1242) |
| igev-stereo-kitti15 | 0.32 (375x1242) | 0.61 (375x1242) | 0.55 (375x1242) | 2.56 (375x1242) | 0.72 (375x1242) | 0.52 (375x1242) |
| igev-stereo-middlebury | 0.32 (375x1242) | 0.61 (375x1242) | 0.56 (375x1242) | 2.56 (375x1242) | 0.71 (375x1242) | 0.53 (375x1242) |
| igev-stereo-sceneflow | 0.32 (375x1242) | 0.59 (375x1242) | 0.56 (375x1242) | 2.56 (375x1242) | 0.71 (375x1242) | 0.52 (375x1242) |
| las2-h | 0.26 (375x1242) | 0.38 (375x1242) | 0.60 (375x1242) | 1.21 (375x1242) | 0.41 (375x1242) | 0.24 (375x1242) |
| las2-l | 0.39 (375x1242) | 0.53 (375x1242) | 0.66 (375x1242) | 0.04 (375x1242) | 0.33 (375x1242) | 0.18 (375x1242) |
| las2-m | 0.17 (375x1242) | 0.25 (375x1242) | 0.77 (375x1242) | 0.02 (375x1242) | 0.40 (375x1242) | 0.18 (375x1242) |
| las2-s | 0.11 (375x1242) | 0.66 (375x1242) | 0.60 (375x1242) | 0.02 (375x1242) | 0.34 (375x1242) | 0.17 (375x1242) |
| mocha-v1-sceneflow | 1.95 (375x1242) | 5.88 (375x1242) | 1.24 (375x1242) | 1.85 (375x1242) | 1.07 (375x1242) | 0.61 (375x1242) |
| mocha-v2-sceneflow | 2.37 (375x1242) | 9.65 (375x1242) | 1.73 (375x1242) | 0.40 (375x1242) | 0.85 (375x1242) | 0.61 (375x1242) |
| monster-mix-all | 5.85 (375x1242) | 2.02 (375x1242) | 2.69 (375x1242) | 1.26 (375x1242) | 0.70 (375x1242) | 0.55 (375x1242) |
| monster-plusplus-mix-all | 8.37 (375x1242) | 1.05 | 3.12 (375x1242) | 1.23 (375x1242) | 1.85 | 0.42 (375x1242) |
| monster-sceneflow | 5.85 (375x1242) | 2.61 (375x1242) | 2.31 (375x1242) | 1.26 (375x1242) | 0.74 (375x1242) | 0.47 (375x1242) |
| nmrf-sceneflow | 0.21 (375x1242) | 0.17 | 0.16 | 0.77 (375x1242) | 0.88 | 0.85 |
| psmnet-sceneflow | 0.20 (375x1242) | 0.30 (375x1242) | 0.59 (375x1242) | 0.53 (375x1242) | 0.32 (375x1242) | 0.16 (375x1242) |
| raft-stereo-eth3d | 0.27 (375x1242) | 0.25 | 0.55 (375x1242) | 1.45 (375x1242) | 0.75† | 0.10 (375x1242) |
| raft-stereo-middlebury | 0.27 (375x1242) | 0.25 | 0.73 (375x1242) | 1.45 (375x1242) | 0.75† | 0.10 (375x1242) |
| raft-stereo-sceneflow | 0.27 (375x1242) | 0.25 | 0.46 (375x1242) | 1.45 (375x1242) | 0.75† | 0.10 (375x1242) |
| rt-monster-plusplus-mix-all | 0.99 (375x1242) | 0.63 (375x1242) | 0.93 (375x1242) | 0.66 (375x1242) | 0.39 (375x1242) | 0.35 (375x1242) |
| s2m2-l | 1.38 | 2.61 (375x1242) | 0.58† | 1.01 | 0.76 (375x1242) | 0.37† |
| s2m2-m | 3.95 (375x1242) | 1.21 (375x1242) | 0.31† | 0.27 (375x1242) | 0.70 (375x1242) | 0.25† |
| s2m2-s | 0.22 (375x1242) | 0.22 | 0.20† | 0.14 (375x1242) | 0.35† | 0.11† |
| s2m2-xl | 4.50 (375x1242) | 2.64 (375x1242) | 0.90† | 0.53 (375x1242) | 0.89 (375x1242) | 0.68† |
| selective-igev-eth3d-finetune | 0.36 (375x1242) | 0.68 (375x1242) | 0.60 (375x1242) | 2.25 (375x1242) | 1.02 (375x1242) | 0.57 (375x1242) |
| selective-igev-eth3d-train | 0.36 (375x1242) | 0.60 (375x1242) | 1.35 (375x1242) | 2.25 (375x1242) | 0.80 (375x1242) | 0.55 (375x1242) |
| selective-igev-kitti12 | 0.36 (375x1242) | 0.91 (375x1242) | 1.30 (375x1242) | 2.25 (375x1242) | 0.83 (375x1242) | 0.55 (375x1242) |
| selective-igev-kitti15 | 0.36 (375x1242) | 0.62 (375x1242) | 1.05 (375x1242) | 2.25 (375x1242) | 0.80 (375x1242) | 0.55 (375x1242) |
| selective-igev-middlebury-finetune | 0.36 (375x1242) | 1.15 (375x1242) | 1.09 (375x1242) | 2.25 (375x1242) | 0.80 (375x1242) | 0.55 (375x1242) |
| selective-igev-middlebury-train | 0.36 (375x1242) | 0.61 (375x1242) | 0.59 (375x1242) | 2.25 (375x1242) | 0.80 (375x1242) | 0.56 (375x1242) |
| selective-igev-sceneflow | 0.36 (375x1242) | 0.58 (375x1242) | 1.04 (375x1242) | 2.25 (375x1242) | 0.81 (375x1242) | 0.56 (375x1242) |
| waft-stereo-b | 3.07 (375x1242) | 0.55 | 1.77 (375x1242) | 0.44 (375x1242) | 1.36 | 0.46 (375x1242) |
| waft-stereo-s | 1.60 (375x1242) | 1.03 | 1.47 (375x1242) | 0.14 (375x1242) | 0.87 | 0.32 (375x1242) |
| any2full-b | 3.73 | 6.38 | 0.74 | 0.34 | 3.34 | 0.26 |
| any2full-l | 9.41 | 1.45 | 1.50 | 0.47 | 0.30 | 0.28 |
| any2full-s | 2.55 | 0.31 | 0.37 | 0.74 | 0.36 | 0.30 |
| da3-base | – | 0.83 (518x770) | 0.80 (518x770) | – | 0.36 (518x770) | 0.19 (518x770) |
| da3-giant-1.1 | 12.39 | 7.21 (518x770) | 5.38 (518x770) | 0.68 | 0.36 (518x770) | 0.37 (518x770) |
| da3-large-1.1 | 3.46 | 1.59 (518x770) | 2.16 (518x770) | 0.45 | 0.41 (518x770) | 0.26 (518x770) |
| da3-small | – | 0.81 (518x770) | 0.84 (518x770) | – | 0.36 (518x770) | 0.22 (518x770) |
| da3metric-large | 2.70 | 4.84 (518x770) | 2.34 (518x770) | 0.28 | 0.24 (518x770) | 0.21 (518x770) |
| da3mono-large | 2.96 | 2.40 (504x504) | 2.23 (504x504) | 0.28 | 0.21 (504x504) | 0.17 (504x504) |
| da3nested-giant-large-1.1 | 28.67 | 18.24 (518x770) | 7.35 (518x770) | 1.63 | 0.46 (518x770) | 0.18 (518x770) |
| depth-anything-v2-b | 3.94 | 1.11 (518x770) | 1.20 (518x770) | 0.08 | 0.16 (518x770) | 0.06 (518x770) |
| depth-anything-v2-l | 5.66 | 3.46 (518x770) | 3.76 (518x770) | 0.15 | 0.13 (518x770) | 0.08 (518x770) |
| depth-anything-v2-metric-hypersim-b | 2.13 | 0.33 (518x770) | 1.13 (518x770) | 0.07 | 0.27 (518x770) | 0.05 (518x770) |
| depth-anything-v2-metric-hypersim-l | 4.87 | 0.84 (518x770) | 1.73 (518x770) | 0.15 | 0.15 (518x770) | 0.07 (518x770) |
| depth-anything-v2-metric-hypersim-s | 1.54 | 0.19 (518x770) | 0.95 (518x770) | 0.17 | 0.23 (518x770) | 0.06 (518x770) |
| depth-anything-v2-metric-vkitti-b | 2.06 | 0.30 (518x770) | 1.13 (518x770) | 0.06 | 0.28 (518x770) | 0.05 (518x770) |
| depth-anything-v2-metric-vkitti-l | 4.87 | 0.84 (518x770) | 1.65 (518x770) | 0.14 | 0.15 (518x770) | 0.05 (518x770) |
| depth-anything-v2-metric-vkitti-s | 1.46 | 0.13 (518x770) | 0.96 (518x770) | 0.04 | 0.16 (518x770) | 0.05 (518x770) |
| depth-anything-v2-s | 0.71 | 0.58 (518x770) | 0.61 (518x770) | 0.38 | 0.08 (518x770) | 0.05 (518x770) |
| depth-pro | 17.34 | 6.20 (518x770) | 4.11 (518x770) | 0.74 | 0.70 (518x770) | 0.38 (518x770) |
| depthfm-v1 | – | 3.58 | 4.59 | – | 6.00 | 3.73 |
| distill-any-depth-b | 0.84 | 0.29 (518x770) | 1.13 (518x770) | 0.06 | 0.27 (518x770) | 0.04 (518x770) |
| distill-any-depth-l | 3.03 | 0.82 (518x770) | 1.68 (518x770) | 0.14 | 0.14 (518x770) | 0.06 (518x770) |
| distill-any-depth-s | 0.25 | 0.13 (518x770) | 0.96 (518x770) | 0.04 | 0.16 (518x770) | 0.04 (518x770) |
| lingbot-depth | 4.81 | 1.38 | 1.36 | 1.38 | 0.53 | 0.33 |
| lingbot-depth-dc | 7.54 | 1.29 | 1.33 | 1.36 | 0.53 | 0.34 |
| lotus-normal-d-v1-1 | 2.10 | 5.48 | 2.70 | 0.56 | 0.69 | 0.32 |
| lotus-normal-g-v1-1 | 10.43 | 4.37 | 3.49 | 1.15 | 0.59 | 0.38 |
| marigold-depth-v1-1 | 1.32 | 11.04 (518x770) | 2.49 (518x770) | 0.60 | 0.89 (518x770) | 0.50 (518x770) |
| marigold-normals-lcm-v0-1 | 6.02 | 4.11 | 8.22 | 2.86 | 0.62 | 0.47 |
| marigold-normals-v1-1 | 8.30 | 1.10 | 1.34 | 0.89 | 0.77 | 0.48 |
| marigold-v2-depth | 174.65 (518x770) | 7.80 | 6.20 | 1.76 (518x770) | 5.09 | 3.89 |
| metric3d-vit-large | 9.96 | 2.39 (518x770) | 0.71 (518x770) | 0.88 | 0.42 (518x770) | 0.50 (518x770) |
| midas-dpt-beit-large-512 | 5.16 | 2.49 | 1.97 (518x770) | 1.14 | 0.09 | 0.20 (518x770) |
| moge-2-vitb-normal | 1.26 | 0.49 (518x770) | 1.24 (518x770) | 0.24 | 0.40 (518x770) | 0.28 (518x770) |
| moge-2-vitl-normal | 7.24 | 0.90 | 5.62 (518x770) | 0.17 | 0.33 | 0.50 (518x770) |
| moge-2-vits-normal | 0.88 | 1.18 (518x770) | 0.21 (518x770) | 1.50 | 0.30 (518x770) | 0.44 (518x770) |
| moge-3-vitl | 10.60 | 2.31 (518x770) | 1.16 (518x770) | 2.92 | 0.69 (518x770) | 0.74 (518x770) |
| omni-dc | 9.52 | 2.47 | 2.44 | 2.04 | 1.06 | 0.94 |
| pointdit-b-512 | 2.57 | 1.67 (518x770) | 1.74 (518x770) | 0.11 | 0.18 (518x770) | 0.15 (518x770) |
| pointdit-l-512 | 9.47 | 3.96 (518x770) | 3.91 (518x770) | 0.12 | 0.25 (518x770) | 0.23 (518x770) |
| prompt-depth-anything-l | 4.22 | 1.50 (756x1008) | 2.78 (756x1008) | 0.63 | 0.30 (756x1008) | 0.22 (756x1008) |
| prompt-depth-anything-s | 0.38 | 0.37 (756x1008) | 1.20 (756x1008) | 0.68 | 0.24 (756x1008) | 0.18 (756x1008) |
| sapiens2-normal-0.4b | 2.97 (2048x1536) | 1.37 (1024x768) | 1.39 (1024x768) | 0.34 (2048x1536) | 0.27 (1024x768) | 0.15 (1024x768) |
| sapiens2-normal-1b | 3.88 (2048x1536) | 40.42 (1024x768) | 26.97 (1024x768) | 0.59 (2048x1536) | 0.49 (1024x768) | 0.60 (1024x768) |
| stablenormal-turbo | 6.36 | 2.94 | 3.25 | 1.13 | 0.54 | 0.35 |
| unidepth-v2-vitl14 | 3.80 | 4.16 | 1.90 (518x770) | 0.38 | 0.15 | 0.30 (518x770) |
| unik3d-vitl | 7.28 | 0.88 | 3.77 (518x770) | 0.57 | 0.34 | 0.30 (518x770) |
| video-depth-anything-metric-s | 0.39 | 0.19 (480x640) | 0.19 (480x640) | 1.83 | 0.44 (480x640) | 0.50 (480x640) |
| video-depth-anything-s | 0.40 | 0.98 (480x640) | 0.38 (480x640) | 1.84 | 0.54 (480x640) | 0.37 (480x640) |
| zipdepth-base | 0.15 | 0.27 | 0.17 (518x770) | 0.55 | 0.03 | 0.49 (518x770) |
| zipdepth-base-npu | 0.14 | 0.06 | 0.27 (518x770) | 0.01 | 0.00 | 0.33 (518x770) |
| zoedepth-nk | 8.35 | 0.46 | 0.58 (518x770) | 1.53 | 0.49 | 0.28 (518x770) |
| alexnet.tv_in1k | 2.51 | 1.30 | 1.40 | 0.81 | 0.02 | 0.06 |
| coatnet_0_rw_224.sw_in1k | 0.38 | 1.37 | 1.94 | 0.31 | 0.38 | 0.28 |
| coatnet_1_rw_224.sw_in1k | 0.47 | 1.44 | 2.45 | 0.15 | 0.37 | 0.28 |
| coatnet_2_rw_224.sw_in12k_ft_in1k | 0.74 | 1.52 | 2.88 | 0.31 | 0.51 | 0.44 |
| coatnet_nano_rw_224.sw_in1k | 0.28 | 1.37 | 2.25 | 0.54 | 0.42 | 0.45 |
| coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k | 0.47 | 1.49 | 2.82 | 0.02 | 0.37 | 0.29 |
| coatnet_rmlp_1_rw_224.sw_in1k | 0.47 | 1.47 | 2.46 | 0.02 | 0.37 | 0.29 |
| coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k | 0.71 | 2.04 | 2.61 | 0.02 | 0.48 | 0.43 |
| coatnet_rmlp_2_rw_224.sw_in1k | 0.71 | 2.51 | 2.58 | 0.02 | 0.49 | 0.43 |
| coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k | 0.74 (384x384) | 2.27 (384x384) | 2.41 (384x384) | 0.05 (384x384) | 0.43 (384x384) | 0.40 (384x384) |
| coatnet_rmlp_nano_rw_224.sw_in1k | 0.26 | 1.36 | 2.04 | 0.19 | 0.39 | 0.31 |
| convnext_base.fb_in1k | 0.95 | 1.91 | 1.99 | 0.01 | 0.25 | 0.27 |
| convnext_base.fb_in22k_ft_in1k | 0.89 | 2.07 | 1.97 | 0.01 | 0.25 | 0.26 |
| convnext_base.fb_in22k_ft_in1k_384 | 0.87 | 2.54 | 1.91 | 0.01 | 0.25 | 0.26 |
| convnext_large.fb_in1k | 1.89 | 2.79 | 2.58 | 0.02 | 0.25 | 0.24 |
| convnext_large.fb_in22k_ft_in1k | 1.91 | 2.55 | 2.62 | 0.01 | 0.25 | 0.28 |
| convnext_large.fb_in22k_ft_in1k_384 | 1.75 | 2.58 | 2.51 | 0.02 | 0.25 | 0.25 |
| convnext_small.fb_in1k | 0.65 | 1.81 | 1.59 | 0.01 | 0.22 | 0.19 |
| convnext_small.fb_in22k_ft_in1k | 0.52 | 1.67 | 1.93 | 0.01 | 0.22 | 0.21 |
| convnext_small.fb_in22k_ft_in1k_384 | 0.52 | 1.70 | 1.81 | 0.01 | 0.22 | 0.36 |
| convnext_tiny.fb_in1k | 0.41 | 1.48 | 1.50 | 0.49 | 0.24 | 0.24 |
| convnext_tiny.fb_in22k_ft_in1k | 0.35 | 1.49 | 1.45 | 0.01 | 0.24 | 0.24 |
| convnext_tiny.fb_in22k_ft_in1k_384 | 0.35 | 1.57 | 1.48 | 0.01 | 0.24 | 0.24 |
| convnextv2_base.fcmae_ft_in22k_in1k | 2.70 | 2.09 | 2.12 | 0.63 | 0.33 | 0.16 |
| davit_base.msft_in1k | 0.99 | 1.84 | 3.74 | 0.56 | 0.27 | 0.08 |
| davit_small.msft_in1k | 0.53 | 1.60 | 2.91 | 0.02 | 0.23 | 0.08 |
| davit_tiny.msft_in1k | 0.39 | 1.47 | 2.35 | 0.85 | 0.25 | 0.12 |
| deit_base_patch16_224.fb_in1k | 2.52 | 1.97 | 1.96 | 0.31 | 0.10 | 0.07 |
| densenet121.tv_in1k | 1.22 | 1.71 | 2.01 | 0.56 | 0.17 | 0.04 |
| dinov2_vitl14_lc | 5.80 | 3.34 | 3.94 | 0.32 | 0.02 | 0.10 |
| docling-figure-classifier-v2.5 | 0.09 | 0.15 | 1.76 (1543x679) | 0.01 | 0.01 | 0.00 (1543x679) |
| efficientformer_l1.snap_dist_in1k | 0.22 | 1.71 | 1.99 | 0.22 | 0.07 | 0.07 |
| efficientformer_l3.snap_dist_in1k | 0.37 | 1.86 | 2.28 | 0.03 | 0.08 | 0.06 |
| efficientformer_l7.snap_dist_in1k | 0.93 | 2.27 | 2.87 | 0.03 | 0.07 | 0.06 |
| efficientformerv2_l.snap_dist_in1k | 0.32 | 2.74 | 2.91 | 0.73 | 0.43 | 0.09 |
| efficientformerv2_s0.snap_dist_in1k | 0.17 | 1.88 | 2.03 | 1.76 | 0.50 | 0.08 |
| efficientformerv2_s1.snap_dist_in1k | 0.19 | 1.96 | 2.14 | 0.59 | 0.43 | 0.09 |
| efficientformerv2_s2.snap_dist_in1k | 0.24 | 2.68 | 2.53 | 0.86 | 0.44 | 0.09 |
| efficientnet_b0.tv_in1k | 1.25 | 0.17 | 1.53 | 2.86 | 0.38 | 0.06 |
| efficientnet_b4.tv_in1k | 0.41 | 1.83 | 2.11 | 1.72 | 0.95 | 0.09 |
| efficientnet_v2_s.tv_in1k | 1.48 | 1.78 | 2.11 | 0.97 | 0.42 | 0.06 |
| efficientvit_b2.r288_in1k | 1.84 | 2.31 | 2.43 | 1.89 | 0.73 | 0.07 |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 6.98 | 4.54 | 5.89 | 0.39 | 0.17 | 0.17 |
| falconsai-nsfw-vit | 2.95 | 2.63 | 2.42 | 0.27 | 0.09 | 0.09 |
| fastvit_sa24.apple_dist_in1k | 0.31 (256x256) | 2.45 (256x256) | 2.77 (256x256) | 0.03 (256x256) | 0.82 (256x256) | 0.05 (256x256) |
| fastvit_t12.apple_dist_in1k | 0.14 (256x256) | 1.81 (256x256) | 2.01 (256x256) | 0.71 (256x256) | 0.41 (256x256) | 0.04 (256x256) |
| fastvit_t8.apple_dist_in1k | 0.21 (256x256) | 2.10 (256x256) | 1.83 (256x256) | 0.98 (256x256) | 0.85 (256x256) | 0.05 (256x256) |
| focalnet_base_lrf.ms_in1k | 0.91 | 1.89 | 3.85 | 0.03 | 0.62 | 0.14 |
| focalnet_base_srf.ms_in1k | 0.89 | 1.92 | 3.27 | 0.05 | 0.49 | 0.14 |
| focalnet_small_lrf.ms_in1k | 0.54 | 1.86 | 3.29 | 0.03 | 0.69 | 0.12 |
| focalnet_small_srf.ms_in1k | 0.54 | 1.73 | 3.08 | 0.02 | 0.49 | 0.12 |
| focalnet_tiny_lrf.ms_in1k | 0.36 | 2.56 | 2.86 | 0.15 | 0.77 | 0.14 |
| focalnet_tiny_srf.ms_in1k | 0.40 | 1.49 | 2.61 | 0.45 | 0.49 | 0.14 |
| hgnetv2_b0.ssld_stage2_ft_in1k | 0.19 | 1.67 | 1.74 | 1.36 | 0.73 | 0.05 |
| hgnetv2_b1.ssld_stage2_ft_in1k | 0.31 | 1.87 | 1.73 | 0.31 | 0.40 | 0.05 |
| hgnetv2_b2.ssld_stage2_ft_in1k | 0.23 | 1.79 | 1.89 | 0.59 | 0.39 | 0.05 |
| hgnetv2_b3.ssld_stage2_ft_in1k | 0.27 | 1.81 | 1.96 | 0.17 | 0.40 | 0.05 |
| hgnetv2_b4.ssld_stage2_ft_in1k | 0.32 | 1.74 | 2.11 | 0.30 | 0.39 | 0.05 |
| hgnetv2_b5.ssld_stage2_ft_in1k | 0.49 | 1.95 | 2.17 | 0.30 | 0.40 | 0.05 |
| hgnetv2_b6.ssld_stage2_ft_in1k | 0.86 | 2.21 | 2.65 | 0.45 | 0.46 | 0.05 |
| inception_v3.tv_in1k | 1.62 | 1.70 | 2.10 | 0.40 | 0.10 | 0.05 |
| mobilenet_v2.tv2_in1k | 1.23 | 0.11 | 1.51 | 1.65 | 0.03 | 0.05 |
| mobilenet_v3_large.tv2_in1k | 1.25 | 0.34 | 1.46 | 1.97 | 0.03 | 0.05 |
| mobilenetv1_100.ra4_e3600_r224_in1k | 1.34 | 1.80 | 2.22 | 1.50 | 0.35 | 0.05 |
| mobilenetv4_conv_medium.e500_r256_in1k | 1.56 | 0.36 | 1.89 | 2.29 | 0.04 | 0.05 |
| pplcnet-doc-ori | 0.61 | 1.89 | 1.82 | 0.63 | 0.61 | 0.10 |
| regnety_160.tv2_in1k | 3.07 | 2.94 | 2.74 | 0.48 | 0.24 | 0.05 |
| repvit_m0_9.dist_300e_in1k | 0.20 | 1.65 | 2.01 | 2.43 | 0.28 | 0.08 |
| repvit_m0_9.dist_450e_in1k | 0.19 | 1.65 | 1.96 | 0.01 | 0.27 | 0.05 |
| repvit_m1_0.dist_300e_in1k | 0.20 | 1.64 | 2.00 | 1.44 | 0.28 | 0.05 |
| repvit_m1_0.dist_450e_in1k | 0.20 | 1.74 | 1.96 | 0.01 | 0.27 | 0.05 |
| repvit_m1_1.dist_300e_in1k | 0.20 | 1.86 | 1.97 | 1.36 | 0.28 | 0.06 |
| repvit_m1_1.dist_450e_in1k | 0.21 | 1.89 | 2.35 | 0.01 | 0.27 | 0.05 |
| repvit_m1_5.dist_300e_in1k | 0.26 | 1.84 | 2.63 | 0.02 | 0.27 | 0.05 |
| repvit_m1_5.dist_450e_in1k | 0.25 | 1.86 | 2.21 | 0.02 | 0.28 | 0.05 |
| repvit_m2_3.dist_300e_in1k | 0.33 | 2.00 | 2.41 | 1.54 | 0.28 | 0.05 |
| repvit_m2_3.dist_450e_in1k | 0.34 | 2.01 | 2.64 | 0.03 | 0.27 | 0.06 |
| resnet152.tv2_in1k | 2.34 | 2.01 | 2.33 | 0.24 | 0.09 | 0.04 |
| resnet18.tv_in1k | 0.27 | 1.25 | 1.40 | 0.00 | 0.06 | 0.04 |
| resnet50.tv2_in1k | 0.51 | 0.16 | 1.48 | 0.01 | 0.00 | 0.04 |
| shufflenet_v2_x1_0.tv_in1k | 1.13 | 1.44 | 1.30 | 1.15 | 0.36 | 0.11 |
| shvit_s1.in1k | 0.31 | 2.16 | 2.91 | 0.92 | 0.41 | 0.40 |
| shvit_s2.in1k | 0.20 | 2.32 | 2.31 | 0.30 | 0.48 | 0.45 |
| shvit_s3.in1k | 0.21 | 2.80 | 2.22 | 0.57 | 0.54 | 0.45 |
| shvit_s4.in1k | 0.23 (256x256) | 2.49 (256x256) | 2.38 (256x256) | 0.31 (256x256) | 0.44 (256x256) | 0.40 (256x256) |
| squeezenet1_1.tv_in1k | 1.09 | 1.19 | 1.33 | 0.37 | 0.06 | 0.08 |
| starnet_s1.in1k | 0.18 | 1.60 | 2.20 | 0.26 | 0.24 | 0.21 |
| starnet_s2.in1k | 0.17 | 1.62 | 1.86 | 0.02 | 0.24 | 0.06 |
| starnet_s3.in1k | 0.30 | 1.60 | 1.82 | 0.01 | 0.24 | 0.05 |
| starnet_s4.in1k | 0.21 | 1.66 | 2.00 | 0.01 | 0.24 | 0.05 |
| swin_base_patch4_window7_224.ms_in22k_ft_in1k | 2.71 | 2.03 | 2.28 | 0.41 | 0.14 | 0.09 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 0.56 | 1.83 | 1.44 | 0.60 | 0.41 | 0.11 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 0.37 | 1.98 | 1.45 | 0.99 | 0.40 | 0.10 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 0.69 (384x384) | 2.26 (384x384) | 1.81 (384x384) | 0.80 (384x384) | 0.38 (384x384) | 0.07 (384x384) |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 1.46 (512x512) | 3.05 (512x512) | 2.72 (512x512) | 0.16 (512x512) | 0.38 (512x512) | 0.05 (512x512) |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 0.26 | 2.02 | 1.37 | 1.28 | 0.26 | 0.12 |
| vgg16.tv_in1k | 3.22 | 1.74 | 1.90 | 0.30 | 0.00 | 0.06 |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 2.49 | 0.73 | 2.05 | 0.28 | 0.00 | 0.07 |
| vit_so400m_patch14_siglip_378.webli_ft_in1k | 7.52 | 6.07 | 5.82 | 0.35 | 0.12 | 0.09 |
| wd-convnext-tagger-v3 | 2.92 (448x448) | 2.34 (448x448) | 2.50 (448x448) | 0.48 (448x448) | 0.24 (448x448) | 0.07 (448x448) |
| wd-eva02-large-tagger-v3 | 4.82 (448x448) | 4.58 (448x448) | 4.22 (448x448) | 0.35 (448x448) | 0.15 (448x448) | 0.08 (448x448) |
| wd-vit-large-tagger-v3 | 4.74 (448x448) | 5.56 (448x448) | 4.50 (448x448) | 0.44 (448x448) | 0.11 (448x448) | 0.07 (448x448) |
| wd-vit-tagger-v3 | 2.33 (448x448) | 2.25 (448x448) | 2.47 (448x448) | 0.32 (448x448) | 0.09 (448x448) | 0.06 (448x448) |
| bisenet-face-parsing | 0.16 | 0.20 (512x512) | 0.61 (512x512) | 0.47 | 0.28 (512x512) | 0.08 (512x512) |
| deeplabv3-r101-d8-ade20k | 1.64 (512x512) | 2.28 (512x512) | 1.92 (512x512) | 0.03 (512x512) | 0.11 (512x512) | 0.03 (512x512) |
| deeplabv3plus-r101-d8-ade20k | 4.72 (512x512) | 1.11 (512x512) | 1.15 (512x512) | 0.66 (512x512) | 0.11 (512x512) | 0.02 (512x512) |
| dinov2-b-linear-ade20k | 12.01 (512x512) | 0.27 | 1.11 | 0.02 (512x512) | 0.10 | 0.07 |
| dinov2-l-linear-ade20k | 7.86 (512x512) | 0.81 | 1.83 | 0.38 (512x512) | 0.16 | 0.10 |
| dinov2-s-linear-ade20k | 4.02 (512x512) | 0.12 | 1.00 | 0.30 (512x512) | 0.09 | 0.06 |
| eomt-l-dinov2-ade20k | 4.80 (512x512) | 3.13 | 2.83 | 0.54 (512x512) | 0.05 | 0.25 |
| eomt-l-dinov3-ade20k | 1.83 (512x512) | 3.20 | 2.92 | 0.07 (512x512) | 0.08 | 0.23 |
| fcn-r101-d8-ade20k | 4.72 (512x512) | 1.42 (512x512) | 4.35 (512x512) | 0.39 (512x512) | 0.10 (512x512) | 0.02 (512x512) |
| hrnet-w48-fcn-ade20k | 1.48 (512x512) | 1.18 (512x512) | 1.52 (512x512) | 0.08 (512x512) | 0.11 (512x512) | 0.03 (512x512) |
| mask2former-swinl-ade20k | 4.86 (512x512) | 3.03 | 2.82 | 0.76 (512x512) | 0.13 | 0.32 |
| oneformer-swinl-ade20k | 5.08 (512x512) | 6.95 | 4.46 | 0.81 (512x512) | 0.50 | 0.49 |
| pspnet-r101-d8-ade20k | 1.35 (512x512) | 1.42 (512x512) | 1.59 (512x512) | 0.09 (512x512) | 0.30 (512x512) | 0.04 (512x512) |
| sapiens-seg-0.3b-goliath | 4.92 (512x512) | 1.28 | 0.76 | 1.02 (512x512) | 0.30 | 0.22 |
| sapiens-seg-1b-goliath | 11.33 (512x512) | 0.80 | 1.03 | 0.57 (512x512) | 0.47 | 0.29 |
| sapiens2-seg-0.4b | 4.17 (2048x1536) | 1.69 (1024x768) | 1.21 (1024x768) | 0.27 (2048x1536) | 0.31 (1024x768) | 0.18 (1024x768) |
| sapiens2-seg-1b | 4.78 (2048x1536) | 37.48 (1024x768) | 33.16 (1024x768) | 0.54 (2048x1536) | 0.54 (1024x768) | 0.49 (1024x768) |
| segformer-b0-ade20k | 4.83 (512x512) | 2.55 | 2.92 | 2.23 (512x512) | 0.08 | 0.01 |
| segformer-b2-clothes | 2.80 | 3.72 (512x512) | 3.65 (512x512) | 1.23 | 0.24 (512x512) | 0.06 (512x512) |
| segformer-b5-ade20k | 1.24 (512x512) | 3.09 | 3.43 | 0.50 (512x512) | 0.08 | 0.03 |
| segformer-b5-face-parsing | 3.22 | 4.16 (512x512) | 4.87 (512x512) | 1.00 | 0.23 (512x512) | 0.09 (512x512) |
| segnext-mscan-b-ade20k | 0.37 | 0.26 (512x512) | 1.34 (512x512) | 0.19 | 0.58 (512x512) | 0.18 (512x512) |
| segnext-mscan-l-ade20k | 0.57 | 0.57 (512x512) | 1.51 (512x512) | 0.06 | 0.41 (512x512) | 0.10 (512x512) |
| segnext-mscan-s-ade20k | 0.23 | 0.15 (512x512) | 1.29 (512x512) | 0.32 | 0.72 (512x512) | 0.19 (512x512) |
| segnext-mscan-t-ade20k | 0.19 | 0.13 (512x512) | 1.26 (512x512) | 0.34 | 0.65 (512x512) | 0.20 (512x512) |
| ben2 | 2.29 | 13.95 | 1.12 | 0.93 | 0.92 | 0.43 |
| birefnet | 3.60 | 0.46 | 13.58 | 0.39 | 0.56 | 0.37 |
| birefnet-hr-matting | – | 0.46 | 0.74 | – | 0.78 | 0.25 |
| birefnet-lite | 8.04 | 0.67 | 0.20 | 1.10 | 0.42 | 0.47 |
| birefnet-matting | – | 0.29 | 0.38 | – | 0.58 | 0.24 |
| birefnet-portrait | – | 0.29 | 0.38 | – | 0.57 | 0.24 |
| inspyrenet | 6.68 | 0.78 | 1.14 | 1.49 | 0.62 | 0.46 |
| inspyrenet-fast | 5.93 | 11.07 | 0.75 | 1.33 | 0.79 | 0.86 |
| isnet | 1.58 | 0.23 | 1.54 | 0.41 | 0.34 | 0.12 |
| isnet-general-use | 1.58 | 0.24 | 1.32 | 0.41 | 0.29 | 0.09 |
| matanyone | 3.39 | 0.40 | 0.35 | 2.37 | 1.87 | 1.56 |
| rmbg-2.0 | 6.42 | 0.94 | 0.64 | 0.94 | 0.49 | 0.47 |
| u2net | 0.64 | 0.49 | 1.37 | 0.40 | 0.21 | 0.11 |
| u2net-human-seg | 0.54 | 0.32 | 1.37 | 0.38 | 0.30 | 0.11 |
| u2netp | 0.18 | 0.11 | 1.28 | 0.47 | 0.26 | 0.11 |
| vitmatte-b | 0.21 | 0.52 | 1.32 | 0.56 | 0.35 | 0.25 |
| vitmatte-s | 2.85 | 0.16 | 1.30 | 0.72 | 0.41 | 0.20 |
| anyline | 0.11 | 0.17 | 0.15 (1024x1024) | 0.62 | 0.05 | 0.52 (1024x1024) |
| hed | 0.24 | 0.18 | 0.31 (1024x1024) | 0.06 | 0.01 | 0.12 (1024x1024) |
| lineart | 0.65 | 0.16 | 0.28 (1024x1024) | 0.05 | 0.02 | 0.10 (1024x1024) |
| lineart-anime | 0.74 | 0.82 | 0.54 (1024x1024) | 0.04 | 0.01 | 0.13 (1024x1024) |
| lineart-coarse | 0.16 | 0.16 | 0.52 (1024x1024) | 0.05 | 0.02 | 0.09 (1024x1024) |
| mlsd | 0.21 | 0.17 | 0.57 (1024x1024) | 0.06 | 0.01 | 0.49 (1024x1024) |
| pidinet | 0.28 | 0.16 | 0.17 (1024x1024) | 0.06 | 0.01 | 0.62 (1024x1024) |
| teed | 0.13 | 0.16 | 0.16 (1024x1024) | 0.08 | 0.01 | 0.44 (1024x1024) |
| clipseg | 3.05 | 4.93 | 4.54 | 0.02 | 0.29 | 0.24 |
| edgetam | 0.26 | 2.02 | 11.04 (1200x1800) | 0.03 | 0.56 | 0.01 (1200x1800) |
| efficientvit-sam-l0 | 0.35 | 1.36 | 0.81 | 0.82 | 0.74 | 0.24 |
| efficientvit-sam-l1 | 0.31 | 0.86 | 0.90 | 0.03 | 0.67 | 0.23 |
| efficientvit-sam-l2 | 0.39 | 0.93 | 1.00 | 0.04 | 0.67 | 0.24 |
| efficientvit-sam-xl0 | 0.62 | 2.67 | 2.14 | 0.59 | 0.52 | 0.26 |
| efficientvit-sam-xl1 | 1.06 | 3.24 | 3.21 | 0.04 | 0.53 | 0.24 |
| insid3-vitl16 | 1.06 | 2.69 | 1.39 | 1.11 | 0.44 | 0.46 |
| mobile-sam | 0.21 | 0.71 | 0.82 | 1.01 | 0.42 | 0.31 |
| sam-hq-vit-b | 0.77 | 0.69 | 0.97 | 0.19 | 0.39 | 0.38 |
| sam-hq-vit-h | 3.92 | 2.27 | 2.01 | 0.32 | 0.52 | 0.48 |
| sam-hq-vit-l | 1.98 | 1.35 | 1.25 | 0.20 | 0.43 | 0.42 |
| sam-vit-b | 0.75 | 0.32 | 0.33 | 0.18 | 0.56 | 0.54 |
| sam-vit-h | 4.61 | 1.38 | 1.27 | 0.38 | 0.53 | 0.44 |
| sam-vit-l | 1.80 | 0.81 | 0.68 | 0.27 | 0.42 | 0.41 |
| sam2.1-hiera-base-plus | 0.74 | 0.80 | 1.15 | 0.14 | 0.26 | 0.24 |
| sam2.1-hiera-large | 1.95 | 1.46 | 2.07 | 0.18 | 0.23 | 0.22 |
| sam2.1-hiera-small | 0.48 | 0.94 | 1.07 | 0.14 | 0.16 | 0.16 |
| sam2.1-hiera-tiny | 0.41 | 0.95 | 0.99 | 0.15 | 0.17 | 0.17 |
| sam3 | 1.35 | 3.85 | 1.19 | 0.26 | 0.30 | 0.27 |
| sam3.1 | 2.09 | 1.09 | 1.29 | 0.26 | 0.28 | 0.26 |
| cellpose-sam | 2.13 (2048x2048) | 1.81 (677x677) | 1.32 (677x677) | 1.08 (2048x2048) | 0.39 (677x677) | 0.35 (677x677) |
| deepforest-bird | 0.35 | 0.19 | 0.30 | 0.15 | 0.39 | 0.23 |
| deepforest-tree | 0.36 | 0.31 | 0.30 | 0.16 | 0.39 | 0.26 |
| deim-l-coco | 2.34 | 1.51 | 1.61 | 0.52 | 0.67 | 0.32 |
| deim-m-coco | 2.24 | 1.38 | 1.52 | 0.58 | 0.68 | 0.35 |
| deim-n-coco | 2.39 | 1.61 | 1.25 | 0.62 | 1.35 | 0.58 |
| deim-s-coco | 2.08 | 1.29 | 1.43 | 0.53 | 0.69 | 0.35 |
| deim-x-coco | 2.63 | 1.72 | 1.84 | 0.48 | 0.64 | 0.29 |
| detr-r101-coco | 0.95 | 1.24 | 0.78 | 0.06 | 0.15 | 0.13 |
| detr-r50-coco | 2.55 | 0.86 | 0.99 | 0.83 | 0.21 | 0.21 |
| dfine-l-coco | 3.68 | 1.72 | 1.56 | 1.41 | 0.67 | 0.32 |
| dfine-m-coco | 3.63 | 1.36 | 1.49 | 1.55 | 0.70 | 0.34 |
| dfine-n-coco | 5.24 | 1.25 | 1.21 | 4.07 | 0.85 | 0.62 |
| dfine-s-coco | 2.99 | 1.24 | 1.39 | 1.44 | 0.70 | 0.36 |
| dfine-x-coco | 3.88 | 1.65 | 1.83 | 1.45 | 0.64 | 0.29 |
| faster-rcnn-r50-fpn-3x-coco | 0.73 | 2.96 | 1.63 | 0.04 | 0.38 | 0.38 |
| grounding-dino-base | 4.16 | 3.29 | 4.22 | 0.99 | 0.53 | 0.45 |
| grounding-dino-tiny | 4.06 | 3.01 | 4.14 (320x320) | 1.18 | 0.51 | 0.42 (320x320) |
| llmdet-base | 1.58 | 5.89 | 3.27 | 0.37 | 0.49 | 0.46 |
| llmdet-large | 1.67 | 3.51 | 3.36 | 0.99 | 0.78 | 0.67 |
| llmdet-tiny | 1.52 | 5.03 | 3.16 | 0.37 | 0.48 | 0.45 |
| lw-detr-large-coco | 3.82 | 3.20 | 3.04 | 0.72 | 0.36 | 0.34 |
| lw-detr-medium-coco | 3.91 | 3.64 | 3.65 | 0.64 | 0.34 | 0.33 |
| lw-detr-small-coco | 4.14 | 2.72 | 2.91 | 0.63 | 0.35 | 0.33 |
| lw-detr-tiny-coco | 3.80 | 2.69 | 2.91 | 0.64 | 0.35 | 0.33 |
| lw-detr-xlarge-coco | 4.72 | 3.32 | 4.25 | 0.71 | 0.34 | 0.38 |
| mask-rcnn-r50-fpn-3x-coco | 0.97 | 2.13 | 1.49 | 0.84 | 0.43 | 0.40 |
| mm-grounding-dino-base | 4.10 | 3.33 | 4.67 | 1.03 | 0.53 | 0.45 |
| mm-grounding-dino-large | 1.60 | 4.22 | 3.56 | 0.99 | 0.78 | 0.68 |
| mm-grounding-dino-tiny | 4.17 | 3.26 | 3.42 (320x320) | 0.99 | 0.52 | 0.43 (320x320) |
| owlv2-b16 | 8.22 | 3.41 | 3.32 | 0.74 | 0.26 | 0.24 |
| owlv2-l14 | 9.55 | 4.44 | 4.10 | 1.18 | 0.39 | 0.35 |
| rf-detr-l-coco | 1.10 | 6.42 | 3.36 | 0.02 | 0.47 | 0.47 |
| rf-detr-m-coco | 2.77 | 3.59 | 2.96 | 0.02 | 0.42 | 0.35 |
| rf-detr-n-coco | 5.93 | 2.59 | 2.67 | 0.56 | 0.35 | 0.35 |
| rf-detr-s-coco | 2.74 | 2.61 | 2.65 | 0.02 | 0.35 | 0.34 |
| rf-detr-seg-2xl-coco | 0.47 | 3.37 | 5.77 | 0.06 | 0.34 | 0.36 |
| rf-detr-seg-l-coco | 0.44 | 3.12 | 2.88 | 0.02 | 0.34 | 0.33 |
| rf-detr-seg-m-coco | 0.44 | 3.95 | 2.74 | 0.02 | 0.40 | 0.34 |
| rf-detr-seg-n-coco | 0.43 | 2.92 | 2.84 | 0.03 | 0.36 | 0.34 |
| rf-detr-seg-s-coco | 0.42 | 3.18 | 2.79 | 0.02 | 0.35 | 0.34 |
| rf-detr-seg-xl-coco | 0.61 | 3.20 | 2.92 | 0.04 | 0.33 | 0.33 |
| rtdetrv2-l-coco | 0.66 | 1.54 | 1.89 | 0.04 | 0.36 | 0.30 |
| rtdetrv2-m-coco | 0.45 | 1.45 | 1.64 | 0.02 | 0.37 | 0.33 |
| rtdetrv2-ms-coco | 0.52 | 1.51 | 1.80 | 0.06 | 0.34 | 0.31 |
| rtdetrv2-s-coco | 1.32 | 1.37 | 1.51 | 0.42 | 0.39 | 0.36 |
| rtdetrv2-x-coco | 1.13 | 1.79 | 2.14 | 0.08 | 0.32 | 0.28 |
| rtdetrv4-l-coco | 1.43 | 1.15 | 0.83 | 0.71 | 0.60 | 0.30 |
| rtdetrv4-m-coco | 1.22 | 0.90 | 0.68 | 0.85 | 0.64 | 0.33 |
| rtdetrv4-s-coco | 1.01 | 1.51 | 0.58 | 0.79 | 0.77 | 0.34 |
| rtdetrv4-x-coco | 1.95 | 2.84 | 1.30 | 0.73 | 0.54 | 0.23 |
| rtmdet-l-coco | 0.68 | 0.99 | 2.43 | 0.32 | 1.29 | 1.17 |
| rtmdet-m-coco | 0.46 | 0.72 | 1.66 | 0.31 | 1.30 | 1.20 |
| rtmdet-m-person | 0.51 | 0.31 | 1.00 | 0.03 | 0.39 | 0.25 |
| rtmdet-nano-person | 0.14 | 0.19 | 4.13 | 2.69 | 2.20 | 0.60 |
| rtmdet-s-coco | 0.27 | 0.28 | 1.81 | 0.58 | 1.58 | 0.21 |
| rtmdet-tiny-coco | 0.22 | 0.31 | 2.12 | 1.24 | 1.54 | 0.26 |
| rtmdet-x-coco | 1.00 | 1.05 | 2.39 | 0.61 | 1.26 | 1.16 |
| tatr-detection | 0.33 | 0.30 | 0.56 | 0.12 | 0.37 | 0.15 |
| tatr-structure | 0.32 | 0.32 | 0.35 | 0.14 | 0.42 | 0.27 |
| tatr-structure-v1.1 | 0.32 | 0.29 | 0.30 | 0.14 | 0.41 | 0.31 |
| yolox-l | 0.65 | 0.72 | 1.05 | 0.03 | 1.11 | 1.17 |
| yolox-m | 0.32 | 0.41 | 0.84 | 0.03 | 0.23 | 0.18 |
| yolox-s | 0.22 | 0.15 | 1.55 | 0.03 | 1.35 | 0.30 |
| yolox-tiny | 1.55 | 0.18 | 1.58 | 0.52 | 1.31 | 0.31 |
| yolox-x | 0.76 | 0.92 | 1.33 | 0.08 | 0.14 | 1.14 |
| parseq | 0.53 (32x128) | 1.44 (32x128) | 0.91 (32x128) | 1.04 (32x128) | 0.26 (32x128) | 0.20 (32x128) |
| parseq-tiny | 0.34 (32x128) | 0.74 (32x128) | 0.76 (32x128) | 0.95 (32x128) | 0.20 (32x128) | 0.19 (32x128) |
| ppocrv5-mobile | 1.51 | 0.27 | 0.41 | 1.82 | 2.82 | 3.00 |
| ppocrv5-server | 2.07 | 0.56 | 1.07 | 2.03 | 1.87 | 1.11 |
| ppocrv6-medium | 1.16 | 0.26 | 0.25 | 1.09 | 2.33 | 2.15 |
| ppocrv6-small | 0.87 | 0.15 | 0.15 | 1.16 | 2.24 | 2.11 |
| ppocrv6-tiny | 0.93 | 0.15 | 0.15 | 1.19 | 2.50 | 2.36 |
| florence-2-base | 0.87 | 2.93 | 2.93 | 1.59 | 1.07 | 1.12 |
| dwpose-l | 0.50 | 0.88 | 1.64 | 1.14 | 1.83 | 0.28 |
| dwpose-l-384 | 0.42 | 0.58 | 1.67 | 0.42 | 1.10 | 0.28 |
| dwpose-m | 0.26 | 0.24 | 1.51 | 0.60 | 1.10 | 0.29 |
| dwpose-s | 0.19 | 0.12 | 1.48 | 0.47 | 1.02 | 0.29 |
| dwpose-t | 0.16 | 0.17 | 0.69 | 0.33 | 1.24 | 0.29 |
| gem-x-body | – | 4.47 | 4.42 | – | 0.89 | 0.16 |
| hrnet-w32 | 0.45 | 0.25 | 2.53 | 0.38 | 0.56 | 0.28 |
| hrnet-w32-384 | 0.42 | 0.25 | 2.04 | 0.23 | 0.57 | 0.25 |
| hrnet-w48 | 0.72 | 0.72 | 1.76 | 0.23 | 0.35 | 0.20 |
| hrnet-w48-384 | 0.53 | 0.39 | 2.16 | 0.24 | 0.35 | 0.21 |
| mediapipe-face-landmarker | 0.04 | 0.29 | – | 0.01 | 0.00 | – |
| mediapipe-hand-landmarker | 0.04 | 0.51 | – | 0.03 | 0.00 | – |
| nlf-l | 2.49 | 0.83 | 2.61 | 0.23 | 0.38 | 0.04 |
| retinaface-mobilenet0.25 | 0.13 | 0.71 | 1.49 | 1.37 | 0.68 | 0.06 |
| retinaface-resnet50 | 0.43 | 0.71 | 1.55 | 0.31 | 0.11 | 0.10 |
| rf-detr-keypoint-preview | 1.49 | 2.66 | 2.70 | 0.08 | 0.39 | 0.38 |
| rtmo-l | 0.55 | 0.36 | 1.52 | 0.06 | 0.24 | 0.16 |
| rtmo-m | 0.37 | 0.22 | 1.43 | 0.08 | 0.43 | 0.24 |
| rtmo-s | 0.27 | 0.12 | 1.37 | 0.08 | 0.41 | 0.26 |
| rtmo-t | 0.26 | 0.11 | 1.38 | 0.32 | 0.41 | 0.28 |
| rtmpose-l | 0.38 | 0.94 | 1.60 | 0.18 | 0.86 | 0.29 |
| rtmpose-l-384 | 0.58 | 0.41 | 1.56 | 0.17 | 1.00 | 0.29 |
| rtmpose-l-halpe26 | 0.37 | 0.25 | 1.55 | 0.45 | 1.13 | 0.29 |
| rtmpose-l-halpe26-384 | 0.41 | 0.26 | 1.57 | 0.38 | 1.24 | 0.29 |
| rtmpose-m | 0.23 | 0.22 | 1.50 | 0.16 | 1.10 | 0.29 |
| rtmpose-m-384 | 0.23 | 0.20 | 1.48 | 0.35 | 1.25 | 0.29 |
| rtmpose-m-ap10k | 0.23 | 0.13 | 1.48 | 0.19 | 1.14 | 0.29 |
| rtmpose-m-face6 | 0.29 | 0.15 | 1.49 | 0.20 | 1.15 | 0.29 |
| rtmpose-m-halpe26 | 0.25 | 0.14 | 1.51 | 0.45 | 1.04 | 0.30 |
| rtmpose-m-halpe26-384 | 0.26 | 0.13 | 1.48 | 0.34 | 1.15 | 0.29 |
| rtmpose-m-hand5 | 0.23 | 0.13 | 1.49 | 0.22 | 1.13 | 0.29 |
| rtmpose-s | 0.16 | 0.10 | 1.40 | 0.16 | 1.03 | 0.29 |
| rtmpose-s-face6 | 0.31 | 0.17 | 0.69 | 0.35 | 1.11 | 0.30 |
| rtmpose-s-halpe26 | 0.19 | 0.07 | 1.46 | 0.61 | 0.94 | 0.30 |
| rtmpose-t | 0.13 | 0.10 | 1.42 | 0.15 | 0.88 | 0.29 |
| rtmpose-t-face6 | 0.18 | 0.16 | 0.71 | 0.34 | 1.29 | 0.29 |
| rtmpose-t-halpe26 | 0.18 | 0.16 | 0.73 | 0.71 | 0.87 | 0.29 |
| rtmpose-x-halpe26-384 | 0.89 | 0.41 | 1.76 | 0.94 | 1.17 | 0.28 |
| rtmw-l | 0.76 | 0.39 | 1.72 | 0.63 | 1.03 | 0.31 |
| rtmw-l-384 | 0.75 | 0.34 | 1.69 | 0.56 | 1.20 | 0.28 |
| rtmw-m | 0.54 | 0.32 | 1.02 | 1.21 | 0.90 | 0.30 |
| rtmw-x | 1.23 | 1.35 | 2.10 | 0.64 | 0.83 | 0.28 |
| rtmw-x-384 | 1.05 | 0.92 | 1.36 | 0.42 | 0.97 | 0.33 |
| sam-3d-body-dinov3-h | 11.89 (512x512) | 6.41 (512x512) | 73.49 (512x512) | 2.01 (512x512) | 1.23 (512x512) | 1.40 (512x512) |
| sapiens2-pose-0.4b | – | 0.70 (335x500) | 1.34 (335x500) | – | 0.76 (335x500) | 0.44 (335x500) |
| sapiens2-pose-1b | – | 2.14 (335x500) | 14.87 (335x500) | – | 0.67 (335x500) | 0.49 (335x500) |
| vitpose-base | 0.16 | 0.73 | 0.71 | 0.33 | 0.37 | 0.35 |
| vitpose-base-simple | 0.15 | 0.40 | 1.04 | 0.17 | 0.41 | 0.41 |
| vitpose-plus-base | 0.19 | 0.65 | 1.10 | 0.12 | 0.34 | 0.34 |
| vitpose-plus-huge | 0.65 | 2.69 | 2.26 | 0.25 | 0.44 | 0.40 |
| vitpose-plus-large | 0.41 | 1.50 | 1.63 | 0.17 | 0.41 | 0.41 |
| vitpose-plus-small | 0.15 | 0.81 | 1.09 | 0.12 | 0.46 | 0.50 |
| yunet-n | 0.49 | 0.61 | 1.91 | 0.48 | 0.23 | 0.07 |
| yunet-s | 0.19 | 0.57 | 0.59 | 0.01 | 0.28 | 0.06 |
| bioclip | 1.21 | 1.35 | 1.53 | 0.06 | 0.05 | 0.09 |
| bioclip-2 | 3.29 | 1.81 | 1.87 | 0.07 | 0.05 | 0.05 |
| c-radio-v3-b | – | – | – | 0.14 | 0.08 | 0.06 |
| c-radio-v3-g | – | – | – | 0.17 | 0.08 | 0.07 |
| c-radio-v3-h | – | – | – | 0.16 | 0.07 | 0.07 |
| c-radio-v3-l | – | – | – | 0.15 | 0.07 | 0.04 |
| c-radio-v4-h | 5.55 | 6.43 | 2.77 | 0.20 | 0.07 | 0.07 |
| c-radio-v4-so400m | 3.42 | 2.43 | 2.52 | 0.20 | 0.07 | 0.07 |
| clip-b16-laion2b | 13.69 | – | – | 0.16 | 0.06 | 0.05 |
| clip-b16-openai | 16.66 | – | – | 0.09 | 0.07 | 0.06 |
| clip-h14-378-dfn5b | 78.39 | – | – | 0.18 | 0.08 | 0.06 |
| clip-h14-dfn5b | 79.37 | – | – | 0.18 | 0.09 | 0.06 |
| clip-h14-laion2b | 78.69 | – | – | 0.18 | 0.07 | 0.07 |
| clip-l14-336-openai | 30.98 | – | – | 0.17 | 0.06 | 0.03 |
| clip-l14-datacompxl | 39.60 | – | – | 0.17 | 0.04 | 0.03 |
| clip-l14-dfn2b | 39.79 | – | – | 0.17 | 0.06 | 0.04 |
| clip-l14-laion2b | 39.40 | – | – | 0.17 | 0.04 | 0.03 |
| clip-l14-openai | 41.72 | – | – | 0.07 | 0.06 | 0.03 |
| convnext_base.fb_in22k | 0.90 | 2.18 | 2.05 | 0.02 | 0.24 | 0.24 |
| convnext_large.fb_in22k | 2.17 | 2.71 | 2.78 | 0.02 | 0.24 | 0.23 |
| convnext_small.fb_in22k | 0.65 | 1.93 | 1.73 | 0.01 | 0.21 | 0.18 |
| convnext_tiny.fb_in22k | 0.40 | 1.66 | 1.57 | 0.28 | 0.23 | 0.22 |
| dinov2-vitb14 | 1.51 | 0.27 | 0.19 | 0.01 | 0.20 | 0.19 |
| dinov2-vitb14-reg | 1.71 | 0.59 | 0.21 | 0.04 | 0.04 | 0.20 |
| dinov2-vitg14 | 19.29 | 4.37 | 2.22 | 0.05 | 0.10 | 0.16 |
| dinov2-vitg14-reg | 14.67 | 4.32 | 15.39 | 0.09 | 0.03 | 0.15 |
| dinov2-vitl14 | 7.06 | 2.30 | 2.31 | 0.01 | 0.09 | 0.12 |
| dinov2-vitl14-reg | 4.60 | 2.08 | 2.11 | 0.07 | 0.09 | 0.12 |
| dinov2-vits14 | 0.41 | 0.07 | 0.07 | 0.17 | 0.12 | 0.15 |
| dinov2-vits14-reg | 1.32 | 0.21 | 0.08 | 0.11 | 0.13 | 0.17 |
| dinov3-convnext-base | 0.42 | 0.43 | 0.19 | 0.01 | 0.27 | 0.10 |
| dinov3-convnext-large | 1.64 | 0.85 | 0.38 | 0.02 | 0.24 | 0.20 |
| dinov3-convnext-small | 0.27 | 0.25 | 0.11 | 0.01 | 0.33 | 0.07 |
| dinov3-convnext-tiny | 0.43 | 0.48 | 0.08 | 1.03 | 0.42 | 0.12 |
| dinov3-vitb16 | 0.68 | 0.38 | 0.16 | 0.01 | 0.20 | 0.29 |
| dinov3-vith16plus | 5.95 | 2.02 | 1.40 | 0.05 | 0.10 | 0.20 |
| dinov3-vitl16 | 2.37 | 0.54 | 0.52 | 0.02 | 0.18 | 0.25 |
| dinov3-vits16 | 0.48 | 0.07 | 0.06 | 0.95 | 0.27 | 0.26 |
| pe-core-b16-224 | 14.55 | – | – | 0.19 | 0.29 | 0.07 |
| pe-core-g14-448 | 232.98 | 27.16 | 15.98 | 0.28 | 0.56 | 0.12 |
| pe-core-l14-336 | 41.39 | – | – | 0.20 | 0.11 | 0.05 |
| pe-core-s16-384 | 5.70 | – | – | 0.18 | 0.10 | 0.04 |
| pe-core-t16-384 | 3.20 | – | – | 0.19 | 0.12 | 0.07 |
| pe-spatial-b16-512 | 13.65 | – | – | 0.16 | 0.10 | 0.07 |
| pe-spatial-g14-448 | 227.90 | 21.43 | 18.93 | 0.36 | 0.23 | 0.17 |
| pe-spatial-l14-448 | 44.48 | – | – | 0.17 | 0.09 | 0.06 |
| pe-spatial-s16-512 | 5.40 | – | – | 0.16 | 0.08 | 0.06 |
| pe-spatial-t16-512 | 3.09 | – | – | 0.16 | 0.10 | 0.08 |
| siglip2-b16-256 | 14.20 | – | – | 0.18 | 0.07 | 0.05 |
| siglip2-b16-512 | 14.17 | – | – | 0.18 | 0.07 | 0.05 |
| siglip2-g16-256 | 140.56 | 13.75 | 10.31 | 0.22 | 0.11 | 0.13 |
| siglip2-g16-384 | 139.99 | 9.63 | 9.84 | 0.22 | 0.09 | 0.08 |
| siglip2-l16-256 | 40.91 | – | – | 0.19 | 0.05 | 0.03 |
| siglip2-l16-512 | 41.54 | – | – | 0.18 | 0.05 | 0.03 |
| siglip2-so400m14-224 | 54.40 | – | – | 0.20 | 0.08 | 0.07 |
| siglip2-so400m14-378 | 54.79 | – | – | 0.20 | 0.08 | 0.07 |
| siglip2-so400m16-256 | 54.53 | – | – | 0.20 | 0.08 | 0.07 |
| siglip2-so400m16-512 | 54.67 | – | – | 0.20 | 0.08 | 0.07 |
| tipsv2-b14 | 0.90 | 0.20 | 1.42 | 0.07 | 0.18 | 0.09 |
| tipsv2-l14 | 3.10 | 2.91 | 1.44 | 0.02 | 0.08 | 0.11 |
| vjepa2-vitg-fpc64-256 | 1.25 | 9.88 | 2.22 | 0.26 | 0.14 | 0.16 |
| vjepa2-vitl-fpc64-256 | 1.37 | 1.02 | 1.50 | 0.29 | 0.09 | 0.16 |
| bioclip-2-text | 2.95 | 2.70 | 2.67 | 0.03 | 0.16 | 0.14 |
| bioclip-text | 1.48 | 2.51 | 2.54 | 0.03 | 0.15 | 0.14 |
| boq-dinov2 | 1.22 | 0.24 | 1.09 | 0.04 | 0.23 | 0.13 |
| clip-b16-openai-text | 0.27 | 3.99 | 2.93 | 0.04 | 0.16 | 0.16 |
| clip-b32-openai-text | 0.31 | 3.75 | 2.93 | 0.04 | 0.18 | 0.16 |
| clip-l14-openai-text | 0.45 | 5.65 | 3.61 | 0.08 | 0.20 | 0.17 |
| lvface-b | 1.52 | 0.77 | 0.70 | 0.02 | 0.15 | 0.13 |
| lvface-l | 3.17 | 1.90 | 0.95 | 0.02 | 0.15 | 0.13 |
| lvface-s | 0.96 | 0.34 | 0.54 | 0.01 | 0.17 | 0.13 |
| lvface-t | 0.26 | 0.16 | 0.33 | 0.02 | 0.25 | 0.15 |
| megaloc | 2.49 | 0.50 | 1.36 | 0.56 | 0.37 | 0.22 |
| siglip2-b16-256-text | 1.79 | 5.79 | 4.02 | 0.46 | 0.14 | 0.14 |
| siglip2-l16-256-text | 2.14 | 7.41 | 5.53 | 0.03 | 0.13 | 0.13 |
| anycalib-pinhole | 4.09 | 1.73 | 1.53 | 0.58 | 0.69 | 0.37 |
| geocalib-pinhole | 1.80 | 0.27 | 0.44 | 0.84 | 1.84 | 0.74 |
| anysplat | 8.38 | 4.71 (336x518) | 4.04 (336x518) | 2.21 | 0.89 (336x518) | 0.71 (336x518) |
| depthsplat-small-re10k | 5.02 | 0.22 (336x518) | 1.47 (336x518) | 2.04 | 0.97 (336x518) | 0.71 (336x518) |
| lingbot-map | 74.27 | 6.58 (480x640) | 5.69 (480x640) | 6.47 | 1.08 (480x640) | 0.84 (480x640) |
| loopmap | 35.00 | 3.99 | 1.95 | 3.38 | 2.95 | 1.44 |
| mapanything-apache | 8.95 | 1.53 (336x518) | 0.92 (336x518) | 2.85 | 1.03 (336x518) | 0.88 (336x518) |
| mvsanywhere | 13.85 | 0.93 (448x672) | 1.76 (448x672) | 1.57 | 0.72 (448x672) | 0.48 (448x672) |
| mvsplat-re10k | 5.62 | 0.15 (336x518) | 1.27 (336x518) | 3.53 | 1.02 (336x518) | 0.69 (336x518) |
| patchmatchnet | 2.72 | 0.16 (1536x1024) | 0.17 (1536x1024) | 0.85 | 0.86 (1536x1024) | 0.56 (1536x1024) |
| pi3 | 10.93 | 3.46 (336x518) | 3.78 (336x518) | 1.56 | 1.28 (336x518) | 0.70 (336x518) |
| pi3x | 34.94 | 1.84 | 2.23 | 3.27 | 2.36 | 0.89 |
| resplat-base-re10k | 5.22 | 0.90 (480x640) | 3.30 (480x640) | 3.69 | 7.76 (480x640) | 1.98 (480x640) |
| resplat-small-dl3dv | 3.18 | 0.72 (480x640) | 3.88 (480x640) | 2.67 | 2.51 (480x640) | 2.84 (480x640) |
| triposr | 11.06 (512x512) | 6.71 (512x512) | 1.09 (512x512) | 3.25 (512x512) | 0.82 (512x512) | 0.46 (512x512) |
| vggt-1b | 24.52 | 6.78 (336x518) | 7.03 (336x518) | 2.34 | 1.02 (336x518) | 0.75 (336x518) |
| vggt-omega-1b-512 | 24.25 | 2.18 (336x518) | 5.24 (336x518) | 1.28 | 0.95 (336x518) | 0.75 (336x518) |
| flowformer-small-chairs | 0.16 (375x1242) | 1.59 (375x1242) | 1.19 (375x1242) | 0.37 (375x1242) | 0.56 (375x1242) | 0.55 (375x1242) |
| flowformer-small-sintel | 0.15 (375x1242) | 1.56 (375x1242) | 1.29 (375x1242) | 0.30 (375x1242) | 0.58 (375x1242) | 0.55 (375x1242) |
| flowformer-small-things | 0.15 (375x1242) | 1.42 (375x1242) | 1.18 (375x1242) | 0.30 (375x1242) | 0.56 (375x1242) | 0.55 (375x1242) |
| flowseek-t | 0.87 | 0.18 (375x1242) | 0.28 (375x1242) | 0.63 | 0.46 (375x1242) | 0.38 (375x1242) |
| flowseek-t-things | 0.78 | 0.18 (375x1242) | 0.67 (375x1242) | 0.46 | 0.47 (375x1242) | 0.40 (375x1242) |
| flowseek-t-things-notartan | 0.81 | 0.18 (375x1242) | 0.37 (375x1242) | 0.46 | 0.46 (375x1242) | 0.38 (375x1242) |
| gmflow-scale1-mixdata | 0.13 | 0.16 | 0.16 (375x1242) | 0.76 | 0.56 | 0.57 (375x1242) |
| gmflow-scale1-things | 0.14 | 0.16 | 0.16 | 0.94 | 0.56 | 0.88 |
| gmflow-scale2-mixdata | 0.13 | 0.16 | 0.17 (375x1242) | 1.62 | 1.14 | 0.71 (375x1242) |
| gmflow-scale2-regrefine6-kitti | 0.15 | 0.46 | 0.17 (375x1242) | 2.20 | 1.68 | 0.89 (375x1242) |
| gmflow-scale2-regrefine6-mixdata | 0.14 | 0.25 | 0.17 (375x1242) | 2.20 | 1.68 | 0.89 (375x1242) |
| gmflow-scale2-regrefine6-sintelft | 0.15 | 0.26 | 0.36 (375x1242) | 2.37 | 1.68 | 0.72 (375x1242) |
| gmflow-scale2-regrefine6-things | 0.15 | 0.16 | 0.16 | 2.19 | 1.67 | 1.90 |
| gmflow-scale2-sintel | 0.13 | 0.16 | 0.16 (375x1242) | 1.62 | 1.14 | 0.72 (375x1242) |
| gmflow-scale2-things | 0.14 | 0.17 | 0.17 (375x1242) | 1.61 | 1.14 | 0.70 (375x1242) |
| megaflow | 9.56 | 1.96 (375x1242) | 7.10 (375x1242) | 6.77 | 0.76 (375x1242) | 0.67 (375x1242) |
| memflow | 0.16 | 0.06 | 1.18 | 3.82 | 0.97 | 0.88 |
| memflow-kitti | 0.14 | 0.14 | 0.97 | 3.06 | 0.98 | 0.88 |
| memflow-sintel | 0.14 | 0.10 | 0.95 | 3.06 | 0.98 | 0.88 |
| memfof | 2.06 | 0.22 (375x1242) | 1.84 (375x1242) | 1.29 | 0.41 (375x1242) | 0.29 (375x1242) |
| memfof-kitti | 2.59 (375x1242) | 0.21 (375x1242) | 1.07 (375x1242) | 0.96 (375x1242) | 0.65 (375x1242) | 0.56 (375x1242) |
| memfof-sintel | 1.30 (375x1242) | 0.69 (375x1242) | 2.49 (375x1242) | 0.90 (375x1242) | 0.57 (375x1242) | 1.04 (375x1242) |
| memfof-spring | 1.12 | 2.21 | 0.51 | 1.04 | 0.61 | 0.63 |
| neuflow-v2 | 0.20 | 0.26 | 0.96 (375x1242) | 0.22 | 0.07 | 0.18 (375x1242) |
| neuflow-v2-sintel | 0.17 | 1.29 (375x1242) | 0.95 (375x1242) | 0.08 | 0.81 (375x1242) | 0.18 (375x1242) |
| neuflow-v2-things | 0.17 | 0.38 | 0.26 | 0.08 | 0.07 | 0.06 |
| raft-large | 0.14 | 0.17 | 1.07 | 0.76 | 0.30 | 0.11 |
| raft-large-kitti | 0.14 | 0.17 | 1.06 | 0.58 | 0.30 | 0.11 |
| raft-large-things | 0.13 | 0.25 | 1.07 | 0.58 | 0.30 | 0.11 |
| raft-small | 0.09 | 0.16 | 1.06 | 0.43 | 0.17 | 0.07 |
| recover-cx | 3.28 | 0.19 (375x1242) | 0.47 (375x1242) | 0.74 | 0.46 (375x1242) | 0.35 (375x1242) |
| recover-mn | 2.03 | 0.26 (375x1242) | 0.48 (375x1242) | 0.53 | 1.08 (375x1242) | 1.05 (375x1242) |
| recover-rn | 2.44 | 0.18 (375x1242) | 0.60 (375x1242) | 0.51 | 0.49 (375x1242) | 0.36 (375x1242) |
| sea-raft-m | 0.53 | 0.29 | 1.15 | 0.37 | 0.27 | 0.07 |
| sea-raft-m-kitti | 0.67 | 1.02 | 1.14 | 0.37 | 0.27 | 0.07 |
| sea-raft-m-spring | 0.57 | 0.74 | 1.14 | 0.06 | 0.05 | 0.02 |
| sea-raft-m-things | 0.55 | 0.29 | 1.13 | 0.37 | 0.27 | 0.07 |
| sea-raft-s | 0.30 | 0.18 | 1.10 | 0.30 | 0.21 | 0.05 |
| sea-raft-s-kitti | 0.30 | 0.27 | 1.10 | 0.30 | 0.21 | 0.05 |
| sea-raft-s-spring | 0.31 | 0.34 | 1.11 | 0.04 | 0.04 | 0.02 |
| waft-a1 | 5.87 | 0.51 | 0.57 (375x1242) | 3.41 | 0.79 | 0.21 (375x1242) |
| waft-a1-kitti | 4.06 | 0.54 | 1.40 (375x1242) | 2.87 | 0.79 | 0.28 (375x1242) |
| waft-a1-sintel | 2.93 | 0.51 | 0.69 (375x1242) | 2.87 | 0.79 | 0.21 (375x1242) |
| aliked-flexglue | 4.50 | 0.92 | 0.97 | 1.66 | 1.20 | 1.06 |
| aliked-lightglue | 1.49 | 0.17 | 1.46 | 0.73 | 0.79 | 0.90 |
| dedode-v2-b | 3.73 | 0.67 | 0.55 | 1.10 | 0.75 | 0.84 |
| dedode-v2-g | 6.36 | 1.12 | 3.01 | 1.51 | 1.04 | 0.68 |
| disk-lightglue | 1.43 | 0.20 | 0.57 | 0.64 | 0.63 | 0.30 |
| loftr-indoor | 1.49 | 0.32 | 0.54 | 0.69 | 0.53 | 0.43 |
| loftr-outdoor | 0.35 | 0.24 | 0.67 | 0.24 | 0.58 | 0.37 |
| loma-b | 8.07 | 2.53 | 1.61 | 0.78 | 1.27 | 0.76 |
| loma-b128 | 3.71 | 0.52 | 0.85 | 0.90 | 0.64 | 0.66 |
| loma-b64 | 3.58 | 0.28 | 0.91 | 0.90 | 0.76 | 0.65 |
| loma-g | 9.92 | 2.36 | 2.19 | 0.86 | 0.80 | 0.68 |
| loma-l | 8.24 | 1.49 | 3.06 | 0.79 | 0.69 | 0.76 |
| loma-r | 8.02 | 2.80 | 1.93 | 0.78 | 0.73 | 0.81 |
| romav1 | 6.28 | 2.34 | 3.17 | 2.57 | 0.92 | 1.03 |
| romav2 | 5.45 | 0.85 | 0.96 | 2.09 | 0.91 | 0.62 |
| xfeat | 1.51 | 0.16 | 0.17 | 0.63 | 0.74 | 0.64 |
| xfeat-lighterglue | 1.46 | 0.25 | 0.16 | 0.69 | 0.68 | 0.73 |
| alltracker | 1.68 | 0.89 | 0.26 | 1.31 | 2.08 | 0.49 |
| alltracker-tiny | 1.22 | 0.06 | 0.96 | 1.40 | 0.73 | 0.54 |
| bootstapir | 0.60 | 0.32 | 1.14 | 0.90 | 0.80 | 0.66 |
| cotracker3-offline | 0.65 | 0.28 | 0.19 | 0.87 | 0.42 | 0.52 |
| cotracker3-online | 0.54 | 0.27 | 0.18 | 0.54 | 0.47 | 0.52 |
| locotrack-b | 0.14 (8x480x854) | 0.35 | 0.18 | 0.77 (8x480x854) | 0.72 | 0.87 |
| locotrack-s | 0.11 (8x480x854) | 0.06 | 1.13 | 0.78 (8x480x854) | 0.65 | 0.66 |
| tapir | 0.35 | 0.19 | 1.13 | 0.83 | 0.84 | 0.69 |
| tapnext | 16.92 | 2.37 | 3.01 | 2.17 | 0.67 | 0.54 |
| tapnext-pp | 4.83 | 1.34 | 1.28 | 1.80 | 0.77 | 0.67 |
| track-on-r | 0.88 | 0.24 | 1.11 | 2.91 | 1.99 | 1.72 |
| track-on2 | 3.77 | 1.16 | 0.63 | 3.63 | 1.96 | 1.76 |
| ema-vfi | 2.69 | 0.83 (480x854) | 0.81 (480x854) | 0.50 | 0.43 (480x854) | 0.36 (480x854) |
| ema-vfi-small | 0.36 | 0.27 (480x854) | 0.56 (480x854) | 0.18 | 0.48 (480x854) | 0.36 (480x854) |
| ema-vfi-small-t | 1.05 | 0.28 (480x854) | 0.56 (480x854) | 0.17 | 0.44 (480x854) | 0.35 (480x854) |
| ema-vfi-t | 2.77 | 0.73 (480x854) | 1.18 (480x854) | 0.49 | 0.40 (480x854) | 0.36 (480x854) |
| film | 0.29 | 0.43 | 0.65 | 0.95 | 0.42 | 0.33 |
| gimm-vfi-r | 2.05 (480x854) | 0.27 | 0.59 | 1.34 (480x854) | 2.62 | 1.63 |
| gimm-vfi-r-p | 2.96 (480x854) | 0.27 (480x854) | 0.58 (480x854) | 1.44 (480x854) | 1.00 (480x854) | 0.68 (480x854) |
| rife-4.25 | 1.42 | 0.16 | 1.50 | 0.27 | 0.45 | 0.20 |
| rife-4.25-lite | 0.18 | 0.24 | 0.60 | 0.12 | 0.27 | 0.20 |
| rife-4.26 | 0.18 | 0.16 | 0.29 | 0.05 | 0.33 | 0.21 |
| big-lama | 0.52 | 0.81 | 0.72 | 0.33 | 0.25 | 0.15 |
| codeformer | 1.24 | 0.69 | 0.65 | 0.41 | 0.23 | 0.23 |
| dat-2-x4 | 2.04 | 0.71 | 0.72 | 5.52 | 2.14 | 2.01 |
| dat-light-x4 | 3.48 | 0.21 | 1.25 | 2.72 | 1.30 | 1.15 |
| dat-x4 | 2.20 | 2.99 | 0.71 | 6.13 | 2.31 | 2.15 |
| drct-l-x4 | 2.09 | 0.79 | 1.84 | 15.38 | 1.70 | 1.45 |
| drct-x4 | 1.88 | 0.39 | 1.32 | 8.66 | 1.02 | 0.77 |
| gfpgan-v1.4 | 0.86 | 1.04 | 0.78 | 0.33 | 0.25 | 0.07 |
| hat-s-x4 | 3.14 | 0.35 | 1.58 | 4.41 | 1.27 | 1.07 |
| hat-x4 | 1.75 | 0.47 | 1.36 | 5.42 | 1.81 | 1.57 |
| nafnet-gopro | 1.50 | 0.35 | 0.64 | 0.39 | 0.28 | 0.23 |
| nafnet-sidd | 1.16 | 0.79 | 0.70 | 0.29 | 0.37 | 0.24 |
| real-hat-gan-x4 | 1.96 | 1.24 | 1.49 | 5.41 | 1.77 | 1.56 |
| realesr-general-x4v3 | 0.16 | 0.40 | 0.31 | 0.20 | 0.29 | 0.05 |
| realesrgan-x2plus | 1.54 | 0.25 | 1.26 | 0.42 | 0.26 | 0.11 |
| realesrgan-x4plus | 1.62 | 0.20 | 2.43 | 1.64 | 0.62 | 0.43 |
| realesrgan-x4plus-anime-6b | 1.30 | 0.10 | 1.30 | 0.50 | 0.23 | 0.15 |
| realplksr-nomoswebphoto-x4 | 0.21 | 0.18 | 0.56 | 0.76 | 0.41 | 0.25 |
| restormer-deblur | 0.36 | 0.28 | 0.60 | 0.90 | 0.71 | 0.53 |
| restormer-derain | 0.34 | 0.29 | 0.58 | 0.90 | 0.72 | 0.53 |
| restormer-sidd | 0.34 | 0.29 | 0.59 | 0.89 | 0.89 | 0.53 |
| seedvr2-3b | 96.20 | 2.65 | 3.27 | 13.89 | 2.45 | 2.46 |
| seedvr2-7b | – | 222.77 | 118.43 | – | 3.17 | 3.18 |
| span-x2 | 0.23 | 0.10 | 2.88 | 0.32 | 0.26 | 0.10 |
| span-x4 | 0.45 | 0.10 | 1.11 | 0.58 | 0.26 | 0.05 |
| swin2sr-x2 | 1.81 | 0.49 | 0.62 | 4.12 | 1.15 | 0.86 |
| swin2sr-x4 | 1.63 | 0.48 | 0.57 | 3.58 | 1.16 | 1.02 |
| swin2sr-x4-real | 1.89 | 0.47 | 0.57 | 3.75 | 1.18 | 0.88 |
| swinir-l-x4-real | 2.15 | 0.70 | 1.46 | 5.95 | 2.19 | 1.10 |
| swinir-m-x2 | 2.95 | 0.67 | 0.43 | 4.49 | 0.85 | 0.63 |
| swinir-m-x4 | 2.07 | 0.44 | 1.28 | 3.27 | 1.36 | 0.65 |
| swinir-m-x4-real | 2.06 | 0.40 | 1.31 | 3.33 | 1.39 | 0.70 |
| uvdoc | 0.28 | 0.16 | 0.29 | 0.38 | 0.25 | 0.12 |
| nnfoundation-cnn | 1.18 | 0.56 | 0.39 | 0.69 | 0.27 | 0.29 |
| nnfoundation-vit | 9.54 (192x192) | 1.24 (192x192) | 1.27 (192x192) | 2.37 (192x192) | 1.87 (192x192) | 1.76 (192x192) |
| nninteractive | 3.23 | 1.09 | 0.65 | 1.04 | 0.48 | 0.40 |
| totalsegmentator-total | 0.27 | 0.77 | 0.77 | 8.54 | 2.10 | 1.88 |
| totalsegmentator-total-3mm | 0.05 | 1.18 | 1.19 | 2.64 | 0.26 | 0.21 |
| totalsegmentator-total-6mm | 0.29 | 1.35 | 1.20 | 3.53 | 0.25 | 0.14 |
| totalsegmentator-v3-total | 0.07 | 1.35 | 0.98 | 8.59 | 2.29 | 1.55 |
| totalsegmentator-v3-total-3mm | 0.05 | 1.33 | 1.19 | 2.51 | 0.32 | 0.18 |
| totalsegmentator-v3-total-6mm | 0.05 | 1.39 | 1.19 | 2.99 | 0.25 | 0.16 |
| totalsegmentator-v3-total-single | 0.35 | 0.41 | 0.52 | 7.11 | 2.67 | 1.75 |
| totalsegmentator-v3-total-small | 0.05 | 1.17 | 0.96 | 7.76 | 3.55 | 1.73 |
| totalsegmentator-v3-total-small-3mm | 0.05 | 1.28 | 1.26 | 2.80 | 0.34 | 0.18 |

† measured after the portable load or an earlier input in the same process.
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
| aanet-plus-sceneflow | 994x1482 | 148 ms | 143 ms | 202 ms | 77.5 ms | 89.3 s | 145 s | 1142 / 1506 | 3020 / 3716 | 677 / 922 | 1786 / 1834 |
| aanet-sceneflow | 994x1482 | 115 ms | 91.8 ms | 91.2 ms | 75.9 ms | 79.9 s | 211 s | 849 / 1076 | 754 / 928 | 539 / 866 | 602 / 620 |
| bridgedepth-rvc-pretrain | 994x1482 | 444 ms | 337 ms | public API unavailable | 355 ms | 118 s | – | 2707 / 2924 | 2329 / 2360 | 2097 / 2322 | – |
| bridgedepth-rvc-pretrain | 375x1242 | 114 ms | – | 284 ms, fp32 engine (DINOv2 and DPT monocular branch with eager stereo inference) | 94.7 ms | – | 50.0 s | 1910 / 2006 | – | 1323 / 1446 | 2410 / 2588 |
| bridgedepth-sf | 994x1482 | 438 ms | 325 ms | public API unavailable | 350 ms | 111 s | – | 2656 / 2872 | 2280 / 2308 | 2046 / 2270 | – |
| bridgedepth-sf | 375x1242 | 111 ms | – | 284 ms, fp32 engine (DINOv2 and DPT monocular branch with eager stereo inference) | 92.1 ms | – | 54.1 s | 1859 / 1954 | – | 1272 / 1394 | 2358 / 2508 |
| c-fast-foundationstereo | 994x1482 | 330 ms | 339 ms | 451 ms | 135 ms | 75.4 s | 240 s | 2110 / 3414 | 1649 / 1792 | 1124 / 1242 | 1425 / 1462 |
| c-foundationstereo-s | 994x1482 | 3628 ms | 2773 ms | 2229 ms | 1300 ms | 626 s | 444 s | 3863 / 6034 | 7298 / 7624 | 2232 / 3648 | 10027 / 10108 |
| cas-gwcnet-c-sceneflow | 994x1482 | 327 ms | 295 ms | public API unavailable | 153 ms | 61.7 s | – | 1675 / 2578 | 2098 / 2448 | 1199 / 1656 | – |
| cas-gwcnet-gc-sceneflow | 994x1482 | 438 ms | 383 ms | public API unavailable | 180 ms | 63.7 s | – | 2116 / 4468 | 6592 / 6670 | 1265 / 2250 | – |
| cfnet-sceneflow | 994x1482 | 372 ms | 249 ms | 171 ms | 143 ms | 53.0 s | 139 s | 1822 / 2496 | 1026 / 1398 | 951 / 1390 | 1357 / 1410 |
| crestereo-eth3d | 994x1482 | 724 ms | 398 ms | 298 ms | 229 ms | 120 s | 224 s | 810 / 946 | 695 / 748 | 644 / 732 | 703 / 740 |
| defom-stereo-vitl-sceneflow | 994x1482 | 1436 ms | 1002 ms | public API unavailable | 617 ms | 122 s | – | 3109 / 3452 | 3021 / 3292 | 2400 / 3696 | – |
| defom-stereo-vitl-sceneflow | 375x1242 | 404 ms | – | 1151 ms, bf16 engine (whole graph at fixed 375 x 1242) | 173 ms | – | 168 s | 2394 / 2538 | – | 1369 / 1860 | 1782 / 1790 |
| dlnr-middlebury | 994x1482 | 399 ms | 303 ms | 241 ms | 213 ms | 67.9 s | 156 s | 1502 / 1976 | 1343 / 1692 | 860 / 962 | 1455 / 1546 |
| dlnr-sceneflow | 994x1482 | 398 ms | 301 ms | 241 ms | 214 ms | 69.0 s | 161 s | 2635 / 3142 | 1343 / 1672 | 1236 / 1606 | 1711 / 1784 |
| fast-acvnet-generalization | 994x1482 | 54.1 ms | 36.4 ms | 36.1 ms | 36.1 ms | 41.9 s | 68.4 s | 691 / 1090 | 549 / 678 | 541 / 670 | 573 / 624 |
| fast-acvnet-kitti12 | 994x1482 | 54.0 ms | 36.2 ms | 36.2 ms | 36.1 ms | 42.0 s | 68.7 s | 691 / 1090 | 549 / 678 | 541 / 670 | 573 / 624 |
| fast-acvnet-kitti15 | 994x1482 | 54.0 ms | 36.5 ms | 36.2 ms | 36.1 ms | 42.2 s | 70.3 s | 691 / 1090 | 549 / 678 | 541 / 670 | 573 / 624 |
| fast-acvnet-plus-generalization | 994x1482 | 63.8 ms | 42.0 ms | 40.8 ms | 38.6 ms | 40.9 s | 74.1 s | 689 / 1090 | 549 / 830 | 537 / 654 | 1127 / 1178 |
| fast-acvnet-plus-kitti12 | 994x1482 | 63.8 ms | 42.1 ms | 40.6 ms | 38.6 ms | 41.9 s | 71.9 s | 689 / 1090 | 549 / 830 | 537 / 654 | 1127 / 1178 |
| fast-acvnet-plus-kitti15 | 994x1482 | 63.8 ms | 42.1 ms | 40.7 ms | 38.6 ms | 39.5 s | 73.9 s | 689 / 1090 | 549 / 830 | 537 / 654 | 1127 / 1178 |
| fast-acvnet-plus-sceneflow | 994x1482 | 63.8 ms | 41.9 ms | 40.9 ms | 38.6 ms | 40.6 s | 72.8 s | 689 / 1090 | 549 / 830 | 537 / 654 | 1127 / 1178 |
| fast-acvnet-sceneflow | 994x1482 | 54.0 ms | 36.2 ms | 36.7 ms | 36.2 ms | 41.8 s | 71.3 s | 691 / 1090 | 584 / 698 | 541 / 670 | 563 / 576 |
| fast-foundationstereo | 994x1482 | 330 ms | 339 ms | 156 ms | 135 ms | 78.4 s | 157 s | 2110 / 3414 | 1613 / 1752 | 1124 / 1242 | 1342 / 1398 |
| foundationstereo-vit-l | 994x1482 | 2989 ms | 2501 ms | 1513 ms | 1438 ms | 226 s | 611 s | 2426 / 3576 | 3453 / 3954 | 2334 / 3806 | 4253 / 4322 |
| foundationstereo-vit-s | 994x1482 | 2511 ms | 2044 ms | 1196 ms | 1114 ms | 212 s | 545 s | 1806 / 3268 | 2822 / 3646 | 1679 / 2794 | 2794 / 2872 |
| great-igev-eth3d | 994x1482 | 1086 ms | 829 ms | 940 ms | 393 ms | 224 s | 685 s | 1401 / 2718 | 2831 / 3362 | 1137 / 1730 | 6151 / 6172 |
| great-igev-kitti | 994x1482 | 1086 ms | 830 ms | 942 ms | 391 ms | 225 s | 687 s | 1401 / 2718 | 2831 / 3362 | 1137 / 1732 | 6155 / 6234 |
| great-igev-middlebury | 994x1482 | 1787 ms | 1676 ms | fails: unsupported: the engine builds, but its execution context needs 16.4 GB of activation memory at 994x1482 (more than the 16 GB GPU) | 579 ms | 326 s | – | 1605 / 2474 | 5228 / 5720 | 1482 / 2628 | – |
| great-igev-middlebury | 375x1242 | 494 ms | – | 3697 ms, fp32 engine (MobileNetV2 feature pyramid with eager stereo inference) | 175 ms | – | 13.1 s | 1157 / 2078 | – | 1064 / 1630 | 2388 / 4022 |
| great-igev-sceneflow | 994x1482 | 1086 ms | 830 ms | 944 ms | 392 ms | 224 s | 675 s | 1401 / 2718 | 2831 / 3362 | 1137 / 1730 | 6155 / 6234 |
| gwcnet-g-sceneflow | 994x1482 | 334 ms | 417 ms | 275 ms | 131 ms | 52.6 s | 66.0 s | 1622 / 2464 | 1527 / 1864 | 1128 / 1816 | 3634 / 3648 |
| gwcnet-gc-sceneflow | 994x1482 | 343 ms | 420 ms | 669 ms | 149 ms | 83.8 s | 117 s | 1825 / 2890 | 1774 / 2246 | 1543 / 1956 | 2732 / 2786 |
| hitnet-eth3d | 994x1482 | 67.6 ms | 27.7 ms | 31.1 ms | 22.8 ms | 39.1 s | 136 s | 867 / 1960 | 719 / 728 | 623 / 754 | 912 / 920 |
| hitnet-middlebury-d400 | 994x1482 | 176 ms | 71.5 ms | 74.9 ms | 49.0 ms | 55.4 s | 166 s | 1701 / 3222 | 1296 / 1332 | 1207 / 1600 | 1985 / 2014 |
| igev-plusplus-eth3d | 994x1482 | 1067 ms | 716 ms | 494 ms | 383 ms | 159 s | 425 s | 1585 / 2150 | 952 / 1074 | 961 / 1510 | 3765 / 3786 |
| igev-plusplus-kitti12 | 994x1482 | 1067 ms | 718 ms | 494 ms | 385 ms | 158 s | 422 s | 1585 / 2150 | 917 / 1054 | 961 / 1510 | 3821 / 3900 |
| igev-plusplus-kitti15 | 994x1482 | 1067 ms | 718 ms | 494 ms | 384 ms | 159 s | 425 s | 1585 / 2150 | 917 / 1052 | 961 / 1510 | 3821 / 3900 |
| igev-plusplus-middlebury | 994x1482 | 1067 ms | 718 ms | 494 ms | 384 ms | 157 s | 436 s | 1585 / 2150 | 917 / 1054 | 961 / 1510 | 3821 / 3900 |
| igev-plusplus-sceneflow | 994x1482 | 1067 ms | 718 ms | 495 ms | 384 ms | 158 s | 426 s | 1585 / 2150 | 917 / 1054 | 961 / 1510 | 3821 / 3900 |
| igev-stereo-eth3d | 994x1482 | 763 ms | 527 ms | 339 ms | 281 ms | 111 s | 213 s | 1236 / 1486 | 807 / 1052 | 835 / 1168 | 1350 / 1370 |
| igev-stereo-kitti12 | 994x1482 | 763 ms | 527 ms | 340 ms | 281 ms | 112 s | 215 s | 1236 / 1486 | 771 / 1012 | 835 / 1168 | 1313 / 1372 |
| igev-stereo-kitti15 | 994x1482 | 763 ms | 527 ms | 340 ms | 281 ms | 110 s | 214 s | 1236 / 1486 | 771 / 1012 | 835 / 1168 | 1315 / 1374 |
| igev-stereo-middlebury | 994x1482 | 763 ms | 527 ms | 338 ms | 281 ms | 110 s | 214 s | 1236 / 1486 | 771 / 1012 | 835 / 1168 | 1317 / 1376 |
| igev-stereo-sceneflow | 994x1482 | 763 ms | 527 ms | 340 ms | 280 ms | 111 s | 216 s | 1236 / 1486 | 771 / 1012 | 835 / 1168 | 1317 / 1376 |
| las2-h | 994x1482 | 113 ms | 75.0 ms | public API unavailable | 53.6 ms | 37.5 s | – | 1002 / 1046 | 579 / 724 | 872 / 960 | – |
| las2-h | 375x1242 | 35.5 ms | – | 17.5 ms (whole graph at fixed 375 x 1242) | 15.0 ms | – | 100 s | 365 / 390 | – | 298 / 368 | 300 / 308 |
| las2-l | 994x1482 | 75.7 ms | 46.6 ms | 23.4 ms | 30.1 ms | 30.5 s | 97.5 s | 648 / 716 | 385 / 432 | 268 / 362 | 393 / 424 |
| las2-m | 994x1482 | 37.1 ms | 28.6 ms | 13.2 ms | 18.1 ms | 24.0 s | 98.3 s | 584 / 664 | 252 / 300 | 235 / 336 | 343 / 386 |
| las2-s | 994x1482 | 27.9 ms | 23.7 ms | 10.3 ms | 14.3 ms | 22.4 s | 86.9 s | 557 / 608 | 238 / 264 | 226 / 320 | 258 / 304 |
| mocha-v1-sceneflow | 994x1482 | 1057 ms | 735 ms | 447 ms | 451 ms | 154 s | 371 s | 1634 / 2088 | 1129 / 1268 | 1408 / 1676 | 1466 / 1590 |
| mocha-v2-sceneflow | 994x1482 | 1033 ms | 713 ms | 437 ms | 446 ms | 148 s | 361 s | 1634 / 2088 | 1122 / 1308 | 1409 / 1674 | 1400 / 1486 |
| monster-mix-all | 994x1482 | 1585 ms | 1098 ms | 674 ms | 623 ms | 105 s | 391 s | 1943 / 2246 | 2081 / 2272 | 1844 / 2200 | 2898 / 2960 |
| monster-plusplus-mix-all | 994x1482 | 1634 ms | 1126 ms | 697 ms | 635 ms | 109 s | 416 s | 2194 / 2620 | 2328 / 2532 | 1842 / 2198 | 3489 / 3552 |
| monster-sceneflow | 994x1482 | 1585 ms | 1096 ms | 671 ms | 624 ms | 103 s | 384 s | 1943 / 2246 | 2081 / 2272 | 1844 / 2200 | 2865 / 2928 |
| nmrf-sceneflow | 994x1482 | 208 ms | 161 ms | 184 ms | 164 ms | 84.8 s | 142 s | 1204 / 1556 | 854 / 1104 | 777 / 924 | 1027 / 1134 |
| psmnet-sceneflow | 994x1482 | 308 ms | 440 ms | 669 ms | 140 ms | 60.0 s | 88.9 s | 1914 / 2896 | 1760 / 2082 | 1747 / 1960 | 1611 / 1630 |
| raft-stereo-eth3d | 994x1482 | 746 ms | 506 ms | 333 ms | 275 ms | 99.9 s | 132 s | 1388 / 1492 | 815 / 988 | 722 / 738 | 952 / 972 |
| raft-stereo-middlebury | 994x1482 | 746 ms | 506 ms | 334 ms | 274 ms | 100 s | 132 s | 1388 / 1492 | 780 / 988 | 722 / 758 | 1012 / 1090 |
| raft-stereo-sceneflow | 994x1482 | 746 ms | 507 ms | 333 ms | 274 ms | 100 s | 132 s | 1388 / 1492 | 780 / 988 | 722 / 758 | 1014 / 1092 |
| rt-monster-plusplus-mix-all | 994x1482 | 95.8 ms | 77.0 ms | 44.1 ms | 48.2 ms | 69.4 s | 150 s | 1025 / 1276 | 2750 / 2942 | 836 / 954 | 1139 / 1210 |
| s2m2-l | 994x1482 | 1017 ms | 650 ms | 497 ms | 376 ms | 144 s | 374 s | 3234 / 3816 | 3169 / 3514 | 1249 / 1568 | 2910 / 2982 |
| s2m2-m | 994x1482 | 670 ms | 420 ms | 285 ms | 248 ms | 126 s | 305 s | 2289 / 2766 | 2197 / 2572 | 876 / 1162 | 1958 / 2002 |
| s2m2-s | 994x1482 | 348 ms | 186 ms | 137 ms | 113 ms | 95.9 s | 363 s | 1733 / 1930 | 1579 / 1710 | 686 / 820 | 1186 / 1240 |
| s2m2-xl | 994x1482 | 1824 ms | 1298 ms | 753 ms | 682 ms | 153 s | 408 s | 4811 / 5234 | 5594 / 6014 | 2092 / 2274 | 5283 / 5338 |
| selective-igev-eth3d-finetune | 994x1482 | 996 ms | 691 ms | 461 ms | 340 ms | 126 s | 256 s | 1229 / 1486 | 919 / 1088 | 823 / 1194 | 1279 / 1316 |
| selective-igev-eth3d-train | 994x1482 | 998 ms | 691 ms | 462 ms | 341 ms | 127 s | 260 s | 1238 / 1486 | 915 / 1028 | 832 / 1172 | 1278 / 1334 |
| selective-igev-kitti12 | 994x1482 | 998 ms | 691 ms | 462 ms | 341 ms | 125 s | 255 s | 1238 / 1486 | 915 / 1028 | 832 / 1172 | 1278 / 1334 |
| selective-igev-kitti15 | 994x1482 | 998 ms | 691 ms | 462 ms | 341 ms | 127 s | 256 s | 1238 / 1486 | 915 / 1028 | 832 / 1172 | 1278 / 1334 |
| selective-igev-middlebury-finetune | 994x1482 | 998 ms | 692 ms | 462 ms | 341 ms | 127 s | 258 s | 1238 / 1486 | 915 / 1028 | 832 / 1172 | 1280 / 1316 |
| selective-igev-middlebury-train | 994x1482 | 998 ms | 692 ms | 462 ms | 341 ms | 128 s | 256 s | 1238 / 1486 | 915 / 1028 | 832 / 1172 | 1278 / 1334 |
| selective-igev-sceneflow | 994x1482 | 998 ms | 692 ms | 463 ms | 341 ms | 127 s | 255 s | 1238 / 1486 | 915 / 1028 | 832 / 1172 | 1278 / 1334 |
| waft-stereo-b | 994x1482 | 1092 ms | 571 ms | public API unavailable | 269 ms | 104 s | – | 3014 / 4398 | 3908 / 3936 | 1312 / 1518 | – |
| waft-stereo-b | 384x1248 | 363 ms | – | 1209 ms, fp32 engine (standalone build) | – | – | 107 s | 1528 / 1826 | – | – | 1447 / 1454 |
| waft-stereo-s | 994x1482 | 651 ms | 357 ms | 170 ms | 196 ms | 95.1 s | 152 s | 1617 / 1958 | 2024 / 2058 | 842 / 1050 | 1061 / 1114 |
| any2full-b | 994x1482 | 26.8 ms | 24.2 ms | 15.8 ms | 17.2 ms | 97.0 s | 64.4 s | 538 / 596 | 442 / 496 | 442 / 550 | 731 / 794 |
| any2full-l | 994x1482 | 67.7 ms | 63.8 ms | 40.2 ms | 42.3 ms | 33.9 s | 79.0 s | 1178 / 1250 | 987 / 1092 | 1042 / 1254 | 1860 / 1928 |
| any2full-s | 994x1482 | 12.4 ms | 9.88 ms | 6.72 ms | 8.10 ms | 26.4 s | 59.0 s | 274 / 312 | 223 / 294 | 192 / 290 | 366 / 398 |
| da3-giant-1.1 | 994x1482 | 71.5 ms | 64.3 ms | 37.2 ms | 45.1 ms | 47.2 s | 84.1 s | 2634 / 2728 | 2487 / 2528 | 2491 / 2702 | 4795 / 4842 |
| da3-large-1.1 | 994x1482 | 30.0 ms | 26.5 ms | 13.8 ms | 16.1 ms | 45.4 s | 62.6 s | 988 / 1088 | 841 / 868 | 824 / 848 | 1562 / 1622 |
| da3metric-large | 994x1482 | 24.3 ms | 21.2 ms | 14.4 ms | 14.4 ms | 26.6 s | 58.2 s | 811 / 868 | 792 / 828 | 779 / 868 | 1465 / 1502 |
| da3mono-large | 994x1482 | 24.1 ms | 21.2 ms | 14.4 ms | 14.4 ms | 25.0 s | 52.3 s | 814 / 868 | 792 / 828 | 782 / 868 | 1463 / 1520 |
| da3nested-giant-large-1.1 | 994x1482 | 92.5 ms | 85.4 ms | 51.9 ms | 53.7 ms | 60.0 s | 154 s | 3118 / 3194 | 3124 / 3194 | 3112 / 3178 | 6152 / 6226 |
| depth-anything-v2-b | 994x1482 | 18.7 ms | 17.0 ms | 10.9 ms | 10.6 ms | 14.2 s | 32.7 s | 459 / 550 | 340 / 394 | 334 / 450 | 539 / 596 |
| depth-anything-v2-l | 994x1482 | 54.8 ms | 51.7 ms | 32.4 ms | 31.7 ms | 20.6 s | 43.5 s | 1030 / 1180 | 850 / 952 | 879 / 1034 | 1579 / 1634 |
| depth-anything-v2-metric-hypersim-b | 994x1482 | 18.9 ms | 17.0 ms | 10.8 ms | 10.7 ms | 16.0 s | 32.0 s | 454 / 550 | 340 / 394 | 330 / 444 | 539 / 614 |
| depth-anything-v2-metric-hypersim-l | 994x1482 | 54.9 ms | 51.3 ms | 32.3 ms | 31.5 ms | 20.2 s | 43.5 s | 1026 / 1180 | 850 / 910 | 875 / 1034 | 1579 / 1634 |
| depth-anything-v2-metric-hypersim-s | 994x1482 | 7.72 ms | 6.67 ms | 4.47 ms | 4.82 ms | 15.8 s | 29.8 s | 244 / 294 | 201 / 224 | 138 / 192 | 305 / 348 |
| depth-anything-v2-metric-vkitti-b | 994x1482 | 18.9 ms | 17.0 ms | 10.9 ms | 10.7 ms | 15.9 s | 32.0 s | 454 / 550 | 340 / 394 | 330 / 444 | 539 / 614 |
| depth-anything-v2-metric-vkitti-l | 994x1482 | 55.0 ms | 51.3 ms | 32.4 ms | 31.5 ms | 20.1 s | 43.4 s | 1026 / 1180 | 850 / 910 | 875 / 1034 | 1579 / 1634 |
| depth-anything-v2-metric-vkitti-s | 994x1482 | 7.72 ms | 6.68 ms | 4.47 ms | 4.75 ms | 15.8 s | 29.9 s | 244 / 294 | 201 / 224 | 138 / 192 | 305 / 348 |
| depth-anything-v2-s | 994x1482 | 7.65 ms | 6.65 ms | 4.46 ms | 4.64 ms | 15.7 s | 29.9 s | 248 / 294 | 201 / 224 | 141 / 194 | 273 / 308 |
| depth-pro | 994x1482 | 521 ms | 488 ms | 299 ms | 274 ms | 39.2 s | 163 s | 3036 / 3298 | 3053 / 3198 | 2221 / 2504 | 4816 / 4882 |
| depthfm-v1 | 994x1482 | 4895 ms | 3947 ms | 2235 ms | 2167 ms | 102 s | 608 s | 4863 / 6420 | 9240 / 10292 | 3724 / 4224 | 12696 / 12746 |
| depthfm-v1 | 480x640 | 907 ms | – | 353 ms (fixed-shape exported depth network) | – | – | – | 4430 / 7296 | – | – | 3479 / 3494 |
| distill-any-depth-b | 994x1482 | 18.7 ms | 17.0 ms | 10.8 ms | 10.7 ms | 16.2 s | 33.0 s | 454 / 550 | 340 / 394 | 330 / 444 | 539 / 614 |
| distill-any-depth-l | 994x1482 | 55.0 ms | 51.6 ms | 32.4 ms | 31.4 ms | 20.1 s | 42.5 s | 1026 / 1180 | 850 / 910 | 875 / 1034 | 1579 / 1634 |
| distill-any-depth-s | 994x1482 | 7.72 ms | 6.67 ms | 4.46 ms | 4.73 ms | 15.9 s | 29.9 s | 244 / 294 | 201 / 224 | 138 / 192 | 305 / 348 |
| lingbot-depth | 994x1482 | 280 ms | 251 ms | 188 ms | 160 ms | 28.0 s | 65.5 s | 1559 / 1872 | 1381 / 1572 | 1243 / 1360 | 1821 / 1876 |
| lingbot-depth-dc | 994x1482 | 281 ms | 252 ms | 188 ms | 160 ms | 32.4 s | 67.3 s | 1559 / 1872 | 1381 / 1572 | 1243 / 1360 | 1821 / 1876 |
| lotus-normal-d-v1-1 | 994x1482 | 269 ms | 222 ms | 107 ms | 114 ms | 63.9 s | 183 s | 2650 / 3130 | 2344 / 2416 | 2446 / 2712 | 4215 / 4242 |
| lotus-normal-g-v1-1 | 994x1482 | 269 ms | 222 ms | 107 ms | 115 ms | 63.4 s | 183 s | 2650 / 3130 | 2344 / 2416 | 2446 / 2710 | 4213 / 4240 |
| marigold-depth-v1-1 | 994x1482 | 410 ms | 342 ms | 172 ms | 188 ms | 127 s | 285 s | 2648 / 3168 | 2341 / 2418 | 2448 / 2708 | 4263 / 4318 |
| marigold-normals-lcm-v0-1 | 994x1482 | 273 ms | 223 ms | 109 ms | 118 ms | 64.5 s | 182 s | 2665 / 3134 | 2348 / 2436 | 2345 / 2472 | 4220 / 4250 |
| marigold-v2-depth | 994x1482 | 4763 ms | 4599 ms | public API unavailable | 3805 ms | 141 s | – | 1408 / 1838 | 1959 / 2120 | 1408 / 1838 | – |
| marigold-v2-depth | 480x640 | 1179 ms | – | 1156 ms, bf16 engine (VAE encoder and decoder with eager streamed NF4 transformer) | – | – | 137 s | 717 / 964 | – | – | 2042 / 2198 |
| metric3d-vit-large | 994x1482 | 165 ms | 149 ms | 91.4 ms | 90.8 ms | 54.7 s | 96.6 s | 1143 / 1322 | 1126 / 1148 | 1260 / 1406 | 1867 / 1952 |
| midas-dpt-beit-large-512 | 994x1482 | 78.8 ms | 58.8 ms | 52.2 ms | 50.2 ms | 32.6 s | 53.5 s | 992 / 1418 | 1088 / 1116 | 979 / 1100 | 1514 / 1592 |
| moge-2-vitb-normal | 994x1482 | 74.4 ms | 60.9 ms | 35.5 ms | 35.8 ms | 133 s | 127 s | 694 / 990 | 972 / 1172 | 870 / 992 | 1044 / 1092 |
| moge-2-vitl-normal | 994x1482 | 136 ms | 124 ms | 75.6 ms | 70.8 ms | 152 s | 173 s | 1138 / 1492 | 1411 / 1634 | 1316 / 1456 | 1882 / 1936 |
| moge-2-vits-normal | 994x1482 | 56.3 ms | 43.9 ms | 24.5 ms | 26.9 ms | 124 s | 131 s | 536 / 814 | 836 / 992 | 713 / 860 | 768 / 852 |
| moge-3-vitl | 994x1482 | 326 ms | 311 ms | 1015 ms, fp32 engine (standalone FP32 DINOv2 encoder only) | 137 ms | 136 s | 33.1 s | 1364 / 1738 | 1500 / 1724 | 1176 / 1262 | 4590 / 5382 |
| moge-3-vitl | 480x640 | 356 ms | – | fails: unsupported: torch.export stops at a data-dependent grid size in the sparse level selection (moge/sparse.py:142, GuardOnDataDependentSymNode) | – | – | – | 1376 / 1734 | – | – | – |
| omni-dc | 994x1482 | 396 ms | 411 ms | 915 ms, fp32 engine (standalone FP32 Depth Anything V2 network only) | 246 ms | 137 s | 39.5 s | 2680 / 4998 | 4201 / 5932 | 2607 / 4052 | 5034 / 6260 |
| omni-dc | 480x640 | 134 ms | – | fails: unsupported: torch.export stops at the data-dependent convergence test of the iterative solver (omni_dc/net.py:626, if bool(st.done), GuardOnDataDependentSymNode) | – | – | – | 1346 / 1940 | – | – | – |
| pointdit-b-512 | 994x1482 | 31.1 ms | 23.7 ms | 15.5 ms | 18.4 ms | 33.6 s | 86.5 s | 446 / 504 | 465 / 524 | 446 / 520 | 795 / 898 |
| pointdit-l-512 | 994x1482 | 94.6 ms | 76.0 ms | 49.1 ms | 56.3 ms | 57.3 s | 150 s | 1297 / 1430 | 1316 / 1430 | 1318 / 1608 | 2474 / 2626 |
| prompt-depth-anything-l | 756x1008 | 125 ms | 117 ms | 75.3 ms | 68.2 ms | 21.2 s | 52.5 s | 1318 / 1488 | 968 / 1148 | 1099 / 1370 | 1649 / 1714 |
| prompt-depth-anything-l | 994x1482 | 112 ms | 104 ms (single-image call, CUDA tensor input) | 67.9 ms (single-image engine) | 61.6 ms | 23.4 s | 55.6 s | 1091 / 1390 | 950 / 1108 | 1084 / 1336 | 1631 / 1714 |
| prompt-depth-anything-s | 756x1008 | 18.4 ms | 16.3 ms | 10.5 ms | 11.3 ms | 14.7 s | 46.6 s | 363 / 442 | 260 / 322 | 248 / 386 | 368 / 410 |
| prompt-depth-anything-s | 994x1482 | 17.5 ms | 14.0 ms (single-image call, CUDA tensor input) | 9.84 ms (single-image engine) | 10.7 ms | 20.4 s | 40.0 s | 306 / 408 | 254 / 302 | 248 / 418 | 336 / 376 |
| sapiens2-normal-0.4b | 1024x768 | 151 ms | 127 ms | 280 ms | 78.7 ms | 26.0 s | 65.7 s | 1396 / 1460 | 1322 / 1360 | 1268 / 1460 | 2324 / 2360 |
| sapiens2-normal-0.4b | 2048x1536 | 152 ms | 127 ms | 285 ms | 79.8 ms | 27.4 s | 65.8 s | 1423 / 1500 | 1349 / 1500 | 1295 / 1520 | 2421 / 2436 |
| sapiens2-normal-1b | 1024x768 | 368 ms | 318 ms | 394 ms | 188 ms | 38.2 s | 120 s | 3467 / 3524 | 3394 / 3524 | 3339 / 3546 | 6444 / 6492 |
| sapiens2-normal-1b | 2048x1536 | 370 ms | 318 ms | 399 ms | 190 ms | 38.7 s | 124 s | 3494 / 3564 | 3421 / 3544 | 3366 / 3526 | 6541 / 6568 |
| stablenormal-turbo | 994x1482 | 290 ms | 238 ms | 118 ms | 128 ms | 76.3 s | 198 s | 3345 / 3820 | 3019 / 3106 | 3028 / 3192 | 5587 / 5626 |
| unidepth-v2-vitl14 | 994x1482 | 99.8 ms | 96.4 ms | 64.3 ms | 62.2 ms | 31.1 s | 119 s | 1208 / 1472 | 1304 / 1392 | 994 / 1292 | 1815 / 1842 |
| unik3d-vitl | 994x1482 | 107 ms | 94.4 ms | 58.0 ms | 63.0 ms | 32.8 s | 105 s | 1063 / 1152 | 1258 / 1312 | 994 / 1282 | 1609 / 1678 |
| video-depth-anything-metric-s | 480x640 | 142 ms | 101 ms (single image) | 60.2 ms (single image) | 42.8 ms | 32.5 s | 82.1 s | 958 / 1574 | 1143 / 1464 | 607 / 1034 | 886 / 914 |
| video-depth-anything-metric-s | 994x1482 | 160 ms | 112 ms (single-image call, CUDA tensor input) | 67.7 ms (single-image engine) | 48.3 ms | 34.2 s | 92.5 s | 1083 / 1764 | 1263 / 1524 | 691 / 1086 | 988 / 1022 |
| video-depth-anything-metric-s | 32x994x1482 | 620 ms | 721 ms (32-frame clip, decoded CPU RGB to CPU depth) | 253 ms (32-frame clip, CUDA tensors in and out) | 356 ms | 65.9 s | 110 s | 1321 / 2180 | 1513 / 1992 | 923 / 1316 | 1995 / 2370 |
| video-depth-anything-s | 88x1080x1920 | 1389 ms | 1314 ms (full 88-frame clip) | – | 737 ms | 82.7 s | – | 4146 / 4526 | 7762 / 8530 | 3675 / 3952 | – |
| video-depth-anything-s | 480x640 | 142 ms | 100 ms (single image) | 60.3 ms (single image) | 42.8 ms | 34.8 s | 103 s | 958 / 1574 | 1143 / 1344 | 607 / 1034 | 886 / 914 |
| video-depth-anything-s | 88x480x640 | 935 ms | 762 ms (full 88-frame clip) | 524 ms (full 88-frame clip) | 479 ms | 51.8 s | 181 s | 1429 / 1888 | 2587 / 3260 | 1323 / 1646 | 2753 / 3148 |
| video-depth-anything-s | 994x1482 | 160 ms | 112 ms (single-image call, CUDA tensor input) | 67.7 ms (single-image engine) | 48.3 ms | 33.6 s | 100 s | 1083 / 1764 | 1263 / 1524 | 691 / 1086 | 988 / 1022 |
| video-depth-anything-s | 32x994x1482 | 619 ms | 719 ms (32-frame clip, decoded CPU RGB to CPU depth) | 253 ms (32-frame clip, CUDA tensors in and out) | 354 ms | 62.9 s | 104 s | 1321 / 2180 | 1513 / 1990 | 923 / 1316 | 1995 / 2370 |
| zipdepth-base | 994x1482 | 2.99 ms | 1.60 ms | 0.725 ms | 2.33 ms | 9.36 s | 23.9 s | 98 / 120 | 112 / 130 | 87 / 112 | 138 / 182 |
| zipdepth-base-npu | 994x1482 | 3.01 ms | 1.63 ms | 0.669 ms | 2.35 ms | 9.10 s | 16.1 s | 98 / 120 | 112 / 130 | 80 / 92 | 138 / 182 |
| zoedepth-nk | 994x1482 | 124 ms | 71.7 ms | 73.3 ms | 69.5 ms | 93.8 s | 138 s | 1843 / 1944 | 1813 / 1880 | 1722 / 2160 | 2246 / 2306 |
| alexnet.tv_in1k | 224x224 | 0.970 ms | 0.824 ms | 0.401 ms | 0.723 ms | 4.33 s | 13.4 s | 151 / 224 | 183 / 204 | 153 / 276 | 278 / 312 |
| coatnet_0_rw_224.sw_in1k | 224x224 | 6.49 ms | 3.59 ms | 0.849 ms | 1.39 ms | 12.1 s | 38.2 s | 102 / 124 | 120 / 142 | 98 / 166 | 158 / 170 |
| coatnet_1_rw_224.sw_in1k | 224x224 | 10.7 ms | 5.58 ms | 1.38 ms | 2.12 ms | 16.2 s | 42.0 s | 132 / 158 | 149 / 176 | 136 / 258 | 231 / 250 |
| coatnet_2_rw_224.sw_in12k_ft_in1k | 224x224 | 11.9 ms | 5.53 ms | 1.73 ms | 3.40 ms | 16.2 s | 36.0 s | 207 / 240 | 211 / 240 | 211 / 294 | 374 / 416 |
| coatnet_nano_rw_224.sw_in1k | 224x224 | 7.23 ms | 4.71 ms | 0.709 ms | 1.25 ms | 13.9 s | 31.8 s | 74 / 86 | 96 / 126 | 72 / 138 | 102 / 124 |
| coatnet_rmlp_1_rw2_224.sw_in12k_ft_in1k | 224x224 | 12.3 ms | 6.63 ms | 1.55 ms | 2.06 ms | 17.9 s | 42.6 s | 132 / 158 | 162 / 176 | 136 / 260 | 257 / 276 |
| coatnet_rmlp_1_rw_224.sw_in1k | 224x224 | 12.4 ms | 6.54 ms | 1.47 ms | 2.09 ms | 18.6 s | 43.8 s | 131 / 156 | 155 / 176 | 136 / 230 | 243 / 262 |
| coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k | 224x224 | 10.5 ms | 6.52 ms | 1.87 ms | 3.41 ms | 18.4 s | 41.0 s | 239 / 260 | 238 / 260 | 219 / 332 | 402 / 444 |
| coatnet_rmlp_2_rw_224.sw_in1k | 224x224 | 10.6 ms | 6.34 ms | 1.92 ms | 2.40 ms | 18.4 s | 45.9 s | 239 / 260 | 238 / 260 | 219 / 330 | 404 / 446 |
| coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k | 384x384 | 14.0 ms | 6.92 ms | 3.69 ms | 4.13 ms | 18.6 s | 42.3 s | 309 / 358 | 326 / 370 | 392 / 758 | 464 / 500 |
| coatnet_rmlp_nano_rw_224.sw_in1k | 224x224 | 8.09 ms | 9.89 ms | 0.868 ms | 1.28 ms | 13.9 s | 37.1 s | 78 / 106 | 110 / 126 | 72 / 138 | 122 / 144 |
| convnext_base.fb_in1k | 224x224 | 5.84 ms | 3.37 ms | 1.45 ms | 2.00 ms | 10.9 s | 32.5 s | 211 / 234 | 323 / 334 | 208 / 236 | 482 / 494 |
| convnext_base.fb_in22k_ft_in1k | 224x224 | 5.84 ms | 3.37 ms | 1.45 ms | 2.01 ms | 11.4 s | 31.3 s | 211 / 234 | 323 / 334 | 208 / 236 | 482 / 494 |
| convnext_base.fb_in22k_ft_in1k_384 | 224x224 | 5.79 ms | 3.41 ms | 2.31 ms | 3.05 ms | 10.8 s | 31.2 s | 229 / 252 | 336 / 354 | 213 / 232 | 493 / 522 |
| convnext_large.fb_in1k | 224x224 | 5.81 ms | 3.45 ms | 2.50 ms | 3.28 ms | 10.8 s | 33.9 s | 423 / 432 | 642 / 652 | 419 / 434 | 986 / 1006 |
| convnext_large.fb_in22k_ft_in1k | 224x224 | 5.88 ms | 3.44 ms | 2.50 ms | 3.28 ms | 10.8 s | 35.0 s | 423 / 432 | 642 / 652 | 419 / 434 | 986 / 1006 |
| convnext_large.fb_in22k_ft_in1k_384 | 224x224 | 6.11 ms | 5.80 ms | 4.23 ms | 5.21 ms | 10.7 s | 33.4 s | 449 / 492 | 654 / 672 | 426 / 454 | 1001 / 1040 |
| convnext_small.fb_in1k | 224x224 | 5.97 ms | 3.47 ms | 1.16 ms | 1.84 ms | 10.6 s | 30.5 s | 136 / 150 | 211 / 230 | 134 / 152 | 278 / 294 |
| convnext_small.fb_in22k_ft_in1k | 224x224 | 5.84 ms | 3.50 ms | 1.17 ms | 1.84 ms | 10.5 s | 30.9 s | 136 / 150 | 211 / 230 | 134 / 152 | 278 / 294 |
| convnext_small.fb_in22k_ft_in1k_384 | 224x224 | 5.82 ms | 3.36 ms | 1.68 ms | 2.53 ms | 10.7 s | 31.8 s | 150 / 172 | 223 / 232 | 138 / 152 | 317 / 350 |
| convnext_tiny.fb_in1k | 224x224 | 3.31 ms | 2.09 ms | 0.682 ms | 1.15 ms | 8.22 s | 27.4 s | 94 / 110 | 150 / 170 | 92 / 110 | 184 / 200 |
| convnext_tiny.fb_in22k_ft_in1k | 224x224 | 3.34 ms | 2.08 ms | 0.687 ms | 1.15 ms | 8.09 s | 28.3 s | 94 / 110 | 150 / 170 | 92 / 110 | 184 / 200 |
| convnext_tiny.fb_in22k_ft_in1k_384 | 224x224 | 3.30 ms | 2.05 ms | 0.970 ms | 1.56 ms | 7.90 s | 28.2 s | 108 / 132 | 162 / 170 | 96 / 110 | 192 / 226 |
| convnextv2_base.fcmae_ft_in22k_in1k | 224x224 | 10.2 ms | 3.85 ms | 2.13 ms | 3.05 ms | 14.4 s | 35.1 s | 220 / 234 | 324 / 356 | 206 / 326 | 486 / 518 |
| davit_base.msft_in1k | 224x224 | 11.7 ms | 5.48 ms | 2.28 ms | 2.09 ms | 21.8 s | 71.1 s | 212 / 224 | 242 / 262 | 209 / 244 | 403 / 422 |
| davit_small.msft_in1k | 224x224 | 12.8 ms | 5.54 ms | 1.92 ms | 1.88 ms | 21.8 s | 66.4 s | 136 / 150 | 166 / 190 | 134 / 168 | 234 / 254 |
| davit_tiny.msft_in1k | 224x224 | 6.33 ms | 3.10 ms | 1.03 ms | 1.27 ms | 15.5 s | 53.8 s | 96 / 116 | 125 / 136 | 97 / 172 | 159 / 166 |
| deit_base_patch16_224.fb_in1k | 224x224 | 2.89 ms | 2.09 ms | 1.12 ms | 1.47 ms | 7.27 s | 28.3 s | 203 / 226 | 238 / 266 | 210 / 240 | 394 / 420 |
| densenet121.tv_in1k | 224x224 | 9.68 ms | 5.49 ms | 0.686 ms | 1.39 ms | 20.4 s | 33.6 s | 53 / 70 | 89 / 112 | 51 / 110 | 85 / 106 |
| dinov2_vitl14_lc | 224x224 | 5.43 ms | 5.09 ms | 4.22 ms | 4.88 ms | 12.1 s | 38.2 s | 623 / 1228 | 660 / 688 | 626 / 684 | 1233 / 1262 |
| docling-figure-classifier-v2.5 | 224x224 | 4.92 ms | 5.47 ms | 0.537 ms | 0.856 ms | 10.7 s | 19.9 s | 46 / 70 | 78 / 94 | 42 / 80 | 79 / 92 |
| efficientformer_l1.snap_dist_in1k | 224x224 | 3.72 ms | 1.69 ms | 0.335 ms | 0.762 ms | 9.10 s | 35.4 s | 93 / 104 | 125 / 144 | 92 / 212 | 128 / 142 |
| efficientformer_l3.snap_dist_in1k | 224x224 | 6.37 ms | 2.57 ms | 0.750 ms | 1.24 ms | 11.8 s | 39.4 s | 161 / 216 | 193 / 216 | 161 / 234 | 227 / 286 |
| efficientformer_l7.snap_dist_in1k | 224x224 | 9.65 ms | 3.69 ms | 1.40 ms | 2.00 ms | 14.4 s | 40.0 s | 300 / 324 | 332 / 364 | 309 / 374 | 460 / 490 |
| efficientformerv2_l.snap_dist_in1k | 224x224 | 17.1 ms | 7.43 ms | 1.21 ms | 1.90 ms | – | – | 93 / 144 | 132 / 206 | 100 / 178 | unknown |
| efficientformerv2_s0.snap_dist_in1k | 224x224 | 7.62 ms | 3.27 ms | 0.545 ms | 0.857 ms | – | – | 44 / 64 | 77 / 100 | 44 / 70 | unknown |
| efficientformerv2_s1.snap_dist_in1k | 224x224 | 8.91 ms | 3.91 ms | 0.632 ms | 0.984 ms | 12.7 s | 41.2 s | 50 / 88 | 82 / 108 | 51 / 80 | 86 / 126 |
| efficientformerv2_s2.snap_dist_in1k | 224x224 | 13.9 ms | 5.67 ms | 0.924 ms | 1.38 ms | – | – | 64 / 104 | 98 / 120 | 66 / 90 | unknown |
| efficientnet_b0.tv_in1k | 224x224 | 4.98 ms | 2.88 ms | 0.536 ms | 0.884 ms | 9.12 s | 25.8 s | 48 / 96 | 80 / 96 | 46 / 94 | 81 / 92 |
| efficientnet_b4.tv_in1k | 224x224 | 9.93 ms | 5.39 ms | 1.63 ms | 2.02 ms | 13.8 s | 34.9 s | 89 / 114 | 124 / 154 | 90 / 118 | 157 / 200 |
| efficientnet_v2_s.tv_in1k | 224x224 | 10.2 ms | 5.39 ms | 1.35 ms | 1.91 ms | 12.1 s | 32.0 s | 81 / 126 | 116 / 146 | 81 / 132 | 149 / 198 |
| efficientvit_b2.r288_in1k | 224x224 | 12.9 ms | 6.91 ms | 0.790 ms | 1.21 ms | 11.0 s | 35.3 s | 85 / 144 | 120 / 164 | 88 / 142 | 154 / 216 |
| eva02_large_patch14_448.mim_m38m_ft_in22k_in1k | 224x224 | 18.2 ms | 14.9 ms | 12.4 ms | 14.1 ms | 21.0 s | 43.5 s | 648 / 664 | 674 / 684 | 652 / 786 | 1259 / 1286 |
| falconsai-nsfw-vit | 224x224 | 2.83 ms | 2.02 ms | 1.12 ms | 1.43 ms | 8.29 s | 27.4 s | 201 / 226 | 236 / 266 | 209 / 240 | 393 / 420 |
| fastvit_sa24.apple_dist_in1k | 256x256 | 6.36 ms | 3.97 ms | 0.818 ms | 1.51 ms | 8.44 s | 54.5 s | 85 / 118 | 113 / 148 | 82 / 140 | 148 / 200 |
| fastvit_t12.apple_dist_in1k | 256x256 | 3.36 ms | 2.32 ms | 0.431 ms | 0.884 ms | 7.39 s | 39.7 s | 55 / 66 | 86 / 94 | 54 / 88 | 89 / 114 |
| fastvit_t8.apple_dist_in1k | 256x256 | 3.44 ms | 2.55 ms | 0.368 ms | 0.807 ms | 6.81 s | 30.8 s | 45 / 118 | 77 / 92 | 45 / 88 | 78 / 108 |
| focalnet_base_lrf.ms_in1k | 224x224 | 15.5 ms | 7.47 ms | 2.08 ms | 3.29 ms | 19.7 s | 63.9 s | 212 / 234 | 235 / 274 | 219 / 302 | 404 / 432 |
| focalnet_base_srf.ms_in1k | 224x224 | 14.2 ms | 6.94 ms | 1.74 ms | 2.81 ms | 17.8 s | 63.8 s | 211 / 234 | 234 / 272 | 217 / 300 | 401 / 430 |
| focalnet_small_lrf.ms_in1k | 224x224 | 15.8 ms | 7.28 ms | 1.70 ms | 3.02 ms | 19.5 s | 62.5 s | 136 / 152 | 162 / 192 | 136 / 216 | 265 / 286 |
| focalnet_small_srf.ms_in1k | 224x224 | 14.0 ms | 6.90 ms | 1.49 ms | 2.54 ms | 17.8 s | 65.3 s | 136 / 152 | 161 / 190 | 134 / 212 | 234 / 256 |
| focalnet_tiny_lrf.ms_in1k | 224x224 | 8.07 ms | 3.94 ms | 0.952 ms | 1.83 ms | 13.3 s | 49.9 s | 95 / 118 | 120 / 138 | 92 / 154 | 158 / 186 |
| focalnet_tiny_srf.ms_in1k | 224x224 | 7.36 ms | 3.72 ms | 0.864 ms | 1.59 ms | 12.9 s | 52.0 s | 95 / 118 | 120 / 136 | 91 / 154 | 159 / 188 |
| hgnetv2_b0.ssld_stage2_ft_in1k | 224x224 | 3.46 ms | 1.78 ms | 0.334 ms | 0.650 ms | 6.74 s | 21.2 s | 48 / 70 | 78 / 110 | 46 / 84 | 77 / 100 |
| hgnetv2_b1.ssld_stage2_ft_in1k | 224x224 | 3.47 ms | 1.84 ms | 0.307 ms | 0.690 ms | 7.07 s | 20.1 s | 50 / 68 | 80 / 108 | 47 / 84 | 81 / 104 |
| hgnetv2_b2.ssld_stage2_ft_in1k | 224x224 | 4.55 ms | 2.33 ms | 0.383 ms | 0.854 ms | 7.65 s | 23.4 s | 59 / 94 | 89 / 134 | 57 / 100 | 91 / 128 |
| hgnetv2_b3.ssld_stage2_ft_in1k | 224x224 | 5.22 ms | 2.55 ms | 0.436 ms | 1.02 ms | 7.99 s | 24.6 s | 76 / 114 | 99 / 152 | 67 / 108 | 100 / 150 |
| hgnetv2_b4.ssld_stage2_ft_in1k | 224x224 | 4.53 ms | 2.66 ms | 0.463 ms | 0.955 ms | 7.84 s | 19.8 s | 82 / 116 | 107 / 134 | 73 / 126 | 139 / 182 |
| hgnetv2_b5.ssld_stage2_ft_in1k | 224x224 | 7.04 ms | 4.13 ms | 0.758 ms | 1.38 ms | 9.97 s | 23.8 s | 114 / 150 | 146 / 190 | 115 / 174 | 209 / 250 |
| hgnetv2_b6.ssld_stage2_ft_in1k | 224x224 | 9.44 ms | 5.44 ms | 1.42 ms | 2.19 ms | 11.2 s | 26.9 s | 198 / 224 | 217 / 264 | 189 / 238 | 347 / 394 |
| inception_v3.tv_in1k | 224x224 | 5.13 ms | 3.03 ms | 0.685 ms | 1.38 ms | 8.61 s | 22.4 s | 120 / 164 | 152 / 184 | 119 / 184 | 184 / 234 |
| mobilenet_v2.tv2_in1k | 224x224 | 2.95 ms | 1.82 ms | 0.261 ms | 0.555 ms | 6.56 s | 16.3 s | 43 / 70 | 77 / 92 | 42 / 64 | 76 / 84 |
| mobilenet_v3_large.tv2_in1k | 224x224 | 3.80 ms | 2.19 ms | 0.393 ms | 0.661 ms | 10.2 s | 36.5 s | 46 / 76 | 79 / 90 | 46 / 68 | 80 / 106 |
| mobilenetv1_100.ra4_e3600_r224_in1k | 224x224 | 1.77 ms | 1.21 ms | 0.176 ms | 0.487 ms | 4.59 s | 14.1 s | 44 / 70 | 77 / 90 | 43 / 64 | 77 / 106 |
| mobilenetv4_conv_medium.e500_r256_in1k | 224x224 | 3.91 ms | 2.48 ms | 0.345 ms | 0.752 ms | 6.98 s | 19.6 s | 54 / 86 | 87 / 102 | 55 / 76 | 88 / 116 |
| pplcnet-doc-ori | 224x224 | 2.06 ms | 1.51 ms | 0.269 ms | 0.476 ms | 5.52 s | 32.0 s | 38 / 48 | 70 / 88 | 38 / 62 | 68 / 78 |
| regnety_160.tv2_in1k | 224x224 | 8.08 ms | 5.42 ms | 1.78 ms | 1.94 ms | 8.01 s | 28.1 s | 208 / 250 | 236 / 290 | 200 / 376 | 364 / 420 |
| repvit_m0_9.dist_300e_in1k | 224x224 | 5.35 ms | 3.30 ms | 0.509 ms | 0.882 ms | 8.62 s | 33.7 s | 45 / 76 | 77 / 96 | 45 / 50 | 75 / 108 |
| repvit_m0_9.dist_450e_in1k | 224x224 | 5.41 ms | 3.34 ms | 0.489 ms | 0.876 ms | 8.11 s | 30.5 s | 45 / 76 | 77 / 96 | 45 / 50 | 77 / 110 |
| repvit_m1_0.dist_300e_in1k | 224x224 | 5.29 ms | 3.33 ms | 0.503 ms | 0.899 ms | 8.20 s | 35.2 s | 48 / 78 | 80 / 118 | 48 / 52 | 78 / 110 |
| repvit_m1_0.dist_450e_in1k | 224x224 | 5.44 ms | 3.21 ms | 0.477 ms | 0.899 ms | 8.29 s | 40.2 s | 48 / 78 | 80 / 118 | 48 / 52 | 80 / 112 |
| repvit_m1_1.dist_300e_in1k | 224x224 | 5.03 ms | 6.12 ms | 0.470 ms | 0.864 ms | 7.72 s | 33.0 s | 51 / 62 | 83 / 102 | 51 / 56 | 83 / 96 |
| repvit_m1_1.dist_450e_in1k | 224x224 | 4.99 ms | 6.07 ms | 0.478 ms | 0.859 ms | 7.57 s | 33.4 s | 51 / 62 | 83 / 102 | 51 / 56 | 83 / 96 |
| repvit_m1_5.dist_300e_in1k | 224x224 | 8.55 ms | 4.89 ms | 0.766 ms | 1.28 ms | 10.2 s | 38.9 s | 62 / 94 | 94 / 114 | 62 / 68 | 96 / 130 |
| repvit_m1_5.dist_450e_in1k | 224x224 | 8.71 ms | 4.93 ms | 0.760 ms | 1.29 ms | 10.1 s | 33.8 s | 62 / 94 | 94 / 114 | 62 / 68 | 94 / 128 |
| repvit_m2_3.dist_300e_in1k | 224x224 | 11.1 ms | 6.51 ms | 1.03 ms | 1.76 ms | 11.9 s | 41.2 s | 80 / 128 | 112 / 148 | 80 / 112 | 149 / 200 |
| repvit_m2_3.dist_450e_in1k | 224x224 | 10.9 ms | 6.49 ms | 1.03 ms | 1.76 ms | 11.8 s | 40.8 s | 80 / 128 | 112 / 148 | 80 / 112 | 149 / 200 |
| resnet152.tv2_in1k | 224x224 | 8.51 ms | 4.55 ms | 1.09 ms | 1.94 ms | 8.82 s | 22.7 s | 153 / 200 | 185 / 240 | 153 / 246 | 282 / 334 |
| resnet18.tv_in1k | 224x224 | 1.44 ms | 1.04 ms | 0.220 ms | 0.570 ms | 4.31 s | 14.0 s | 59 / 88 | 91 / 108 | 58 / 142 | 89 / 120 |
| resnet50.tv2_in1k | 224x224 | 3.15 ms | 2.10 ms | 0.466 ms | 0.927 ms | 8.31 s | 24.0 s | 89 / 142 | 119 / 138 | 85 / 126 | 152 / 166 |
| shufflenet_v2_x1_0.tv_in1k | 224x224 | 3.72 ms | 1.98 ms | 0.329 ms | 0.967 ms | 7.73 s | 16.9 s | 39 / 48 | 71 / 88 | 54 / 66 | 70 / 80 |
| shvit_s1.in1k | 224x224 | 6.75 ms | 3.11 ms | 0.510 ms | 0.888 ms | 10.2 s | 23.3 s | 47 / 58 | 78 / 98 | 47 / 56 | 77 / 90 |
| shvit_s2.in1k | 224x224 | 6.76 ms | 3.90 ms | 0.533 ms | 0.976 ms | 10.1 s | 24.0 s | 56 / 88 | 88 / 128 | 57 / 82 | 87 / 120 |
| shvit_s3.in1k | 224x224 | 8.11 ms | 3.64 ms | 0.575 ms | 0.995 ms | 10.9 s | 24.6 s | 62 / 112 | 94 / 132 | 62 / 88 | 92 / 144 |
| shvit_s4.in1k | 256x256 | 9.13 ms | 4.11 ms | 0.658 ms | 1.17 ms | 11.3 s | 26.3 s | 67 / 90 | 99 / 138 | 68 / 92 | 101 / 154 |
| squeezenet1_1.tv_in1k | 224x224 | 1.78 ms | 1.13 ms | 0.214 ms | 0.472 ms | 4.49 s | 9.10 s | 7 / 28 | 39 / 48 | 8 / 12 | 38 / 40 |
| starnet_s1.in1k | 224x224 | 3.88 ms | 2.41 ms | 0.774 ms | 0.683 ms | 6.23 s | 24.4 s | 41 / 52 | 73 / 92 | 41 / 56 | 73 / 86 |
| starnet_s2.in1k | 224x224 | 3.02 ms | 1.96 ms | 0.622 ms | 0.578 ms | 5.71 s | 24.7 s | 43 / 54 | 75 / 94 | 43 / 58 | 74 / 88 |
| starnet_s3.in1k | 224x224 | 4.19 ms | 2.60 ms | 0.878 ms | 0.715 ms | 6.03 s | 27.5 s | 47 / 60 | 79 / 100 | 47 / 64 | 80 / 96 |
| starnet_s4.in1k | 224x224 | 5.63 ms | 3.37 ms | 1.18 ms | 0.912 ms | 6.84 s | 28.0 s | 50 / 66 | 82 / 106 | 51 / 72 | 85 / 104 |
| swin_base_patch4_window7_224.ms_in22k_ft_in1k | 224x224 | 10.8 ms | 4.19 ms | 1.48 ms | 2.10 ms | 26.9 s | 64.2 s | 211 / 230 | 243 / 270 | 221 / 250 | 404 / 432 |
| tiny_vit_11m_224.dist_in22k_ft_in1k | 224x224 | 4.89 ms | 2.92 ms | 0.513 ms | 0.994 ms | 13.4 s | 60.7 s | 65 / 78 | 93 / 130 | 61 / 94 | 98 / 128 |
| tiny_vit_21m_224.dist_in22k_ft_in1k | 224x224 | 4.90 ms | 2.95 ms | 0.714 ms | 1.23 ms | 12.8 s | 50.3 s | 89 / 140 | 114 / 166 | 83 / 120 | 153 / 216 |
| tiny_vit_21m_384.dist_in22k_ft_in1k | 384x384 | 4.62 ms | 2.79 ms | 1.31 ms | 1.91 ms | 11.9 s | 65.7 s | 160 / 194 | 174 / 204 | 133 / 172 | 255 / 298 |
| tiny_vit_21m_512.dist_in22k_ft_in1k | 512x512 | 4.62 ms | 3.14 ms | 2.13 ms | 3.34 ms | 11.9 s | 79.3 s | 313 / 332 | 314 / 362 | 257 / 278 | 499 / 518 |
| tiny_vit_5m_224.dist_in22k_ft_in1k | 224x224 | 5.00 ms | 2.92 ms | 0.514 ms | 0.940 ms | 13.8 s | 54.0 s | 52 / 74 | 81 / 102 | 48 / 90 | 86 / 118 |
| vgg16.tv_in1k | 224x224 | 1.99 ms | 1.86 ms | 1.17 ms | 1.50 ms | 4.08 s | 15.9 s | 313 / 372 | 342 / 368 | 332 / 388 | 599 / 628 |
| vit_base_patch16_224.augreg2_in21k_ft_in1k | 224x224 | 3.02 ms | 2.10 ms | 1.14 ms | 1.48 ms | 7.26 s | 28.6 s | 205 / 390 | 238 / 266 | 210 / 240 | 394 / 420 |
| vit_so400m_patch14_siglip_378.webli_ft_in1k | 224x224 | 13.6 ms | 13.3 ms | 11.4 ms | 13.1 ms | 14.2 s | 60.7 s | 900 / 1052 | 909 / 944 | 889 / 916 | 1701 / 1752 |
| wd-convnext-tagger-v3 | 448x448 | 6.11 ms | 4.45 ms | 3.10 ms | 4.57 ms | 12.2 s | 39.7 s | 262 / 308 | 380 / 392 | 241 / 324 | 521 / 548 |
| wd-eva02-large-tagger-v3 | 448x448 | 18.3 ms | 15.7 ms | 12.4 ms | 14.1 ms | 22.4 s | 39.5 s | 685 / 886 | 714 / 724 | 687 / 826 | 1280 / 1306 |
| wd-vit-large-tagger-v3 | 448x448 | 13.0 ms | 13.3 ms | 11.2 ms | 12.8 ms | 13.5 s | 36.2 s | 671 / 756 | 713 / 742 | 669 / 676 | 1266 / 1290 |
| wd-vit-tagger-v3 | 448x448 | 4.08 ms | 5.33 ms | 3.32 ms | 4.18 ms | 9.55 s | 18.8 s | 248 / 334 | 282 / 302 | 243 / 250 | 421 / 446 |
| bisenet-face-parsing | 512x512 | 2.49 ms | 1.34 ms | 0.678 ms | 1.67 ms | 5.79 s | 12.9 s | 51 / 72 | 76 / 110 | 62 / 92 | 85 / 110 |
| bisenet-face-parsing | 1024x2048 | 3.19 ms | 2.09 ms | 1.40 ms (full-resolution logits engine) | 2.38 ms | 7.28 s | 16.2 s | 151 / 202 | 151 / 190 | 162 / 208 | 269 / 332 |
| deeplabv3-r101-d8-ade20k | 1024x2048 | 48.2 ms | 42.1 ms | 30.6 ms | 20.2 ms | 9.60 s | 25.8 s | 413 / 644 | 450 / 512 | 358 / 400 | 1764 / 1806 |
| deeplabv3plus-r101-d8-ade20k | 1024x2048 | 47.5 ms | 44.6 ms | 30.9 ms | 18.0 ms | 10.9 s | 23.3 s | 398 / 628 | 410 / 432 | 359 / 432 | 1683 / 1732 |
| dinov2-b-linear-ade20k | 1024x2048 | 33.8 ms | 35.8 ms | 49.5 ms | 19.8 ms | 10.8 s | 40.6 s | 623 / 808 | 1455 / 1504 | 630 / 822 | 3367 / 3424 |
| dinov2-l-linear-ade20k | 1024x2048 | 85.2 ms | 84.5 ms | 82.1 ms | 51.5 ms | 15.5 s | 43.8 s | 1030 / 1294 | 1870 / 1904 | 1038 / 1240 | 4257 / 4318 |
| dinov2-s-linear-ade20k | 1024x2048 | 18.8 ms | 20.7 ms | 40.3 ms | 11.8 ms | 10.6 s | 36.2 s | 493 / 558 | 1331 / 1376 | 496 / 550 | 3084 / 3130 |
| eomt-l-dinov2-ade20k | 1024x2048 | 51.2 ms | 49.4 ms | 54.3 ms | 34.9 ms | 16.5 s | 52.9 s | 1358 / 1678 | 1585 / 1624 | 960 / 1304 | 3475 / 3500 |
| eomt-l-dinov3-ade20k | 1024x2048 | 55.0 ms | 50.0 ms | 61.9 ms | 38.8 ms | 22.1 s | 57.5 s | 1356 / 1680 | 1584 / 1624 | 959 / 1306 | 3475 / 3522 |
| fcn-r101-d8-ade20k | 1024x2048 | 41.1 ms | 35.6 ms | 27.4 ms | 16.6 ms | 8.53 s | 22.1 s | 329 / 568 | 414 / 472 | 292 / 374 | 1656 / 1714 |
| hrnet-w48-fcn-ade20k | 1024x2048 | 27.6 ms | 23.9 ms | 20.9 ms | 11.2 ms | 35.7 s | 29.7 s | 334 / 540 | 421 / 448 | 268 / 350 | 1662 / 1692 |
| mask2former-swinl-ade20k | 1024x2048 | 101 ms | 94.2 ms | 55.6 ms | 50.2 ms | 101 s | 129 s | 1077 / 1656 | 1485 / 1514 | 926 / 1216 | 3051 / 3090 |
| oneformer-swinl-ade20k | 1024x2048 | 136 ms | 182 ms | 83.3 ms | 70.1 ms | 85.8 s | 140 s | 1781 / 2384 | 2372 / 2426 | 1687 / 1998 | 4524 / 4576 |
| pspnet-r101-d8-ade20k | 1024x2048 | 49.1 ms | 41.3 ms | 29.8 ms | 25.0 ms | 11.0 s | 45.8 s | 352 / 582 | 414 / 472 | 338 / 368 | 1859 / 1898 |
| sapiens-seg-0.3b-goliath | 1024x2048 | 133 ms | 118 ms | 156 ms | 83.3 ms | 12.5 s | 52.9 s | 1281 / 1624 | 1373 / 1462 | 1281 / 1600 | 2465 / 2526 |
| sapiens-seg-1b-goliath | 1024x2048 | 277 ms | 263 ms | 244 ms | 170 ms | 18.8 s | 84.9 s | 2883 / 3362 | 2986 / 3084 | 2883 / 3286 | 5694 / 5742 |
| sapiens2-seg-0.4b | 1024x768 | 120 ms | 95.0 ms | 291 ms | 59.4 ms | 37.8 s | 47.4 s | 1047 / 1250 | 1044 / 1142 | 986 / 1218 | 1928 / 1958 |
| sapiens2-seg-0.4b | 2048x1536 | 123 ms | 97.0 ms | 292 ms | 62.5 ms | 30.3 s | 48.9 s | 1073 / 1200 | 1069 / 1162 | 1014 / 1218 | 2252 / 2278 |
| sapiens2-seg-1b | 1024x768 | 332 ms | 282 ms | 403 ms | 167 ms | 50.5 s | 122 s | 3075 / 3412 | 3074 / 3148 | 3017 / 3476 | 5974 / 6020 |
| sapiens2-seg-1b | 2048x1536 | 336 ms | 284 ms | 405 ms | 170 ms | 44.3 s | 130 s | 3102 / 3442 | 3099 / 3186 | 3044 / 3480 | 6278 / 6340 |
| segformer-b0-ade20k | 1024x2048 | 11.8 ms | 9.27 ms | 5.51 ms | 2.94 ms | 12.3 s | 60.9 s | 248 / 278 | 336 / 356 | 121 / 170 | 1480 / 1522 |
| segformer-b2-clothes | 512x512 | 8.17 ms | 4.38 ms | 2.68 ms | 2.85 ms | 17.6 s | 63.1 s | 153 / 188 | 182 / 228 | 126 / 190 | 312 / 328 |
| segformer-b2-clothes | 1024x2048 | 8.81 ms | 4.85 ms | 3.33 ms (full-resolution logits engine) | 3.85 ms | 19.6 s | 61.4 s | 205 / 270 | 204 / 228 | 156 / 214 | 459 / 508 |
| segformer-b5-ade20k | 1024x2048 | 39.3 ms | 31.4 ms | 22.8 ms | 25.6 ms | 33.8 s | 83.9 s | 445 / 632 | 543 / 630 | 361 / 474 | 2069 / 2110 |
| segformer-b5-face-parsing | 512x512 | 21.8 ms | 14.1 ms | 6.33 ms | 7.08 ms | 34.5 s | 84.7 s | 276 / 312 | 305 / 352 | 264 / 328 | 538 / 552 |
| segformer-b5-face-parsing | 1024x2048 | 23.4 ms | 13.3 ms | 7.03 ms (full-resolution logits engine) | 9.53 ms | 37.1 s | 87.1 s | 332 / 398 | 331 / 352 | 279 / 338 | 722 / 766 |
| segnext-mscan-b-ade20k | 1024x2048 | 28.6 ms | 40.7 ms | 23.3 ms | 12.4 ms | 24.1 s | 66.3 s | 287 / 344 | 491 / 526 | 193 / 230 | 1553 / 1622 |
| segnext-mscan-l-ade20k | 1024x2048 | 43.3 ms | 63.6 ms | 32.3 ms | 20.8 ms | 34.9 s | 82.2 s | 328 / 430 | 532 / 578 | 279 / 312 | 1634 / 1694 |
| segnext-mscan-s-ade20k | 1024x2048 | 18.9 ms | 24.9 ms | 18.0 ms | 8.12 ms | 17.2 s | 56.6 s | 260 / 322 | 465 / 482 | 167 / 206 | 1493 / 1544 |
| segnext-mscan-t-ade20k | 1024x2048 | 16.2 ms | 16.6 ms | 16.0 ms | 5.82 ms | 19.1 s | 59.6 s | 242 / 280 | 446 / 480 | 118 / 166 | 1476 / 1498 |
| ben2 | 1080x1920 | 109 ms | 103 ms | 58.2 ms | 54.2 ms | 70.8 s | 140 s | 1177 / 1830 | 813 / 916 | 693 / 1032 | 1280 / 1326 |
| birefnet | 1080x1920 | 119 ms | 138 ms | 87.8 ms | 81.8 ms | 93.8 s | 201 s | 1010 / 1284 | 1874 / 1932 | 1077 / 1294 | 1753 / 1814 |
| birefnet-lite | 1080x1920 | 51.5 ms | 50.2 ms | 49.0 ms | 35.5 ms | 75.1 s | 156 s | 582 / 780 | 1469 / 1552 | 608 / 846 | 874 / 934 |
| inspyrenet | 1080x1920 | 107 ms | 85.8 ms | 51.1 ms | 47.1 ms | 70.8 s | 133 s | 1159 / 1876 | 913 / 1018 | 1077 / 1524 | 1181 / 1252 |
| inspyrenet-fast | 1080x1920 | 38.5 ms | 17.7 ms | 6.99 ms | 11.0 ms | 76.6 s | 138 s | 369 / 498 | 345 / 376 | 370 / 478 | 561 / 600 |
| isnet | 1080x1920 | 17.6 ms | 13.1 ms | 6.70 ms | 8.91 ms | 33.8 s | 34.4 s | 500 / 522 | 350 / 400 | 241 / 334 | 404 / 436 |
| isnet-general-use | 1080x1920 | 17.6 ms | 13.1 ms | 6.66 ms | 8.91 ms | 33.9 s | 32.3 s | 500 / 522 | 350 / 400 | 241 / 334 | 404 / 436 |
| matanyone | 1080x1920 | 845 ms | 635 ms | fails: unsupported: the portable matanyone path is a stateful video pipeline (memory bank updated per frame, inference_core) and exposes no single exportable module (BackendUnavailableError) | 459 ms | 35.9 s | – | 2083 / 2712 | 1363 / 3452 | 1421 / 1564 | – |
| matanyone | 100x288x512 | 1721 ms | – | 1476 ms, fp32 engine (frame and key encoder with eager video memory and alpha decoder, 100 frames) | – | – | 15.8 s | 414 / 496 | – | – | 474 / 542 |
| rmbg-2.0 | 1080x1920 | 119 ms | 110 ms | 88.1 ms | 82.0 ms | 82.9 s | 219 s | 1010 / 1284 | 1874 / 1932 | 1077 / 1294 | 1723 / 1784 |
| u2net | 1080x1920 | 8.67 ms | 9.09 ms | 3.07 ms | 4.43 ms | – | 36.0 s | 240 / 278 | 221 / 258 | 160 / 236 | 335 / 390 |
| u2net-human-seg | 1080x1920 | 8.77 ms | 6.18 ms | 3.08 ms | 4.43 ms | – | 34.7 s | 240 / 278 | 193 / 234 | 160 / 236 | 335 / 390 |
| u2netp | 1080x1920 | 8.47 ms | 5.73 ms | 1.87 ms | 2.50 ms | – | 26.1 s | 139 / 178 | 129 / 144 | 72 / 130 | 206 / 236 |
| vitmatte-b | 1080x1920 | 178 ms | 157 ms | 108 ms | 75.3 ms | 32.6 s | 48.8 s | 715 / 1240 | 1166 / 1472 | 731 / 1054 | 1233 / 1262 |
| vitmatte-s | 1080x1920 | 98.2 ms | 81.9 ms | 54.6 ms | 47.2 ms | 31.5 s | 51.3 s | 564 / 898 | 1025 / 1284 | 595 / 868 | 876 / 920 |
| anyline | 1024x1024 | 21.0 ms | 11.6 ms | 12.9 ms (full line map only; memory estimated) | 7.02 ms | 40.0 s | 29.6 s | 362 / 384 | 306 / 346 | 139 / 196 | 528 / 542 |
| anyline | 1080x1920 | 45.2 ms | 24.6 ms | 23.8 ms (full line map only; memory estimated) | 13.6 ms | – | – | 648 / 702 | 511 / 832 | 252 / 312 | unknown |
| hed | 1024x1024 | 5.97 ms | 4.81 ms | 2.57 ms | 3.14 ms | 9.37 s | 11.6 s | 121 / 166 | 137 / 166 | 108 / 134 | 170 / 178 |
| hed | 1080x1920 | 11.0 ms | 8.25 ms | 4.96 ms | 5.22 ms | 11.7 s | 13.9 s | 194 / 250 | 197 / 224 | 170 / 224 | 259 / 280 |
| lineart | 1024x1024 | 9.93 ms | 6.49 ms | 4.80 ms | 5.25 ms | 9.92 s | 10.3 s | 129 / 164 | 117 / 164 | 94 / 146 | 150 / 176 |
| lineart | 1080x1920 | 18.3 ms | 10.9 ms | 9.35 ms | 9.19 ms | 12.5 s | 11.6 s | 222 / 284 | 178 / 184 | 160 / 224 | 238 / 256 |
| lineart-anime | 1024x1024 | 3.83 ms | 2.80 ms | 1.54 ms | 2.62 ms | 10.3 s | 13.4 s | 162 / 210 | 180 / 206 | 162 / 182 | 304 / 314 |
| lineart-anime | 1080x1920 | 7.12 ms | 4.92 ms | 3.74 ms | 4.71 ms | 22.1 s | 16.6 s | 218 / 256 | 229 / 252 | 218 / 284 | 379 / 402 |
| lineart-coarse | 1024x1024 | 9.92 ms | 6.49 ms | 4.80 ms | 5.29 ms | 9.66 s | 10.5 s | 129 / 164 | 117 / 164 | 94 / 146 | 150 / 176 |
| lineart-coarse | 1080x1920 | 18.3 ms | 10.8 ms | 9.34 ms | 9.20 ms | 12.9 s | 11.2 s | 222 / 284 | 178 / 184 | 160 / 224 | 238 / 256 |
| mlsd | 1024x1024 | 7.65 ms | 4.61 ms | 5.75 ms, fp32 engine (standalone CNN with eager resize and line decoding) | 6.66 ms | 11.4 s | – | 76 / 112 | 101 / 130 | 77 / 114 | 295 / 310 |
| mlsd | 1080x1920 | 8.51 ms | 5.18 ms | 8.56 ms, fp32 engine (standalone CNN with eager resize, line decoding and drawing) | 6.69 ms | 12.2 s | 17.8 s | 133 / 208 | 159 / 208 | 134 / 208 | 320 / 322 |
| pidinet | 1024x1024 | 6.55 ms | 5.66 ms | 4.50 ms | 4.86 ms | 12.4 s | 20.4 s | 187 / 222 | 166 / 190 | 147 / 180 | 187 / 200 |
| pidinet | 1080x1920 | 13.0 ms | 10.6 ms | 9.04 ms | 8.78 ms | 16.1 s | 22.6 s | 331 / 388 | 216 / 246 | 259 / 302 | 307 / 312 |
| teed | 1024x1024 | 2.47 ms | 1.10 ms | 0.799 ms | 1.21 ms | 9.06 s | 12.5 s | 68 / 88 | 71 / 104 | 32 / 46 | 106 / 120 |
| teed | 1080x1920 | 3.95 ms | 1.58 ms | 1.95 ms | 1.26 ms | 13.7 s | 13.7 s | 122 / 146 | 103 / 146 | 59 / 84 | 180 / 186 |
| clipseg | 1024x1024 | 4.59 ms | 3.22 ms | 1.76 ms (segmentation network on a normalized 352x352 image and precomputed text embedding only) | 2.82 ms | – | – | 333 / 364 | 353 / 382 | 341 / 412 | unknown |
| edgetam | 1024x1024 | 9.39 ms | 6.16 ms | 2.27 ms (image encoder only) | 7.22 ms | 16.9 s | 43.6 s | 123 / 164 | 139 / 162 | 123 / 150 | 165 / 190 |
| efficientvit-sam-l0 | 1024x1024 | 11.1 ms | 6.44 ms | 5.56 ms, fp32 engine (image encoder only) | 4.48 ms | 25.2 s | 19.9 s | 158 / 190 | 188 / 228 | 168 / 272 | 404 / 428 |
| efficientvit-sam-l1 | 1024x1024 | 14.4 ms | 11.3 ms | 7.30 ms, fp32 engine (image encoder only) | 5.18 ms | 24.8 s | 22.0 s | 183 / 234 | 212 / 252 | 202 / 254 | 517 / 578 |
| efficientvit-sam-l2 | 1024x1024 | 17.8 ms | 10.8 ms | 9.65 ms, fp32 engine (image encoder only) | 6.03 ms | 26.1 s | 24.1 s | 209 / 240 | 238 / 278 | 226 / 326 | 633 / 690 |
| efficientvit-sam-xl0 | 1024x1024 | 19.0 ms | 14.2 ms | 22.7 ms, fp32 engine (image encoder only) | 9.75 ms | 24.0 s | 29.8 s | 433 / 506 | 397 / 424 | 401 / 492 | 1288 / 1328 |
| efficientvit-sam-xl1 | 1024x1024 | 28.9 ms | 22.9 ms | 38.4 ms, fp32 engine (image encoder only) | 15.3 ms | 26.7 s | 36.6 s | 586 / 676 | 562 / 616 | 569 / 686 | 1894 / 1960 |
| insid3-vitl16 | 1024x1024 | 255 ms | 235 ms | 64.1 ms (image encoder only) | 141 ms | 17.2 s | 42.1 s | 986 / 1228 | 985 / 1206 | 986 / 1778 | 1339 / 1508 |
| mobile-sam | 1024x1024 | 10.5 ms | 6.22 ms | 4.99 ms (image encoder only) | 7.07 ms | 25.5 s | 60.9 s | 171 / 190 | 203 / 232 | 203 / 314 | 219 / 252 |
| sam-hq-vit-b | 1024x1024 | 46.2 ms | 39.4 ms | 28.0 ms (image encoder only) | 24.4 ms | 32.8 s | 39.0 s | 374 / 516 | 372 / 422 | 356 / 456 | 609 / 642 |
| sam-hq-vit-h | 1024x1024 | 209 ms | 187 ms | 125 ms (image encoder only) | 125 ms | 42.3 s | 69.1 s | 1469 / 1746 | 1476 / 1526 | 1474 / 1700 | 2790 / 2818 |
| sam-hq-vit-l | 1024x1024 | 112 ms | 97.0 ms | 68.3 ms (image encoder only) | 59.3 ms | 32.9 s | 53.3 s | 819 / 1074 | 822 / 902 | 794 / 894 | 1482 / 1538 |
| sam-vit-b | 1024x1024 | 44.1 ms | 40.9 ms | 27.3 ms (image encoder only) | 22.2 ms | 14.5 s | 36.4 s | 364 / 482 | 362 / 400 | 343 / 378 | 545 / 582 |
| sam-vit-h | 1024x1024 | 207 ms | 188 ms | 124 ms (image encoder only) | 122 ms | 42.6 s | 69.7 s | 1453 / 1692 | 1436 / 1484 | 1458 / 1686 | 2744 / 2784 |
| sam-vit-l | 1024x1024 | 110 ms | 97.2 ms | 67.5 ms (image encoder only) | 56.9 ms | 32.9 s | 53.4 s | 806 / 980 | 793 / 862 | 781 / 860 | 1453 / 1520 |
| sam2.1-hiera-base-plus | 1024x1024 | 31.1 ms | 26.4 ms | 16.7 ms (image encoder only) | 17.1 ms | 28.3 s | 43.7 s | 403 / 558 | 365 / 404 | 365 / 404 | 588 / 620 |
| sam2.1-hiera-large | 1024x1024 | 67.4 ms | 59.5 ms | 38.1 ms (image encoder only) | 38.0 ms | 38.9 s | 55.3 s | 733 / 948 | 678 / 748 | 685 / 710 | 1212 / 1232 |
| sam2.1-hiera-small | 1024x1024 | 17.9 ms | 14.9 ms | 9.93 ms (image encoder only) | 11.0 ms | 24.5 s | 40.2 s | 307 / 422 | 283 / 326 | 277 / 334 | 429 / 452 |
| sam2.1-hiera-tiny | 1024x1024 | 15.8 ms | 14.2 ms | 8.56 ms (image encoder only) | 9.69 ms | 13.4 s | 34.1 s | 293 / 410 | 270 / 322 | 263 / 322 | 414 / 446 |
| sam3 | 1024x1024 | 172 ms | 167 ms | 89.5 ms (image encoder only) | 98.7 ms | 66.6 s | 54.2 s | 1849 / 2030 | 1863 / 1944 | 1896 / 2014 | 2926 / 2944 |
| sam3.1 | 1024x1024 | 166 ms | 158 ms | 90.2 ms (image encoder only) | 93.7 ms | 39.1 s | 119 s | 1822 / 1924 | 1863 / 1924 | 1796 / 1842 | 1142 / 1144 |
| cellpose-sam | 383x512 | 170 ms | 144 ms | fails: unsupported: torch.export stops at a data-dependent tensor comparison (DataDependentOutputException: aten.equal.default) in the network graph | 102 ms | 199 s | – | 801 / 922 | 803 / 832 | 735 / 792 | – |
| cellpose-sam | 2048x2048 | 2519 ms | 2319 ms | 55.4 ms (one batch of 256x256 tiles only) | 1454 ms | 500 s | 39.1 s | 1424 / 1922 | 1443 / 1572 | 1418 / 1820 | 1372 / 1384 |
| deepforest-bird | 800x1344 | 21.7 ms | 14.0 ms | 6.95 ms (network only, before box decoding and NMS) | 9.75 ms | 14.6 s | 23.5 s | 224 / 328 | 163 / 250 | 174 / 220 | 174 / 194 |
| deepforest-tree | 800x1344 | 22.2 ms | 14.3 ms | 6.99 ms (network only, before box decoding and NMS) | 10.2 ms | 16.0 s | 23.4 s | 224 / 328 | 163 / 250 | 174 / 220 | 174 / 194 |
| deim-l-coco | 800x1344 | 16.7 ms | 7.99 ms | 3.39 ms | 4.55 ms | 49.8 s | 58.1 s | 158 / 192 | 175 / 198 | 146 / 194 | 229 / 266 |
| deim-m-coco | 800x1344 | 14.0 ms | 6.73 ms | 2.54 ms | 3.48 ms | 39.1 s | 58.2 s | 130 / 156 | 149 / 166 | 124 / 152 | 204 / 232 |
| deim-n-coco | 800x1344 | 10.5 ms | 5.44 ms | 1.10 ms | 1.78 ms | 28.0 s | 65.6 s | 92 / 124 | 101 / 118 | 62 / 98 | 104 / 128 |
| deim-s-coco | 800x1344 | 11.5 ms | 5.63 ms | 1.68 ms | 2.44 ms | 31.3 s | 57.5 s | 108 / 138 | 131 / 152 | 105 / 130 | 163 / 176 |
| deim-x-coco | 800x1344 | 19.1 ms | 11.0 ms | 5.10 ms | 6.85 ms | 48.8 s | 66.5 s | 232 / 260 | 245 / 284 | 216 / 280 | 352 / 394 |
| detr-r101-coco | 800x1344 | 18.6 ms | 14.7 ms | 6.60 ms | 8.76 ms | 17.7 s | 35.0 s | 320 / 376 | 272 / 330 | 251 / 326 | 377 / 440 |
| detr-r50-coco | 800x1344 | 12.3 ms | 9.27 ms | 4.40 ms | 7.00 ms | 21.7 s | 33.4 s | 283 / 340 | 233 / 292 | 214 / 290 | 318 / 350 |
| dfine-l-coco | 800x1344 | 16.8 ms | 7.91 ms | 3.19 ms | 4.54 ms | 45.7 s | 58.7 s | 158 / 192 | 175 / 198 | 146 / 194 | 219 / 256 |
| dfine-m-coco | 800x1344 | 13.9 ms | 6.79 ms | 2.49 ms | 3.47 ms | 36.4 s | 54.6 s | 130 / 156 | 149 / 166 | 124 / 152 | 204 / 232 |
| dfine-n-coco | 800x1344 | 10.6 ms | 5.43 ms | 1.08 ms | 1.78 ms | 26.7 s | 64.4 s | 92 / 124 | 101 / 118 | 62 / 98 | 104 / 128 |
| dfine-s-coco | 800x1344 | 11.7 ms | 5.63 ms | 1.65 ms | 2.44 ms | 31.2 s | 51.4 s | 108 / 138 | 131 / 152 | 105 / 130 | 147 / 160 |
| dfine-x-coco | 800x1344 | 19.0 ms | 11.0 ms | 5.64 ms | 6.83 ms | 47.7 s | 107 s | 232 / 260 | 245 / 284 | 216 / 280 | 342 / 374 |
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 21.9 ms | 18.9 ms | 5.35 ms (backbone + FPN only) | 13.3 ms | 26.0 s | 15.6 s | 347 / 428 | 413 / 438 | 346 / 392 | 439 / 494 |
| grounding-dino-base | 800x1344 | 118 ms | 131 ms | 159 ms, fp32 engine (fixed 80-class text prompt) | 94.3 ms | 98.4 s | 130 s | 1009 / 1122 | 2669 / 2800 | 1009 / 1122 | 1153 / 1160 |
| grounding-dino-base | 320x320 | – | – | 17.6 ms, fp32 engine (fixed 80-class text prompt) | – | – | 119 s | – | – | – | 609 / 628 |
| grounding-dino-tiny | 800x1344 | 95.1 ms | 111 ms | 116 ms, fp32 engine (fixed 80-class text prompt) | 72.1 ms | 72.5 s | 104 s | 865 / 926 | 2550 / 2664 | 865 / 926 | 883 / 888 |
| grounding-dino-tiny | 320x320 | 60.4 ms | – | 13.6 ms, fp32 engine (network with fixed COCO prompts, standalone build) | 46.8 ms | – | – | 739 / 786 | – | 739 / 786 | 387 / 406 |
| llmdet-base | 800x1344 | 126 ms | 98.7 ms | 95.0 ms | 103 ms | 145 s | 166 s | 1113 / 1564 | 1304 / 1344 | 1113 / 1564 | 1339 / 1372 |
| llmdet-large | 800x1344 | 415 ms | 358 ms | 376 ms | 308 ms | 174 s | 183 s | 1996 / 2230 | 3285 / 3488 | 1996 / 2168 | 2915 / 2964 |
| llmdet-tiny | 800x1344 | 103 ms | 80.1 ms | 82.4 ms | 80.5 ms | 151 s | 164 s | 994 / 1324 | 1186 / 1226 | 994 / 1324 | 1113 / 1166 |
| lw-detr-large-coco | 800x1344 | 10.2 ms | 5.62 ms | 3.45 ms | 5.63 ms | 29.6 s | 56.0 s | 213 / 252 | 195 / 208 | 201 / 278 | 270 / 296 |
| lw-detr-medium-coco | 800x1344 | 8.90 ms | 3.74 ms | 2.30 ms | 3.82 ms | 22.4 s | 63.3 s | 137 / 150 | 147 / 174 | 137 / 192 | 185 / 212 |
| lw-detr-small-coco | 800x1344 | 8.85 ms | 3.63 ms | 1.36 ms | 2.80 ms | 23.0 s | 63.1 s | 100 / 132 | 116 / 134 | 104 / 154 | 121 / 130 |
| lw-detr-tiny-coco | 800x1344 | 7.44 ms | 2.98 ms | 0.999 ms | 2.20 ms | 21.6 s | 60.3 s | 95 / 120 | 112 / 130 | 100 / 144 | 116 / 128 |
| lw-detr-xlarge-coco | 800x1344 | 12.1 ms | 10.7 ms | 6.58 ms | 9.47 ms | 30.5 s | 57.5 s | 360 / 388 | 339 / 358 | 349 / 412 | 544 / 566 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 23.5 ms | 21.5 ms | 5.34 ms (backbone + FPN only) | 14.9 ms | 29.3 s | 18.3 s | 357 / 428 | 333 / 358 | 357 / 412 | 444 / 496 |
| mm-grounding-dino-base | 800x1344 | 125 ms | 132 ms | 158 ms, fp32 engine (fixed 80-class text prompt) | 103 ms | 105 s | 125 s | 1113 / 1564 | 2669 / 2800 | 1113 / 1564 | 1153 / 1160 |
| mm-grounding-dino-base | 320x320 | – | – | 17.7 ms, fp32 engine (fixed 80-class text prompt) | – | – | 134 s | – | – | – | 641 / 662 |
| mm-grounding-dino-large | 800x1344 | 452 ms | 359 ms | 378 ms | 343 ms | 175 s | 185 s | 2508 / 3624 | 3285 / 3488 | 2508 / 3624 | 2915 / 2964 |
| mm-grounding-dino-tiny | 800x1344 | 95.1 ms | 111 ms | 116 ms, fp32 engine (fixed 80-class text prompt) | 72.1 ms | 71.2 s | 104 s | 866 / 928 | 2555 / 2666 | 866 / 928 | 883 / 890 |
| mm-grounding-dino-tiny | 320x320 | 60.6 ms | – | 13.8 ms, fp32 engine (network with fixed COCO prompts, standalone build) | 46.9 ms | – | – | 741 / 788 | – | 741 / 788 | 387 / 408 |
| owlv2-b16 | 800x1344 | 30.9 ms | 28.5 ms | 18.4 ms | 23.8 ms | 10.6 s | 25.9 s | 429 / 490 | 487 / 530 | 427 / 488 | 655 / 726 |
| owlv2-l14 | 800x1344 | 156 ms | 141 ms | 95.9 ms | 110 ms | 12.4 s | 33.8 s | 1037 / 1182 | 1190 / 1242 | 1037 / 1170 | 1786 / 1820 |
| rf-detr-l-coco | 800x1344 | 10.3 ms | 5.32 ms | 2.87 ms | 4.85 ms | 28.7 s | 65.7 s | 150 / 170 | 164 / 182 | 150 / 198 | 203 / 222 |
| rf-detr-m-coco | 800x1344 | 10.5 ms | 4.92 ms | 2.10 ms | 3.46 ms | 27.8 s | 55.3 s | 137 / 164 | 156 / 166 | 137 / 168 | 194 / 216 |
| rf-detr-n-coco | 800x1344 | 9.34 ms | 4.58 ms | 1.15 ms | 2.08 ms | 25.8 s | 60.1 s | 117 / 128 | 141 / 156 | 117 / 154 | 179 / 208 |
| rf-detr-s-coco | 800x1344 | 9.85 ms | 4.56 ms | 1.83 ms | 2.96 ms | 24.4 s | 52.5 s | 129 / 158 | 150 / 162 | 129 / 162 | 188 / 214 |
| rf-detr-seg-2xl-coco | 800x1344 | 19.7 ms | 16.9 ms | 8.62 ms | 15.5 ms | 44.6 s | 69.2 s | 210 / 380 | 245 / 308 | 210 / 400 | 334 / 366 |
| rf-detr-seg-l-coco | 800x1344 | 13.6 ms | 7.08 ms | 3.30 ms | 6.17 ms | 31.5 s | 68.5 s | 151 / 174 | 190 / 208 | 151 / 178 | 218 / 234 |
| rf-detr-seg-m-coco | 800x1344 | 13.2 ms | 6.86 ms | 2.50 ms | 5.01 ms | 32.1 s | 72.4 s | 143 / 166 | 172 / 194 | 142 / 190 | 208 / 228 |
| rf-detr-seg-n-coco | 800x1344 | 11.4 ms | 6.59 ms | 1.52 ms | 3.40 ms | 31.2 s | 54.0 s | 126 / 154 | 158 / 166 | 126 / 158 | 189 / 218 |
| rf-detr-seg-s-coco | 800x1344 | 11.4 ms | 6.55 ms | 2.00 ms | 3.96 ms | 29.8 s | 63.6 s | 133 / 164 | 162 / 190 | 133 / 170 | 197 / 224 |
| rf-detr-seg-xl-coco | 800x1344 | 16.5 ms | 10.8 ms | 5.20 ms | 9.85 ms | 35.3 s | 92.5 s | 178 / 234 | 212 / 246 | 178 / 236 | 302 / 326 |
| rtdetrv2-l-coco | 800x1344 | 12.8 ms | 7.29 ms | 3.32 ms | 4.55 ms | 41.6 s | 48.3 s | 171 / 196 | 204 / 238 | 185 / 224 | 255 / 286 |
| rtdetrv2-m-coco | 800x1344 | 10.1 ms | 5.35 ms | 2.42 ms | 3.23 ms | 31.5 s | 43.7 s | 149 / 184 | 177 / 206 | 154 / 210 | 199 / 222 |
| rtdetrv2-ms-coco | 800x1344 | 9.97 ms | 5.82 ms | 2.62 ms | 3.77 ms | 28.3 s | 44.2 s | 161 / 182 | 193 / 220 | 162 / 212 | 244 / 288 |
| rtdetrv2-s-coco | 800x1344 | 8.38 ms | 4.22 ms | 1.81 ms | 2.58 ms | 37.0 s | 42.2 s | 127 / 162 | 152 / 182 | 128 / 184 | 187 / 218 |
| rtdetrv2-x-coco | 800x1344 | 15.2 ms | 10.9 ms | 5.23 ms | 6.78 ms | 44.2 s | 54.6 s | 249 / 278 | 269 / 296 | 252 / 320 | 381 / 430 |
| rtdetrv4-l-coco | 800x1344 | 17.3 ms | 7.98 ms | 3.92 ms | 4.56 ms | 56.2 s | 97.8 s | 158 / 192 | 178 / 198 | 146 / 194 | 209 / 236 |
| rtdetrv4-m-coco | 800x1344 | 14.1 ms | 6.62 ms | 2.94 ms | 3.49 ms | 49.0 s | 82.2 s | 130 / 156 | 152 / 186 | 124 / 152 | 197 / 234 |
| rtdetrv4-s-coco | 800x1344 | 11.5 ms | 5.52 ms | 2.06 ms | 2.46 ms | 44.6 s | 69.6 s | 108 / 136 | 134 / 152 | 105 / 130 | 151 / 174 |
| rtdetrv4-x-coco | 800x1344 | 19.0 ms | 11.0 ms | 5.69 ms | 6.85 ms | 58.7 s | 103 s | 232 / 260 | 248 / 284 | 216 / 280 | 342 / 374 |
| rtmdet-l-coco | 800x1344 | 9.55 ms | 10.6 ms | 3.59 ms | 4.82 ms | 17.2 s | 25.0 s | 173 / 224 | 178 / 226 | 158 / 302 | 283 / 318 |
| rtmdet-m-coco | 800x1344 | 7.67 ms | 4.78 ms | 2.39 ms | 3.73 ms | 15.7 s | 22.4 s | 93 / 112 | 115 / 130 | 78 / 172 | 156 / 212 |
| rtmdet-m-person | 800x1344 | 7.29 ms | 4.44 ms | 2.38 ms | 3.38 ms | 15.5 s | 24.8 s | 93 / 112 | 115 / 128 | 78 / 172 | 153 / 190 |
| rtmdet-nano-person | 800x1344 | 7.45 ms | 4.23 ms | 0.769 ms | 1.42 ms | 16.3 s | 22.6 s | 9 / 22 | 48 / 64 | 9 / 44 | 49 / 58 |
| rtmdet-s-coco | 800x1344 | 6.08 ms | 3.56 ms | 1.19 ms | 2.22 ms | 14.3 s | 20.1 s | 49 / 80 | 76 / 98 | 39 / 112 | 93 / 130 |
| rtmdet-tiny-coco | 800x1344 | 5.87 ms | 3.43 ms | 0.962 ms | 2.12 ms | 13.7 s | 19.3 s | 36 / 50 | 64 / 94 | 29 / 80 | 80 / 122 |
| rtmdet-x-coco | 800x1344 | 12.8 ms | 11.8 ms | 6.17 ms | 7.90 ms | 18.6 s | 27.8 s | 258 / 288 | 271 / 292 | 237 / 300 | 471 / 504 |
| tatr-detection | 800x1344 | 2.87 ms | 4.05 ms | 1.14 ms (network at 476x800 only, no resize or object decoding) | 1.74 ms | 14.9 s | 27.1 s | 109 / 170 | 150 / 176 | 99 / 146 | 86 / 104 |
| tatr-structure | 800x1344 | 4.00 ms | 4.26 ms | 1.63 ms (network at 595x1000 only, no resize or object decoding) | 2.48 ms | 15.1 s | 27.2 s | 117 / 194 | 166 / 218 | 104 / 154 | 101 / 116 |
| tatr-structure-v1.1 | 800x1344 | 3.99 ms | 4.23 ms | 1.63 ms (network at 595x1000 only, no resize or object decoding) | 2.48 ms | 15.2 s | 27.2 s | 117 / 194 | 166 / 218 | 104 / 154 | 101 / 116 |
| yolox-l | 800x1344 | 7.91 ms | 6.15 ms | 3.10 ms | 4.34 ms | 15.3 s | 21.2 s | 157 / 184 | 173 / 208 | 142 / 250 | 279 / 324 |
| yolox-m | 800x1344 | 6.16 ms | 3.70 ms | 2.03 ms | 2.99 ms | 13.4 s | 20.1 s | 88 / 112 | 111 / 132 | 79 / 176 | 152 / 194 |
| yolox-s | 800x1344 | 5.38 ms | 2.95 ms | 1.02 ms | 1.96 ms | 12.7 s | 17.2 s | 51 / 80 | 74 / 96 | 44 / 108 | 86 / 126 |
| yolox-tiny | 800x1344 | 5.29 ms | 2.87 ms | 0.561 ms | 1.47 ms | 13.1 s | 23.7 s | 24 / 50 | 58 / 94 | 25 / 80 | 62 / 90 |
| yolox-x | 800x1344 | 11.3 ms | 11.3 ms | 5.28 ms | 7.22 ms | 15.8 s | 24.1 s | 250 / 288 | 265 / 296 | 243 / 286 | 432 / 478 |
| parseq | 32x128 | 8.12 ms | 8.80 ms | 1.67 ms | 2.52 ms | 19.9 s | 114 s | 84 / 90 | 111 / 118 | 84 / 126 | 148 / 168 |
| parseq-tiny | 32x128 | 7.69 ms | 1.54 ms | 1.67 ms | 1.56 ms | 18.0 s | 102 s | 46 / 66 | 76 / 94 | 46 / 100 | 82 / 90 |
| ppocrv5-mobile | 1080x1920 | 102 ms | 115 ms | 2.68 ms (text detector only) | 33.8 ms | 75.0 s | 156 s | 303 / 526 | 292 / 448 | 233 / 292 | 241 / 268 |
| ppocrv5-server | 1080x1920 | 241 ms | 277 ms | 25.1 ms (text detector only) | 85.2 ms | 105 s | 40.6 s | 617 / 1004 | 958 / 1132 | 474 / 654 | 1131 / 1146 |
| ppocrv6-medium | 1080x1920 | 215 ms | 230 ms | 17.4 ms (text detector only) | 70.7 ms | 42.0 s | 66.3 s | 665 / 958 | 2876 / 2904 | 351 / 402 | 505 / 526 |
| ppocrv6-small | 1080x1920 | 78.6 ms | 143 ms | 4.49 ms (text detector only) | 32.0 ms | 46.8 s | 54.2 s | 295 / 584 | 1377 / 1394 | 172 / 216 | 224 / 270 |
| ppocrv6-tiny | 1080x1920 | 40.9 ms | 55.0 ms | 2.00 ms (text detector only) | 17.6 ms | 50.2 s | 46.1 s | 263 / 336 | 703 / 718 | 129 / 146 | 228 / 298 |
| dwpose-l | 1080x1920 | 7.66 ms | 5.75 ms | 3.33 ms (network on person crops only) | 4.50 ms | 14.8 s | 20.0 s | 206 / 278 | 197 / 216 | 189 / 262 | 277 / 294 |
| dwpose-l-384 | 1080x1920 | 16.2 ms | 11.9 ms | 7.46 ms (network on person crops only) | 9.23 ms | 14.9 s | 20.6 s | 303 / 432 | 253 / 296 | 265 / 362 | 347 / 370 |
| dwpose-m | 1080x1920 | 5.73 ms | 3.80 ms | 2.13 ms (network on person crops only) | 3.32 ms | 12.9 s | 18.9 s | 164 / 216 | 156 / 174 | 155 / 208 | 203 / 228 |
| dwpose-s | 1080x1920 | 4.89 ms | 2.27 ms | 1.17 ms (network on person crops only) | 2.03 ms | 11.8 s | 16.7 s | 130 / 156 | 135 / 150 | 112 / 202 | 149 / 170 |
| dwpose-t | 1080x1920 | 4.46 ms | 3.63 ms | 0.940 ms (network on person crops only) | 1.92 ms | 17.4 s | 16.1 s | 113 / 148 | 129 / 148 | 107 / 144 | 136 / 160 |
| gem-x-body | 360x640 | 292 ms | 78.5 ms | 37.8 ms (network on person crops only) | 45.2 ms | 29.0 s | 69.6 s | 3664 / 3808 | 1968 / 2006 | 2095 / 2192 | 3728 / 3774 |
| gem-x-body | 1080x1920 | 868 ms | 226 ms | 59.3 ms (network on person crops only) | 120 ms | 37.1 s | 61.6 s | 3792 / 4056 | 2023 / 2104 | 2222 / 2356 | 3783 / 3826 |
| hrnet-w32 | 1080x1920 | 20.3 ms | 9.94 ms | 5.18 ms (network on person crops only) | 8.45 ms | 21.1 s | 25.5 s | 195 / 238 | 178 / 214 | 162 / 234 | 216 / 254 |
| hrnet-w32-384 | 1080x1920 | 39.2 ms | 19.6 ms | 10.7 ms (network on person crops only) | 16.0 ms | 21.5 s | 26.3 s | 341 / 414 | 211 / 234 | 262 / 384 | 296 / 320 |
| hrnet-w48 | 1080x1920 | 32.0 ms | 21.2 ms | 9.46 ms (network on person crops only) | 13.2 ms | 21.3 s | 26.9 s | 262 / 302 | 245 / 282 | 227 / 274 | 346 / 388 |
| hrnet-w48-384 | 1080x1920 | 70.7 ms | 46.0 ms | 22.3 ms (network on person crops only) | 27.8 ms | 22.6 s | 28.3 s | 408 / 458 | 278 / 300 | 327 / 420 | 427 / 454 |
| mediapipe-face-landmarker | 256x256 | 2.88 ms | 2.54 ms | fails: unsupported: the ONNX export traces the 128x128 net input to a 1x1 feature map for a 2x2 kernel (RuntimeError: kernel size can't be greater than actual input size), so no engine can be built | – | 12.4 s | – | 7 / 52 | 38 / 94 | – | – |
| mediapipe-face-landmarker | 1080x1920 | 0.996 ms | 8.61 ms | 0.588 ms (network on person crops only) | – | 26.2 s | 46.3 s | 28 / 74 | 71 / 108 | – | 38 / 100 |
| mediapipe-hand-landmarker | 640x960 | 1.39 ms | 1.18 ms | fails: unsupported: torch.export of the generic tflite executor fails (Constant net.lifted_tensor_0 is mutated in the forward method), so no ONNX / engine can be built | – | 8.55 s | – | 17 / 34 | 50 / 134 | – | – |
| mediapipe-hand-landmarker | 1080x1920 | 1.42 ms | 4.89 ms | 0.263 ms (network on person crops only) | – | 23.8 s | 12.2 s | 33 / 38 | 117 / 130 | – | 108 / 138 |
| nlf-l | 360x640 | 54.4 ms | 69.5 ms | 28.2 ms (network on person crops only) | 13.6 ms | 22.8 s | 37.2 s | 650 / 746 | 686 / 724 | 304 / 342 | 1086 / 1118 |
| nlf-l | 1080x1920 | 151 ms | 138 ms | 32.7 ms (network on person crops only) | 35.1 ms | 15.0 s | 38.1 s | 772 / 986 | 724 / 764 | 412 / 482 | 732 / 776 |
| retinaface-mobilenet0.25 | 1080x1920 | 3.64 ms | 2.16 ms | 0.982 ms (network only) | 1.93 ms | 8.87 s | 53.5 s | 86 / 106 | 125 / 148 | 106 / 172 | 133 / 144 |
| retinaface-resnet50 | 1080x1920 | 23.6 ms | 16.5 ms | 9.10 ms (network only) | 11.1 ms | 9.56 s | 20.4 s | 413 / 454 | 374 / 444 | 386 / 474 | 451 / 462 |
| rf-detr-keypoint-preview | 1080x1920 | 15.6 ms | 7.82 ms | 4.28 ms (network on person crops only) | 8.01 ms | – | 67.2 s | 177 / 204 | 160 / 180 | 177 / 226 | 264 / 294 |
| rtmo-l | 1080x1920 | 10.0 ms | 7.07 ms | 2.90 ms (network on person crops only) | 5.78 ms | 18.9 s | 39.6 s | 211 / 242 | 192 / 224 | 182 / 220 | 277 / 306 |
| rtmo-m | 1080x1920 | 7.44 ms | 4.99 ms | 2.03 ms (network on person crops only) | 4.25 ms | 18.0 s | 39.4 s | 168 / 192 | 146 / 170 | 135 / 170 | 194 / 232 |
| rtmo-s | 1080x1920 | 6.72 ms | 6.74 ms | 1.21 ms (network on person crops only) | 2.84 ms | 21.1 s | 36.7 s | 142 / 176 | 121 / 136 | 106 / 140 | 133 / 164 |
| rtmo-t | 1080x1920 | 7.82 ms | 6.68 ms | 0.886 ms (network on person crops only) | 2.16 ms | 20.7 s | 36.8 s | 122 / 140 | 111 / 134 | 82 / 114 | 112 / 150 |
| rtmpose-l | 1080x1920 | 7.17 ms | 5.32 ms | 3.20 ms (network on person crops only) | 4.10 ms | 14.2 s | 19.4 s | 195 / 264 | 185 / 194 | 177 / 248 | 230 / 266 |
| rtmpose-l-384 | 1080x1920 | 14.9 ms | 10.7 ms | 7.08 ms (network on person crops only) | 8.09 ms | 15.0 s | 20.3 s | 292 / 414 | 242 / 274 | 253 / 368 | 297 / 322 |
| rtmpose-l-halpe26 | 1080x1920 | 7.17 ms | 5.34 ms | 3.20 ms (network on person crops only) | 4.10 ms | 14.3 s | 19.6 s | 196 / 264 | 186 / 194 | 178 / 248 | 231 / 266 |
| rtmpose-l-halpe26-384 | 1080x1920 | 14.9 ms | 10.6 ms | 7.08 ms (network on person crops only) | 8.11 ms | 15.1 s | 20.6 s | 293 / 414 | 243 / 276 | 254 / 370 | 299 / 322 |
| rtmpose-m | 1080x1920 | 5.68 ms | 3.42 ms | 2.02 ms (network on person crops only) | 2.97 ms | 12.7 s | 17.8 s | 155 / 212 | 147 / 172 | 115 / 216 | 157 / 176 |
| rtmpose-m-384 | 1080x1920 | 10.6 ms | 7.09 ms | 4.33 ms (network on person crops only) | 5.99 ms | 13.6 s | 18.6 s | 225 / 272 | 190 / 212 | 204 / 270 | 212 / 242 |
| rtmpose-m-ap10k | 1080x1920 | 6.34 ms | 4.54 ms | 2.57 ms (network on person crops only) | 3.76 ms | 13.0 s | 18.2 s | 171 / 230 | 176 / 192 | 160 / 224 | 172 / 188 |
| rtmpose-m-face6 | 1080x1920 | 6.65 ms | 4.79 ms | 2.67 ms (network on person crops only) | 4.01 ms | 12.8 s | 18.4 s | 179 / 234 | 182 / 192 | 167 / 240 | 216 / 240 |
| rtmpose-m-halpe26 | 1080x1920 | 5.68 ms | 3.44 ms | 2.02 ms (network on person crops only) | 3.00 ms | 12.9 s | 18.0 s | 156 / 212 | 148 / 172 | 115 / 218 | 160 / 180 |
| rtmpose-m-halpe26-384 | 1080x1920 | 10.5 ms | 7.12 ms | 4.34 ms (network on person crops only) | 6.07 ms | 13.7 s | 18.9 s | 226 / 272 | 190 / 212 | 204 / 290 | 212 / 238 |
| rtmpose-m-hand5 | 1080x1920 | 6.35 ms | 4.51 ms | 2.58 ms (network on person crops only) | 3.77 ms | 12.9 s | 18.3 s | 171 / 230 | 176 / 192 | 160 / 224 | 174 / 192 |
| rtmpose-s | 1080x1920 | 4.87 ms | 2.07 ms | 1.06 ms (network on person crops only) | 1.83 ms | 11.5 s | 16.5 s | 124 / 154 | 129 / 150 | 96 / 186 | 137 / 170 |
| rtmpose-s-face6 | 1080x1920 | 4.94 ms | 2.69 ms | 1.28 ms (network on person crops only) | 2.27 ms | 11.9 s | 16.9 s | 144 / 204 | 164 / 190 | 120 / 232 | 158 / 178 |
| rtmpose-s-halpe26 | 1080x1920 | 4.83 ms | 2.11 ms | 1.07 ms (network on person crops only) | 1.83 ms | 11.7 s | 16.6 s | 125 / 154 | 130 / 150 | 97 / 188 | 138 / 170 |
| rtmpose-t | 1080x1920 | 4.55 ms | 4.07 ms | 0.866 ms (network on person crops only) | 1.71 ms | 16.4 s | 15.9 s | 109 / 126 | 125 / 148 | 91 / 146 | 127 / 164 |
| rtmpose-t-face6 | 1080x1920 | 4.56 ms | 2.23 ms | 1.04 ms (network on person crops only) | 2.19 ms | 11.5 s | – | 130 / 160 | 159 / 168 | 113 / 196 | 83 / 106 |
| rtmpose-t-halpe26 | 1080x1920 | 4.53 ms | 1.94 ms | 0.871 ms (network on person crops only) | 1.71 ms | 13.5 s | 17.2 s | 110 / 126 | 125 / 128 | 92 / 146 | 128 / 164 |
| rtmpose-x-halpe26-384 | 1080x1920 | 26.4 ms | 21.1 ms | 13.3 ms (network on person crops only) | 15.7 ms | 17.4 s | 23.0 s | 374 / 524 | 262 / 298 | 317 / 462 | 430 / 456 |
| rtmw-l | 1080x1920 | 15.2 ms | 9.34 ms | 5.17 ms (network on person crops only) | 7.43 ms | 18.8 s | 24.9 s | 259 / 350 | 242 / 264 | 234 / 310 | 354 / 396 |
| rtmw-l-384 | 1080x1920 | 31.6 ms | 19.5 ms | 11.2 ms (network on person crops only) | 16.3 ms | 19.8 s | 26.8 s | 374 / 628 | 298 / 344 | 309 / 432 | 424 / 452 |
| rtmw-m | 1080x1920 | 10.9 ms | 6.23 ms | 3.34 ms (network on person crops only) | 5.42 ms | 18.7 s | 23.1 s | 182 / 252 | 183 / 202 | 183 / 256 | 231 / 256 |
| rtmw-x | 1080x1920 | 24.0 ms | 15.3 ms | 8.47 ms (network on person crops only) | 12.0 ms | 20.4 s | 27.0 s | 338 / 468 | 320 / 328 | 308 / 382 | 497 / 514 |
| rtmw-x-384 | 1080x1920 | 50.3 ms | 35.8 ms | 19.3 ms (network on person crops only) | 35.6 ms | 31.1 s | 29.8 s | 469 / 698 | 361 / 388 | 432 / 536 | 581 / 624 |
| sam-3d-body-dinov3-h | 512x512 | 891 ms | 329 ms (image encoder compiled; decoders eager) | 29.6 ms (image encoder on the body crop only; decoders, hand crops and MHR outside) | 163 ms | 21.5 s | 43.7 s | 3889 / 3954 | 2864 / 2896 | 2194 / 2264 | 4456 / 4486 |
| sapiens2-pose-0.4b | 335x500 | 126 ms | 103 ms | 61.5 ms (network on person crops only) | 59.5 ms | 31.8 s | 58.9 s | 1095 / 1324 | 1034 / 1082 | 955 / 1100 | 2005 / 2052 |
| sapiens2-pose-1b | 335x500 | 350 ms | 300 ms | 184 ms (network on person crops only) | 173 ms | 45.6 s | 123 s | 3230 / 3508 | 3168 / 3246 | 3091 / 3494 | 6246 / 6272 |
| vitpose-base | 1080x1920 | 17.4 ms | 16.4 ms | 8.88 ms (network on person crops only) | 11.2 ms | 10.5 s | 35.8 s | 305 / 376 | 597 / 622 | 278 / 352 | 473 / 516 |
| vitpose-base-simple | 1080x1920 | 17.6 ms | 16.0 ms | 9.36 ms (network on person crops only) | 11.5 ms | 11.8 s | 35.0 s | 320 / 402 | 590 / 622 | 300 / 350 | 499 / 550 |
| vitpose-plus-base | 1080x1920 | 17.4 ms | 16.4 ms | 8.87 ms (network on person crops only) | 11.2 ms | 10.6 s | 35.0 s | 305 / 376 | 597 / 622 | 278 / 352 | 473 / 516 |
| vitpose-plus-huge | 1080x1920 | 101 ms | 92.9 ms | 58.7 ms (network on person crops only) | 62.3 ms | 21.2 s | 47.3 s | 1384 / 1532 | 1641 / 1682 | 1350 / 1502 | 2595 / 2654 |
| vitpose-plus-large | 1080x1920 | 51.5 ms | 46.9 ms | 29.3 ms (network on person crops only) | 32.6 ms | 17.9 s | 39.0 s | 736 / 804 | 1014 / 1062 | 704 / 772 | 1312 / 1338 |
| vitpose-plus-small | 1080x1920 | 7.38 ms | 5.58 ms | 3.39 ms (network on person crops only) | 5.49 ms | – | – | 166 / 220 | 180 / 212 | 143 / 190 | unknown |
| yunet-n | 1080x1920 | 2.90 ms | 1.79 ms | 0.794 ms (network only) | 1.54 ms | 8.40 s | 12.1 s | 96 / 114 | 124 / 144 | 80 / 86 | 119 / 150 |
| yunet-s | 1080x1920 | 2.63 ms | 1.65 ms | 0.680 ms (network only) | 1.36 ms | 7.92 s | 13.4 s | 96 / 114 | 124 / 144 | 80 / 86 | 114 / 146 |
| bioclip | 224x224 | 3.17 ms | 2.47 ms | 1.13 ms (image to final tokens, no pooling) | 1.41 ms | 6.53 s | 23.7 s | 213 / 340 | 247 / 372 | 210 / 242 | 199 / 200 |
| bioclip-2 | 224x224 | 6.04 ms | 6.28 ms | 4.18 ms (image to final tokens, no pooling) | 6.11 ms | 9.01 s | 31.9 s | 623 / 724 | 659 / 756 | 623 / 660 | 622 / 642 |
| c-radio-v3-b | 224x224 | 3.04 ms | 7.33 ms | 1.19 ms | 1.36 ms | 8.29 s | 37.4 s | 217 / 246 | 278 / 306 | 214 / 248 | 427 / 454 |
| c-radio-v3-g | 224x224 | 14.6 ms | 25.5 ms | 10.3 ms | 10.7 ms | 16.5 s | 57.1 s | 2266 / 2308 | 2329 / 2368 | 2263 / 2310 | 4483 / 4530 |
| c-radio-v3-h | 224x224 | 8.90 ms | 18.1 ms | 6.62 ms | 7.43 ms | 14.7 s | 44.7 s | 1289 / 1308 | 1350 / 1386 | 1286 / 1308 | 2558 / 2586 |
| c-radio-v3-l | 224x224 | 5.53 ms | 11.8 ms | 3.06 ms | 3.28 ms | 11.3 s | 41.8 s | 648 / 686 | 710 / 746 | 645 / 706 | 1297 / 1350 |
| c-radio-v4-h | 224x224 | 8.91 ms | 17.9 ms | 6.64 ms | 7.40 ms | 12.9 s | 51.2 s | 1286 / 1308 | 1351 / 1388 | 1286 / 1308 | 2558 / 2586 |
| c-radio-v4-so400m | 224x224 | 6.22 ms | 14.2 ms | 3.75 ms | 4.14 ms | 11.5 s | 49.0 s | 861 / 906 | 927 / 966 | 861 / 908 | 1695 / 1740 |
| clip-b16-laion2b | 224x224 | 3.09 ms | 2.41 ms | 1.12 ms | 1.36 ms | 6.49 s | 24.3 s | 202 / 226 | 237 / 266 | 203 / 230 | 394 / 422 |
| clip-b16-openai | 224x224 | 3.35 ms | 2.39 ms | 1.11 ms | 1.36 ms | 6.37 s | 14.6 s | 204 / 226 | 237 / 266 | 203 / 250 | 394 / 422 |
| clip-h14-378-dfn5b | 224x224 | 11.4 ms | 11.8 ms | 7.85 ms | 8.24 ms | 13.6 s | 58.9 s | 1254 / 1288 | 1290 / 1328 | 1251 / 1312 | 2468 / 2510 |
| clip-h14-dfn5b | 224x224 | 11.4 ms | 11.5 ms | 7.76 ms | 8.54 ms | 13.0 s | 36.3 s | 1252 / 1268 | 1289 / 1310 | 1250 / 1292 | 2465 / 2490 |
| clip-h14-laion2b | 224x224 | 11.2 ms | 11.6 ms | 7.84 ms | 8.27 ms | 14.3 s | 40.6 s | 1249 / 1268 | 1289 / 1310 | 1250 / 1272 | 2467 / 2492 |
| clip-l14-336-openai | 224x224 | 6.16 ms | 6.36 ms | 4.25 ms | 4.76 ms | 10.7 s | 33.1 s | 625 / 646 | 658 / 686 | 622 / 668 | 1235 / 1264 |
| clip-l14-datacompxl | 224x224 | 5.99 ms | 6.24 ms | 4.19 ms | 4.76 ms | 10.5 s | 32.1 s | 621 / 666 | 658 / 686 | 622 / 670 | 1232 / 1282 |
| clip-l14-dfn2b | 224x224 | 6.16 ms | 6.16 ms | 4.14 ms | 4.76 ms | 11.4 s | 26.6 s | 623 / 666 | 658 / 686 | 622 / 690 | 1230 / 1280 |
| clip-l14-laion2b | 224x224 | 5.98 ms | 6.19 ms | 4.19 ms | 4.76 ms | 10.4 s | 32.0 s | 621 / 666 | 658 / 686 | 622 / 670 | 1232 / 1282 |
| clip-l14-openai | 224x224 | 6.16 ms | 6.17 ms | 4.14 ms | 4.76 ms | 10.2 s | 23.0 s | 623 / 666 | 658 / 686 | 622 / 690 | 1230 / 1280 |
| convnext_base.fb_in22k | 224x224 | 5.80 ms | 3.21 ms | 1.51 ms | 1.96 ms | 10.2 s | 29.9 s | 209 / 214 | 321 / 334 | 204 / 216 | 480 / 494 |
| convnext_large.fb_in22k | 224x224 | 5.82 ms | 3.34 ms | 2.50 ms | 3.23 ms | 9.87 s | 46.7 s | 420 / 430 | 639 / 650 | 413 / 434 | 983 / 1006 |
| convnext_small.fb_in22k | 224x224 | 5.92 ms | 3.36 ms | 1.16 ms | 1.79 ms | 9.51 s | 35.1 s | 134 / 150 | 210 / 230 | 130 / 150 | 277 / 292 |
| convnext_tiny.fb_in22k | 224x224 | 3.26 ms | 2.08 ms | 0.726 ms | 1.10 ms | 12.0 s | 33.9 s | 93 / 108 | 148 / 170 | 88 / 110 | 183 / 200 |
| dinov2-vitb14 | 224x224 | 2.92 ms | 2.20 ms | 1.30 ms | 1.59 ms | 9.52 s | 25.2 s | 205 / 226 | 240 / 266 | 215 / 240 | 367 / 384 |
| dinov2-vitb14-reg | 224x224 | 2.94 ms | 2.30 ms | 1.33 ms | 1.62 ms | 6.12 s | 29.2 s | 207 / 226 | 240 / 246 | 215 / 240 | 399 / 402 |
| dinov2-vitg14 | 224x224 | 18.9 ms | 18.3 ms | 12.0 ms | 12.5 ms | 19.0 s | 46.5 s | 2216 / 2230 | 2267 / 2290 | 2237 / 2400 | 4392 / 4410 |
| dinov2-vitg14-reg | 224x224 | 18.7 ms | 18.3 ms | 12.0 ms | 12.6 ms | 15.4 s | 56.9 s | 2217 / 2228 | 2267 / 2290 | 2237 / 2402 | 4400 / 4418 |
| dinov2-vitl14 | 224x224 | 6.13 ms | 6.03 ms | 4.25 ms | 4.71 ms | 13.2 s | 33.5 s | 622 / 644 | 661 / 666 | 629 / 680 | 1235 / 1262 |
| dinov2-vitl14-reg | 224x224 | 6.38 ms | 6.17 ms | 4.27 ms | 4.70 ms | 9.55 s | 42.0 s | 624 / 646 | 661 / 666 | 629 / 680 | 1237 / 1242 |
| dinov2-vits14 | 224x224 | 2.95 ms | 2.02 ms | 0.601 ms | 0.933 ms | 9.99 s | 22.9 s | 79 / 98 | 111 / 140 | 81 / 94 | 141 / 160 |
| dinov2-vits14-reg | 224x224 | 2.98 ms | 2.19 ms | 0.614 ms | 0.937 ms | 6.11 s | 32.1 s | 80 / 98 | 111 / 118 | 81 / 94 | 145 / 164 |
| dinov3-convnext-base | 224x224 | 5.71 ms | 3.41 ms | 1.45 ms | 2.19 ms | 11.4 s | 29.6 s | 208 / 232 | 241 / 252 | 174 / 214 | 400 / 430 |
| dinov3-convnext-large | 224x224 | 5.45 ms | 4.30 ms | 2.50 ms | 3.61 ms | 11.3 s | 30.0 s | 419 / 430 | 459 / 470 | 409 / 452 | 804 / 824 |
| dinov3-convnext-small | 224x224 | 5.42 ms | 3.41 ms | 1.17 ms | 1.98 ms | 10.6 s | 25.9 s | 134 / 150 | 165 / 188 | 100 / 132 | 232 / 252 |
| dinov3-convnext-tiny | 224x224 | 3.04 ms | 1.96 ms | 0.681 ms | 1.22 ms | 7.76 s | 22.8 s | 93 / 108 | 123 / 148 | 59 / 110 | 126 / 158 |
| dinov3-vitb16 | 224x224 | 4.76 ms | 2.85 ms | 1.14 ms | 1.35 ms | 16.4 s | 25.0 s | 200 / 206 | 236 / 244 | 167 / 194 | 393 / 480 |
| dinov3-vith16plus | 224x224 | 14.1 ms | 13.6 ms | 7.86 ms | 7.83 ms | 29.7 s | 99.2 s | 1646 / 1666 | 1699 / 1726 | 1643 / 1668 | 3280 / 3628 |
| dinov3-vitl16 | 224x224 | 10.2 ms | 6.88 ms | 2.98 ms | 3.12 ms | 25.9 s | 34.4 s | 616 / 626 | 655 / 666 | 615 / 640 | 1226 / 1418 |
| dinov3-vits16 | 224x224 | 5.19 ms | 3.24 ms | 0.564 ms | 0.863 ms | 13.2 s | 25.0 s | 76 / 84 | 109 / 124 | 45 / 50 | 107 / 120 |
| pe-core-b16-224 | 224x224 | 4.97 ms | 2.50 ms | 1.17 ms | 1.47 ms | 8.71 s | 25.8 s | 218 / 266 | 251 / 286 | 218 / 268 | 409 / 460 |
| pe-core-g14-448 | 224x224 | 25.7 ms | 24.5 ms | 15.0 ms | 17.0 ms | 29.9 s | 106 s | 3640 / 3670 | 3667 / 3690 | 3640 / 3696 | 7189 / 7230 |
| pe-core-l14-336 | 224x224 | 9.09 ms | 6.53 ms | 4.34 ms | 4.97 ms | 13.9 s | 50.1 s | 650 / 668 | 683 / 706 | 648 / 672 | 1260 / 1286 |
| pe-core-s16-384 | 224x224 | 4.80 ms | 2.39 ms | 0.581 ms | 1.05 ms | 8.75 s | 36.7 s | 83 / 102 | 113 / 122 | 83 / 96 | 145 / 166 |
| pe-core-t16-384 | 224x224 | 4.68 ms | 2.29 ms | 0.432 ms | 0.782 ms | 8.89 s | 36.1 s | 48 / 56 | 78 / 96 | 47 / 50 | 79 / 88 |
| pe-spatial-b16-512 | 224x224 | 4.74 ms | 2.67 ms | 1.20 ms | 1.40 ms | 8.67 s | 35.1 s | 207 / 226 | 237 / 266 | 204 / 248 | 397 / 422 |
| pe-spatial-g14-448 | 224x224 | 25.7 ms | 24.3 ms | 14.9 ms | 16.9 ms | 28.3 s | 126 s | 3582 / 3592 | 3608 / 3630 | 3583 / 3676 | 7136 / 7156 |
| pe-spatial-l14-448 | 224x224 | 8.84 ms | 6.59 ms | 4.35 ms | 4.87 ms | 13.7 s | 53.4 s | 626 / 668 | 658 / 686 | 623 / 672 | 1235 / 1284 |
| pe-spatial-s16-512 | 224x224 | 4.51 ms | 2.67 ms | 0.580 ms | 1.02 ms | 8.67 s | 35.3 s | 81 / 100 | 110 / 120 | 79 / 96 | 142 / 144 |
| pe-spatial-t16-512 | 224x224 | 4.48 ms | 2.12 ms | 0.426 ms | 0.771 ms | 8.45 s | 33.1 s | 49 / 56 | 77 / 96 | 46 / 50 | 78 / 88 |
| siglip2-b16-256 | 224x224 | 3.28 ms | 2.53 ms | 1.13 ms | 1.43 ms | 6.89 s | 24.3 s | 216 / 248 | 250 / 266 | 216 / 248 | 407 / 440 |
| siglip2-b16-512 | 224x224 | 3.31 ms | 2.75 ms | 1.14 ms | 1.44 ms | 6.85 s | 24.3 s | 219 / 266 | 251 / 286 | 217 / 268 | 408 / 460 |
| siglip2-g16-256 | 224x224 | 14.7 ms | 15.3 ms | 9.99 ms | 10.7 ms | 17.9 s | 51.2 s | 2261 / 2288 | 2307 / 2348 | 2262 / 2312 | 4441 / 4474 |
| siglip2-g16-384 | 224x224 | 14.7 ms | 16.9 ms | 10.2 ms | 10.7 ms | 19.3 s | 54.1 s | 2262 / 2288 | 2308 / 2348 | 2263 / 2312 | 4442 / 4474 |
| siglip2-l16-256 | 224x224 | 5.71 ms | 5.15 ms | 2.93 ms | 3.36 ms | 10.8 s | 31.7 s | 643 / 668 | 679 / 708 | 643 / 670 | 1253 / 1282 |
| siglip2-l16-512 | 224x224 | 5.70 ms | 5.38 ms | 2.91 ms | 3.35 ms | 11.1 s | 28.2 s | 647 / 666 | 681 / 706 | 644 / 670 | 1252 / 1278 |
| siglip2-so400m14-224 | 224x224 | 6.38 ms | 6.71 ms | 3.77 ms | 4.32 ms | 12.3 s | 34.7 s | 858 / 868 | 887 / 908 | 858 / 892 | 1659 / 1674 |
| siglip2-so400m14-378 | 224x224 | 6.38 ms | 6.98 ms | 3.79 ms | 4.33 ms | 12.2 s | 32.4 s | 861 / 908 | 888 / 926 | 860 / 912 | 1660 / 1712 |
| siglip2-so400m16-256 | 224x224 | 6.42 ms | 6.62 ms | 3.60 ms | 4.21 ms | 12.9 s | 30.0 s | 857 / 868 | 894 / 908 | 857 / 890 | 1657 / 1672 |
| siglip2-so400m16-512 | 224x224 | 6.40 ms | 7.02 ms | 3.61 ms | 4.21 ms | 13.2 s | 29.8 s | 861 / 906 | 896 / 928 | 858 / 910 | 1658 / 1712 |
| tipsv2-b14 | 224x224 | 2.93 ms | 2.18 ms | 1.33 ms | 1.58 ms | 9.18 s | 41.5 s | 204 / 224 | 239 / 266 | 212 / 238 | 398 / 422 |
| tipsv2-l14 | 224x224 | 6.15 ms | 6.04 ms | 4.28 ms | 5.35 ms | 12.4 s | 47.9 s | 621 / 624 | 659 / 666 | 625 / 658 | 1236 / 1264 |
| vjepa2-vitg-fpc64-256 | 224x224 | 15.2 ms | 13.7 ms | 9.40 ms | 14.2 ms | 19.3 s | 74.3 s | 1987 / 2142 | 2017 / 2026 | 1983 / 2140 | 3931 / 3950 |
| vjepa2-vitl-fpc64-256 | 224x224 | 9.63 ms | 4.83 ms | 2.98 ms | 5.32 ms | 12.1 s | 37.1 s | 717 / 746 | 656 / 666 | 618 / 658 | 1228 / 1238 |
| bioclip-2-text | 480x640 | 7.43 ms | 6.52 ms | 3.99 ms (image tower with preprocessing, no text inputs) | 5.74 ms | 14.6 s | 42.8 s | 867 / 874 | 905 / 926 | 868 / 968 | 622 / 640 |
| bioclip-text | 480x640 | 4.13 ms | 3.07 ms | 1.10 ms (image tower with preprocessing, no text inputs) | 1.86 ms | 10.8 s | 29.9 s | 335 / 352 | 368 / 384 | 331 / 396 | 206 / 224 |
| boq-dinov2 | 480x640 | 5.73 ms | 3.89 ms | 2.73 ms | 2.95 ms | 11.8 s | 46.4 s | 231 / 254 | 269 / 274 | 233 / 266 | 426 / 434 |
| clip-b16-openai-text | 480x640 | 4.45 ms | 3.07 ms | 1.10 ms | 1.85 ms | 8.72 s | 19.8 s | 335 / 352 | 360 / 370 | 331 / 396 | 526 / 548 |
| clip-b32-openai-text | 480x640 | 4.39 ms | 3.27 ms | 0.814 ms | 1.60 ms | 8.64 s | 19.4 s | 339 / 352 | 361 / 368 | 338 / 374 | 529 / 548 |
| clip-l14-openai-text | 480x640 | 9.43 ms | 6.42 ms | 3.99 ms | 5.26 ms | 12.8 s | 33.0 s | 868 / 894 | 896 / 906 | 868 / 992 | 1476 / 1484 |
| lvface-b | 480x640 | 6.44 ms | 3.79 ms | 1.24 ms | 1.74 ms | 10.0 s | 20.2 s | 255 / 280 | 286 / 296 | 256 / 284 | 480 / 498 |
| lvface-l | 480x640 | 6.98 ms | 4.28 ms | 2.00 ms | 2.55 ms | 10.2 s | 23.9 s | 540 / 560 | 558 / 566 | 541 / 582 | 1043 / 1058 |
| lvface-s | 480x640 | 3.55 ms | 2.22 ms | 0.756 ms | 1.13 ms | 7.17 s | 15.1 s | 182 / 194 | 214 / 230 | 183 / 198 | 344 / 368 |
| lvface-t | 480x640 | 3.50 ms | 2.05 ms | 0.371 ms | 0.712 ms | 6.99 s | 13.7 s | 73 / 90 | 105 / 120 | 73 / 92 | 140 / 164 |
| megaloc | 480x640 | 5.29 ms | 4.27 ms | 3.21 ms | 3.39 ms | 13.2 s | 51.1 s | 483 / 508 | 518 / 530 | 488 / 534 | 937 / 964 |
| siglip2-b16-256-text | 480x640 | 4.97 ms | 3.23 ms | 1.15 ms | 1.87 ms | 8.60 s | 41.8 s | 773 / 794 | 787 / 804 | 772 / 838 | 958 / 966 |
| siglip2-l16-256-text | 480x640 | 8.53 ms | 5.31 ms | 2.96 ms | 3.79 ms | 11.9 s | 45.4 s | 1724 / 1740 | 1754 / 1766 | 1726 / 1842 | 2346 / 2368 |
| anycalib-pinhole | 1080x1920 | 29.4 ms | 25.5 ms | 12.0 ms | 13.7 ms | 16.5 s | 116 s | 705 / 742 | 719 / 756 | 710 / 784 | 778 / 780 |
| anycalib-pinhole | 480x640 | 29.9 ms | – | 12.4 ms | – | – | 118 s | 693 / 704 | – | – | 750 / 768 |
| geocalib-pinhole | 1080x1920 | 53.4 ms | 73.1 ms | 74.5 ms, fp32 engine (standalone FP32 field predictor only) | 29.0 ms | 28.4 s | 29.1 s | 321 / 366 | 246 / 300 | 282 / 494 | 540 / 556 |
| geocalib-pinhole | 1920x1440 | 53.5 ms | – | 109 ms, fp32 engine (field predictor only, standalone build) | – | – | 42.9 s | 279 / 324 | – | – | 540 / 558 |
| anysplat | 336x518 | 506 ms | 427 ms | 314 ms | 311 ms | 80.3 s | 215 s | 4041 / 5020 | 4137 / 4694 | 4039 / 4214 | 7629 / 7674 |
| anysplat | 8x512x640 | 640 ms | 560 ms | 405 ms (full exported module, 8 views) | 392 ms | 106 s | 193 s | 4356 / 4554 | 5212 / 5392 | 4363 / 4574 | 5013 / 5022 |
| depthsplat-small-re10k | 336x518 | 117 ms | 82.2 ms | 86.4 ms | 53.0 ms | 80.0 s | 224 s | 769 / 1102 | 5432 / 5526 | 541 / 590 | 3148 / 3194 |
| depthsplat-small-re10k | 8x512x640 | 117 ms | 95.7 ms | 39.6 ms (full exported module, 8 views) | 71.6 ms | 95.2 s | 196 s | 969 / 1106 | 723 / 816 | 681 / 836 | 1224 / 1234 |
| lingbot-map | 480x640 | 735 ms | 657 ms | 489 ms | 452 ms | 71.0 s | 181 s | 3902 / 5222 | 3339 / 3468 | 3868 / 4050 | 6280 / 6338 |
| lingbot-map | 8x512x640 | 790 ms | 717 ms | 531 ms (full exported module, 8 views) | 490 ms | 56.4 s | 168 s | 3979 / 4050 | 3385 / 3508 | 3953 / 4110 | 3696 / 3708 |
| loopmap | 8x512x640 | 2561 ms | 2055 ms | 2544 ms, fp32 engine (standalone FP32 depth decoder only) | 1205 ms | 137 s | 22.1 s | 3493 / 3610 | 3546 / 3870 | 2585 / 2712 | 3860 / 3974 |
| mapanything-apache | 336x518 | 637 ms | 596 ms | 367 ms | 388 ms | 46.2 s | 137 s | 3252 / 3652 | 3347 / 3792 | 3177 / 3814 | 6220 / 6248 |
| mapanything-apache | 8x512x640 | 735 ms | 684 ms | 421 ms (full exported module, 8 views) | 447 ms | 38.9 s | 120 s | 3486 / 3930 | 3610 / 4190 | 3373 / 3868 | 4333 / 4352 |
| mvsanywhere | 448x672 | 92.5 ms | 70.8 ms | 75.4 ms (standalone build) | 33.8 ms | 153 s | 217 s | 735 / 1118 | 818 / 860 | 618 / 726 | 1581 / 1658 |
| mvsanywhere | 8x512x640 | 114 ms | 85.9 ms | 90.1 ms (full exported module, 8 views) | 41.6 ms | 141 s | 193 s | 764 / 924 | 851 / 900 | 630 / 700 | 1745 / 1754 |
| mvsplat-re10k | 336x518 | 171 ms | 115 ms | 106 ms | 63.7 ms | 102 s | 241 s | 927 / 1516 | 2762 / 2810 | 905 / 1116 | 4953 / 4972 |
| mvsplat-re10k | 8x512x640 | 144 ms | 146 ms | 61.2 ms (full exported module, 8 views) | 88.6 ms | 102 s | 204 s | 1195 / 1440 | 2768 / 2810 | 1169 / 1440 | 2952 / 2964 |
| patchmatchnet | 1536x1024 | 201 ms | 175 ms | 51.0 ms | 29.1 ms | 29.4 s | 82.1 s | 1040 / 1478 | 1798 / 1888 | 651 / 754 | 1073 / 1106 |
| patchmatchnet | 8x512x640 | 45.8 ms | 39.2 ms | 13.1 ms (full exported module, 8 views) | 9.50 ms | 36.5 s | 128 s | 291 / 372 | 478 / 534 | 237 / 292 | 317 / 326 |
| pi3 | 336x518 | 826 ms | 752 ms | – | 511 ms | 55.6 s | – | 2210 / 2326 | 2205 / 2334 | 2218 / 2346 | – |
| pi3 | 8x512x640 | 820 ms | 766 ms | 558 ms (RGB tensor to depth, confidence, points and camera outputs, 8 views) | 513 ms | 48.9 s | 146 s | 2224 / 2274 | 2220 / 2314 | 2232 / 2314 | 2244 / 2266 |
| pi3 | 8x336x518 | 826 ms | – | 556 ms (RGB tensor to depth, confidence, points and camera outputs, 8 views) | – | – | 141 s | 2210 / 2326 | – | – | 2168 / 2188 |
| pi3x | 8x512x640 | 1334 ms | 1056 ms | 1030 ms, bf16 engine (RGB tensor to depth, confidence, points and camera outputs, 8 views) | 546 ms | 106 s | 308 s | 5000 / 5134 | 5019 / 5814 | 3183 / 3382 | 3792 / 3814 |
| resplat-base-re10k | 480x640 | 2273 ms | 7098 ms (standalone Gaussian initialization and recurrent refinement heads, eager rendering and geometry) | fails: unsupported: the full model cannot be exported (the Gaussian pruning in the renderer reads data-dependent counts with .tolist(), torch.export raises GuardOnDataDependentSymNode) | 987 ms | 12.6 s | – | 4150 / 5794 | 4656 / 7630 | 4068 / 4594 | – |
| resplat-base-re10k | 8x512x640 | 2419 ms | 1798 ms | 2392 ms (standalone Gaussian initialization and refinement heads only) | 1074 ms | 171 s | 29.0 s | 4457 / 5874 | 4770 / 5494 | 4369 / 5014 | 5381 / 6860 |
| resplat-base-re10k | 256x256 | 1049 ms | – | 1028 ms (Gaussian initialization and refinement heads with eager depth and rendering) | – | – | – | 1863 / 2680 | – | – | 2173 / 2988 |
| resplat-small-dl3dv | 480x640 | 824 ms | 1538 ms | public API unavailable | 270 ms | 243 s | – | 1103 / 1238 | 4995 / 5138 | 1089 / 1210 | – |
| resplat-small-dl3dv | 8x512x640 | 906 ms | 500 ms | 904 ms (standalone Gaussian initialization and refinement heads only) | 303 ms | 152 s | 33.8 s | 1195 / 1340 | 1059 / 1158 | 1180 / 1310 | 1412 / 1560 |
| resplat-small-dl3dv | 256x448 | 1254 ms | – | 1362 ms (Gaussian initialization and refinement heads with eager depth and rendering) | – | – | – | 902 / 1568 | – | – | 1367 / 1800 |
| triposr | 512x512 | 359 ms | 279 ms | 43.1 ms (triplane generation only) | 80.9 ms | 46.9 s | 74.5 s | 1626 / 1906 | 1768 / 1844 | 1048 / 1156 | 1810 / 1834 |
| vggt-1b | 336x518 | 655 ms | 557 ms | 424 ms | 406 ms | 74.3 s | 199 s | 3510 / 4106 | 3611 / 3856 | 3507 / 3694 | 6421 / 6472 |
| vggt-1b | 8x512x640 | 855 ms | 753 ms | 564 ms (full exported module, 8 views) | 541 ms | 70.1 s | 188 s | 3726 / 3952 | 3852 / 4170 | 3733 / 3972 | 3984 / 3996 |
| vggt-omega-1b-512 | 336x518 | 729 ms | 589 ms | 377 ms | 382 ms | 65.7 s | 187 s | 3140 / 3572 | 3082 / 3154 | 2996 / 3090 | 5657 / 5766 |
| vggt-omega-1b-512 | 8x512x640 | 697 ms | 598 ms | 382 ms (full exported module, 8 views) | 384 ms | 64.6 s | 197 s | 3146 / 3312 | 3097 / 3150 | 2987 / 3030 | 3048 / 3060 |
| flowformer-small-chairs | 1080x1920 | 4006 ms | 3498 ms | 2123 ms, fp32 engine | 1361 ms | 104 s | 271 s | 8780 / 8960 | 10137 / 10216 | 1213 / 1786 | 12488 / 12488 |
| flowformer-small-chairs | 375x1242 | 338 ms | 250 ms | 197 ms, fp32 engine | 139 ms | 98.7 s | 180 s | 744 / 838 | 2438 / 3196 | 299 / 462 | 1080 / 1086 |
| flowformer-small-sintel | 1080x1920 | 4003 ms | 3500 ms | 2122 ms, fp32 engine | 1361 ms | 103 s | 271 s | 8780 / 8960 | 10137 / 10216 | 1213 / 1786 | 12488 / 12488 |
| flowformer-small-sintel | 375x1242 | 336 ms | 250 ms | 196 ms, fp32 engine | 139 ms | 98.9 s | 180 s | 1404 / 1698 | 2438 / 3196 | 299 / 462 | 1080 / 1086 |
| flowformer-small-things | 1080x1920 | 4003 ms | 3501 ms | 2123 ms, fp32 engine | 1362 ms | 104 s | 270 s | 8780 / 8960 | 10137 / 10216 | 1213 / 1786 | 12488 / 12488 |
| flowformer-small-things | 375x1242 | 337 ms | 250 ms | 197 ms, fp32 engine | 139 ms | 99.3 s | 182 s | 1404 / 1698 | 2438 / 3196 | 299 / 462 | 1080 / 1086 |
| flowseek-t | 1080x1920 | 391 ms | 258 ms | 168 ms | 143 ms | 54.2 s | 107 s | 5964 / 6114 | 6126 / 6212 | 770 / 1246 | 11328 / 11350 |
| flowseek-t-things | 1080x1920 | 391 ms | 258 ms | 168 ms | 143 ms | 54.6 s | 102 s | 5964 / 6114 | 6126 / 6212 | 770 / 1246 | 11330 / 11352 |
| flowseek-t-things-notartan | 1080x1920 | 391 ms | 258 ms | 168 ms | 143 ms | 54.3 s | 97.5 s | 5964 / 6114 | 6126 / 6212 | 770 / 1246 | 11328 / 11350 |
| gmflow-scale1-mixdata | 1080x1920 | 442 ms | 373 ms | 190 ms | 160 ms | 26.7 s | 63.7 s | 1957 / 2566 | 2289 / 2500 | 545 / 618 | 3490 / 3490 |
| gmflow-scale1-mixdata | 1088x1920 | – | – | 187 ms (fixed 1088x1920 source pair) | – | – | 67.3 s | – | – | – | 4333 / 4390 |
| gmflow-scale1-things | 1080x1920 | 442 ms | 375 ms | 191 ms | 160 ms | 31.4 s | 68.8 s | 1957 / 2566 | 2289 / 2480 | 545 / 738 | 3490 / 3490 |
| gmflow-scale1-things | 1088x1920 | – | – | 187 ms (fixed 1088x1920 source pair) | – | – | 69.3 s | – | – | – | 4333 / 4390 |
| gmflow-scale2-mixdata | 1080x1920 | 888 ms | 765 ms | 426 ms | 389 ms | 46.6 s | 114 s | 2838 / 3652 | 10865 / 10904 | 1249 / 1426 | 7078 / 7078 |
| gmflow-scale2-mixdata | 384x1248 | 109 ms | – | 212 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.6 s | 501 / 1020 | – | – | 1616 / 2560 |
| gmflow-scale2-regrefine6-kitti | 1080x1920 | 1359 ms | 1116 ms | 840 ms | 693 ms | 58.4 s | 186 s | 2976 / 3594 | 10875 / 10972 | 1254 / 1434 | 7080 / 7080 |
| gmflow-scale2-regrefine6-kitti | 384x1248 | 204 ms | – | 351 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.1 s | 542 / 1078 | – | – | 1660 / 2526 |
| gmflow-scale2-regrefine6-mixdata | 1080x1920 | 1360 ms | 1116 ms | 840 ms | 693 ms | 58.9 s | 188 s | 2976 / 3594 | 10875 / 10972 | 1254 / 1434 | 7080 / 7080 |
| gmflow-scale2-regrefine6-mixdata | 384x1248 | 204 ms | – | 349 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.6 s | 542 / 1078 | – | – | 1660 / 2526 |
| gmflow-scale2-regrefine6-sintelft | 1080x1920 | 1360 ms | 1116 ms | 840 ms | 693 ms | 58.5 s | 187 s | 2976 / 3594 | 10875 / 10972 | 1254 / 1434 | 7080 / 7080 |
| gmflow-scale2-regrefine6-sintelft | 384x1248 | 204 ms | – | 350 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 14.5 s | 542 / 1078 | – | – | 1660 / 2526 |
| gmflow-scale2-regrefine6-things | 1080x1920 | 1360 ms | 1116 ms | 840 ms | 693 ms | 58.2 s | 186 s | 2976 / 3594 | 10875 / 10972 | 1252 / 1412 | 7080 / 7080 |
| gmflow-scale2-regrefine6-things | 384x1248 | 204 ms | – | 350 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.7 s | 542 / 1078 | – | – | 1660 / 2526 |
| gmflow-scale2-sintel | 1080x1920 | 888 ms | 765 ms | 426 ms | 390 ms | 46.6 s | 116 s | 2838 / 3652 | 10865 / 10904 | 1249 / 1426 | 7078 / 7078 |
| gmflow-scale2-sintel | 384x1248 | 109 ms | – | 212 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 12.7 s | 501 / 1020 | – | – | 1616 / 2560 |
| gmflow-scale2-things | 1080x1920 | 887 ms | 765 ms | 425 ms | 390 ms | 46.7 s | 113 s | 2838 / 3652 | 10865 / 10904 | 1249 / 1426 | 7078 / 7078 |
| gmflow-scale2-things | 384x1248 | 109 ms | – | 212 ms, fp32 engine (standalone feature CNN, eager transformer and flow update) | – | – | 13.6 s | 501 / 1020 | – | – | 1616 / 2560 |
| megaflow | 1080x1920 | 1022 ms | 917 ms | 677 ms | 610 ms | 102 s | 214 s | 2633 / 3050 | 2611 / 2886 | 2642 / 2726 | 9265 / 9300 |
| memflow | 1080x1920 | 955 ms | 1642 ms | 780 ms | 504 ms | 78.9 s | 264 s | 5985 / 6082 | 6813 / 6946 | 1779 / 2324 | 12698 / 12698 |
| memflow | 384x1248 | 143 ms | – | 178 ms, fp32 engine (full fixed-shape flow network, standalone trace export and build) | – | – | 99.3 s | 487 / 560 | – | – | 1171 / 1176 |
| memflow-kitti | 1080x1920 | 955 ms | 1644 ms | 780 ms | 504 ms | 72.6 s | 265 s | 5985 / 6082 | 6813 / 6946 | 1779 / 2324 | 12698 / 12698 |
| memflow-kitti | 384x1248 | 142 ms | – | 135 ms (full fixed-shape flow network, standalone engine build) | – | – | 330 s | 488 / 544 | – | – | 859 / 864 |
| memflow-sintel | 1080x1920 | 955 ms | 1640 ms | 780 ms | 504 ms | 76.0 s | 266 s | 5985 / 6082 | 6813 / 6946 | 1779 / 2324 | 12698 / 12698 |
| memflow-sintel | 384x1248 | 143 ms | – | 137 ms (full fixed-shape flow network, standalone trace export and build) | – | – | 140 s | 487 / 560 | – | – | 887 / 892 |
| memfof | 1080x1920 | 365 ms | 291 ms | 160 ms | 208 ms | 50.5 s | 110 s | 1569 / 1988 | 2452 / 2666 | 621 / 736 | 2070 / 2132 |
| memfof-kitti | 375x1242 | 322 ms | 258 ms | fails: unsupported: engine build needs more than the 16 GB of this GPU (CUDA OOM in the builder) | 188 ms | 48.7 s | – | 1336 / 1762 | 2041 / 2226 | 532 / 614 | – |
| memfof-kitti | 1080x1920 | 2223 ms | 1951 ms (full flow inference with expandable CUDA segments) | 961 ms | 939 ms | 57.8 s | 271 s | 14125 / 14488 | 14294 / 14654 | 3309 / 3496 | 11454 / 11454 |
| memfof-kitti | 384x1248 | 330 ms | – | 1335 ms, fp32 engine (ResNet encoders with eager correlation, flow update and upsampling) | – | – | 32.0 s | 1371 / 1816 | – | – | 4252 / 5692 |
| memfof-sintel | 1080x1920 | 2223 ms | 1949 ms | 960 ms | 939 ms | 62.2 s | 271 s | 14125 / 14488 | 14294 / 14636 | 3309 / 3496 | 11454 / 11454 |
| memfof-sintel | 375x1242 | 322 ms | 258 ms | – | 188 ms | 45.0 s | – | 1336 / 1762 | 2041 / 2226 | 532 / 614 | – |
| memfof-sintel | 384x1248 | 330 ms | – | 1334 ms, fp32 engine (ResNet encoders with eager correlation, flow update and upsampling) | – | – | 31.6 s | 1371 / 1816 | – | – | 4252 / 5692 |
| memfof-spring | 1080x1920 | 365 ms | 310 ms | 161 ms | 208 ms | 44.3 s | 91.0 s | 1570 / 1956 | 2452 / 2666 | 621 / 716 | 2108 / 2162 |
| memfof-spring | 1088x1920 | – | – | 160 ms (fixed 1088x1920 source pair) | – | – | 95.8 s | – | – | – | 2070 / 2112 |
| neuflow-v2 | 1080x1920 | 72.0 ms | 91.4 ms | 65.0 ms | 56.9 ms | 28.5 s | 104 s | 2327 / 2398 | 4529 / 4558 | 491 / 678 | 8710 / 8748 |
| neuflow-v2-sintel | 1080x1920 | 71.3 ms | 91.4 ms | 64.9 ms | 56.5 ms | 28.5 s | 102 s | 2366 / 2398 | 4529 / 4558 | 491 / 678 | 8710 / 8748 |
| neuflow-v2-things | 1080x1920 | 71.4 ms | 91.5 ms | 65.0 ms | 56.8 ms | 28.8 s | 104 s | 2366 / 2398 | 4529 / 4558 | 491 / 678 | 8710 / 8748 |
| raft-large | 1080x1920 | 277 ms | 195 ms | 155 ms | 63.5 ms | 41.3 s | 149 s | 5721 / 5758 | 5886 / 5924 | 330 / 402 | 12672 / 12672 |
| raft-large | 384x1248 | 46.3 ms | – | 58.9 ms, fp32 engine | – | – | 147 s | 423 / 506 | – | – | 873 / 918 |
| raft-large-kitti | 1080x1920 | 278 ms | 195 ms | 155 ms | 63.2 ms | 39.3 s | 150 s | 5721 / 5758 | 5886 / 5924 | 330 / 402 | 12672 / 12672 |
| raft-large-kitti | 384x1248 | 46.2 ms | – | 19.8 ms | – | – | 173 s | 423 / 506 | – | – | 845 / 856 |
| raft-large-things | 1080x1920 | 277 ms | 195 ms | 156 ms | 63.4 ms | 39.4 s | 152 s | 5721 / 5758 | 5886 / 5924 | 330 / 402 | 12672 / 12672 |
| raft-large-things | 384x1248 | 46.2 ms | – | 59.0 ms, fp32 engine | – | – | 161 s | 423 / 506 | – | – | 873 / 918 |
| raft-small | 1080x1920 | 137 ms | 110 ms | 98.1 ms | 36.5 ms | 37.0 s | 122 s | 5601 / 5648 | 5704 / 5728 | 208 / 220 | 12416 / 12416 |
| raft-small | 384x1248 | 24.4 ms | – | 20.7 ms, fp32 engine | – | – | 178 s | 385 / 434 | – | – | 803 / 820 |
| recover-cx | 1080x1920 | 103 ms | 89.9 ms | 47.5 ms | 52.4 ms | 13.9 s | 41.6 s | 738 / 1012 | 504 / 572 | 566 / 718 | 603 / 632 |
| recover-mn | 1080x1920 | 44.4 ms | 32.2 ms | 21.2 ms | 22.5 ms | 14.4 s | 56.9 s | 548 / 872 | 365 / 416 | 284 / 424 | 425 / 466 |
| recover-rn | 1080x1920 | 62.8 ms | 48.8 ms | 28.9 ms | 30.7 ms | 9.34 s | 34.1 s | 559 / 896 | 375 / 432 | 398 / 480 | 419 / 466 |
| sea-raft-m | 1080x1920 | 247 ms | 191 ms | 132 ms | 67.3 ms | 34.3 s | 70.0 s | 5792 / 5876 | 5869 / 5920 | 336 / 358 | 11110 / 11130 |
| sea-raft-m-kitti | 1080x1920 | 247 ms | 191 ms | 132 ms | 67.1 ms | 34.9 s | 69.7 s | 5792 / 5876 | 5869 / 5920 | 336 / 358 | 11110 / 11130 |
| sea-raft-m-spring | 1080x1920 | 41.3 ms | 35.7 ms | 20.9 ms | 21.7 ms | 24.1 s | 53.5 s | 548 / 578 | 624 / 642 | 149 / 166 | 960 / 1008 |
| sea-raft-m-spring | 544x960 | – | – | 4.43 ms (fixed 544x960 source pair with the checkpoint's internal half resize) | – | – | 47.1 s | – | – | – | 291 / 318 |
| sea-raft-m-things | 1080x1920 | 247 ms | 192 ms | 132 ms | 67.2 ms | 34.9 s | 73.6 s | 5792 / 5876 | 5869 / 5920 | 336 / 358 | 11110 / 11130 |
| sea-raft-s | 1080x1920 | 195 ms | 150 ms | 108 ms | 44.0 ms | 35.4 s | 68.0 s | 5772 / 5874 | 5828 / 5876 | 314 / 336 | 11043 / 11078 |
| sea-raft-s-kitti | 1080x1920 | 195 ms | 150 ms | 108 ms | 43.9 ms | 31.8 s | 67.3 s | 5772 / 5874 | 5828 / 5876 | 314 / 336 | 11043 / 11078 |
| sea-raft-s-spring | 1080x1920 | 29.3 ms | 25.1 ms | 15.0 ms | 14.5 ms | 18.7 s | 45.6 s | 527 / 556 | 582 / 596 | 128 / 144 | 909 / 954 |
| sea-raft-s-spring | 544x960 | – | – | 3.01 ms (fixed 544x960 source pair with the checkpoint's internal half resize) | – | – | 38.8 s | – | – | – | 215 / 278 |
| waft-a1 | 1080x1920 | 742 ms | 610 ms | 343 ms | 358 ms | 84.7 s | 166 s | 1837 / 2916 | 3479 / 3638 | 1155 / 2392 | 1625 / 1672 |
| waft-a1-kitti | 1080x1920 | 741 ms | 610 ms | 343 ms | 357 ms | 84.1 s | 168 s | 1837 / 2916 | 3479 / 3758 | 1155 / 2392 | 1625 / 1672 |
| waft-a1-sintel | 1080x1920 | 741 ms | 610 ms | 343 ms | 357 ms | 84.7 s | 166 s | 1837 / 2916 | 3479 / 3578 | 1155 / 2392 | 1625 / 1672 |
| aliked-flexglue | 768x1024 | 121 ms | 96.1 ms | 328 ms, fp32 engine (dense descriptor with eager ALIKED and matching) | 112 ms | 78.8 s | 22.3 s | 1463 / 1554 | 1762 / 1826 | 549 / 896 | 2225 / 2410 |
| aliked-lightglue | 768x1024 | 40.6 ms | 29.5 ms | 65.2 ms, fp32 engine (standalone ALIKED encoder with eager keypoint selection and LightGlue) | 35.1 ms | 30.8 s | 26.4 s | 1300 / 1404 | 1653 / 1680 | 1238 / 1324 | 1520 / 1652 |
| dedode-v2-b | 768x1024 | 236 ms | 164 ms | 494 ms, fp32 engine (FP32 public builder probe) | 189 ms | 50.5 s | 67.8 s | 1160 / 1292 | 1893 / 2434 | 1197 / 1246 | 3354 / 3378 |
| dedode-v2-g | 768x1024 | 379 ms | 330 ms | 1197 ms, fp32 engine (FP32 descriptor and bilinear sampling with eager detector, keypoint order and matching) | 332 ms | 86.4 s | 71.7 s | 1761 / 2114 | 2881 / 3316 | 1787 / 1984 | 5282 / 6458 |
| disk-lightglue | 768x1024 | 116 ms | 113 ms | public API unavailable | 49.2 ms | 21.4 s | – | 1950 / 2400 | 1375 / 1502 | 736 / 778 | – |
| loftr-indoor | 768x1024 | 110 ms | 71.0 ms | 199 ms, fp32 engine (ResNetFPN with eager coarse and fine matching) | 61.3 ms | 30.2 s | 26.4 s | 740 / 1396 | 634 / 684 | 651 / 878 | 2218 / 2962 |
| loftr-outdoor | 768x1024 | 110 ms | 176 ms | 199 ms, fp32 engine (ResNetFPN with eager coarse and fine matching) | 61.2 ms | 33.3 s | 26.2 s | 733 / 1396 | 1149 / 1232 | 645 / 878 | 2206 / 2958 |
| loma-b | 768x1024 | 308 ms | 287 ms | 326 ms, bf16 engine (standalone build) | 183 ms | 143 s | 176 s | 1547 / 2546 | 2870 / 3258 | 1139 / 1230 | 1986 / 2010 |
| loma-b128 | 768x1024 | 150 ms | 124 ms | 144 ms, bf16 engine | 93.8 ms | 86.5 s | 103 s | 879 / 1232 | 1398 / 1800 | 484 / 546 | 1062 / 1066 |
| loma-b64 | 768x1024 | 129 ms | 102 ms | 109 ms, bf16 engine | 84.8 ms | 86.6 s | 102 s | 854 / 1210 | 1230 / 1356 | 472 / 542 | 1010 / 1034 |
| loma-g | 768x1024 | 357 ms | 331 ms | 366 ms, bf16 engine | 229 ms | 131 s | 171 s | 2223 / 3204 | 3547 / 3890 | 1477 / 1566 | 2298 / 2322 |
| loma-l | 768x1024 | 318 ms | 298 ms | 336 ms, bf16 engine (standalone build) | 193 ms | 134 s | 157 s | 1685 / 2680 | 3006 / 3194 | 1207 / 1282 | 2042 / 2066 |
| loma-r | 768x1024 | 308 ms | 287 ms | 326 ms, bf16 engine | 183 ms | 142 s | 175 s | 1547 / 2546 | 2870 / 3256 | 1139 / 1230 | 1986 / 2010 |
| romav1 | 768x1024 | 377 ms | 247 ms | public API unavailable | 201 ms | 698 s | – | 1597 / 1738 | 1348 / 1476 | 1601 / 1738 | – |
| romav2 | 768x1024 | 550 ms | 723 ms | 353 ms | 327 ms | 360 s | 185 s | 1989 / 2476 | 3030 / 3144 | 1582 / 1696 | 6694 / 6740 |
| xfeat | 768x1024 | 8.14 ms | 5.65 ms | 5.50 ms, fp32 engine (standalone image CNN, eager keypoint selection and matching) | 6.59 ms | 30.8 s | 11.8 s | 122 / 154 | 186 / 212 | 132 / 152 | 268 / 416 |
| xfeat-lighterglue | 768x1024 | 21.8 ms | 16.2 ms | public API unavailable | 19.8 ms | 39.7 s | – | 445 / 508 | 262 / 278 | 445 / 478 | – |
| alltracker | 480x854 | 385 ms | 284 ms | 228 ms (standalone 16-frame refinement windows only) | 191 ms | 105 s | 52.5 s | 885 / 998 | 1273 / 1358 | 842 / 936 | 1658 / 1922 |
| alltracker | 16x256x256 | 412 ms | – | fails: unsupported: torch.export stops at the data-dependent loop over the unique query start frames (alltracker/model.py:205, queries[:, 0].long().unique().tolist(), GuardOnDataDependentSymNode) | – | – | – | 1438 / 2512 | – | – | – |
| alltracker-tiny | 480x854 | 330 ms | 229 ms | 168 ms (standalone 16-frame refinement windows only) | 186 ms | 103 s | 51.2 s | 919 / 1178 | 1198 / 1338 | 841 / 996 | 1743 / 1834 |
| alltracker-tiny | 16x256x256 | 302 ms | – | fails: unsupported: torch.export stops at the data-dependent loop over the unique query start frames (alltracker/model.py:205, queries[:, 0].long().unique().tolist(), GuardOnDataDependentSymNode) | – | – | – | 1364 / 2548 | – | – | – |
| bootstapir | 480x854 | 226 ms | 183 ms | 99.4 ms (24 frames with 256 queries) | 118 ms | 207 s | 248 s | 507 / 768 | 758 / 832 | 508 / 676 | 905 / 908 |
| cotracker3-offline | 480x854 | 159 ms | 135 ms | 163 ms (24 frames with 256 queries) | 132 ms | 36.5 s | 193 s | 756 / 1014 | 755 / 902 | 666 / 1124 | 871 / 874 |
| cotracker3-online | 480x854 | 180 ms | 159 ms | 181 ms (24 frames with 256 queries) | 150 ms | 37.7 s | 410 s | 756 / 1018 | 701 / 846 | 666 / 968 | 877 / 880 |
| cotracker3-online | 8x256x256 | 97.2 ms | – | 50.3 ms, fp32 engine (fixed eight-frame graph with 16 queries) | – | – | 117 s | 936 / 1298 | – | – | 456 / 472 |
| cotracker3-online | 24x256x256 | 280 ms | – | fails: unsupported: torch.export stops at the data-dependent branch on newly entering points (cotracker/model.py:330, if enter.any(), GuardOnDataDependentSymNode) | – | – | – | 2381 / 2694 | – | – | – |
| locotrack-b | 480x854 | 167 ms | 78.1 ms | 65.8 ms (24 frames with 256 queries) | 67.0 ms | – | 170 s | 538 / 698 | 830 / 916 | 412 / 628 | 849 / 882 |
| locotrack-b | 8x480x854 | 27.2 ms | 9.16 ms (fixed 8-frame, 16-query tensor module) | 6.12 ms (fixed 8-frame, 16-query tensor module) | 17.4 ms | 48.8 s | – | 241 / 278 | 262 / 336 | 232 / 290 | 233 / 242 |
| locotrack-s | 480x854 | 142 ms | 68.8 ms | 49.8 ms (24 frames with 256 queries) | 49.8 ms | – | 159 s | 526 / 682 | 698 / 760 | 393 / 604 | 714 / 762 |
| locotrack-s | 8x480x854 | 25.3 ms | 8.84 ms (fixed 8-frame, 16-query tensor module) | 5.66 ms (fixed 8-frame, 16-query tensor module) | 15.5 ms | 46.7 s | 51.4 s | 229 / 280 | 247 / 316 | 220 / 286 | 251 / 256 |
| tapir | 480x854 | 174 ms | 131 ms | 75.1 ms (24 frames with 256 queries) | 87.7 ms | 169 s | 209 s | 456 / 668 | 630 / 752 | 457 / 578 | 655 / 658 |
| tapnext | 480x854 | 528 ms | 398 ms | 251 ms (24 frames with 256 queries) | 324 ms | 40.5 s | 3056 s | 1220 / 1294 | 1164 / 1272 | 804 / 858 | 1025 / 1028 |
| tapnext-pp | 480x854 | 529 ms | 395 ms | 251 ms (24 frames with 256 queries) | 382 ms | 34.1 s | 2960 s | 1028 / 1094 | 1164 / 1272 | 1013 / 1074 | 1025 / 1028 |
| track-on-r | 480x854 | 1150 ms | 1066 ms | 1091 ms (standalone position and visibility head only) | 618 ms | 66.0 s | 14.6 s | 1030 / 1190 | 1340 / 1454 | 872 / 1170 | 1122 / 1302 |
| track-on-r | 16x256x256 | 1086 ms | – | fails: unsupported: torch.export stops at the data-dependent query start frames in track (track_on/model.py:117) | – | – | – | 1607 / 1930 | – | – | – |
| track-on2 | 480x854 | 1159 ms | 1075 ms | 1088 ms (standalone position and visibility head only) | 633 ms | 60.0 s | 14.6 s | 1030 / 1190 | 1340 / 1454 | 872 / 1174 | 1122 / 1302 |
| track-on2 | 16x256x256 | 1092 ms | – | 961 ms, fp32 engine (eight-frame encoder chunks with eager recurrent decoder, 16-frame clip) | – | – | 46.3 s | 1607 / 1930 | – | – | 1979 / 2288 |
| ema-vfi | 1080x1920 | 225 ms | 165 ms | 124 ms | 125 ms | 90.6 s | 90.9 s | 1681 / 3300 | 3325 / 3542 | 1610 / 2560 | 1719 / 1786 |
| ema-vfi-small | 1080x1920 | 85.8 ms | 59.6 ms | 43.7 ms | 47.5 ms | 78.5 s | 67.6 s | 1022 / 1904 | 1809 / 1890 | 1010 / 1638 | 1018 / 1110 |
| ema-vfi-small-t | 1080x1920 | 85.7 ms | 59.8 ms | 43.4 ms | 47.5 ms | 77.9 s | 68.8 s | 1022 / 1904 | 1809 / 1890 | 1010 / 1638 | 1018 / 1110 |
| ema-vfi-t | 1080x1920 | 225 ms | 165 ms | 125 ms | 126 ms | 84.6 s | 91.5 s | 1681 / 3300 | 3325 / 3702 | 1610 / 2560 | 1719 / 1766 |
| film | 1080x1920 | 412 ms | 332 ms | 189 ms | 181 ms | 41.1 s | 203 s | 2397 / 2702 | 2666 / 3192 | 1961 / 2612 | 2658 / 2658 |
| gimm-vfi-r | 1080x1920 | 2509 ms | 1498 ms | public API unavailable | 850 ms | 307 s | – | 5409 / 6224 | 12051 / 12880 | 3330 / 4956 | – |
| gimm-vfi-r | 480x854 | 382 ms | – | fails: unsupported: the TensorRT 11 ONNX parser rejects the node_scatter_add operator (ScatterElements with reduction add) in the flow warping | 164 ms | – | – | 1330 / 2282 | – | 1253 / 1690 | – |
| gimm-vfi-r-p | 1080x1920 | 2510 ms | 1498 ms | fails: unsupported: the exported graph has a scatter_add node (reduction) that the TensorRT 11 ONNX parser rejects (same limit as gimm-vfi-r) | 851 ms | 307 s | – | 5409 / 6224 | 12051 / 12880 | 3330 / 4956 | – |
| gimm-vfi-r-p | 480x854 | 382 ms | – | 1190 ms, fp32 engine (RAFT feature and context encoders with eager flow update and synthesis) | 164 ms | – | 16.9 s | 1330 / 2282 | – | 1253 / 1690 | 3592 / 6000 |
| rife-4.25 | 1080x1920 | 23.4 ms | 44.9 ms | 17.6 ms | 18.3 ms | 36.1 s | 56.3 s | 610 / 654 | 1094 / 1234 | 581 / 686 | 696 / 714 |
| rife-4.25-lite | 1080x1920 | 19.0 ms | 42.3 ms | 14.1 ms | 14.6 ms | 34.9 s | 49.5 s | 576 / 624 | 1061 / 1374 | 564 / 656 | 696 / 714 |
| rife-4.26 | 1080x1920 | 23.4 ms | 44.5 ms | 17.6 ms | 18.3 ms | 34.9 s | 54.9 s | 610 / 654 | 1094 / 1234 | 581 / 686 | 696 / 714 |
| big-lama | 512x512 | 26.0 ms | 23.4 ms | 33.9 ms | 19.7 ms | 25.9 s | 110 s | 219 / 264 | 312 / 342 | 219 / 284 | 386 / 406 |
| codeformer | 512x512 | 48.0 ms | 30.8 ms | 16.3 ms | 17.9 ms | 34.1 s | 64.8 s | 519 / 756 | 407 / 458 | 420 / 578 | 593 / 642 |
| dat-2-x4 | 512x512 | 1018 ms | 964 ms | 921 ms | 707 ms | 44.3 s | 206 s | 1188 / 2426 | 2546 / 2598 | 1008 / 1030 | 9001 / 9048 |
| dat-light-x4 | 512x512 | 217 ms | 158 ms | 136 ms | 104 ms | 36.7 s | 74.8 s | 397 / 540 | 1385 / 1412 | 361 / 382 | 4144 / 4192 |
| dat-x4 | 512x512 | 1184 ms | 1063 ms | 1001 ms | 867 ms | 43.1 s | 191 s | 1284 / 2704 | 2552 / 2606 | 1015 / 1126 | 9010 / 9056 |
| drct-l-x4 | 512x512 | 1553 ms | 1210 ms | 1412 ms | 1088 ms | 67.2 s | 236 s | 1691 / 3610 | 2005 / 2410 | 1591 / 1694 | 2031 / 2060 |
| drct-l-x4 | 256x256 | 379 ms | – | 289 ms | – | – | 222 s | 643 / 1104 | – | – | 559 / 560 |
| drct-x4 | 512x512 | 797 ms | 618 ms | 731 ms | 560 ms | 40.5 s | 187 s | 1624 / 3546 | 1938 / 2348 | 1537 / 1640 | 9684 / 9728 |
| gfpgan-v1.4 | 512x512 | 20.5 ms | 12.5 ms | 15.8 ms | 11.4 ms | 27.3 s | 115 s | 432 / 546 | 360 / 428 | 335 / 418 | 609 / 644 |
| hat-s-x4 | 512x512 | 862 ms | 750 ms | 604 ms | 517 ms | 41.9 s | 97.1 s | 1177 / 2592 | 2352 / 3068 | 825 / 836 | 1915 / 1940 |
| hat-s-x4 | 256x256 | 208 ms | – | 141 ms | – | – | 89.1 s | 361 / 788 | – | – | 533 / 534 |
| hat-x4 | 512x512 | 1183 ms | 1185 ms | 962 ms | 733 ms | 53.4 s | 93.3 s | 1379 / 3112 | 1811 / 2750 | 1055 / 1086 | 2515 / 2540 |
| hat-x4 | 256x256 | 280 ms | – | 217 ms | – | – | 92.0 s | 430 / 802 | – | – | 681 / 682 |
| nafnet-gopro | 512x512 | 59.9 ms | 37.3 ms | 52.6 ms | 28.3 ms | 46.2 s | 66.5 s | 440 / 506 | 422 / 470 | 312 / 344 | 722 / 734 |
| nafnet-sidd | 512x512 | 60.1 ms | 32.3 ms | 24.5 ms | 22.1 ms | 36.9 s | 33.8 s | 563 / 632 | 450 / 488 | 438 / 504 | 650 / 668 |
| real-hat-gan-x4 | 512x512 | 1184 ms | 1185 ms | 961 ms | 745 ms | 54.3 s | 92.6 s | 1379 / 3112 | 1811 / 2750 | 1053 / 1164 | 2515 / 2540 |
| real-hat-gan-x4 | 256x256 | 280 ms | – | 217 ms | – | – | 98.7 s | 430 / 802 | – | – | 681 / 682 |
| realesr-general-x4v3 | 512x512 | 29.7 ms | 22.6 ms | 11.9 ms | 11.7 ms | 3.89 s | 15.3 s | 80 / 160 | 125 / 144 | 77 / 136 | 220 / 228 |
| realesrgan-x2plus | 512x512 | 97.8 ms | 85.2 ms | 59.7 ms | 52.8 ms | 33.2 s | 40.3 s | 184 / 270 | 323 / 394 | 184 / 298 | 476 / 500 |
| realesrgan-x4plus | 512x512 | 473 ms | 354 ms | 273 ms | 211 ms | 29.9 s | 55.2 s | 293 / 502 | 1091 / 1394 | 293 / 310 | 1546 / 1594 |
| realesrgan-x4plus-anime-6b | 512x512 | 157 ms | 114 ms | 83.1 ms | 68.0 ms | 10.0 s | 36.7 s | 269 / 478 | 1068 / 1370 | 269 / 286 | 1505 / 1552 |
| realplksr-nomoswebphoto-x4 | 512x512 | 182 ms | 154 ms | 247 ms | 109 ms | 15.2 s | 26.2 s | 179 / 260 | 179 / 196 | 179 / 260 | 358 / 366 |
| restormer-deblur | 512x512 | 182 ms | 143 ms | 162 ms | 97.3 ms | 44.1 s | 58.3 s | 724 / 1014 | 660 / 778 | 719 / 1080 | 757 / 774 |
| restormer-derain | 512x512 | 182 ms | 144 ms | 162 ms | 97.3 ms | 41.5 s | 55.3 s | 724 / 1014 | 660 / 778 | 719 / 1080 | 757 / 774 |
| restormer-sidd | 512x512 | 181 ms | 142 ms | 162 ms | 97.3 ms | 35.5 s | 59.7 s | 724 / 1008 | 660 / 778 | 719 / 1080 | 757 / 774 |
| seedvr2-3b | 512x512 | 2178 ms | 1941 ms | 2280 ms, bf16 engine (BF16 VAE encoder and decoder with the host-streamed transformer in PyTorch) | 1349 ms | 238 s | – | 3471 / 6168 | 5237 / 8144 | 2890 / 4376 | 9068 / 9284 |
| seedvr2-3b | 64x64 | – | – | 46.8 ms, bf16 engine | – | – | 324 s | – | – | – | 7662 / 7664 |
| seedvr2-7b | 512x512 | 2646 ms | 2471 ms (VAE only, standalone compile) | 2696 ms, bf16 engine (BF16 VAE encoder and decoder with the host-streamed transformer in PyTorch) | 1810 ms | 52.2 s | 271 s | 3733 / 7124 | 5522 / 9042 | 3153 / 4698 | 9369 / 9860 |
| span-x2 | 512x512 | 17.0 ms | 13.2 ms | 7.98 ms | 7.12 ms | 7.26 s | 9.60 s | 487 / 550 | 204 / 222 | 173 / 190 | 243 / 266 |
| span-x4 | 512x512 | 17.6 ms | 13.2 ms | 8.28 ms | 7.59 ms | 4.57 s | 9.80 s | 487 / 550 | 204 / 222 | 173 / 190 | 319 / 346 |
| swin2sr-x2 | 512x512 | 844 ms | 482 ms | 547 ms | 401 ms | 43.7 s | 112 s | 1464 / 1706 | 1308 / 1516 | 1178 / 1364 | 4941 / 4997 |
| swin2sr-x4 | 512x512 | 869 ms | 496 ms | 556 ms | 425 ms | 45.8 s | 113 s | 1464 / 2766 | 1308 / 1556 | 1234 / 1746 | 5410 / 5470 |
| swin2sr-x4-real | 512x512 | 882 ms | 508 ms | 562 ms | 433 ms | 41.7 s | 128 s | 1464 / 1706 | 1308 / 1556 | 1178 / 1366 | 5409 / 5468 |
| swinir-l-x4-real | 512x512 | 1072 ms | 1426 ms | 1118 ms | 667 ms | 68.1 s | 193 s | 1602 / 1926 | 2153 / 2876 | 1286 / 1358 | 9182 / 9282 |
| swinir-m-x2 | 512x512 | 652 ms | 781 ms | 719 ms | 342 ms | 60.3 s | 102 s | 1191 / 1440 | 1683 / 1796 | 947 / 966 | 5088 / 5144 |
| swinir-m-x4 | 512x512 | 679 ms | 795 ms | 727 ms | 360 ms | 61.8 s | 104 s | 1192 / 2500 | 1684 / 1796 | 947 / 966 | 5525 / 5604 |
| swinir-m-x4-real | 512x512 | 692 ms | 807 ms | 733 ms | 374 ms | 59.6 s | 109 s | 1191 / 1440 | 1683 / 1796 | 947 / 966 | 5427 / 5506 |
| uvdoc | 512x512 | 4.96 ms | 1.98 ms | 0.846 ms | 1.32 ms | 8.84 s | 19.4 s | 36 / 62 | 61 / 80 | 35 / 66 | 70 / 82 |
| nnfoundation-cnn | 200x200 | 220 ms | 170 ms | 255 ms (encoder on a normalized, padded volume only; memory estimated) | 168 ms | 19.8 s | 49.0 s | 2099 / 2796 | 5067 / 5110 | 2099 / 2796 | 3374 / 3398 |
| nnfoundation-vit | 192x192 | 1725 ms | 1440 ms | 7024 ms, fp32 engine (standalone encoder, fixed 192³, TF32 disabled) | 942 ms | 69.5 s | 127 s | 1496 / 1888 | 1406 / 1484 | 1448 / 1902 | 8452 / 8452 |
| nninteractive | 200x200 | 196 ms | 162 ms | fails: unsupported: the TensorRT export accepts only prepared 192x192x192 network patches (sliding-window inference runs in eager code around them), so the table size 200x200 has no whole-model engine | 116 ms | 18.0 s | – | 2025 / 2442 | 3643 / 3832 | 1997 / 2414 | – |
| nninteractive | 192x192 | 204 ms | – | 262 ms (U-Net on one prepared 8-channel, 192³ patch only; memory estimated) | – | – | 58.0 s | 2145 / 2608 | – | – | 2738 / 2740 |
| totalsegmentator-total | 200x200 | 1972 ms | 1504 ms (compiled patch network inside the full sliding-window call) | 1582 ms (five nnU-Net patch networks with eager volume processing) | 981 ms | 28.6 s | 152 s | 1851 / 2650 | 1712 / 2004 | 1194 / 1606 | 6646 / 7136 |
| totalsegmentator-total-3mm | 200x200 | 80.3 ms | 52.7 ms (compiled patch network inside the full sliding-window call) | 74.4 ms (patch network, standalone build) | 27.7 ms | 8.63 s | 31.3 s | 904 / 1404 | 901 / 1030 | 900 / 1376 | 2909 / 2970 |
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
| deeplabv3-r101-d8-ade20k | portable | 33.5 ms / 550 / 784 | 45.5 ms / 978 / 1282 | 43.8 ms / 388 / 628 | 86.9 ms / 2115 / 2330 |
| deeplabv3-r101-d8-ade20k | kernels | 20.0 ms / 583 / 718 | 28.5 ms / 1012 / 1196 | 17.8 ms / 340 / 460 | 13.6 ms / 580 / 706 |
| deeplabv3plus-r101-d8-ade20k | portable | 35.4 ms / 513 / 766 | 48.8 ms / 944 / 1272 | 43.1 ms / 371 / 608 | 85.9 ms / 2074 / 2346 |
| deeplabv3plus-r101-d8-ade20k | kernels | 23.8 ms / 546 / 716 | 34.0 ms / 977 / 1222 | 15.3 ms / 336 / 414 | 11.9 ms / 534 / 598 |
| fcn-r101-d8-ade20k | portable | 28.6 ms / 515 / 720 | 38.9 ms / 943 / 1230 | 37.3 ms / 323 / 556 | 82.0 ms / 2079 / 2294 |
| fcn-r101-d8-ade20k | kernels | 17.6 ms / 549 / 692 | 25.5 ms / 977 / 1154 | 14.7 ms / 278 / 402 | 11.4 ms / 545 / 648 |
| hrnet-w48-fcn-ade20k | portable | 31.0 ms / 523 / 696 | 36.1 ms / 954 / 1194 | 27.2 ms / 327 / 500 | 77.3 ms / 2082 / 2334 |
| hrnet-w48-fcn-ade20k | kernels | 23.0 ms / 523 / 652 | 27.7 ms / 955 / 1114 | 8.7 ms / 255 / 372 | 7.0 ms / 552 / 748 |
| pspnet-r101-d8-ade20k | portable | 31.8 ms / 513 / 810 | 46.8 ms / 941 / 1296 | 44.1 ms / 331 / 564 | 84.8 ms / 2079 / 2332 |
| pspnet-r101-d8-ade20k | kernels | 20.5 ms / 548 / 722 | 32.6 ms / 975 / 1178 | 14.2 ms / 319 / 426 | 11.0 ms / 543 / 600 |
| dinov2-b-linear-ade20k | portable | 22.5 ms / 922 / 1040 | 35.5 ms / 1217 / 1398 | 32.9 ms / 596 / 820 | 76.4 ms / 2257 / 2488 |
| dinov2-b-linear-ade20k | kernels | 18.3 ms / 929 / 1080 | 28.4 ms / 1224 / 1438 | 18.6 ms / 603 / 834 | 17.4 ms / 628 / 940 |
| dinov2-l-linear-ade20k | portable | 56.5 ms / 1330 / 1524 | 86.3 ms / 1624 / 1876 | 84.7 ms / 1004 / 1264 | 110.0 ms / 2665 / 2964 |
| dinov2-l-linear-ade20k | kernels | 39.6 ms / 1338 / 1526 | 62.8 ms / 1632 / 1884 | 49.8 ms / 1011 / 1230 | 37.4 ms / 1036 / 1284 |
| dinov2-s-linear-ade20k | portable | 12.6 ms / 792 / 834 | 20.1 ms / 1088 / 1154 | 17.8 ms / 467 / 562 | 66.8 ms / 2128 / 2374 |
| dinov2-s-linear-ade20k | kernels | 11.5 ms / 796 / 854 | 18.5 ms / 1092 / 1168 | 9.9 ms / 476 / 582 | 11.5 ms / 494 / 714 |
| eomt-l-dinov2-ade20k | portable | 50.3 ms / 1917 / 2484 | 55.4 ms / 2412 / 3506 | 49.9 ms / 1340 / 1656 | 103.5 ms / 3071 / 3280 |
| eomt-l-dinov2-ade20k | kernels | 38.5 ms / 1917 / 2484 | 43.8 ms / 2412 / 3506 | 29.5 ms / 948 / 1182 | 33.5 ms / 1052 / 1212 |
| eomt-l-dinov3-ade20k | portable | 54.2 ms / 1916 / 2486 | 59.2 ms / 2411 / 3502 | 54.0 ms / 1338 / 1658 | 107.4 ms / 3069 / 3280 |
| eomt-l-dinov3-ade20k | kernels | 42.5 ms / 1916 / 2486 | 47.7 ms / 2411 / 3502 | 28.4 ms / 946 / 1182 | 33.6 ms / 1050 / 1212 |
| mask2former-swinl-ade20k | portable | 71.9 ms / 1194 / 1912 | 96.1 ms / 1698 / 3182 | 90.5 ms / 1022 / 1542 | 128.1 ms / 2702 / 2940 |
| mask2former-swinl-ade20k | kernels | 45.3 ms / 1194 / 1816 | 60.5 ms / 1699 / 3056 | 29.7 ms / 759 / 982 | 28.4 ms / 905 / 1114 |
| oneformer-swinl-ade20k | portable | 86.2 ms / 1295 / 1940 | 120.8 ms / 2220 / 3960 | 124.0 ms / 1762 / 2266 | 219.7 ms / 6675 / 7048 |
| oneformer-swinl-ade20k | kernels | 59.0 ms / 1295 / 1858 | 85.4 ms / 2222 / 3854 | 36.8 ms / 805 / 928 | 142.3 ms / 6622 / 6940 |
| sapiens-seg-0.3b-goliath | portable | 131.3 ms / 1621 / 1960 | 132.2 ms / 1627 / 1964 | 132.8 ms / 1290 / 1608 | 144.7 ms / 1404 / 1710 |
| sapiens-seg-0.3b-goliath | kernels | 92.6 ms / 1621 / 1960 | 93.5 ms / 1627 / 1964 | 76.0 ms / 1292 / 1590 | 76.6 ms / 1406 / 1716 |
| sapiens-seg-1b-goliath | portable | 274.9 ms / 3238 / 3718 | 275.7 ms / 3245 / 3734 | 277.9 ms / 2892 / 3390 | 289.8 ms / 3006 / 3358 |
| sapiens-seg-1b-goliath | kernels | 185.7 ms / 3238 / 3718 | 186.6 ms / 3245 / 3734 | 162.2 ms / 2896 / 3330 | 162.8 ms / 3010 / 3392 |
| segformer-b0-ade20k | portable | 5.6 ms / 238 / 288 | 7.9 ms / 260 / 320 | 11.3 ms / 242 / 284 | 61.9 ms / 1997 / 2232 |
| segformer-b0-ade20k | kernels | 4.9 ms / 69 / 88 | 5.0 ms / 82 / 104 | 1.6 ms / 134 / 168 | 2.2 ms / 468 / 534 |
| segformer-b5-ade20k | portable | 28.3 ms / 469 / 668 | 36.7 ms / 707 / 958 | 35.7 ms / 437 / 620 | 84.7 ms / 2175 / 2432 |
| segformer-b5-ade20k | kernels | 26.6 ms / 470 / 668 | 33.7 ms / 708 / 958 | 15.0 ms / 356 / 466 | 12.2 ms / 630 / 838 |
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
| bisenet-face-parsing | portable | - | - | 3.2 ms / 151 / 200 | 12.0 ms / 552 / 604 |
| bisenet-face-parsing | kernels | - | - | 1.7 ms / 164 / 210 | 9.9 ms / 564 / 626 |
| sapiens2-seg-0.4b | portable | - | - | 121.1 ms / 1061 / 1338 | 136.5 ms / 1461 / 1558 |
| sapiens2-seg-0.4b | kernels | - | - | 60.6 ms / 1037 / 1360 | 73.4 ms / 1464 / 1640 |
| sapiens2-seg-1b | portable | - | - | 334.7 ms / 3090 / 3534 | 350.4 ms / 3491 / 3660 |
| sapiens2-seg-1b | kernels | - | - | 171.7 ms / 3068 / 3624 | 184.5 ms / 3496 / 3866 |
| segformer-b2-clothes | portable | - | - | 8.8 ms / 205 / 268 | 16.4 ms / 611 / 698 |
| segformer-b2-clothes | kernels | - | - | 2.4 ms / 160 / 218 | 3.1 ms / 474 / 578 |
| segformer-b5-face-parsing | portable | - | - | 22.5 ms / 331 / 396 | 30.2 ms / 733 / 776 |
| segformer-b5-face-parsing | kernels | - | - | 5.7 ms / 298 / 356 | 7.0 ms / 612 / 714 |
| segnext-mscan-b-ade20k | portable | - | - | 26.6 ms / 282 / 348 | 72.9 ms / 2038 / 2286 |
| segnext-mscan-b-ade20k | kernels | - | - | 6.3 ms / 185 / 262 | 5.6 ms / 504 / 642 |
| segnext-mscan-l-ade20k | portable | - | - | 40.0 ms / 322 / 430 | 83.4 ms / 2080 / 2340 |
| segnext-mscan-l-ade20k | kernels | - | - | 10.5 ms / 269 / 320 | 8.9 ms / 546 / 702 |
| segnext-mscan-s-ade20k | portable | - | - | 17.6 ms / 256 / 326 | 66.4 ms / 2012 / 2264 |
| segnext-mscan-s-ade20k | kernels | - | - | 3.7 ms / 159 / 222 | 3.5 ms / 480 / 596 |
| segnext-mscan-t-ade20k | portable | - | - | 15.9 ms / 239 / 286 | 66.9 ms / 1992 / 2236 |
| segnext-mscan-t-ade20k | kernels | - | - | 2.8 ms / 112 / 158 | 2.9 ms / 459 / 540 |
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

