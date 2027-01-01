# Other GPUs

The reference times and parity checks in these docs come from one RTX 5060 Ti 16 GB (sm_120). The A100, A10, L4, L40S
and RTX PRO 6000 pages are speed surveys, each result checked against the golden outputs. This page explains what runs on
other hardware, how to check your setup, and how to measure your GPU and send us the numbers.

## Overview: none, portable or kernels

`mode="auto"` takes the best entry of your row by itself. **Bold**: tested on at least one such card. The others follow from our code
and from the lists of NVIDIA, AMD and PyTorch (December 2026), nobody has tried them; for RTX 40, 30 and 20 the data center cards of the same
generation passed (L4 and L40S, A10, T4). `none`: PyTorch cannot use the GPU there, so models run on
the processor, in `portable`.

| GPU | Linux | WSL2 | Windows |
|---|---|---|---|
| **NVIDIA, consumer and workstation** | | | |
| RTX 50, RTX PRO Blackwell | **kernels** | **kernels** | **kernels** |
| RTX 40, 30, 20 and the RTX workstation cards of their time | kernels | kernels | kernels |
| GTX 16, T400 to T2000, MX450 | portable | portable | portable |
| GTX 10, GTX 900, GTX 750 | portable (1) | portable (1) | portable (1) |
| GTX 700 and older | none | none | none |
| **NVIDIA, data center** | | | |
| T4, A100, A10, L4, L40S, H100, B200 | **kernels** | kernels | kernels |
| A30, A40, H200, B300 | kernels | kernels | kernels |
| V100, P100, P40, M60 | portable (1) | portable (1) | portable (1) |
| K80 and older | none | none | none |
| Arm hosts: GH200, GB200, DGX Spark, Jetson Thor | kernels (2) | - | - |
| Jetson Orin | **kernels** | - | - |
| Jetson Xavier, TX2, Nano | none | - | - |
| **AMD, consumer and workstation** | | | |
| RX 9000, Radeon AI PRO R9000 (RDNA 4) | kernels | **kernels** | kernels (7) |
| RX 7000, Radeon PRO W7000 (RDNA 3) | kernels | **kernels** (3) | kernels |
| Ryzen chips with RDNA 3 or 3.5 graphics | kernels | kernels (4) | kernels |
| RX 6000, Radeon PRO W6000 (RDNA 2) | portable (5) | none | portable (5) |
| RX 5000 (RDNA 1) | portable (5) | none | portable (5) |
| Vega, RX 500 and older | none | none | none |
| **AMD, data center** | | | |
| Instinct MI100 to MI355X | portable | none | none |
| Radeon PRO V710 (RDNA 3) | kernels | none | **kernels** |
| Radeon PRO V620 (RDNA 2) | portable | none | none |
| **Others** | | | |
| Processor only | **portable** | **portable** | **portable** |
| Intel Arc | portable (6) | portable (6) | portable (6) |

On a Mac with Apple silicon: **portable**, and **kernels** for some families ([Apple silicon](apple.md#apple-silicon-mps)). Intel Macs: none, PyTorch
2.8 and newer has no build for them.

1. Only up to PyTorch 2.14, in its CUDA 12.6 build. [PyTorch 2.15 dropped it](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432),
   and with it NVIDIA drivers older than 580.
2. The driver compiles them on the first load.
3. AMD lists WSL2 for the RX 7900 and 7800 XT, and for the RX 9050, 7700 XT and 7600 only Linux and Windows
   ([AMD's table](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html), ROCm 10.2). `kernels` run wherever PyTorch finds the card.
4. AMD lists WSL2 for the Ryzen AI Max and most Ryzen AI, not for the Ryzen 100 and 200. AMD's
   [release notes](https://rocm.docs.amd.com/en/latest/about/release-notes.html) report memory errors on these chips under WSL2 with ROCm 10.2.
5. AMD offers [PyTorch packages](https://stable.repo.amd.com/rocm/whl-next/) for these chips. Of the cards, its table lists only the PRO W6800, on Linux.
6. Only with `device="xpu"` and Intel's build of PyTorch. Without it, models run on the processor.
7. Not tested there yet: the same kernels are right on RDNA 4 under WSL2, and on RDNA 3 under Windows. [Help test them](#help-test-amd-kernels-on-windows).

What decides:

- `kernels` need matrix units our code is written for: NVIDIA's tensor cores (since RTX 20 and T4) or the matrix instructions of
  RDNA 3 and 4. Consumer or data center makes no difference on NVIDIA.
- AMD's Instinct cards have matrix units of another kind and work in groups of 64 lanes instead of 32: they would need a port, not only
  another build.

`fastforks doctor` shows what your machine gets, and why.

## What runs where

`portable` is plain PyTorch and runs wherever PyTorch runs (CPU, any CUDA GPU, MPS). `kernels` adds our CUDA kernels.
For AMD GPUs see [below](#amd-gpus). On NVIDIA, `kernels` needs all of the following:

- Linux on x86-64 with glibc 2.28 or newer, Windows x64, or Jetson Orin with its own aarch64 builds.
- An NVIDIA GPU with tensor cores: compute capability 7.5 (T4, RTX 20) or newer.
- On x86-64 Linux, driver 525 or newer (CUDA 12.x): every kernel library has a CUDA 12.8 build. From driver 580 on
  (CUDA 13.x) some libraries load a CUDA 13.0 build instead, mostly 0-2 % faster per model (HITNet 13 %). This follows NVIDIA's
  [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html): native
  code built with any 12.x toolkit runs on every 12.x driver, 13.x code on every 13.x driver. We have not tested drivers
  older than a library's toolkit; one that rejects a library puts the model on `portable` (`auto`) or raises (`kernels`),
  and `fastforks doctor` lists such models. PTX needs a driver as new as the toolkit (12.8 or 13.0). The CUDA version of
  the installed PyTorch wheel is a separate requirement.
- On Jetson Orin, JetPack 6 (CUDA 12.6, cuDNN 9.3): the aarch64 builds are built and tested on an Orin Nano. To build them
  yourself, run `python tools/build_kernels.py --cuda-home /usr/local/cuda` on the board. They also carry compute_87 PTX,
  which the driver of a newer Arm host's GPU (Jetson Thor, DGX Spark, GH200) compiles on the first load; not tested on such
  a board. Version 0.5.1 has no builds for Arm hosts, `pip` installed 0.5.0 there. Older Jetsons (Xavier, Nano, TX2) ship
  Python and PyTorch versions too old for FastForks.
- On Windows, a driver that supports CUDA 13.0 for the Windows-specific builds (the DLLs and the MVSAnywhere cubin).
  These builds have no Windows CUDA 12.8 variants. OS-independent cubins follow the Linux rule above.
  See [CUDA kernels on Windows](plans/windows-kernels.md).
- cuDNN 9 (the copy torch ships), for the few convolutions that our kernels do not cover.
- One CUDA device per process for `kernels`.

On x86-64, each kernel library ships native code (SASS) for sm_75, 80, 86, 89, 90, 100 and 120, plus PTX for compute_80. A GPU uses
the exact SASS if there is one. Otherwise it uses SASS with the same major version and the highest lower minor,
otherwise the PTX, which the driver compiles on the first load.

| compute capability | example GPUs | `kernels` uses | tested |
|---|---|---|---|
| CPU | any | not available, `portable` only | yes |
| MPS | Apple silicon | Metal kernels for the families in the table below, else `portable` | M1 Pro ([usage](apple.md#apple-silicon-mps), [speed](devices/apple-m1-pro-16gb.md)); recent Metal changes not yet rechecked |
| < 7.5 | V100, GTX 10xx | not available, `portable` only | no |
| 7.5 without tensor cores | GTX 16xx, T400 to T2000, MX450 | not available, `portable` only | no |
| 7.5 | RTX 20xx, T4 | sm_75 | T4: 616 of 624 models pass their check, median of 34 models 1.5x faster than `portable`; RTX 20xx: no |
| 8.0 | A100, A30 | sm_80 | survey ([A100](devices/a100-sxm4-40gb.md)) |
| 8.6 | RTX 30xx, A10, A40, RTX A6000 | sm_86 | survey ([A10](devices/a10-22gb.md)) |
| 8.7 | Jetson Orin | sm_87 (aarch64) | survey ([Orin Nano Super](devices/jetson-orin-nano-super-8gb.md)) |
| 8.9 | RTX 40xx, L4, L40S, RTX 6000 Ada | sm_89 | survey ([L4](devices/l4-22gb.md), [L40S](devices/l40s-44gb.md)) |
| 9.0 | H100, H200 | sm_90 | H100: 70 of 72 models pass their check, median 1.6x faster than `portable` |
| 10.0 | B200, GB200 (x86-64 hosts only) | sm_100 | B200: all 21 models pass their check, median of 16 models 1.4x faster than `portable` |
| 10.3 | B300 | sm_100 | no |
| 9.0, 11.0, 12.1 (Arm hosts) | GH200, Jetson Thor, DGX Spark | compute_87 PTX of the aarch64 builds, JIT on first load | no |
| 12.0 | RTX 50xx, RTX PRO 6000 Blackwell | sm_120 | yes (RTX 5060 Ti); survey ([RTX PRO 6000](devices/rtx-pro-6000-96gb.md)) |
| 12.1 and newer minors | future 12.x GPUs | sm_120 | no |
| newer majors | future GPUs | compute_80 PTX, JIT on first load | no |

"Built but not tested" means the kernels compile for that target, but nobody has checked them against the reference outputs on
such a GPU. If `kernels` gives wrong results, or a different speed-up than [Benchmarks](benchmarks.md), please
[report it](#contributing-numbers). `portable` with fp16 is the same PyTorch code on every GPU.

Precision: on CUDA, the default `dtype=None` uses each model's tested reduced precision (float16, or bfloat16 for
DEFOM). GPUs before compute capability 8.0 (RTX 20, T4) have no fast bfloat16, so DEFOM computes in float32 there automatically.

`mode="auto"` (the default) picks `kernels` when it can load and falls back to `portable` otherwise. It logs the reason once
per load: at WARNING (visible with default logging) when kernels fails on a CUDA device, else at INFO. `mode="kernels"` never
falls back: it raises `BackendUnavailableError` / `KernelUnavailableError` with the reason and a remedy.

[CUDA graph replay](usage.md#video-and-repeated-sizes) is decided on your GPU while a model runs.

### AMD GPUs

`kernels` runs on AMD graphics cards of the generation RDNA 3 (RX 7000) or newer, with a ROCm build of PyTorch on x86-64
Linux, WSL2 or Windows. It needs ROCm 10.0 or newer (`torch.version.hip` 7.15): most tests ran with ROCm 10.2 and PyTorch 2.14, 58 models
on Windows also with ROCm 10.0 and PyTorch 2.13. With ROCm 7.2 some kernels returned wrong results, so models run `portable` there. That
includes ComfyUI's portable package for AMD (v0.50.0 has ROCm 7.2.1). Older cards (RX 6000 and before) lack the matrix
instructions our kernels are built on and run `portable`, and so do the Instinct cards for data centers. `mode="auto"` picks the right one.

| architecture | example GPUs | `kernels` uses | tested |
|---|---|---|---|
| gfx1100 | RX 7900 XTX, XT, GRE | gfx1100 | RX 7900 XTX under WSL2: 641 models, median 2.1x faster than `portable` |
| other RDNA 3 and 3.5 (gfx11) | RX 7800 XT, 7700 XT, 7600, laptop chips | gfx11-generic | Radeon PRO V710 (gfx1101, the chip of the RX 7800 XT) under Windows: 58 of 58 models match their references |
| RDNA 4 (gfx12) | RX 9070 XT, 9070, 9060 XT | gfx12-generic | RX 9070 XT under WSL2: 652 of 660 models match their references; not tuned, median of 13 models 2.2x faster than `portable` |
| older, or Instinct (gfx9) | RX 6000, MI200 to MI350 | not available, `portable` only | no |

If a PC has an AMD card and a processor with graphics, models load on the card unless you pass `device=`.

Under WSL2, ROCm 10.2 takes a pause of more than 30 s for a hung kernel, and the next launch can fail with `hipErrorIllegalAddress`.
`import fastforks` turns that check off (`ROCR_DISABLE_WAIT_TIMEOUT=1`), if it comes before the first use of the GPU, which
`torch.cuda.is_available()` already is. Otherwise a warning asks you to set the variable yourself.

On Windows, AMD's runtime copies to and from the GPU on an engine that does not always wait for the calculation: results then hold old or
missing data, with any PyTorch program. `import fastforks` switches that engine off (`PAL_DISABLE_SDMA=1`), and so do our ComfyUI nodes
when ComfyUI starts. If your program uses the GPU before it imports fastforks, set the variable yourself before Python starts.

#### Help test: AMD kernels on Windows

On Windows the kernels are tested on one RDNA 3 card, a Radeon PRO V710. On RDNA 4 they are on, but have never run on such a PC. If you have
an RX 9000, an hour of it settles that; an RX 7000 or a Ryzen with RDNA 3 graphics helps too. You need a current AMD driver, [Python 3.13](https://www.python.org/downloads/), Git and
60 GB of disk space; 40 GB are downloaded. In PowerShell:

```powershell
git clone -b dev/v0.5.2 https://github.com/kleinicke/fastforks
cd fastforks
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -U pip
.venv\Scripts\python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1100]==2.14.0+rocm10.2.0" "torchvision[device-gfx1100]==0.29.0+rocm10.2.0"
.venv\Scripts\python -m pip install -e . --group dev --group vision
.venv\Scripts\python tools\rocm_check.py --cover --crashes 2
```

Replace both `gfx1100` (RX 7900) by your card's: `gfx1101` RX 7800 XT and 7700 XT, `gfx1102` RX 7600, `gfx1201` RX 9070, `gfx1200` RX 9060, `gfx1151` Ryzen
AI Max, `gfx1150` Ryzen AI 9, `gfx1103` Ryzen 7040 and 8040. The check runs 58 small models that load every kernel library and compares each with
its reference. It starts with the smallest, stops after two crashes, and goes on where it was when you start it again. Please
[send us](#contributing-numbers) its last lines and `rows.jsonl` and `worker.log` from the folder `ff-check` in your user folder.
Afterwards delete that folder and the clone. If a model is wrong or crashes, `mode="portable"` runs it without our kernels.

### What each family runs on

Per family (families with the same support share a row; from the model cards; variants of a family share it). CPU: `portable`, float32 only.
`kernels` runs only on CUDA and on MPS (where listed); all other pairs run `portable`. fp32 / fp16 / bf16 = float32 / float16 / bfloat16.
"MPS portable (validated)" lists the dtypes checked on Apple silicon, the first is the default; `-` = not validated
there (`device="mps"` still tries, and an op MPS lacks raises).

<!-- capabilities:begin (tools/gen_docs.py, from the model cards) -->
| families | CUDA portable | CUDA kernels | MPS portable (validated) | MPS kernels (libraries, dtype) | MLX portable | MLX kernels (libraries, dtypes) |
|---|---|---|---|---|---|---|
| alexnet, alltracker, any2full, anysplat, bioclip, birefnet, bisenet, boq, c_foundationstereo, c_radio, cas_gwcnet, clip, clipseg, cotracker, dat, deit, densenet, depth_anything_3, depth_anything_3_multiview, depth_pro, depthfm, depthsplat, detr, dfine, dinov2, dinov2_linear, dinov2_linear_cls, dinov3, dlnr, drct, edgetam, ema_vfi, eomt, eva02, fast_acvnet, film, flexglue, florence2, flowseek, gemx, geocalib, gfpgan, gimm_vfi, gmflow, gwcnet, hat, hed, hrnet, image_text, insid3, inspyrenet, lama, lineart_anime, lingbot_depth, lingbot_map, locotrack, loftr, lotus, lvface, lwdetr, mapanything, marigold, marigold_normals, mask2former, matanyone, megaflow, megaloc, metric3d, midas, mlsd, mobile_sam, mobilenetv1, mvsanywhere, nafnet, neuflow_v2, nlf, nnfoundation, nsfw_vit, omni_dc, oneformer, parseq, patchmatchnet, pi3, pointdit, ppocrv5, ppocrv6, prompt_depth_anything, psmnet, rcnn, recover, repvit, restormer, retinaface, rfdetr, rfdetr_keypoint, rife, rtdetrv2, rtmdet, rtmo, s2m2, sam, sam2, sam3, sam3dbody, sam_hq, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, shufflenetv2, siglip, siglip2, squeezenet, stablenormal, starnet, swin2sr, swinir, table_transformer, tapir, tapnext, tipsv2, totalsegmentator, triposr, u2net, unik3d, uvdoc, vgg, vggt_omega, video_depth_anything, vit, vitmatte, vjepa2, waft, waft_stereo, wd_tagger, yunet, zipdepth, zoedepth | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | - |
| coatnet, convnext, convnext_features, convnextv2, davit, dinov3_convnext, document_figure, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, fastvit, focalnet, hgnetv2, inception_v3, mobilenetv2, mobilenetv3, mobilenetv4, pplcnet, regnet, resnet, shvit, swin, tinyvit | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | cnn_mlx fp32/fp16 |
| anycalib, ben2, dedode, deepforest, gnm_head, gnm_landmarks, grounding_dino, memflow, memfof, nninteractive, owlv2, resplat, romav1, track_on, unidepth_v2 | fp16 | fp16 | fp32 | - | fp32/fp16 | - |
| rtmpose | fp16 | fp16 | fp32/fp16 | pose_metal fp32 | fp32/fp16 | - |
| aanet, bridgedepth, cfnet, great_igev, hitnet, igev_stereo, las2, mocha_stereo, monster, monster_plusplus, nmrf | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | - |
| anyline, compact, isnet, realesrgan, span, teed, yolox | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | conv_mlx fp32/fp16 |
| foundationstereo, igev_plusplus, selective_igev | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | graph_mlx fp32/fp16 |
| depth_anything_v2 | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | dpt_mlx fp32/fp16 |
| lineart, rt_monster_plusplus, segformer, segnext | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | graph_mlx fp32/fp16 |
| raft, sea_raft | fp16 | fp16 | fp32/fp16 | flow_metal fp16 | fp32/fp16 | - |
| perception_encoder | fp16 | fp16 | fp32/fp16 | vit_metal fp16 | fp32/fp16 | - |
| codeformer, mmseg, pidinet, realplksr | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | conv_mlx, graph_mlx fp32/fp16 |
| loma, loopmap | bf16 | fp16 | fp32 | - | fp32/fp16 | - |
| vitpose | fp16 | fp16 | fp32/fp16 | pose_metal fp16 | fp32/fp16 | - |
| efficientvit_sam | fp16 | fp16 | fp32 | - | fp32 | - |
| moge | fp16 | fp16 | fp32/fp16 | sparse_metal fp32 | fp32/fp16 | - |
| raft_stereo | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | conv_mlx, graph_mlx fp32/fp16 |
| flowformer | fp32 | fp32 | fp32/fp16 | - | fp32/fp16 | - |
| seedvr2 | bf16 | bf16 | - | - | bf16/fp16 | - |
| xfeat | fp32 | fp16 | fp32 | - | fp32 | - |
| lightglue | fp32 | fp16 | fp32 | - | fp32/fp16 | - |
| marigold_v2 | bf16 | bf16 | - | - | bf16 | - |
| romav2 | bf16 | bf16 | fp32 | roma_metal fp32 | fp32/fp16 | roma_mlx, dpt_mlx, graph_mlx fp32/fp16 |
| defom_stereo | bf16 | fp16 | fp32 | stereo_metal fp16 | fp32/fp16 | - |
| pi3x | bf16 | fp16 | fp32/fp16 | - | fp32/fp16 | - |
| mediapipe_hand | fp16 | - | fp32 | - | fp32 | - |
| mediapipe_face | fp16 | - | fp32/fp16 | - | fp32 | - |
| mvsplat | fp16 | fp16 | fp32/fp16 | mvsplat_metal fp32 | fp32/fp16 | conv_mlx, graph_mlx fp32/fp16 |
| crestereo | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | crestereo_mlx, graph_mlx fp32/fp16 |
| vggt | fp16 | fp16 | fp32/fp16 | vggt_metal fp32 | fp32/fp16 | - |
| cellpose_sam | fp16 | fp16 | fp32/fp16/bf16 | - | fp32/fp16 | - |
<!-- capabilities:end -->

On MPS (Apple silicon), `portable` works for every validated family and `mode="auto"` picks the Metal `kernels` where the card lists
`mps_kernels` (`card.kernel_libs_on(device)` returns the Metal libraries there, the CUDA ones elsewhere). The Metal kernels compile on
the device at first use. They were written and tested on an M1 Pro only; the changes of 2026-11-04 (`mps.adapt` on
all Metal runners, `win_rpe_attn` sentinel, kernel input guards, `rectify` in float64 on CPU) still need a check on a Mac.

The pose and Perception Encoder Metal paths (2026-11-09, M1 Pro) cover the memory-bound parts only and leave the
rest on PyTorch: `vit_metal` rotates PE's q / k in one pass; `pose_metal` runs ViTPose's patch embedding and
deconvolutions as GEMMs plus a Metal overlap-add, DARK decoding in one pass, and RTMPose's OpenCV-exact crops.
RTMPose's `kernels` stays fp32 on MPS (fp16 is not faster there and moves unsure keypoints more).

### Kernel libraries per family

Each family's kernels backend needs these libraries; `fastforks env` shows whether a binary exists for your GPU.

<!-- libraries:begin (tools/gen_docs.py, from the model cards) -->
| library | families |
|---|---|
| `acv_volume` | fast_acvnet |
| `affine_silu` | sapiens |
| `aliked_sddh` | lightglue |
| `aliked_stem` | flexglue, lightglue |
| `birefnet_ops` | birefnet |
| `box_nms` | retinaface, rtmo, yunet |
| `cellpose_ops` | cellpose_sam |
| `cfnet_volume` | cas_gwcnet, cfnet, gwcnet, psmnet |
| `cfs` | c_foundationstereo |
| `channel_attn` | dat, dlnr, florence2, restormer |
| `cotracker_corr` | cotracker |
| `cotracker_window` | cotracker |
| `crestereo` | crestereo |
| `cudnn_hacc` | aanet, alexnet, alltracker, anycalib, anyline, anysplat, ben2, bioclip, birefnet, bisenet, boq, bridgedepth, c_foundationstereo, c_radio, cas_gwcnet, cfnet, clip, clipseg, coatnet, codeformer, compact, convnextv2, cotracker, crestereo, dat, davit, dedode, deepforest, defom_stereo, deit, densenet, depthfm, depthsplat, detr, dfine, dinov2_linear_cls, dlnr, document_figure, drct, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eomt, eva02, fast_acvnet, fastvit, film, florence2, flowformer, flowseek, focalnet, foundationstereo, geocalib, gfpgan, gimm_vfi, gmflow, gnm_head, gnm_landmarks, great_igev, gwcnet, hat, hgnetv2, hrnet, igev_plusplus, igev_stereo, inception_v3, isnet, lama, las2, lightglue, lineart, lineart_anime, lingbot_map, locotrack, loftr, loma, loopmap, lotus, lwdetr, mapanything, marigold, marigold_normals, mask2former, matanyone, megaflow, memflow, memfof, metric3d, midas, mlsd, mmseg, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, mocha_stereo, monster, monster_plusplus, mvsanywhere, mvsplat, nafnet, neuflow_v2, nmrf, nninteractive, nsfw_vit, omni_dc, oneformer, patchmatchnet, perception_encoder, pi3x, pplcnet, ppocrv5, psmnet, raft, raft_stereo, rcnn, realesrgan, realplksr, recover, regnet, repvit, resnet, resplat, restormer, retinaface, rfdetr, rfdetr_keypoint, rife, romav1, romav2, rt_monster_plusplus, rtdetrv2, rtmdet, rtmo, rtmpose, s2m2, sam, sam2, sam3, sam_hq, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, seedvr2, segnext, selective_igev, shufflenetv2, shvit, siglip, siglip2, span, squeezenet, stablenormal, starnet, swin, swin2sr, swinir, table_transformer, tapir, teed, totalsegmentator, track_on, u2net, unidepth_v2, uvdoc, vgg, vggt, vggt_omega, vit, vitmatte, vitpose, waft, waft_stereo, wd_tagger, xfeat, yolox, yunet, zoedepth |
| `cv_resample` | anyline, depth_anything_3, depth_anything_3_multiview, geocalib, hed, lineart, lineart_anime, mlsd, pidinet, prompt_depth_anything, teed |
| `dat_interaction` | dat, drct, hat, sapiens2_normal, swin2sr, swinir |
| `deform_conv` | aanet, birefnet, lightglue |
| `depthsplat_corr` | depthsplat, mvsplat, resplat |
| `detr_decoder` | dfine, rtdetrv2 |
| `detr_ops` | detr, dfine, lwdetr, rcnn, rfdetr, rfdetr_keypoint, rtdetrv2 |
| `dpt_fused` | any2full, anycalib, anysplat, boq, bridgedepth, c_foundationstereo, cellpose_sam, dedode, defom_stereo, depth_anything_3, depth_anything_3_multiview, depth_anything_v2, depth_pro, depthsplat, dinov2, dinov2_linear, dinov3, eomt, flowseek, foundationstereo, gemx, gfpgan, gnm_head, gnm_landmarks, insid3, lingbot_depth, lingbot_map, loma, loopmap, mapanything, megaflow, megaloc, memfof, metric3d, midas, moge, monster, monster_plusplus, mvsanywhere, nafnet, omni_dc, pi3, pi3x, pointdit, prompt_depth_anything, recover, resplat, romav1, romav2, rt_monster_plusplus, sam, sam2, sam3, sam3dbody, sam_hq, sapiens, tipsv2, track_on, triposr, unidepth_v2, unik3d, vggt, vggt_omega, video_depth_anything, vitmatte, vjepa2, waft, waft_stereo, zoedepth |
| `dpt_resize` | depth_anything_3, depth_anything_3_multiview |
| `dual_softmax` | dedode, loftr, loma, xfeat |
| `dw_conv` | alexnet, alltracker, bioclip, bridgedepth, c_foundationstereo, c_radio, clip, coatnet, convnext, convnext_features, convnextv2, dat, davit, dedode, deit, densenet, dfine, dinov2_linear_cls, dinov3_convnext, dlnr, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eomt, eva02, fast_acvnet, fastvit, flexglue, florence2, flowseek, focalnet, foundationstereo, geocalib, gnm_landmarks, great_igev, hgnetv2, hrnet, igev_plusplus, igev_stereo, inception_v3, loma, megaflow, memflow, memfof, mlsd, mmseg, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, mocha_stereo, nlf, nmrf, nsfw_vit, perception_encoder, pidinet, pplcnet, ppocrv5, ppocrv6, recover, regnet, repvit, resnet, restormer, retinaface, rfdetr, romav1, romav2, rtmdet, rtmo, rtmpose, sam2, sea_raft, segformer, segnext, selective_igev, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, tapir, tinyvit, track_on, vgg, vit, wd_tagger, yolox, yunet, zipdepth |
| `dw_conv15` | memflow |
| `edge_components` | anyline |
| `ema_vfi` | ema_vfi |
| `ema_warp` | ema_vfi, film, gimm_vfi, rife |
| `entmax_top` | flexglue |
| `fastbb` | alltracker, bridgedepth, cotracker, crestereo, defom_stereo, depthsplat, dlnr, flowformer, gmflow, memflow, mvsplat, nmrf, resplat, restormer, track_on |
| `few_rows` | anysplat, lingbot_map, vggt |
| `ffs_cutlass` | c_foundationstereo |
| `fft_layout` | lama |
| `flash_hacc` | alltracker, any2full, anycalib, anysplat, ben2, bioclip, birefnet, boq, bridgedepth, c_foundationstereo, c_radio, cellpose_sam, clip, clipseg, coatnet, cotracker, davit, dedode, defom_stereo, deit, depth_anything_3, depth_anything_3_multiview, depth_anything_v2, depth_pro, depthfm, depthsplat, detr, dfine, dinov2, dinov2_linear, dinov2_linear_cls, dinov3, drct, edgetam, efficientvit_sam, eomt, eva02, flexglue, florence2, flowformer, flowseek, foundationstereo, gemx, gmflow, gnm_head, gnm_landmarks, grounding_dino, image_text, insid3, lightglue, lingbot_depth, lingbot_map, locotrack, loma, loopmap, lotus, lvface, lwdetr, mapanything, marigold, marigold_normals, marigold_v2, mask2former, matanyone, megaflow, megaloc, memflow, metric3d, midas, mobile_sam, moge, monster, monster_plusplus, mvsanywhere, mvsplat, neuflow_v2, nmrf, nnfoundation, nsfw_vit, omni_dc, oneformer, owlv2, parseq, perception_encoder, pi3, pi3x, pointdit, prompt_depth_anything, resplat, rfdetr, rfdetr_keypoint, romav1, romav2, rt_monster_plusplus, rtdetrv2, s2m2, sam, sam2, sam3, sam3dbody, sam_hq, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, segformer, siglip, siglip2, stablenormal, swin, table_transformer, tapnext, tinyvit, tipsv2, track_on, triposr, unidepth_v2, unik3d, vggt, vggt_omega, video_depth_anything, vit, vitmatte, vitpose, vjepa2, waft, waft_stereo, wd_tagger, zoedepth |
| `flow_upsample` | flowformer, flowseek, gmflow, memfof, neuflow_v2, recover |
| `frame_attn` | grounding_dino, loftr, track_on, video_depth_anything |
| `fs` | c_foundationstereo, foundationstereo |
| `fvm_conv` | aanet, alexnet, alltracker, any2full, anycalib, anyline, anysplat, ben2, bioclip, birefnet, bisenet, boq, bridgedepth, c_foundationstereo, c_radio, cas_gwcnet, cfnet, clip, clipseg, coatnet, codeformer, compact, convnext, convnext_features, convnextv2, cotracker, crestereo, dat, davit, dedode, deepforest, defom_stereo, deit, densenet, depthfm, depthsplat, detr, dfine, dinov2, dinov2_linear_cls, dinov3_convnext, dlnr, document_figure, drct, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eomt, eva02, fast_acvnet, fastvit, film, flexglue, florence2, flowformer, flowseek, focalnet, foundationstereo, geocalib, gfpgan, gimm_vfi, gmflow, gnm_head, gnm_landmarks, great_igev, grounding_dino, gwcnet, hat, hed, hgnetv2, hitnet, hrnet, igev_plusplus, igev_stereo, image_text, inception_v3, inspyrenet, isnet, lama, las2, lightglue, lineart, lineart_anime, lingbot_map, locotrack, loftr, loma, loopmap, lotus, lvface, lwdetr, mapanything, marigold, marigold_normals, mask2former, matanyone, megaflow, megaloc, memflow, memfof, metric3d, midas, mlsd, mmseg, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, mocha_stereo, monster, monster_plusplus, mvsanywhere, mvsplat, nafnet, neuflow_v2, nlf, nmrf, nnfoundation, nninteractive, nsfw_vit, omni_dc, oneformer, owlv2, parseq, patchmatchnet, perception_encoder, pi3, pi3x, pidinet, pplcnet, ppocrv5, ppocrv6, psmnet, raft, raft_stereo, rcnn, realesrgan, realplksr, recover, regnet, repvit, resnet, resplat, restormer, retinaface, rfdetr, rfdetr_keypoint, rife, romav1, romav2, rt_monster_plusplus, rtdetrv2, rtmdet, rtmo, rtmpose, s2m2, sam, sam2, sam3, sam3dbody, sam_hq, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, sea_raft, seedvr2, segformer, segnext, selective_igev, shufflenetv2, shvit, siglip, siglip2, span, squeezenet, stablenormal, starnet, swin, swin2sr, swinir, table_transformer, tapir, tapnext, teed, tinyvit, tipsv2, totalsegmentator, track_on, u2net, unidepth_v2, uvdoc, vgg, vggt, vggt_omega, vit, vitmatte, vitpose, waft, waft_stereo, wd_tagger, xfeat, yolox, yunet, zipdepth, zoedepth |
| `fvm_extra` | alexnet, bioclip, c_radio, clip, coatnet, convnextv2, davit, deit, densenet, dinov2_linear_cls, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, focalnet, gnm_landmarks, hgnetv2, hrnet, inception_v3, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, perception_encoder, pplcnet, regnet, repvit, resnet, retinaface, rtmdet, rtmo, rtmpose, segformer, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, vgg, vit, wd_tagger, yolox, yunet |
| `fvm_mb` | alexnet, bioclip, c_radio, clip, coatnet, convnextv2, davit, deit, densenet, dinov2_linear_cls, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, focalnet, gnm_landmarks, hgnetv2, hrnet, inception_v3, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, perception_encoder, pplcnet, regnet, repvit, resnet, retinaface, rtmdet, rtmo, rtmpose, segformer, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, vgg, vit, wd_tagger, yolox, yunet |
| `fvm_r3` | alexnet, bioclip, c_radio, clip, coatnet, convnextv2, davit, deit, densenet, dinov2_linear_cls, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, focalnet, gnm_landmarks, hgnetv2, hrnet, inception_v3, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, perception_encoder, pplcnet, regnet, repvit, resnet, retinaface, rtmdet, rtmo, rtmpose, segformer, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, vgg, vit, wd_tagger, yolox, yunet |
| `fvm_seg` | convnext, convnext_features, dinov3_convnext, flexglue, grounding_dino, mask2former, oneformer |
| `gdino` | grounding_dino |
| `gimm_splat` | gimm_vfi |
| `gmflow` | gmflow, neuflow_v2 |
| `gmflow_match` | gmflow, megaflow, neuflow_v2 |
| `group_silu` | codeformer, depthfm, depthsplat, lotus, marigold, marigold_normals, mask2former, mvsplat, oneformer, pi3x, resplat, seedvr2, segnext, stablenormal, waft_stereo |
| `gru_conv` | c_foundationstereo, crestereo, defom_stereo, flowformer, foundationstereo, gimm_vfi, gmflow, great_igev, igev_plusplus, igev_stereo, las2, metric3d, monster, monster_plusplus, raft, raft_stereo, rt_monster_plusplus, s2m2, selective_igev |
| `gsraster` | resplat |
| `halo_conv` | hrnet |
| `head_conv` | matanyone |
| `hitnet` | hitnet |
| `igev` | aanet, ben2, bisenet, c_foundationstereo, cas_gwcnet, cfnet, codeformer, crestereo, dedode, defom_stereo, dlnr, fast_acvnet, great_igev, gwcnet, igev_plusplus, igev_stereo, isnet, las2, lightglue, lineart, loftr, loma, metric3d, mlsd, mmseg, mocha_stereo, monster, monster_plusplus, mvsanywhere, ppocrv5, psmnet, rt_monster_plusplus, selective_igev, u2net, uvdoc, vitmatte, waft, waft_stereo |
| `igevpp` | great_igev, igev_plusplus, igev_stereo, las2, mocha_stereo, monster, monster_plusplus, rt_monster_plusplus, selective_igev |
| `image_normalize` | flexglue, inspyrenet, matanyone |
| `kept_attention` | memflow |
| `key_sampling` | loopmap |
| `keypoint_nms` | xfeat |
| `knn_attention` | resplat |
| `lightglue_ops` | lightglue |
| `ln_rope` | flexglue |
| `locotrack_sample` | alltracker, locotrack, tapir, tapnext |
| `loma_descriptor` | dedode, loma |
| `map_geometry` | mapanything |
| `mask_up` | eomt, mask2former, oneformer |
| `mhr_rig` | sam3dbody |
| `mocha` | dlnr, mocha_stereo |
| `monster_gwc` | rt_monster_plusplus |
| `msda` | grounding_dino, track_on |
| `mvsanywhere` | mvsanywhere |
| `nafnet_gate` | nafnet |
| `nf4` | marigold_v2, seedvr2 |
| `nmf` | geocalib, segnext |
| `norm_act` | codeformer, lightglue, waft_stereo |
| `ocr_levels` | ppocrv5, ppocrv6, rtmdet, yolox |
| `omni_cg` | omni_dc |
| `patch_fill` | any2full |
| `patchmatchnet` | patchmatchnet |
| `pil_resample` | florence2, parseq, table_transformer |
| `pinhole_fit` | anycalib, geocalib |
| `pointdit_norm` | pointdit |
| `pose_heatmap` | sapiens2_pose |
| `pose_warp` | hrnet, rtmo, rtmpose |
| `qk_cosine` | swin2sr |
| `raft` | dlnr, raft_stereo |
| `raft_flow` | film (linux:sm_120), flowformer, flowseek, gimm_vfi, gmflow, megaflow, memflow, memfof, neuflow_v2, raft, sea_raft |
| `recover_motion` | recover |
| `resize_cat` | isnet, lightglue, u2net |
| `rfdetr_input` | rfdetr, rfdetr_keypoint |
| `romav2` | romav1, romav2 |
| `rope_affine` | anysplat, depth_anything_3 (linux:sm_120, linux:sm_87), depth_anything_3_multiview (linux:sm_120, linux:sm_87), lingbot_map, megaflow, pi3, pi3x, vggt |
| `s2m2` | s2m2 |
| `sam3_fpn` | rfdetr, sam3, track_on |
| `sam3_resize` | sam3 |
| `sam3_tracker` | edgetam, sam2, sam3 |
| `sam_ops` | sam, sam_hq, vitmatte |
| `sapiens2_ops` | sapiens2, sapiens2_normal, sapiens2_pose |
| `seg_up` | eomt, gfpgan, mask2former, matanyone, mmseg, patchmatchnet, sapiens, segformer, segnext |
| `shift_windows` | drct, hat, swin2sr, swinir |
| `slide_seg` | dinov2_linear |
| `smish` | anyline, teed |
| `soma_fit` | gemx |
| `sparse_conv` | moge |
| `sr_conv` | compact, ema_vfi, gimm_vfi, realesrgan, span |
| `sr_ops` | compact, ema_vfi, gimm_vfi, realesrgan, span |
| `stereo_ops` | aanet, bridgedepth, c_foundationstereo, dlnr, fast_acvnet, foundationstereo, great_igev, igev_plusplus, igev_stereo, las2, mocha_stereo, monster, monster_plusplus, nmrf, rife, rt_monster_plusplus, selective_igev |
| `stereo_regress` | cas_gwcnet, gwcnet, psmnet |
| `stereo_warp` | monster, monster_plusplus, waft, waft_stereo |
| `style_weights` | gfpgan |
| `swin_attn` | ben2, birefnet, grounding_dino, inspyrenet, mask2former, oneformer |
| `swin_mlp` | drct, hat, swin2sr, swinir |
| `tapnext_state` | tapnext |
| `topk_readout` | matanyone |
| `torch_ln` | alltracker, any2full, anycalib, anysplat, ben2, bioclip, birefnet, boq, bridgedepth, c_foundationstereo, c_radio, cellpose_sam, clip, clipseg, coatnet, convnext, convnext_features, convnextv2, cotracker, dat, davit, dedode, deit, depth_anything_3 (linux:sm_120, linux:sm_87), depth_anything_3_multiview (linux:sm_120, linux:sm_87), depth_anything_v2, depth_pro, depthfm, depthsplat, detr, dfine, dinov2, dinov2_linear, dinov2_linear_cls, dinov3, dinov3_convnext, dlnr, drct, edgetam, efficientvit_sam, ema_vfi, eomt, eva02, flexglue, florence2, flowformer, flowseek, focalnet, foundationstereo, gemx, gmflow, gnm_head, gnm_landmarks, great_igev, grounding_dino, hat, image_text, insid3, inspyrenet, lingbot_map, loftr, loma, loopmap, lotus, lvface, lwdetr, mapanything, marigold, marigold_normals, mask2former, matanyone, megaflow, megaloc, memfof, metric3d, midas, mobile_sam, moge, mvsanywhere, mvsplat, nafnet, neuflow_v2, nmrf, nsfw_vit, omni_dc, oneformer, owlv2, parseq, perception_encoder, pi3, pi3x, pointdit, prompt_depth_anything, recover, resplat, restormer, rfdetr, rfdetr_keypoint, romav1, romav2, rt_monster_plusplus, rtdetrv2, s2m2, sam, sam2, sam3, sam3dbody, sam_hq, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, sea_raft, segformer, segnext, siglip, siglip2, stablenormal, swin, swin2sr, swinir, table_transformer, tapir, tapnext, tinyvit, tipsv2, track_on, triposr, unidepth_v2, unik3d, vggt, vggt_omega, vit, vitmatte, vitpose, vjepa2, waft, waft_stereo, wd_tagger, zoedepth |
| `torch_resize` | aanet, alexnet, alltracker, any2full, anycalib, anysplat, ben2, bioclip, birefnet, bisenet, boq, bridgedepth, c_foundationstereo, c_radio, cas_gwcnet, cfnet, clip, clipseg, coatnet, convnext, convnext_features, convnextv2, cotracker, crestereo, dat, davit, dedode, deepforest, defom_stereo, deit, densenet, depth_anything_3, depth_anything_3_multiview, depth_anything_v2, depth_pro, depthfm, depthsplat, detr, dfine, dinov2, dinov2_linear_cls, dinov3, dinov3_convnext, dlnr, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eomt, eva02, fastvit, film, flexglue, flowseek, focalnet, foundationstereo, geocalib, gimm_vfi, gmflow, grounding_dino, hat, hed, hgnetv2, image_text, inception_v3, insid3, inspyrenet, isnet, las2, lightglue, lineart, lineart_anime, lingbot_depth, lingbot_map, locotrack, loftr, loma, loopmap, lotus, lvface, lwdetr, mapanything, marigold, marigold_normals, mask2former, matanyone, megaflow, megaloc, memflow, memfof, metric3d, midas, mlsd, mmseg, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, mocha_stereo, moge, monster, monster_plusplus, mvsanywhere, mvsplat, nafnet, neuflow_v2, nlf, nsfw_vit, omni_dc, oneformer, owlv2, patchmatchnet, perception_encoder, pi3, pi3x, pidinet, pointdit, pplcnet, ppocrv5, ppocrv6, prompt_depth_anything, psmnet, regnet, repvit, resnet, resplat, retinaface, rfdetr, romav1, romav2, rt_monster_plusplus, rtdetrv2, rtmdet, rtmo, rtmpose, s2m2, sam, sam2, sam3dbody, sam_hq, sapiens, sapiens2, sapiens2_normal, segformer, segnext, selective_igev, shufflenetv2, shvit, siglip, siglip2, squeezenet, stablenormal, starnet, swin, swin2sr, swinir, tapir, tapnext, tinyvit, tipsv2, track_on, triposr, u2net, unidepth_v2, unik3d, uvdoc, vgg, vggt, vggt_omega, video_depth_anything, vit, vitmatte, vjepa2, waft, waft_stereo, wd_tagger, xfeat, yolox, yunet, zipdepth, zoedepth |
| `triposr_ops` | triposr |
| `vggt_omega` | loopmap, vggt_omega |
| `vit_gemm` | ben2, birefnet, depth_anything_3 (linux:sm_120, linux:sm_87), depth_anything_3_multiview (linux:sm_120, linux:sm_87), depthfm, dinov2, dinov3, eomt, flexglue, gemx, gmflow, insid3, inspyrenet, lightglue, lotus, mapanything, marigold, marigold_normals, marigold_v2, nafnet, nnfoundation, pointdit, resplat, romav2, sam3, sam3dbody, sapiens2, sapiens2_normal, sapiens2_pose, stablenormal, track_on, triposr |
| `vjepa2_ops` | vjepa2 |
| `vol_norm` | lineart, lineart_anime, nnfoundation, nninteractive, totalsegmentator |
| `zoe_attractor` | zoedepth |
<!-- libraries:end -->

## Check your setup

```bash
fastforks env
```

This prints the fastforks, Python, torch, CUDA, cuDNN and driver versions, and the GPU with its compute capability.
For each kernel library it shows which binary your GPU would use and whether it is already downloaded.
`fastforks doctor` prints the same after a list of the models that cannot run here, or that run on `portable` because
their kernels cannot load, with the reason and the fix. Example of `fastforks env` on the
tested machine (RTX 5060 Ti, 2026-10-27):

```text
fastforks              0.5.1
python                 3.12.15 (linux x86_64)
torch                  2.14.1+cu130 (CUDA 13.0, cuDNN 92400)
driver                 supports CUDA 13.2
gpu                    NVIDIA GeForce RTX 5060 Ti, sm_120
kernels cfs            sm_120, local
kernels crestereo      sm_120, local
kernels cudnn_hacc     our conv kernels (fvm_conv); cuDNN for the few they do not take (cuDNN 9.24.0)
kernels fastbb         sm_120, local
kernels fs             sm_120, local
kernels fvm_conv       sm_120, local
kernels hitnet         sm_120, local
kernels igev           sm_120, local
kernels raft           sm_120, local
kernels s2m2           sm_120, local
```

Possible states of a kernel library:

| state | meaning |
|---|---|
| `sm_XY, local` | ready |
| `sm_XY, not downloaded yet (fastforks download --kernels)` | downloaded on the first `kernels` load, or now with `fastforks download MODEL --kernels` |
| `compute_80 (PTX, JIT-compiled on first load), local` | no native code for this GPU: the first load takes longer and speed is untested |
| `unusable here: no binary for sm_XY ...` or `... has no tensor cores ...` | GPU older than RTX 20, or a GTX 16: `portable` only |
| `..., but needs a driver for CUDA >= 13.0 (have ...)` | update the NVIDIA driver |
| `built for ...; no CUDA GPU` | no GPU visible to torch |
| `cuDNN plans ... (unusable: ...)` | torch's cuDNN 9 (`libcudnn.so.9`) cannot be loaded: reinstall torch |

Which backend a loaded model uses:

```python
import logging

from fastforks import stereo

logging.basicConfig(level=logging.INFO)  # shows every backend choice, e.g. "kernels unavailable (...); using portable"
model = stereo.load("las2-s")
print(model.backend.mode)  # "kernels" or "portable"
stereo.load("las2-s", mode="kernels")  # raises with the reason instead of falling back
```

Offline machines: download weights and kernels on a machine with internet, copy the cache, and point
`FASTFORKS_CACHE` at the copy.

```bash
fastforks download las2-s depth-anything-v2-s --kernels --all-archs   # --all-archs: binaries for every target
# copy the cache folder (see FASTFORKS_CACHE) to the offline machine, then there:
export FASTFORKS_CACHE=/path/to/copy FASTFORKS_OFFLINE=1
```

### Common errors

| message contains | fix |
|---|---|
| `no binary for sm_70` (or older) | GPU older than compute capability 7.5: use `mode="portable"` (or `auto`) |
| `update the NVIDIA driver to >= 580` (or another version) | the driver is too old for this library; `fastforks doctor` lists the models it keeps on `portable` |
| `backend API is not usable: ...` | torch's cuDNN 9 (`libcudnn.so.9`) cannot be loaded: reinstall torch |
| `cannot download ... fastforks download --kernels` | no network: download on another machine, set `FASTFORKS_CACHE` to a copy of the cache (see Offline machines above) |
| `built for Linux x86-64` / `needs a CUDA device` / `ROCm/HIP` | `portable` only on this host |
| `kernels already runs on cuda:0 in this process` | the kernels and their buffers are per process: use one process per GPU |

## Measure your GPU

`fastforks bench` times one model on a synthetic image (a pair for stereo). It runs 4 warm-up calls, then prints the
median of `--runs` calls and the peak memory of the torch allocator:

```bash
fastforks bench las2-s --mode kernels --size 375x1242 --runs 20
fastforks bench las2-s --mode portable --size 375x1242 --runs 20
```

Output of the two commands on the tested machine (2026-11-05):

```text
las2-s@1 375x1242 kernels float16: 4.0 ms (median of 20), peak 115 MiB allocated / 326 MiB reserved
las2-s@1 375x1242 portable float16: 20.5 ms (median of 20), peak 302 MiB allocated / 330 MiB reserved
```

To measure the models of the [Benchmarks](benchmarks.md) tables in both modes and save everything to one file:

```bash
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
out=fastforks_bench_$gpu.txt
fastforks env > "$out"
for m in las2-s hitnet-eth3d s2m2-s igev-stereo-sceneflow crestereo-eth3d depth-anything-v2-s; do
  for mode in kernels portable; do
    fastforks bench "$m" --mode "$mode" --size 375x1242 --runs 20 2>&1 | tee -a "$out"
  done
done
```

Close other GPU programs first. Laptop GPUs and GPUs without a fixed clock vary by 5-10 % between runs, so run the
loop twice and report both runs.

Check that `kernels` and `portable` agree on your GPU:

```python
import numpy as np

from fastforks import stereo

rng = np.random.default_rng(0)
left = rng.integers(0, 256, (375, 1242, 3), dtype=np.uint8)
right = np.roll(left, -8, axis=1)
a = stereo.load("las2-s", mode="kernels")(left, right).disparity
b = stereo.load("las2-s", mode="portable")(left, right).disparity
print("max |kernels - portable| px:", (a - b).abs().max().item(), "mean:", (a - b).abs().mean().item())
```

On the tested machine this prints `max |kernels - portable| px: 4.794837951660156 mean: 0.1790103018283844` (2026-10-27).
Random images have no real structure, so single pixels can differ by several pixels of disparity: compare the mean. The GPU reference tests compare both modes with one stored reference output on a
synthetic pair (`tests/synth.py`), by the mean and the 99th percentile of the difference.

## Contributing numbers

Open an issue at [github.com/kleinicke/fastforks](https://github.com/kleinicke/fastforks/issues) titled
"Numbers: <GPU name>" and attach:

1. the `fastforks env` output,
2. the bench file from the loop above (both runs),
3. the output of the agreement snippet,
4. anything unusual: errors, a slow first load (PTX JIT), clocks locked or not, laptop or desktop.

Numbers from untested architectures (everything except sm_120) are the most useful. If a `kernels` load fails, the full
error message and `fastforks env` are enough.
