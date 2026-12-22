# Other GPUs

The reference times and parity checks in these docs come from one RTX 5060 Ti 16 GB (sm_120). The A100, A10, L4, L40S
and RTX PRO 6000 pages are speed surveys, each result checked against the golden outputs. This page explains what runs on
other hardware, how to check your setup, and how to measure your GPU and send us the numbers.

## What runs where

`portable` is plain PyTorch and runs wherever PyTorch runs (CPU, any CUDA GPU, MPS). `kernels` adds our CUDA kernels.
It needs all of the following:

- Linux on x86-64 with glibc 2.34 or newer, Windows x64, or Jetson Orin with its own aarch64 builds.
- An NVIDIA GPU with compute capability 8.0 or newer.
- On x86-64 Linux, driver 580 or newer (CUDA 13.0) for the full set of builds. Drivers from 525 on (CUDA 12.x) run the
  models whose libraries all have a CUDA 12.8 build; `fastforks doctor` counts the others. This follows NVIDIA's
  [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html): native
  code built with any 12.x toolkit runs on every 12.x driver, 13.x code on every 13.x driver. We have not tested drivers
  older than a library's toolkit; one that rejects a library puts the model on `portable` (`auto`) or raises (`kernels`).
  PTX needs a driver as new as the toolkit (12.8, 13.0 or 13.1). The CUDA version of the installed PyTorch wheel is a
  separate requirement.
- On Jetson Orin, use the JetPack 6 builds (CUDA 12.6, cuDNN 9.3). To build locally, run
  `python tools/build_kernels.py --cuda-home /usr/local/cuda` on the board. The aarch64 builds also carry
  compute_87 PTX, which the driver of a newer aarch64 GPU (Jetson Thor, DGX Spark, GH200) compiles on the first load;
  built but not tested on such a board. Older Jetsons (Xavier, Nano, TX2) ship Python and PyTorch versions too old
  for FastForks.
- On Windows, a driver that supports CUDA 13.0 for the Windows-specific builds (the DLLs and the MVSAnywhere cubin).
  These builds have no Windows CUDA 12.8 variants. OS-independent cubins follow the Linux rule above.
  See [CUDA kernels on Windows](plans/windows-kernels.md).
- cuDNN 9 (the copy torch ships): most stereo families build fp16-accumulate cuDNN plans through its backend API.
- One CUDA device per process for `kernels`.

On x86-64, each kernel library ships native code (SASS) for sm_80, 86, 89, 90, 100 and 120, plus PTX for compute_80. A GPU uses
the exact SASS if there is one. Otherwise it uses SASS with the same major version and the highest lower minor,
otherwise the PTX, which the driver compiles on the first load.

| compute capability | example GPUs | `kernels` uses | tested |
|---|---|---|---|
| CPU | any | not available, `portable` only | yes |
| MPS | Apple silicon | Metal kernels for the families in the table below, else `portable` | M1 Pro ([usage](usage.md#apple-silicon-mps), [speed](devices/apple-m1-pro-16gb.md)); recent Metal changes not yet rechecked |
| < 8.0 | T4, V100, RTX 20xx, GTX 10xx | not available, `portable` only | no |
| 8.0 | A100, A30 | sm_80 | survey ([A100](devices/a100-sxm4-40gb.md)) |
| 8.6 | RTX 30xx, A10, A40, RTX A6000 | sm_86 | survey ([A10](devices/a10-22gb.md)) |
| 8.7 | Jetson Orin | sm_87 (aarch64) | survey ([Orin Nano Super](devices/jetson-orin-nano-super-8gb.md)) |
| 8.9 | RTX 40xx, L4, L40S, RTX 6000 Ada | sm_89 | survey ([L4](devices/l4-22gb.md), [L40S](devices/l40s-44gb.md)) |
| 9.0 | H100, H200 | sm_90 | no |
| 10.0 | B200, GB200 (x86-64 hosts only) | sm_100 | no |
| 10.3 | B300 | sm_100 | no |
| 9.0, 11.0, 12.1 (aarch64) | GH200, Jetson Thor, DGX Spark | compute_87 PTX of the aarch64 builds, JIT on first load | no |
| 12.0 | RTX 50xx, RTX PRO 6000 Blackwell | sm_120 | yes (RTX 5060 Ti); survey ([RTX PRO 6000](devices/rtx-pro-6000-96gb.md)) |
| 12.1 and newer minors | future 12.x GPUs | sm_120 | no |
| newer majors | future GPUs | compute_80 PTX, JIT on first load | no |

"Built but not tested" means the kernels compile for that target, but nobody has checked them against the reference outputs on
such a GPU. If `kernels` gives wrong results, or a different speed-up than [Benchmarks](benchmarks.md), please
[report it](#contributing-numbers). `portable` with fp16 is the same PyTorch code on every GPU.

Precision: on CUDA, the default `dtype=None` uses each model's tested reduced precision (float16, or bfloat16 for
DEFOM). GPUs before compute capability 8.0 have no fast bfloat16, so DEFOM computes in float32 there automatically.

`mode="auto"` (the default) picks `kernels` when it can load and falls back to `portable` otherwise. It logs the reason once
per load: at WARNING (visible with default logging) when kernels fails on a CUDA device, else at INFO. `mode="kernels"` never
falls back: it raises `BackendUnavailableError` / `KernelUnavailableError` with the reason and a remedy.

[CUDA graph replay](usage.md#video-and-repeated-sizes) can use results from a compatible GPU automatically.
Jetson has separate defaults from desktop cards. Measure locally to check the benefit on your hardware.

### What each family runs on

Per family (families with the same support share a row; from the model cards; variants of a family share it). CPU: `portable`, float32 only.
`kernels` runs only on CUDA and on MPS (where listed); all other pairs run `portable`. fp32 / fp16 / bf16 = float32 / float16 / bfloat16.
"MPS portable (validated)" lists the dtypes checked on Apple silicon, the first is the default; `-` = not validated
there (`device="mps"` still tries, and an op MPS lacks raises).

<!-- capabilities:begin (tools/gen_docs.py, from the model cards) -->
| families | CUDA portable | CUDA kernels | MPS portable (validated) | MPS kernels (libraries, dtype) | MLX portable | MLX kernels (libraries, dtypes) |
|---|---|---|---|---|---|---|
| alexnet, alltracker, any2full, anysplat, bioclip, birefnet, bisenet, boq, c_foundationstereo, c_radio, cas_gwcnet, clip, clipseg, cotracker, dat, deit, densenet, depth_anything_3, depth_pro, depthfm, depthsplat, detr, dfine, dinov2, dinov2_linear, dinov2_linear_cls, dinov3, dlnr, drct, edgetam, ema_vfi, eomt, eva02, fast_acvnet, film, flexglue, florence2, flowseek, geocalib, gfpgan, gimm_vfi, gmflow, gwcnet, hat, hed, hrnet, image_text, insid3, inspyrenet, lama, lineart_anime, lingbot_depth, lingbot_map, locotrack, loftr, lotus, lvface, lwdetr, mapanything, marigold, marigold_normals, mask2former, matanyone, megaflow, megaloc, metric3d, midas, mlsd, mobile_sam, mobilenetv1, mvsanywhere, nafnet, neuflow_v2, nnfoundation, nsfw_vit, omni_dc, oneformer, parseq, patchmatchnet, pi3, pointdit, ppocrv5, ppocrv6, prompt_depth_anything, psmnet, rcnn, recover, repvit, restormer, retinaface, rfdetr, rfdetr_keypoint, rife, rtdetrv2, rtmdet, rtmo, s2m2, sam, sam2, sam3, sam_hq, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, shufflenetv2, siglip, siglip2, squeezenet, stablenormal, starnet, swin2sr, swinir, table_transformer, tapir, tapnext, tipsv2, totalsegmentator, triposr, u2net, unik3d, uvdoc, vgg, vggt_omega, video_depth_anything, vit, vitmatte, vjepa2, waft, waft_stereo, wd_tagger, yunet, zipdepth, zoedepth | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | - |
| coatnet, convnext, convnext_features, convnextv2, davit, dinov3_convnext, document_figure, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, fastvit, focalnet, hgnetv2, inception_v3, mobilenetv2, mobilenetv3, mobilenetv4, pplcnet, regnet, resnet, shvit, swin, tinyvit | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | cnn_mlx fp32/fp16 |
| anycalib, ben2, dedode, deepforest, grounding_dino, memflow, memfof, nninteractive, owlv2, resplat, romav1, track_on, unidepth_v2 | fp16 | fp16 | fp32 | - | fp32/fp16 | - |
| rtmpose | fp16 | fp16 | fp32/fp16 | pose_metal fp32 | fp32/fp16 | - |
| aanet, bridgedepth, cfnet, great_igev, hitnet, igev_stereo, las2, mocha_stereo, monster, monster_plusplus, nmrf | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | - |
| anyline, compact, isnet, realesrgan, span, teed, yolox | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | conv_mlx fp32/fp16 |
| foundationstereo, igev_plusplus, selective_igev | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | graph_mlx fp32/fp16 |
| depth_anything_v2 | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | dpt_mlx fp32/fp16 |
| lineart, rt_monster_plusplus, segformer, segnext | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | graph_mlx fp32/fp16 |
| raft, sea_raft | fp16 | fp16 | fp32/fp16 | flow_metal fp16 | fp32/fp16 | - |
| perception_encoder | fp16 | fp16 | fp32/fp16 | vit_metal fp16 | fp32/fp16 | - |
| codeformer, mmseg, pidinet, realplksr | fp16 | fp16 | fp32/fp16 | - | fp32/fp16 | conv_mlx, graph_mlx fp32/fp16 |
| loma | bf16 | fp16 | fp32 | - | fp32/fp16 | - |
| vitpose | fp16 | fp16 | fp32/fp16 | pose_metal fp16 | fp32/fp16 | - |
| efficientvit_sam | fp16 | fp16 | fp32 | - | fp32 | - |
| moge | fp16 | fp16 | fp32/fp16 | sparse_metal fp32 | fp32/fp16 | - |
| raft_stereo | fp16 | fp16 | fp32/fp16 | stereo_metal fp16 | fp32/fp16 | conv_mlx, graph_mlx fp32/fp16 |
| gemx, nlf, sam3dbody | fp32 | fp16 | fp32/fp16 | - | fp32/fp16 | - |
| flowformer | fp32 | fp32 | fp32/fp16 | - | fp32/fp16 | - |
| seedvr2 | bf16 | bf16 | - | - | bf16/fp16 | - |
| lightglue | fp32 | fp16 | fp32 | - | fp32/fp16 | - |
| xfeat | fp32 | fp32 | fp32 | - | fp32 | - |
| loopmap | bf16 | - | fp32 | - | fp32/fp16 | - |
| pi3x | bf16 | - | fp32/fp16 | - | fp32/fp16 | - |
| marigold_v2 | bf16 | bf16 | - | - | bf16 | - |
| romav2 | bf16 | bf16 | fp32 | roma_metal fp32 | fp32/fp16 | roma_mlx, dpt_mlx, graph_mlx fp32/fp16 |
| defom_stereo | bf16 | fp16 | fp32 | stereo_metal fp16 | fp32/fp16 | - |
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
| `attn128` | ben2 (linux:sm_120) |
| `bilinear_cl` | ben2, birefnet, inspyrenet, vitmatte, zoedepth |
| `birefnet_ops` | birefnet |
| `box_nms` | retinaface, rtmo, yunet |
| `cascade_volume` | cas_gwcnet |
| `cellpose_ops` | cellpose_sam |
| `cfnet_volume` | cas_gwcnet, cfnet, gwcnet |
| `cfs` | c_foundationstereo |
| `cotracker_corr` | cotracker |
| `cotracker_window` | cotracker |
| `crestereo` | crestereo |
| `cudnn_hacc` | aanet, alexnet, anycalib, anysplat, ben2, bioclip, birefnet, bisenet, c_foundationstereo, c_radio, cas_gwcnet, cfnet, clip, coatnet, codeformer, compact, convnextv2, crestereo, dat, davit, dedode, deepforest, defom_stereo, deit, densenet, depthfm, depthsplat, detr, dfine, dinov2_linear_cls, dlnr, document_figure, drct, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, ema_vfi, eva02, fast_acvnet, fastvit, film, flowseek, focalnet, foundationstereo, geocalib, gfpgan, gimm_vfi, great_igev, gwcnet, hat, hgnetv2, hrnet, igev_plusplus, igev_stereo, inception_v3, isnet, lama, las2, lightglue, lineart, lingbot_map, loftr, loma, lotus, lwdetr, marigold, marigold_normals, megaflow, memfof, metric3d, midas, mlsd, mmseg, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, mocha_stereo, monster, monster_plusplus, mvsanywhere, mvsplat, nafnet, neuflow_v2, nninteractive, nsfw_vit, perception_encoder, pplcnet, ppocrv5, psmnet, raft, raft_stereo, rcnn, realesrgan, realplksr, recover, regnet, repvit, resnet, resplat, restormer, retinaface, rife, rt_monster_plusplus, rtdetrv2, rtmdet, rtmo, rtmpose, s2m2, sam3, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, sea_raft, segformer, selective_igev, shufflenetv2, shvit, siglip, siglip2, span, squeezenet, stablenormal, starnet, swin, swin2sr, swinir, table_transformer, totalsegmentator, track_on, u2net, unidepth_v2, uvdoc, vgg, vggt, vit, vitmatte, waft, waft_stereo, wd_tagger, yolox, yunet, zoedepth |
| `cutlass_conv` | aanet, ben2, bisenet, c_foundationstereo, cas_gwcnet, cfnet, codeformer, crestereo, dedode, defom_stereo, dlnr, fast_acvnet, gimm_vfi, great_igev, gwcnet, igev_plusplus, igev_stereo, isnet, las2, lightglue, lineart, loftr, loma, metric3d, mlsd, mmseg, mocha_stereo, monster, monster_plusplus, mvsanywhere, ppocrv5, psmnet, raft, raft_stereo, rt_monster_plusplus, sea_raft, selective_igev, u2net, uvdoc, vitmatte, waft, waft_stereo |
| `cv_resample` | anyline, hed, lineart, lineart_anime, mlsd, pidinet, teed |
| `dat_interaction` | dat, drct, hat, swin2sr, swinir |
| `deform_conv` | aanet, birefnet, lightglue |
| `depthsplat_corr` | depthsplat, resplat |
| `detr_ops` | detr, dfine, rcnn, rtdetrv2 |
| `dpt_fused` | any2full, anycalib, anysplat, boq, cellpose_sam, defom_stereo, depth_anything_3, depth_anything_v2, depth_pro, dinov2, dinov2_linear, dinov3, eomt, flowseek, gemx, gfpgan, insid3, lingbot_depth, loma (linux:sm_120), mapanything, megaloc, memfof, metric3d, moge, monster, monster_plusplus, mvsanywhere, nafnet, omni_dc, pointdit, prompt_depth_anything, recover, sam, sam2, sam3, sam3dbody, sam_hq, sapiens, tipsv2, track_on, triposr, unidepth_v2, unik3d, vggt_omega, video_depth_anything, vitmatte, vjepa2, waft, waft_stereo |
| `dpt_resize` | depth_anything_3 |
| `dual_softmax` | dedode, loftr, xfeat |
| `dw_conv` | dfine, memflow |
| `edge_components` | anyline |
| `ema_warp` | ema_vfi, film, gimm_vfi |
| `entmax_top` | flexglue |
| `fastbb` | any2full, anycalib, anysplat, boq, bridgedepth, c_foundationstereo, c_radio, crestereo, defom_stereo, depth_anything_3, depth_anything_v2, depth_pro, depthsplat, dinov2, dinov2_linear, dinov3, dlnr, eomt, flowformer, foundationstereo, gemx, gmflow, insid3, lingbot_depth, lingbot_map, loma (linux:sm_120), mapanything, megaflow, megaloc, metric3d, moge, monster, monster_plusplus, mvsanywhere, mvsplat, nmrf, omni_dc, pi3, pointdit, prompt_depth_anything, resplat, restormer, rfdetr, rfdetr_keypoint, romav1, rt_monster_plusplus, sam3, sam3dbody, sapiens, sapiens2, sapiens2_normal, sapiens2_pose, tipsv2, track_on, triposr, unidepth_v2, unik3d, vggt, vggt_omega, video_depth_anything, vjepa2, waft, waft_stereo |
| `ffs_cutlass` | c_foundationstereo |
| `fft_layout` | lama |
| `flash80` | c_radio |
| `flash_hacc` | bioclip (linux:sm_120), cellpose_sam, clip (linux:sm_120), depthfm, flexglue, lightglue, lotus, marigold, marigold_normals, nnfoundation, perception_encoder (linux:sm_120), sam, sam2, sam_hq, siglip2 (linux:sm_120), stablenormal, vitmatte |
| `flow_upsample` | flowformer, flowseek, gmflow, memfof, neuflow_v2 (linux:sm_87), recover |
| `flowseek_corr` | flowseek |
| `frame_attn` | video_depth_anything |
| `fs` | c_foundationstereo, convnext, convnext_features, dinov3_convnext, flexglue, foundationstereo, memfof |
| `fs_cutlass` | c_foundationstereo, foundationstereo |
| `fvm_conv` | alexnet, alltracker, bioclip, c_radio, clip, clipseg, coatnet, codeformer, convnext, convnext_features, convnextv2, cotracker, davit, deepforest, deit, densenet, detr, dfine, dinov2_linear_cls, dinov3_convnext, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, flexglue, focalnet, hed, hgnetv2, hrnet, image_text, inception_v3, inspyrenet, isnet, locotrack, loftr, lvface, matanyone, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, owlv2, perception_encoder, pidinet, pplcnet, ppocrv5, ppocrv6, rcnn, recover, regnet, repvit, resnet, retinaface, rfdetr, rtdetrv2, rtmdet, rtmo, rtmpose, segformer, segnext, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, table_transformer, tapir, tapnext, tinyvit, u2net, vgg, vit, vitpose, wd_tagger, yolox, yunet, zipdepth |
| `fvm_extra` | alexnet, bioclip, c_radio, clip, coatnet, convnextv2, davit, deit, densenet, dinov2_linear_cls, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, focalnet, hgnetv2, hrnet, inception_v3, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, perception_encoder, pplcnet, regnet, repvit, resnet, retinaface, rtmdet, rtmo, rtmpose, segformer, segnext, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, vgg, vit, wd_tagger, yolox, yunet |
| `fvm_mb` | alexnet, bioclip, c_radio, clip, coatnet, convnextv2, davit, deit, densenet, dinov2_linear_cls, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, focalnet, hgnetv2, hrnet, inception_v3, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, perception_encoder, pplcnet, regnet, repvit, resnet, retinaface, rtmdet, rtmo, rtmpose, segformer, segnext, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, vgg, vit, wd_tagger, yolox, yunet |
| `fvm_r3` | alexnet, bioclip, c_radio, clip, coatnet, convnextv2, davit, deit, densenet, dinov2_linear_cls, document_figure, edgetam, efficientformer, efficientformerv2, efficientnet, efficientnetv2, efficientvit, efficientvit_sam, ema_vfi, eva02, fastvit, focalnet, hgnetv2, hrnet, inception_v3, mobile_sam, mobilenetv1, mobilenetv2, mobilenetv3, mobilenetv4, nlf, nsfw_vit, perception_encoder, pplcnet, regnet, repvit, resnet, retinaface, rtmdet, rtmo, rtmpose, segformer, segnext, shufflenetv2, shvit, siglip, siglip2, squeezenet, starnet, swin, vgg, vit, wd_tagger, yolox, yunet |
| `fvm_seg` | convnext, convnext_features, dinov3_convnext, flexglue, grounding_dino, mask2former, oneformer |
| `gimm_splat` | gimm_vfi |
| `gmflow` | gmflow |
| `gmflow_match` | gmflow |
| `group_silu` | codeformer, depthfm, depthsplat, lotus, marigold, marigold_normals, mask2former, mvsplat, oneformer, stablenormal, waft_stereo |
| `gsraster` | resplat |
| `halo_conv` | hrnet |
| `head_conv` | matanyone |
| `hitnet` | hitnet |
| `hitnet_conv` | aanet, hitnet, lama, rife |
| `igev` | aanet, ben2, bisenet, c_foundationstereo, cas_gwcnet, cfnet, codeformer, crestereo, dedode, defom_stereo, dlnr, fast_acvnet, great_igev, gwcnet, igev_plusplus, igev_stereo, isnet, las2, lightglue, lineart, loftr, loma, metric3d, mlsd, mmseg, mocha_stereo, monster, monster_plusplus, mvsanywhere, ppocrv5, psmnet, rt_monster_plusplus, selective_igev, u2net, uvdoc, vitmatte, waft, waft_stereo |
| `igevpp` | great_igev, igev_plusplus, monster_plusplus |
| `image_normalize` | flexglue, inspyrenet, matanyone |
| `keypoint_nms` | xfeat |
| `knn_attention` | resplat |
| `lightglue_ops` | lightglue |
| `ln_rope` | flexglue |
| `locotrack_sample` | cotracker, locotrack |
| `loma_descriptor` | loma |
| `map_geometry` | mapanything |
| `mask_up` | mask2former, oneformer |
| `mhr_rig` | sam3dbody |
| `mocha` | mocha_stereo |
| `monster_gwc` | rt_monster_plusplus |
| `msda` | grounding_dino, track_on |
| `mvsanywhere` | mvsanywhere |
| `mvsplat_corr` | mvsplat |
| `nafnet_gate` | nafnet |
| `nf4` | marigold_v2, seedvr2 |
| `norm_act` | codeformer, lightglue, waft_stereo |
| `ocr_levels` | ppocrv5, ppocrv6 |
| `omni_cg` | omni_dc |
| `pad_conv` | moge |
| `patchmatchnet` | patchmatchnet |
| `pil_resample` | parseq, table_transformer |
| `pointdit_norm` | pointdit |
| `pose_heatmap` | sapiens2_pose |
| `pose_warp` | hrnet, rtmo, rtmpose |
| `qk_cosine` | swin2sr |
| `raft` | dlnr, raft_stereo |
| `raft_flow` | film (linux:sm_120), flowformer, flowseek, gimm_vfi, gmflow, megaflow, memflow, memfof, neuflow_v2, raft, sea_raft |
| `recover_motion` | recover |
| `resize_cat` | isnet, lightglue, u2net |
| `resize_cat_px` | isnet, u2net |
| `rfdetr_input` | rfdetr, rfdetr_keypoint |
| `romav2` | romav1, romav2 |
| `rope_affine` | anysplat, depth_anything_3 (linux:sm_120), lingbot_map, megaflow, pi3, vggt |
| `s2m2` | s2m2 |
| `s2m2_cutlass` | s2m2 |
| `sam3_fpn` | sam3 |
| `sam3_resize` | sam3 |
| `sam3_tracker` | sam3 |
| `sam_ops` | sam, sam_hq |
| `sapiens2_ops` | sapiens2, sapiens2_normal, sapiens2_pose |
| `seg_conv` | mmseg, segnext |
| `seg_up` | dinov2_linear, eomt, gfpgan, loma, mask2former, matanyone, mmseg, patchmatchnet, sapiens, segformer, segnext |
| `shift_windows` | drct, hat, swin2sr, swinir |
| `smish` | anyline, teed |
| `sparse_conv` | moge |
| `sr_conv` | compact, film, gimm_vfi, inspyrenet, realesrgan, span |
| `sr_norm` | dat, drct, hat, loftr, sam2, swin2sr, swinir |
| `sr_ops` | codeformer, compact, ema_vfi, gimm_vfi, lineart_anime, realesrgan, span |
| `stereo_ops` | c_foundationstereo, foundationstereo, great_igev, igev_plusplus, igev_stereo, las2, mocha_stereo, monster, monster_plusplus, rt_monster_plusplus, selective_igev |
| `stereo_regress` | cas_gwcnet, gwcnet, psmnet |
| `stereo_warp` | monster, monster_plusplus, waft_stereo |
| `style_weights` | gfpgan |
| `swin_attn` | ben2, birefnet, inspyrenet |
| `swin_mlp` | drct, hat, swin2sr, swinir |
| `tapnext_state` | tapnext |
| `torch_ln` | bioclip, bridgedepth, clip, depth_anything_3 (linux:sm_120), depth_anything_v2, dinov2, dinov3 (linux:sm_120), flexglue, florence2, grounding_dino, insid3 (linux:sm_120), lwdetr, nmrf, pointdit (linux:sm_120), rfdetr, rfdetr_keypoint, sam3 (linux:sm_120), sapiens, segformer, siglip2, vitpose |
| `torch_resize` | bioclip (linux:sm_120), clip (linux:sm_120), detr, dinov2 (linux:sm_120), dinov3 (linux:sm_120), insid3 (linux:sm_120), isnet, mobilenetv2 (linux:sm_120), perception_encoder (linux:sm_120), pointdit (linux:sm_120), resnet (linux:sm_120), siglip2 (linux:sm_120), vit (linux:sm_120) |
| `triposr_ops` | triposr |
| `vggt_omega` | vggt_omega |
| `vggt_rotary` | megaflow, vggt |
| `vit_gemm` | ben2, birefnet, depth_anything_3 (linux:sm_120), depthfm, dinov2, dinov3, flexglue, gemx, gmflow, insid3, inspyrenet, lightglue, lotus, mapanything, marigold, marigold_normals, mask2former, nnfoundation, oneformer, pointdit, resplat, sam3, sam3dbody, sapiens2, sapiens2_normal, sapiens2_pose, stablenormal, triposr |
| `vjepa2_ops` | vjepa2 |
| `vol_norm` | lineart, lineart_anime, nnfoundation, nninteractive, totalsegmentator |
| `window_norm` | ben2, birefnet, inspyrenet, parseq, sam2, segformer |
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
fastforks              0.1.0
python                 3.12.15 (linux x86_64)
torch                  2.14.1+cu130 (CUDA 13.0, cuDNN 92400)
driver                 supports CUDA 13.2
gpu                    NVIDIA GeForce RTX 5060 Ti, sm_120
kernels cfs            sm_120, local
kernels crestereo      sm_120, local
kernels cudnn_hacc     no binaries: cuDNN plans via the cuDNN backend API (cuDNN 9.24.0)
kernels cutlass_conv   sm_120, local
kernels fastbb         sm_120, local
kernels fs             sm_120, local
kernels fs_cutlass     sm_120, local
kernels hitnet         sm_120, local
kernels hitnet_conv    sm_120, local
kernels igev           sm_120, local
kernels raft           sm_120, local
kernels s2m2           sm_120, local
kernels s2m2_cutlass   sm_120, local
```

Possible states of a kernel library:

| state | meaning |
|---|---|
| `sm_XY, local` | ready |
| `sm_XY, not downloaded yet (fastforks download --kernels)` | downloaded on the first `kernels` load, or now with `fastforks download MODEL --kernels` |
| `compute_80 (PTX, JIT-compiled on first load), local` | no native code for this GPU: the first load takes longer and speed is untested |
| `no binary for sm_XY (built: ...)` | GPU too old (< 8.0): `portable` only |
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
| `no binary for sm_75` | GPU older than compute capability 8.0: use `mode="portable"` (or `auto`) |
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
