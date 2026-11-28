# fastforks

Faster versions of published vision models behind one API: stereo matching, monocular and multi-view depth, image
classification, semantic and promptable segmentation (SAM), object detection and feature backbones (DINOv2, DINOv3).
You load a model by its id and get the original network's output, faster.

Docs, model tables and benchmarks: **[fastforks.dev](https://fastforks.dev)**.

Every model has two backends; kernels run only where the GPU and driver fit (otherwise `auto` uses portable):

- **portable**: the original network in plain PyTorch, checked against the authors' code. Validated on CPU, NVIDIA
  CUDA and Apple MPS; other PyTorch devices are untested.
- **kernels**: the same network with our CUDA kernels (NVIDIA sm_80 or newer, Linux or Windows x86-64) and, for 19 families, Metal
  kernels on Apple silicon. Across the models and sizes we measured, the median is 1.9x faster than portable, with a
  quarter at 2.5x or more and the best at 10x (small classifiers at batch 1). A few plain ViT classifiers gain nothing
  ([benchmarks](https://fastforks.dev/benchmarks)).

By default (`mode="auto"`) fastforks uses kernels where they can run and the recorded measurements prefer them, and portable everywhere else.

| task | package | call → result | example models |
|---|---|---|---|
| [stereo matching](https://fastforks.dev/tasks/stereo) | `fastforks.stereo` | `model(left, right)` → disparity | `igev-stereo-sceneflow`, `raft-stereo-middlebury`, `las2-s` |
| [optical flow](https://fastforks.dev/tasks/flow) | `fastforks.flow` | `model(image1, image2)` → per-pixel motion `[2, H, W]` (dx, dy in pixels) | `raft-large`, `raft-small` |
| [dense matching](https://fastforks.dev/tasks/matching) | `fastforks.matching` | `model(image1, image2)` → for every pixel of image1 its position in image2 `[2, H1, W1]` (pixels) and a certainty `[H1, W1]` | `romav2`, `romav1` |
| [structure from motion](https://fastforks.dev/sfm) | `fastforks.matching.sfm` | `colmap_database(images, db)` → COLMAP database (retrieval, matching, verification); `reconstruct(images, out)` → camera poses + sparse points | `loma-b` (default), `aliked-lightglue` (fast), `disk-lightglue` |
| [monocular depth](https://fastforks.dev/tasks/depth) | `fastforks.depth` | `model(image)` → depth or inverse depth | `depth-anything-v2-s`, `moge-2-vitl-normal`, `depth-pro` |
| [multi-view depth](https://fastforks.dev/tasks/multiview) | `fastforks.multiview` | `model(images)` → depth, points, cameras per view; calibrated MVS (mvsanywhere, patchmatchnet) also take `intrinsics=`, `cam_to_world=` (patchmatchnet also needs `depth_range=(near, far)` and returns the reference view only); VGGT / MapAnything / AnySplat: images only; AnySplat also returns `result.gaussians` (3DGS, `.save("x.ply")`) | `mvsanywhere`, `vggt-1b`, `mapanything-apache` |
| [image classification](https://fastforks.dev/tasks/classification) | `fastforks.classification` | `model(image)` → logits, `top(k)` | `resnet50.tv2_in1k`, `efficientnet_b0.tv_in1k`, `vit_base_patch16_224.augreg2_in21k_ft_in1k`, `wd-vit-tagger-v3`, `falconsai-nsfw-vit` |
| [semantic segmentation](https://fastforks.dev/tasks/segmentation) | `fastforks.segmentation` | `model(image)` → label map | `segformer-b0-ade20k`, `mask2former-swinl-ade20k`, `eomt-l-dinov2-ade20k`, `segformer-b2-clothes`, `bisenet-face-parsing` |
| [promptable segmentation: SAM / SAM 2](https://fastforks.dev/tasks/promptable_segmentation) | `fastforks.promptable_segmentation` | `model(image, input_points=[[x, y]], input_labels=[1])` or `input_boxes=` → `masks [3, H, W]` bool + `iou_scores [3]` (one point) | `sam-vit-b`, `sam2.1-hiera-large` |
| promptable segmentation: SAM 3 concepts | `fastforks.promptable_segmentation` | `model(image, text="cat")` and / or exemplar boxes `input_boxes=` → every instance of the concept | `sam3` |
| [object detection](https://fastforks.dev/tasks/detection) | `fastforks.detection` | `model(image)` → boxes, labels, scores | `faster-rcnn-r50-fpn-3x-coco`, `mask-rcnn-r50-fpn-3x-coco` |
| [matting / background removal](https://fastforks.dev/tasks/matting) | `fastforks.matting` | `model(image)` → alpha `[H, W]` in [0, 1] (1 = foreground) | `birefnet`, `birefnet-lite`, `ben2`, `isnet-general-use`, `u2net`, `inspyrenet` |
| line art / edge maps | `fastforks.edges` | `model(image)` → edges `[H, W]` in [0, 1] (1 = line), ControlNet preprocessors | `lineart`, `lineart-coarse` |
| text recognition (OCR) | `fastforks.ocr` | `model(image)` → text lines in reading order: quads `[N, 4, 2]`, texts, scores | `ppocrv5-server`, `ppocrv5-mobile`, `parseq` |
| [point tracking](https://fastforks.dev/tasks/tracking) | `fastforks.tracking` | `model(frames, queries)` with queries `[Q, 3]` `(t, x, y)` → `tracks [T, Q, 2]` (pixels) + `visibility [T, Q]` | `tapnext`, `tapnext-pp`, `bootstapir`, `tapir`, `alltracker`, `alltracker-tiny`, `track-on2`, `track-on-r`, `locotrack-b`, `locotrack-s` |
| frame interpolation | `fastforks.interpolation` | `model(frame1, frame2, timestep=0.5)` → `frame [3, H, W]` RGB in [0, 1] | `rife-4.25`, `rife-4.26`, `rife-4.25-lite`, `gimm-vfi-r`, `gimm-vfi-r-p`, `ema-vfi`, `ema-vfi-small`, `ema-vfi-t`, `ema-vfi-small-t`, `film` |
| [image retrieval / place recognition](https://fastforks.dev/tasks/retrieval) | `fastforks.retrieval` | `model(image)` → descriptor `[D]` (unit norm); `retrieval.top_k(queries, database)`, `retrieval.pairs(descriptors)` | `megaloc` |
| [camera calibration](https://fastforks.dev/tasks/calibration) | `fastforks.calibration` | `model(image)` → intrinsics `[3, 3]`, gravity `[3]`, roll / pitch / vertical FoV (rad) | `geocalib-pinhole`, `anycalib-pinhole` |
| image restoration / upscaling | `fastforks.restoration` | `model(image)` (`tile=512` for large images) → `image [3, sH, sW]` RGB in [0, 1], s = `model.scale` | `realesrgan-x4plus`, `realesrgan-x2plus`, `realesrgan-x4plus-anime-6b`, `hat-x4`, `dat-x4`, `codeformer`, `realesr-general-x4v3`, `realplksr-nomoswebphoto-x4`, `gfpgan-v1.4` |
| [human pose](https://fastforks.dev/tasks/pose) | `fastforks.pose` | `model(image, boxes=person_boxes)` → 17 COCO keypoints (133 whole-body for DWPose) with scores per person | `rtmpose-m`, `vitpose-plus-base`, `rtmpose-l-384` |
| 3D medical segmentation | `fastforks.volume` | `model(ct, meta=meta)` (`volume.read_nifti`) or `model(ct, spacing=...)` → `labels [D, H, W]` per voxel (117 TotalSegmentator classes); `volume.load(folder)` for any nnU-Net v2 export | `totalsegmentator-total`, `totalsegmentator-total-3mm` |
| [feature backbones](https://fastforks.dev/tasks/features) | `fastforks.features` | `model(image)` → token features, image embedding | `dinov2-vitb14`, `dinov3-vitl16`, `dinov3-convnext-small` |

The task links go to the model pages, which list every model of the task with its licences, accuracy, speed and
memory. Not sure which model to use? The
[overview](https://fastforks.dev/models) compares them per task and names the
fastest, the most accurate and the best commercially usable ones.

```python
from fastforks import stereo

model = stereo.load("igev-stereo-sceneflow")  # kernels on a supported NVIDIA GPU or Apple silicon, else portable
result = model("left.png", "right.png")
result.disparity  # [H, W] float32 tensor, pixels
result.backend  # which backend ran, on which device

cpu_model = stereo.load("igev-stereo-sceneflow", device="cpu")  # also with a CUDA build of PyTorch
```

One line per task (families built on timm, torchvision or transformers need that extra; see the install table below):

```python
# needs: pip install "fastforks-core[torchvision]"
from fastforks import classification, depth, detection, segmentation

depth.load("depth-anything-v2-s")("room.jpg").inverse_depth  # [H, W] float32 relative inverse depth
detection.load("rtdetrv2-s-coco")("street.jpg", score_threshold=0.5).to_list()  # dicts: box, class_name, score
classification.load("resnet50.tv2_in1k")("cat.jpg").top(3)  # [(class name, probability), ...]
segmentation.load("dinov2-s-linear-ade20k")("street.jpg").labels  # [H, W] class index per pixel
```

`mode="kernels"` or `mode="portable"` forces a backend; kernels raises with the reason if it cannot run here instead of
silently falling back. `fastforks bench igev-stereo-sceneflow` times both on your machine. For deployment, TensorRT can
be faster than kernels for a few models (see [export](https://fastforks.dev/export)).
The [usage guide](https://fastforks.dev/usage) has a quickstart per task and covers
precision, batches, video, several GPUs, `torch.compile`, ONNX and TensorRT export, and loading your own weights.

## Install

Install PyTorch for your platform first ([pytorch.org](https://pytorch.org/get-started/locally/)); fastforks uses the
build you have, CUDA or CPU-only. Then:

```
pip install fastforks                            # everything: all models + timm, torchvision, transformers, ONNX
pip install "fastforks[tensorrt]"                # everything + TensorRT export

pip install fastforks-core                       # lean: every model whose code licence is permissive, no extra libraries
pip install "fastforks-core[nc]"                 # + models with non-commercial or GPL code (S2M2, FoundationStereo, MonSter, CoEx, ...)
pip install "fastforks-core[timm]"               # libraries some model families are built on
pip install "fastforks-core[torchvision]"
pip install "fastforks-core[transformers]"
pip install "fastforks-core[onnx]"               # ONNX export
pip install "fastforks-core[tensorrt]"           # TensorRT export
pip install "fastforks-core[sfm]"                # pycolmap: `fastforks sfm --reconstruct` (the COLMAP mapper)
pip install "fastforks-core[nifti]"              # nibabel: `fastforks.volume.read_nifti` / `write_nifti`
pip install "fastforks-core[dicom]"              # + pydicom: `fastforks.volume.read_dicom`
pip install "fastforks-core[codes]"              # tapirscan: `fastforks.ocr.scan_codes` (barcodes, QR / Data Matrix codes)
pip install "fastforks-core[mlx]"                # Apple MLX backend (device="mlx", Apple silicon)
pip install "fastforks-core[libs]"               # timm, torchvision, transformers and ONNX at once
```

Without an extra, every task works except these (`MissingDependencyError` names the extra when one is missing):

| Task | Needs |
| --- | --- |
| classification | `[timm]` (11 models) or `[torchvision]` (15 models) |
| segmentation | `[transformers]` (SegFormer, Mask2Former, ...); the other 10 models need none |
| detection | `[torchvision]` for the R-CNN models |
| volume | `[nifti]` for `read_nifti` / `write_nifti`, `[dicom]` for `read_dicom` |
| stereo, depth, features, promptable segmentation, multi-view | none |
| ONNX / TensorRT export | `[onnx]` / `[tensorrt]` |

`pip install fastforks` pulls a default torch build, which may be CPU-only on your platform. For a CUDA build install torch
first from [pytorch.org](https://pytorch.org/get-started/locally/) (e.g. `pip install torch torchvision --index-url
https://download.pytorch.org/whl/cu130`, or `.../whl/cpu` for a CPU-only machine; install `torchvision` from the same index, or the `[torchvision]` extra pulls a mismatched build and `import torchvision` fails); `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.

From a git checkout (every model, like `fastforks`):

```
uv pip install -e '.[libs]'                      # or pip install -e '.[libs]'; `pip install .` (no -e) works too
```

`fastforks` is `fastforks-core[nc,libs]`; both install the same `import fastforks`. For commercial products start from
`fastforks-core`. Weights with a non-commercial licence (S2M2, FoundationStereo, but also `bridgedepth-sf` with
permissive code) are never downloaded unless you set `FASTFORKS_NONCOMMERCIAL=1`; `weights=PATH` uses a copy you have.
A model whose library is missing fails in `load` with the extra to install. Weights and kernels are downloaded on first use
into `~/.cache/fastforks` and checked against a recorded SHA-256; `fastforks download MODEL` fetches them ahead of
time, and the [Docker guide](https://fastforks.dev/docker) covers offline machines
and Docker images. Weights you already have are used in place: files in the Hugging Face hub cache (e.g. from
`hf download`) or in a directory on `FASTFORKS_WEIGHTS_PATH`, or one file passed as `load(..., weights=PATH)`.
Gated weights (e.g. DINOv3): accept the licence on the model's Hugging Face page, log in (`hf auth login`, or
`huggingface_hub.login()` in Python), and load the model; the download goes through `huggingface_hub`. fastforks never
handles your Hugging Face token.

Requirements: Python >= 3.11 and PyTorch >= 2.8. Metal kernels run on Apple silicon (see the usage guide). The CUDA kernels need Linux or Windows on x86-64, an NVIDIA GPU of compute
capability 8.0 or newer (RTX 30 series, A100 and later) and a driver >= 570. So far it is tested only on an
RTX 5060 Ti: `fastforks env` shows what your GPU would use, and
[Other GPUs](https://fastforks.dev/other-gpus) explains how to measure it and send
us the numbers.

## Models and licences

Many models are licensed for non-commercial use only. Each model page lists the code licence, the weights licence,
the training data and a commercial-use flag, which is `yes` only if both the code and the weights licence allow
commercial use. Each model directory keeps the original licence file, and weights are downloaded from the authors'
own hosts (a few from a mirror of the same files).

```python
import fastforks
from fastforks import stereo

stereo.list_models(commercial="yes")  # stereo models whose code and weights licences allow commercial use
print(fastforks.describe_models(stereo.list_models("igev*")))  # licences, and what blocks a "yes"
```

Training-data terms (SceneFlow, KITTI, ImageNet, ...) are shown as a note next to the flag; the
[usage guide](https://fastforks.dev/usage#licences-and-commercial-use) explains how
the flag is set. None of this is legal advice.

## Command line

```
fastforks list [PATTERN] [--task TASK] [--commercial yes|no|unclear] [--tier stable|experimental|deprecated] [--format text|json|csv]
fastforks info depth-anything-v2-s                                       # one model in detail
fastforks download [MODEL ...] [--kernels]                               # fetch weights and kernels ahead of time
fastforks stereo run LEFT RIGHT --model MODEL --out DIR                  # a stereo model over many pairs (folders or globs)
fastforks sfm IMAGES OUT [--reconstruct] [--matcher MODEL]               # image folder -> COLMAP database (-> poses + points)
fastforks bench igev-stereo-sceneflow [--mode auto|portable|kernels] [--size HxW]  # portable and kernels side by side
fastforks export MODEL --format onnx|trt [--size HxW] [--fp16] [-o FILE]
fastforks doctor                                                         # which models can run here, and what blocks the others
fastforks env                                                            # versions, GPU, kernel binaries (for bug reports)
```

`fastforks COMMAND --help` lists all options.

## Licence

The fastforks core, the wrappers and our kernels are Apache-2.0 (LICENSE). Vendored model code keeps its original
licence (the `LICENSE*` file in each model directory), and so do our modifications of it.

## Contributing

See [CONTRIBUTING.md](https://github.com/kleinicke/fastforks/blob/main/CONTRIBUTING.md); the checklist for adding a model
is there. What changed between releases: [CHANGELOG.md](https://github.com/kleinicke/fastforks/blob/main/CHANGELOG.md).
- 2026-11-28 — `dev/v0.3.1-nm1`: RT-DETRv4 S/M/L/X added to the dfine family (DEIM network, official weights); GPU goldens pass; 11.5-19.1 ms portable at 512x512, 97-221 MiB; parity/AP pending [RT-DETRv4](results/2026-11-28_nm1_rtdetrv4.md)
- 2026-11-28 — `dev/v0.3.1-realrun`: new ComfyUI nodes run in the real server 7c78b56 via the API (13 cases): all ok after 2 fixes (Calibrate board read non-existent camera attributes, hand-eye refine none gave NaN rmse); peaks 0.5-4.1 GB, 0.3-7 s; hand-eye/BAL/document inputs synthetic [New nodes in real ComfyUI](results/2026-11-28_comfyui_new_nodes_real.md)
- 2026-11-28 — `dev/v0.3.1-ocr6`: PP-OCRv6 tiny/small/medium added (PIR replay in torch, pinned upstream weights): CPU pipeline identical to PaddleOCR 3.7 on 18 image/size pairs; GPU goldens, sizes and speed done: results/2026-11-28_ocr6.md
- 2026-11-28 — `dev/v0.3.1-nm2`: ZipDepth base / npu added (portable only; fp16 fix: grouped 1x1 convs densified, 5.3 -> 3.0 ms): network max |diff| 3.7e-7 vs the official code, end to end 2.2e-3 (cv2 uint8 vs torch resize); 994x1482 portable 3.0 ms / 98 MiB vs original 4.4 ms fp32 (120 MiB), 7.4 ms autocast; GPU goldens, sizes, docs done: results/2026-11-28_nm2_zipdepth.md
- 2026-11-28 — `dev/v0.3.1-nm2`: EdgeTAM added (SAM 2 prompt side + RepViT trunk, image mode only, no video; portable + kernels): low-res logits max |diff| 8.4e-5 vs the official predictor on truck.jpg (point / 2 points / box; binary mask 2 of 6.5 M px differ); 1200x1800 kernels 7.0 ms / 142 MiB, portable 11.3 ms vs original 48.5 ms fp32 (430 MiB), 39.0 ms autocast; GPU goldens, sizes, docs done: results/2026-11-28_nm2_edgetam.md
- 2026-11-28 — `dev/v0.3.1-nm4`: V-JEPA 2 video encoder added (ViT-L and ViT-g fpc64-256, features family, `.video()` clip API; portable only, no SSv2 head): bit-exact vs HF VJEPA2Model fp32 (TF32 off) on DAVIS bear; fp16 error on par with HF autocast; ViT-L 64x256x256 clip 298 ms / 1332 MiB vs HF 2651 ms fp32 (2052 MiB), 549 ms autocast; ViT-g 796 ms / 2801 MiB vs 5089 ms (4838 MiB), 1156 ms; GPU+CPU goldens, sizes, docs done: results/2026-11-28_nm4_vjepa2.md
- 2026-11-28 — `dev/v0.3.1-nm5`: LVFace T/S/B/L added to the retrieval family (face descriptor of an aligned 112x112 crop; portable only, no kernels; weights nc: Glint360K): descriptor max |diff| 2e-7 vs the official `get_model` (CPU fp32, astronaut face crop; fp16 GPU 4e-4); 480x640 portable 4.1-6.9 ms vs original 8.6-17.4 ms fp32; GPU goldens, sizes, docs done: results/2026-11-28_nm5_lvface.md
- 2026-11-28 — `dev/v0.3.1-nm6`: Docling DocumentFigureClassifier v2.5 added (classification/document_figure; HF EfficientNet-B0 as timm tf_efficientnet_b0, portable + kernels): logits max |diff| 3.4e-3 fp32 / 3e-2 fp16 vs HF, top-1 identical; 224x224 kernels 2.9 ms / 70 MiB vs original 7.0 ms fp32 (70 MiB); goldens, sizes, docs done: results/2026-11-28_nm6_docfig.md
- 2026-11-28 — `dev/v0.3.1-nm8`: TripoSR added (multiview/triposr; one image -> triplane + coloured mesh, new `MultiViewResult.mesh`, `multiview.object_view`; exact factorised density grid + torch marching cubes, portable only, MIT/MIT): fp32 triplane max diff 0.2-0.33 (abs max ~3.5k), Chamfer 3e-5 vs the official code; fp16 R 256 358 ms vs 1628 ms upstream fp32 (1656 / 1906 vs 2557 / 3230 MiB), R 512 2.34 s vs 10.4 s (2388 / 3196 vs 7935 / 10590 MiB); no goldens yet: results/2026-11-28_nm8_triposr.md
- 2026-11-28 — `dev/v0.3.1-nm7`: Cellpose-SAM added (detection/cellpose_sam; SAM ViT-L flows + torch-only mask post-processing, portable only, BSD-3, training data partly CC-BY-NC): fp32 flows max |diff| 3e-5 vs the official code, our post-processing on its flows gives identical masks, AP vs GT 1.0 (fp16 0.996 on gray_2D); 2048x2048 (1534 cells) portable fp16 3.5 s vs original 5.9 s bf16 / 9.3 s fp32 (dense masks 6.4 GB, upstream label map 2.9 GB reserved), 677x677 432 vs 710 ms; goldens, sizes, docs done: results/2026-11-28_nm7_cellpose_sam.md
- 2026-11-28 — `dev/v0.3.1-nm9`: MediaPipe Face Landmarker added (pose/mediapipe_face; BlazeFace + 478-point mesh from the `.task` bundle, TFLite graphs parsed and run as torch ops via new `shared/tflite.py`, no LiteRT at inference, Apache-2.0 code + weights, face-478 label set): landmarks max 0.026 px fp32 / 0.073 px fp16 vs Google's mediapipe 1.2.3; 3.0 ms per image on CUDA fp16 (256x256 and 1080x1920, 35 / 98 MB) vs 7.6-7.9 ms original on CPU; hand landmarker left out (1.6-5.5 px off): results/2026-11-28_nm9_mediapipe_face.md
- 2026-11-28 — `dev/v0.3.1-hand`: MediaPipe Hand Landmarker added (pose/mediapipe_hand; palm detector + 21-point hand net from the `.task` bundle via `shared/tflite.py`, Apache-2.0 code + weights, coco-wholebody-hand-21 labels). Earlier 1.6-5.5 px gap root-caused: the Tasks graph sets target angle 90 in radians (= 116.62 deg) and the landmark crops replicate the border (shared `blaze.warp` fixed, face edge crops 0.18 -> 0.02 px). Landmarks vs mediapipe 1.2.3: 0.03-0.11 px mean per hand fp32 on clean photos (golden max 0.13 px CPU / 0.19 px fp16); 3.1 ms per image CUDA fp16 (107 / 156 MB) vs 28 ms original on CPU: results/2026-11-28_nm9_mediapipe_hand.md
- 2026-11-28 — `dev/v0.3.1-nm11`: Sapiens2 seg + normal added (segmentation/sapiens2, depth/sapiens2_normal; 0.4b / 1b, ViT with bf16 RoPE, GQA, SwiGLU, portable fp16, custom Sapiens2 licence -> not in the commercial pack, weights pinned not hosted; pose and 5B not ported): seg fp16 pixel agreement 0.99987 vs official fp32 (official bf16 0.99932), normal fp16 mean angle 0.37 / 0.58 deg (official bf16 0.33 / 0.48); 1024x768 seg 119 / 331 ms vs official bf16 135 / 394 ms (1055 / 3084 vs 2672 / 8766 MB), normal 158 / 373 ms vs 177 / 439 ms (1405 / 3477 vs 3235 / 9461 MB), same at 2048x1536; goldens, sizes, docs done: results/2026-11-28_nm11_sapiens2.md
- 2026-11-28 — `dev/v0.3.1-nm12`: Sapiens2 pose added (pose/sapiens2_pose; 0.4b / 1b, 308 Goliath keypoints, nm11 ViT backbone + deconv heatmap head, GPU UDP crop matching OpenCV 5 warpAffine, GPU DARK-UDP decode, portable fp16, custom licence -> not in the commercial pack, weights pinned not hosted): sure keypoints (score >= 0.3) fp16 mean 0.19 / 0.036 px vs official fp32 (official bf16 2.04 / 0.031 px; DARK Newton outliers are upstream behaviour, open item: general clamp); 1 person 127 / 350 ms vs official bf16 294 / 556 ms (1093 / 3228 vs 2754 / 9093 MB), 4 people 534 / 1465 vs 1192 / 2234 ms; goldens on a COCO image (astronaut too unsure), sizes, docs done: results/2026-11-28_nm12_sapiens2_pose.md
