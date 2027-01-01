# fastforks

Faster versions of published vision models behind one API: stereo matching, monocular and multi-view depth, image
classification, semantic and promptable segmentation (SAM), object detection and feature backbones (DINOv2, DINOv3).
You load a model by its id and get the original network's output, faster.

Docs, model tables and benchmarks: **[fastforks.dev](https://fastforks.dev)**. Also available as
[ComfyUI nodes](#comfyui).

Every model has two backends; kernels run only where the GPU and driver fit (otherwise `auto` uses portable):

- **portable**: the original network in plain PyTorch, checked against the authors' code. Validated on CPU, NVIDIA
  CUDA and Apple MPS; other PyTorch devices are untested. On Apple silicon,
  many models also have an [MLX](https://fastforks.dev/usage#apple-silicon-mlx) port.
- **kernels**: the same network with our CUDA kernels (NVIDIA RTX 20 series or newer, Linux or Windows x86-64), their AMD builds (RX 7000
  series or newer, Linux x86-64 or WSL2) and, for 19 families, Metal kernels on Apple silicon.
  <!-- gain:begin (tools/gen_docs.py, from docs/data/speed.jsonl) -->
  On an RTX 5060 Ti the median of 642 models is 2.3x faster than portable, a quarter
  are 3.2x or more, the best 9x ([benchmarks](https://fastforks.dev/benchmarks)).
  <!-- gain:end -->

By default (`mode="auto"`) fastforks uses kernels where they can run and the recorded measurements prefer them, and portable everywhere else.

| task | package | call → result | example models |
|---|---|---|---|
| [stereo matching](https://fastforks.dev/tasks/stereo) | `fastforks.stereo` | `model(left, right)` → disparity | `las2-m`, `waft-stereo-s`, `igev-stereo-sceneflow` |
| [optical flow](https://fastforks.dev/tasks/flow) | `fastforks.flow` | `model(image1, image2)` → per-pixel motion `[2, H, W]` (dx, dy in pixels) | `neuflow-v2-things`, `raft-large`, `waft-a1` |
| [dense matching](https://fastforks.dev/tasks/matching) | `fastforks.matching` | `model(image1, image2)` → for every pixel of image1 its position in image2 `[2, H1, W1]` (pixels) and a certainty `[H1, W1]` | `romav2`, `romav1` |
| [structure from motion](https://fastforks.dev/sfm) | `fastforks.matching.sfm` | `colmap_database(images, db)` → COLMAP database (retrieval, matching, verification); `reconstruct(images, out)` → camera poses + sparse points | `loma-b` (default), `aliked-lightglue` (fast), `disk-lightglue` |
| [monocular depth](https://fastforks.dev/tasks/depth) | `fastforks.depth` | `model(image)` → depth or inverse depth | `depth-anything-v2-s`, `da3metric-large`, `moge-2-vitl-normal` |
| [multi-view depth](https://fastforks.dev/tasks/multiview) | `fastforks.multiview` | `model(images)` → depth, points, cameras per view; calibrated MVS (mvsanywhere, patchmatchnet) also take `intrinsics=`, `cam_to_world=` (patchmatchnet also needs `depth_range=(near, far)` and returns the reference view only); VGGT / MapAnything / AnySplat: images only; AnySplat also returns `result.gaussians` (3DGS, `.save("x.ply")`) | `mvsanywhere`, `vggt-1b`, `mapanything-apache` |
| [image classification](https://fastforks.dev/tasks/classification) | `fastforks.classification` | `model(image)` → logits, `top(k)` | `resnet50.tv2_in1k`, `tiny_vit_21m_224.dist_in22k_ft_in1k`, `eva02_large_patch14_448`, `wd-vit-tagger-v3`, `falconsai-nsfw-vit` |
| [semantic segmentation](https://fastforks.dev/tasks/segmentation) | `fastforks.segmentation` | `model(image)` → label map | `segnext-mscan-b-ade20k`, `eomt-l-dinov2-ade20k`, `segformer-b2-clothes`, `bisenet-face-parsing` |
| [promptable segmentation: SAM / SAM 2](https://fastforks.dev/tasks/promptable_segmentation) | `fastforks.promptable_segmentation` | `model(image, input_points=[[x, y]], input_labels=[1])` or `input_boxes=` → `masks [3, H, W]` bool + `iou_scores [3]` (one point) | `efficientvit-sam-xl0`, `sam2.1-hiera-small`, `sam2.1-hiera-large` |
| [promptable segmentation: SAM 3 concepts](https://fastforks.dev/tasks/promptable_segmentation) | `fastforks.promptable_segmentation` | `model(image, text="cat")` and / or exemplar boxes `input_boxes=` → every instance of the concept | `sam3` |
| [object detection](https://fastforks.dev/tasks/detection) | `fastforks.detection` | `model(image)` → boxes, labels, scores | `rf-detr-s-coco`, `rtdetrv4-x-coco`, `rf-detr-seg-l-coco` (masks) |
| [matting / background removal](https://fastforks.dev/tasks/matting) | `fastforks.matting` | `model(image)` → alpha `[H, W]` in [0, 1] (1 = foreground) | `birefnet`, `birefnet-lite`, `ben2`, `isnet-general-use`, `u2net`, `inspyrenet` |
| [line art / edge maps](https://fastforks.dev/tasks/edges) | `fastforks.edges` | `model(image)` → edges `[H, W]` in [0, 1] (1 = line), ControlNet preprocessors | `lineart`, `lineart-coarse` |
| [vision language](docs/models/vision_language.md) | `fastforks.vision_language` | `model(image, prompt="<CAPTION>")` → text, tokens and structured answers | `florence-2-base` |
| [text recognition (OCR)](https://fastforks.dev/tasks/ocr) | `fastforks.ocr` | `model(image)` → text lines in reading order: quads `[N, 4, 2]`, texts, scores | `ppocrv6-small`, `ppocrv6-medium`, `ppocrv5-server`, `parseq` |
| [point tracking](https://fastforks.dev/tasks/tracking) | `fastforks.tracking` | `model(frames, queries)` with queries `[Q, 3]` `(t, x, y)` → `tracks [T, Q, 2]` (pixels) + `visibility [T, Q]` | `tapnext`, `tapnext-pp`, `bootstapir`, `tapir`, `alltracker`, `alltracker-tiny`, `track-on2`, `track-on-r`, `locotrack-b`, `locotrack-s` |
| [frame interpolation](https://fastforks.dev/tasks/interpolation) | `fastforks.interpolation` | `model(frame1, frame2, timestep=0.5)` → `frame [3, H, W]` RGB in [0, 1] | `rife-4.25`, `rife-4.26`, `rife-4.25-lite`, `gimm-vfi-r`, `gimm-vfi-r-p`, `ema-vfi`, `ema-vfi-small`, `ema-vfi-t`, `ema-vfi-small-t`, `film` |
| [image retrieval / place recognition](https://fastforks.dev/tasks/retrieval) | `fastforks.retrieval` | `model(image)` → descriptor `[D]` (unit norm); `retrieval.top_k(queries, database)`, `retrieval.pairs(descriptors)` | `megaloc` |
| [camera calibration](https://fastforks.dev/tasks/calibration) | `fastforks.calibration` | `model(image)` → intrinsics `[3, 3]`, gravity `[3]`, roll / pitch / vertical FoV (rad) | `geocalib-pinhole`, `anycalib-pinhole` |
| [image restoration / upscaling](https://fastforks.dev/tasks/restoration) | `fastforks.restoration` | `model(image)` (`tile=512` for large images) → `image [3, sH, sW]` RGB in [0, 1], s = `model.scale` | `realesrgan-x4plus`, `realesrgan-x2plus`, `realesrgan-x4plus-anime-6b`, `swinir-l-x4-real`, `hat-x4`, `codeformer`, `realesr-general-x4v3`, `realplksr-nomoswebphoto-x4`, `gfpgan-v1.4` |
| [human pose](https://fastforks.dev/tasks/pose) | `fastforks.pose` | `model(image, boxes=person_boxes)` → 17 COCO keypoints (133 whole-body for DWPose) with scores per person | `rtmpose-l-halpe26`, `rtmo-l` (no person detector needed), `vitpose-plus-base` |
| [3D medical segmentation](https://fastforks.dev/tasks/volume) | `fastforks.volume` | `model(ct, meta=meta)` (`volume.read_nifti`) or `model(ct, spacing=...)` → `labels [D, H, W]` per voxel (117 TotalSegmentator classes); `volume.load(folder)` for any nnU-Net v2 export | `totalsegmentator-v3-total-3mm`, `totalsegmentator-v3-total-single` (1.5 mm) |
| [feature backbones](https://fastforks.dev/tasks/features) | `fastforks.features` | `model(image)` → token features, image embedding | `dinov2-vitb14`, `dinov3-vitl16`, `dinov3-convnext-small` |

The task links go to the model pages, which list every model of the task with its licences, accuracy, speed and
memory. Not sure which model to use? The
[overview](https://fastforks.dev/models) compares them per task and names the
most accurate ones at each speed, commercially usable ones first.

```python
from fastforks import stereo

model = stereo.load("las2-m")  # kernels on a supported NVIDIA GPU or Apple silicon, else portable
result = model("left.png", "right.png")
result.disparity  # [H, W] float32 tensor, pixels
result.backend  # which backend ran, on which device

cpu_model = stereo.load("las2-m", device="cpu")  # also with a CUDA build of PyTorch
```

One line per task (families built on timm or torchvision need that extra; see the install table below):

```python
# needs: pip install "fastforks-core[torchvision]"
from fastforks import classification, depth, detection, segmentation

depth.load("depth-anything-v2-s")("room.jpg").inverse_depth  # [H, W] float32 relative inverse depth
detection.load("rtdetrv2-s-coco")("street.jpg", score_threshold=0.5).to_list()  # dicts: box, class_name, score
classification.load("resnet50.tv2_in1k")("cat.jpg").top(3)  # [(class name, probability), ...]
segmentation.load("dinov2-s-linear-ade20k")("street.jpg").labels  # [H, W] class index per pixel
```

`mode="kernels"` or `mode="portable"` forces a backend; kernels raises with the reason if it cannot run here instead of
silently falling back. `fastforks bench las2-m` times both on your machine. For deployment, a
TensorRT engine can be faster for small networks such as classifiers and detectors (see
[export](https://fastforks.dev/export)).
The [usage guide](https://fastforks.dev/usage) has a quickstart per task and covers
precision, batches, video, several GPUs, `torch.compile`, ONNX and TensorRT export, and loading your own weights.

## Install

fastforks uses the PyTorch you have. The one that pip installs by itself is right for Linux with an NVIDIA driver 580 or
newer and for Macs. On other machines install PyTorch first:

| Machine | First |
| --- | --- |
| Windows, driver 580 or newer | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` |
| Driver 525 to 575, or a GTX 10 / V100 GPU | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` |
| AMD GPU, Linux, WSL2 or Windows | the ROCm build of PyTorch: see [AMD's guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/) |
| No NVIDIA or AMD GPU | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |

`nvidia-smi` shows the driver version. Then:

```
pip install fastforks                            # all models + timm, torchvision, tokenizers, ONNX, and MLX on Apple silicon
pip install "fastforks[tensorrt]"                # + TensorRT export (NVIDIA only)
pip install "fastforks[sfm,nifti,dicom,codes]"   # + COLMAP mapper, NIfTI / DICOM volumes, barcode / QR scanning

pip install fastforks-core                       # lean: every model whose code licence is permissive, no extra libraries
pip install "fastforks-core[nc]"                 # + models with non-commercial or GPL code (S2M2, FoundationStereo, MonSter, ...)
pip install "fastforks-core[timm]"               # libraries some model families are built on
pip install "fastforks-core[torchvision]"
pip install "fastforks-core[tokenizers]"         # the text of SigLIP 2 and Florence-2
pip install "fastforks-core[onnx]"               # ONNX export
pip install "fastforks-core[tensorrt]"           # TensorRT export
pip install "fastforks-core[sfm]"                # pycolmap: `fastforks sfm --reconstruct` (the COLMAP mapper)
pip install "fastforks-core[nifti]"              # nibabel: `fastforks.volume.read_nifti` / `write_nifti`
pip install "fastforks-core[dicom]"              # + pydicom: `fastforks.volume.read_dicom`
pip install "fastforks-core[codes]"              # tapirscan: `fastforks.ocr.scan_codes` (barcodes, QR / Data Matrix codes)
pip install "fastforks-core[mlx]"                # Apple MLX backend (device="mlx", Apple silicon)
pip install "fastforks-core[libs]"               # timm, torchvision, tokenizers and ONNX at once
```

`MissingDependencyError` names the extra a model needs:

<!-- extras:begin (tools/gen_docs.py, from the model cards) -->
| Extra | Models that need it |
| --- | --- |
| `[timm]` | classification (90 of 105), promptable segmentation (1 of 21), features (42 of 62), flow (3 of 43) |
| `[tokenizers]` | vision language (all 4), retrieval (7 of 13) |
| `[torchvision]` | classification (15 of 105), detection (16 of 70) |
<!-- extras:end -->

`python -c "import torch; print(torch.cuda.is_available())"` prints `True` if PyTorch can use the GPU. Always install
`torchvision` from the same index as `torch`, or `import torchvision` fails.

From a git checkout (every model, like `fastforks`):

```
uv pip install -e '.[libs]'                      # or pip install -e '.[libs]'; `pip install .` (no -e) works too
```

`fastforks` is `fastforks-core[nc,libs]`; both install the same `import fastforks`. For commercial products start from
`fastforks-core`. Weights with a non-commercial licence (S2M2, FoundationStereo, but also `bridgedepth-sf` with
permissive code) are never downloaded unless you set `FASTFORKS_NONCOMMERCIAL=1`; `weights=PATH` uses a copy you have.
A model whose library is missing fails in `load` with the extra to install. Weights and kernels are downloaded on first use
into `~/.cache/fastforks` and checked against a recorded SHA-256. Run `fastforks download MODEL --kernels` to
fetch both ahead of time. For CUDA binaries alone, use `--kernels-only`. Add `--dry-run` to see the total size
before downloading. The [Docker guide](https://fastforks.dev/docker) covers offline machines and images.
Weights you already have are used in place: files in the Hugging Face hub cache (e.g. from
`hf download`) or in a directory on `FASTFORKS_WEIGHTS_PATH`, or one file passed as `load(..., weights=PATH)`.
Gated weights (e.g. DINOv3): accept the licence on the model's Hugging Face page, log in (`hf auth login`, or
`huggingface_hub.login()` in Python), and load the model; the download goes through `huggingface_hub`. fastforks never
handles your Hugging Face token.

FastForks requires Python >= 3.10 and PyTorch >= 2.8. Metal kernels run on Apple silicon (see the usage guide).
Desktop CUDA kernels need Linux or Windows on x86-64 and an NVIDIA GPU with tensor cores: RTX 20 series,
T4 and later (GTX 16 cards have none). On Linux the NVIDIA driver must be 525 or newer, on Windows 580 or newer.
AMD kernels need Linux or Windows on x86-64, a PyTorch build for ROCm 10.0 or newer and an RX 7000 card or newer (RDNA 3).
`fastforks doctor` names the models that run without their kernels on your machine, and why, and
[Other GPUs](https://fastforks.dev/other-gpus) explains how to measure it and send
us the numbers.

## ComfyUI

The `fastforks` node pack brings these models to ComfyUI: one node per task with a model dropdown and automatic weight
download, on Windows, Linux and macOS. Install it with ComfyUI-Manager (search for `fastforks`) or with

```
comfy node install fastforks
```

then restart ComfyUI; example workflows are among its templates. The same models run up to 29x faster than in popular
nodes, with less VRAM (RTX 5060 Ti: Metric3D v2 normals 29x, Depth Anything V2 6x). Unlike the Python package,
installing the pack allows downloading non-commercial weights (tagged `[non-commercial]`); set
`FASTFORKS_COMMERCIAL_ONLY=1` to refuse every model not cleared for commercial use. See the
[nodes and models](https://github.com/kleinicke/fastforks/tree/main/integrations/comfyui) and the
[node reference](https://github.com/kleinicke/fastforks/blob/main/docs/comfyui.md).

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
fastforks bench las2-m [--mode auto|portable|kernels] [--size HxW]       # portable and kernels side by side
fastforks export MODEL --format onnx|trt [--size HxW] [--fp16] [-o FILE]
fastforks doctor                                                         # which models can run here, and what blocks the others
fastforks doctor raft-small                                              # device, mode and kernels one model gets here, and why
fastforks env                                                            # versions, GPU, kernel binaries (for bug reports)
```

`fastforks COMMAND --help` lists all options.

## Licence

The fastforks core, the wrappers and our kernels are Apache-2.0 (LICENSE). Vendored model code keeps its original
licence (the `LICENSE*` file in each model directory), and so do our modifications of it.

## Contributing

See [CONTRIBUTING.md](https://github.com/kleinicke/fastforks/blob/main/CONTRIBUTING.md); the checklist for adding a model
is there. What changed between releases: [CHANGELOG.md](https://github.com/kleinicke/fastforks/blob/main/CHANGELOG.md).
