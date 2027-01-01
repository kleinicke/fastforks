# Usage guide

Not sure which model to use? The [overview](overview.md) compares them per task: commercial status, accuracy, speed against the original code and memory.

## Other pages

- [Recipes](recipes.md): frame interpolation, stabilisation, dataset curation, tracking and anonymisation in videos, faces, photo effects, object removal, scanning
- [Servers and deployments](deployment.md): web services, threads, several GPUs, running on the CPU
- [Apple silicon](apple.md): MPS and MLX
- [Windows](windows.md)
- [Export](export.md) and [Docker, offline use](docker.md)

## Install

From a git checkout: `uv pip install -e '.[libs]'` (or `pip install -e '.[libs]'`; a plain `pip install .` works too)
installs every model plus timm, torchvision, tokenizers and ONNX (`[libs]`).

`pip install fastforks` installs everything: every model plus timm, torchvision, tokenizers and ONNX export.
`pip install fastforks-core` is the lean install: the API and every model whose code licence is permissive, no optional
libraries; its extras add the rest. `fastforks-core[nc]` adds the models with non-commercial or GPL code (S2M2,
FoundationStereo, MonSter, ...; see [licences](#licences-and-commercial-use)), `fastforks-core[timm]` /
`[torchvision]` / `[tokenizers]` the libraries some families need, `fastforks-core[onnx]` ONNX export and
`fastforks-core[libs]` all of those libraries; `fastforks` is `fastforks-core[nc,libs]`. TensorRT is a separate extra
(`fastforks-core[tensorrt]`, or `fastforks[tensorrt]`), and so is Apple's MLX (`fastforks-core[mlx]`, Apple silicon
only; see [MLX](apple.md#apple-silicon-mlx)). A model whose library is missing fails in
`load` with the pip command to run, before any weight is read.
`fastforks.model_card(id).requires` (or the task's `model_card`) shows what a model needs and
`list_models(runnable=True)` lists the models whose dependencies are installed and whose non-commercial opt-in is set; it does not check weight access (gated repos), downloads or the offline cache.

A release is the `fastforks-core` wheel with the permissive model code, the `fastforks-nc` wheel with the rest and the
`fastforks` metapackage (no code), so `fastforks-core` never pulls non-commercial or GPL code.

### Cache and environment variables

Weights and kernel binaries are downloaded on first use into the user cache (`~/.cache/fastforks` on Linux; the
download line names the folder; `fastforks env` prints it with its size). It grows with every model you use; to free
space delete the folder (`fastforks download MODEL` refetches). `XDG_CACHE_HOME` is honoured. Concurrent downloads of
the same file are safe but not deduplicated. Path variables expand `~`; relative paths resolve against the current
directory.

For models whose card lists a float16 copy, float16 CUDA runs download a half-size float16 copy of the weights
(`fastforks/<model>-fp16` on Hugging Face, pinned by revision) when the float32 file is not on disk. The copy gives bit-identical
results: the model it builds is the same as from the float32 file. A float32 file already on disk is used and cast on load, and
`fastforks download MODEL` fetches the float32 file.

| variable | meaning |
|---|---|
| `FASTFORKS_CACHE` | cache directory (default: the platform user cache) |
| `FASTFORKS_WEIGHTS_PATH` | extra directories searched for weight files before downloading (`os.pathsep`-separated) |
| `FASTFORKS_READ_CACHES` | other fastforks cache directories whose files are used in place, never written (`os.pathsep`-separated; e.g. the user cache when an app moves `FASTFORKS_CACHE`) |
| `FASTFORKS_KERNEL_PATH` | extra directories searched for kernel binaries (offline machines, own builds) |
| `FASTFORKS_AMD_WINDOWS` | `1` tries the AMD kernels on native Windows on RDNA 4 (RX 9000), where nobody has tested them yet (without it: portable) |
| `FASTFORKS_OFFLINE` | `1` = never touch the network (also `HF_HUB_OFFLINE=1`); missing files raise `WeightsDownloadError` |
| `FASTFORKS_NONCOMMERCIAL` | `1` = also download weights with non-commercial licences (off in every install, also `fastforks`) |
| `FASTFORKS_COMMERCIAL_ONLY` | `1` = refuse (and hide from `list`, `download`) every model not cleared for commercial use |
| `FASTFORKS_MLX` | `0` = `device="mps"` always runs PyTorch MPS, never an [MLX port](apple.md#what-auto-picks-on-a-mac) |
| `FASTFORKS_OUTPUTS` | `numpy` = results hold NumPy arrays instead of torch tensors, as `fastforks.set_outputs("numpy")` (see [Inputs and outputs](#inputs-and-outputs)); default `torch` |
| `FASTFORKS_MLX_PLAN_CACHE` | a directory: [MLX](apple.md#apple-silicon-mlx) graph ports keep the exported graph and the tuning decisions of each input size there, so the first call of a size in a new process skips them (off by default; see "First call" there) |
| `FASTFORKS_MLX_TUNING` | overrides single tunables of the [MLX](apple.md#apple-silicon-mlx) backend, e.g. `winograd=0,threadgroup=128` (for measuring; `tools/mlx_tune.py`) |
| `FASTFORKS_MLX_GRAPH` | `1` = diagnostics only: every family whose [MLX](apple.md#apple-silicon-mlx) network is written by hand builds the exported-graph translation it replaced instead (the family's `GRAPH_RUNNERS`; the libnet classifiers' generic translation), to A/B the two (`tools/mlx_core_ab.py`); any other value: no effect |
| `FASTFORKS_CUDA_GRAPHS` | `0` = no [CUDA graph replay](#video-and-repeated-sizes) in this process |
| `FASTFORKS_SDPA` | which `scaled_dot_product_attention` backends CUDA calls may use, in priority order: `auto` (default: PyTorch's order where the build has flash, as the Linux wheels do; without flash, as in the Windows wheels, cuDNN, then memory-efficient, then math; logged), `torch` (PyTorch's order everywhere), or a priority list of `flash`, `cudnn`, `efficient`, `math`: `efficient,math,cudnn` is PyTorch's own order without flash (see `fastforks.shared.sdpa`); a call none of the listed backends supports raises. A policy without flash also runs the SAM / HQ-SAM / ViTMatte global attention as SDPA with a dense bias mask (`fastforks.shared.sam_attention`, logged) |
| `HF_ENDPOINT` | an `https://` mirror of huggingface.co, as for `huggingface_hub`: all Hugging Face files come from there (hash-checked as always) |
| `FASTFORKS_HF_ENDPOINT` | redirects only our own Hugging Face repos (kernels, mirrored weights) to a mirror or `file://` stand-in, not the authors' hosts; for a full mirror use `FASTFORKS_WEIGHTS_PATH` |
| `HF_TOKEN` | sent only to our own Hugging Face repos (private or rate-limited access); other repos: `huggingface_hub`'s own login |

The three on/off variables take `1/true/yes/on` or `0/false/no/off/empty` (any case); any other value raises
`OptionsError`. `mode` and `device` are load arguments; there are no `FASTFORKS_MODE` / `FASTFORKS_DEVICE` variables.

## Quickstart per task

Every task works the same way: `<task>.load(model_id)` once, then call the model; `<task>.list_models()` (or
`fastforks.list_models()` for all tasks, `fastforks list` on the command line) shows the installed ids. On the command line the task is a filter, not a
word: `fastforks list --task classification --runnable` (a bare `fastforks list classification` is a name pattern and
matches nothing; `--runnable` hides models whose extra is missing).

Stereo matching ([models](models/stereo.md), [API](api/stereo.md)):

```python
from fastforks import stereo

model = stereo.load("las2-m")  # our kernels on a supported GPU, else portable PyTorch (GPU or CPU)
result = model("left.png", "right.png")
result.disparity  # [H, W] float32 tensor on the model's device, pixels at the input resolution (x_left - x_right)
result.backend  # what ran: Backend(mode='kernels', device='cuda:0', dtype='float16', kernels=(...))
```

Monocular depth ([models](models/depth.md), [API](api/depth.md)):

```python
from fastforks import depth

model = depth.load("depth-anything-v2-s")
result = model("room.jpg")  # metric models: model("room.jpg", intrinsics=K), K [3, 3] in pixels (see below)
result.inverse_depth  # [H, W] float32; result.kind says what the maps mean (here relative inverse depth)
result.backend
```

`result.kind` is `metric` (metres) or a relative kind (unknown scale or shift: `da3mono-large`, MiDaS, Depth Anything V2). Metric
models differ in the camera: `metric3d-vit-large` and `da3metric-large` need the real `intrinsics=` for correct metres
(`da3metric-large`: metres = output x focal / 300; without `intrinsics=` it assumes a 300 px focal length, which is
too small for a real camera), `unidepth-v2-vitl14`, `unik3d-vitl`, `depth-pro` and MoGe estimate the camera (given
`intrinsics=` replace `fx`) and return it as `result.intrinsics`, `zoedepth-nk` takes none. `fastforks info MODEL` shows `kind`.

Video depth: `depth.load("video-depth-anything-s").video(frames)` takes the frames of one clip (a list of images, a `[T, H, W, 3]` array or a folder)
and returns `[T, H, W]` maps that are consistent over time. Calling the model itself with a list or batch treats every
frame as an independent image (flicker; the call warns for a video model).

Other tasks work the same way (families built on timm or torchvision need that extra):

```python
# needs: pip install "fastforks-core[torchvision]"
from fastforks import classification, features, segmentation

classification.load("resnet50")("cat.jpg").top(3)  # [(class name, probability), ...]
segmentation.load("dinov2-s-linear-ade20k")("street.jpg").labels  # [H, W] class index per pixel
features.load("dinov2-vitb14")("cat.jpg").pooler_output  # image embedding; .last_hidden_state has all tokens
```

```python
# needs: pip install "fastforks-core[tokenizers]" "fastforks-core[nc]"
# MVSAnywhere's code and weights are non-commercial: its weights download only with FASTFORKS_NONCOMMERCIAL=1
import torch

from fastforks import (
    calibration,
    detection,
    edges,
    flow,
    matting,
    multiview,
    ocr,
    pose,
    promptable_segmentation,
    retrieval,
)

det = detection.load("rf-detr-s-coco")
det("street.jpg", score_threshold=0.5).to_list()  # dicts: box, class_name, score
# defaults of every detection family: score >= 0.05, at most 100 boxes (load options score_threshold, max_detections)
# a batch gives list[DetectionResult] (one per image); pose, OCR and sparse matching also return a list, the others a batched result
sam = promptable_segmentation.load("sam2.1-hiera-small")
# one point (x, y) in pixels, label 1 = foreground: masks [3, H, W] bool (3 candidates), iou_scores [3]
r = sam("cat.jpg", input_points=[[320, 240]], input_labels=[1])
best = r.masks[r.iou_scores.argmax()]  # [H, W]; several prompts add a leading axis; also input_boxes=, text= (SAM 3)
objects = sam.generate_masks("street.jpg")  # no prompt: masks [N, H, W] of everything it finds, .boxes, .scores
# text prompts (SAM 3) and detectors drop results below score_threshold=; a text prompt's result also has the mask logits, pred_masks
multiview.load("mvsanywhere")(
    ["a.jpg", "b.jpg"], intrinsics=K, cam_to_world=poses
).depth  # [1, H, W]: the reference view (reference= picks it)
people = pose.load("rtmpose-m")(  # top-down: one box (x0, y0, x1, y1 in pixels) per person
    "street.jpg", boxes=[[40, 30, 220, 400]]
)  # e.g. the person boxes of a detector
people.keypoints, people.keypoint_scores  # [P, 17, 2] pixels of the input, [P, 17]; names: people.keypoint_names
flow.load("raft-large")("frame1.png", "frame2.png").flow  # [2, H, W]: dx, dy in pixels, frame 1 -> frame 2
matting.load("birefnet-lite")("photo.jpg").alpha  # [H, W] in [0, 1]: 1 = foreground (background removal)
edges.load("lineart")("photo.jpg").edges  # [H, W] in [0, 1]: 1 = line (ControlNet preprocessor)
lines = ocr.load("ppocrv6-small")("receipt.jpg")
lines.texts, lines.boxes, lines.scores  # N strings in reading order, [N, 4, 2] quads in pixels, [N]
vpr = retrieval.load("megaloc")
d = [vpr(p).descriptor for p in paths]  # each [8448], unit norm; any image sizes
retrieval.pairs(torch.stack(d), k=20)  # [P, 2] image pairs to match (each image with its 20 nearest), e.g. for SfM
clip = retrieval.load("siglip2-b16-256-text")  # CLIP / SigLIP 2: image and text embeddings in one space
clip.zero_shot("photo.jpg", ["a dog", "a cat"])  # [2] probabilities (SigLIP 2: one sigmoid per label)
clip.search("a red car", torch.stack([clip(p).descriptor for p in paths]), k=5)  # (scores, index) of the best images

bio = retrieval.load("bioclip-2-text")  # or "bioclip-text" for the smaller image and text towers
taxa = ["Vulpes vulpes", "Canis lupus", "Lynx lynx"]
prob = bio.zero_shot("wildlife.jpg", taxa)  # relative to the candidates you supply
names = bio.encode_text([f"a photo of a {name}." for name in taxa])
similarity = bio.encode_image("wildlife.jpg") @ names.T  # cosine similarities before softmax

cam = calibration.load("geocalib-pinhole")(image)  # one photo: no checkerboard, no EXIF
cam.intrinsics, cam.roll, cam.pitch, cam.vfov  # [3, 3] (pixels of the input), radians
cam.extras["vfov_uncertainty"]  # radians, to rank or reject photos: larger is less certain (also roll, pitch)
```

3D CT segmentation ([models](models/volume.md), [API](api/volume.md)); also any trained nnU-Net v2 model folder or
checkpoint via `volume.load(path, folds=..., step=..., mirror=...)`:

```python
# read_nifti / write_nifti need: pip install "fastforks-core[nifti]" (read_dicom: [dicom])
from fastforks import volume

ct, meta = volume.read_nifti("ct.nii.gz")  # [D, H, W] float32 (RAS-canonical), meta.spacing in mm
seg = volume.load("totalsegmentator-v3-total-3mm")(ct, meta=meta)  # or spacing=(d, h, w); seg.save("seg.nii.gz")
seg.labels  # [D, H, W] uint8 class index on the input grid; seg.class_names {1: "spleen", ...}
volume.write_nifti("seg.nii.gz", seg.labels.cpu().numpy(), meta)  # on the grid of ct.nii.gz
```

The input must be a CT in Hounsfield units (air about -1000, soft tissue 0 to 100; not normalised, not uint8) with axes
`[D, H, W]` (slice axis first) and `spacing` in mm in that order. Organ volumes in mL:

```python
import numpy as np

ml = float(np.prod(meta.spacing)) / 1000  # mL per voxel
labels = seg.labels.cpu().numpy()
volumes = {name: round(float((labels == i).sum()) * ml) for i, name in seg.class_names.items() if (labels == i).any()}
```

DICOM series: `volume.read_dicom("series_folder")` (needs `pip install "fastforks-core[dicom]"`) returns the same
`(ct, meta)` as `read_nifti`: slices sorted by position, Hounsfield units, RAS-canonical `[D, H, W]` (no flipping),
spacing and affine from the tags; `model(ct, meta=meta)` and `write_nifti` work as above. Give a folder with one series.

Any single object from clicks, boxes or scribbles (`nninteractive`); each prompt corrects the same mask, and `mask=`
starts from an existing one, here a label of the segmentation above:

```python
# nnInteractive's weights are non-commercial: they download only with FASTFORKS_NONCOMMERCIAL=1
session = volume.load("nninteractive").session(ct, mask=seg.labels == 1)  # without mask=: from nothing
mask = session.add_point((40, 120, 200)).mask  # (z, y, x) voxel of the object; [D, H, W] bool
mask = session.add_point((42, 90, 210), positive=False).mask  # not part of it
```

The upstream TotalSegmentator aorta report accepts named binary NIfTI masks. The [mask export example](plans/totalsegmentator-coverage.md#using-fastforks-masks-with-the-upstream-report) shows how to supply its general-anatomy inputs from a FastForks CT segmentation.

Detections to a picture and to COCO-style records (`det` as above; one image):

```python
from PIL import Image, ImageDraw

image = Image.open("street.jpg")
result = det(image, score_threshold=0.5)  # the default 0.05 keeps up to 100 mostly spurious boxes
draw = ImageDraw.Draw(image)
for d in result.to_list():  # box = (x0, y0, x1, y1) pixels; label = index into det.class_names (not a COCO category id)
    draw.rectangle(d["box"], outline="red", width=2)
    draw.text(d["box"][:2], f"{d['class_name']} {d['score']:.2f}", fill="red")
image.save("detections.png")
coco = [  # COCO results format: bbox = [x, y, width, height]; category_id: look the name up in your annotation file
    {
        "image_id": 1,
        "category_name": d["class_name"],
        "score": d["score"],
        "bbox": [d["box"][0], d["box"][1], d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]],
    }
    for d in result.to_list()
]
```

Background removal to a transparent PNG, or onto a new background:

```python
from fastforks import matting

result = matting.load("birefnet-lite")("photo.jpg")
result.save("cutout.png", image="photo.jpg")
colours = result.foreground("photo.jpg")  # [3, H, W]: hair and soft edges without the colour of the old background
on_white = result.alpha * colours + (1 - result.alpha)
```

Keypoints to a picture (`people` from the pose example above; `people.skeleton` lists the limbs as index pairs):

```python
from PIL import Image, ImageDraw

image = Image.open("street.jpg").convert("RGB")
draw = ImageDraw.Draw(image)
for kp, sc in zip(people.keypoints.cpu().tolist(), people.keypoint_scores.cpu().tolist()):
    for a, b in people.skeleton:
        if sc[a] > 0.3 and sc[b] > 0.3:
            draw.line([*kp[a], *kp[b]], fill="lime", width=2)
image.save("pose.png")
```

Surface normals as a normal-map picture (`lotus-normal-d-v1-1`; MoGe returns normals only with `depth.load("moge-2-vitb-normal", normals=True)`;
`result.save` writes depth maps, not normals):

```python
from PIL import Image
from fastforks import depth

normals = depth.load("lotus-normal-d-v1-1")("photo.jpg").normals  # [H, W, 3] unit vectors, x right, y down, z forward
Image.fromarray(((normals.cpu().numpy() + 1) * 127.5).round().astype("uint8")).save("normals.png")
```

Dense matching of two photos ([models](models/matching.md), [API](api/matching.md)): warp, matches, geometry and a plot (PIL only):

```python
from fastforks import matching
from PIL import Image, ImageDraw

result = matching.load("romav2")("a.jpg", "b.jpg")  # paths, PIL images, numpy arrays or tensors; sizes may differ
result.warp, result.certainty  # [2, H1, W1] (x, y) in pixels of image 2, [H1, W1] in [0, 1]
v = result.verify()  # 5000 sampled matches + fundamental-matrix RANSAC (no intrinsics needed): v.geometry.F
points1, points2 = v.points1[v.inliers].cpu().numpy(), v.points2[v.inliers].cpu().numpy()  # [N, 2] pixels
pose = matching.estimate_pose(points1, points2, K1, K2)  # numpy / list / tensor inputs; pose.R, pose.t (unit length)

a, b = Image.open("a.jpg").convert("RGB"), Image.open("b.jpg").convert("RGB")
canvas = Image.new("RGB", (a.width + b.width, max(a.height, b.height)))
canvas.paste(a, (0, 0)), canvas.paste(b, (a.width, 0))
draw = ImageDraw.Draw(canvas)
for (x1, y1), (x2, y2) in zip(points1[::5], points2[::5]):
    draw.line([x1, y1, x2 + a.width, y2], fill=(255, 0, 0))
canvas.save("matches.png")
```

Two unrelated photos still give a fundamental matrix (`ok=True`: 7 matches always fit one); judge a pair by
`v.inliers.sum()` and `result.certainty.mean()`, not by `ok`. A list of path pairs gives a list of results; a `[B, 3, H, W]` batch one result with a leading batch dimension.

How a call runs: the model card (`card.toml`) is resolved to a variant (the id and revision); the variant and `mode` select a
runner (portable or kernels backend) with its weights; the task API (`<task>.load`) wraps the runner and turns the input into
tensors; calling it returns the typed result, whose `.backend` records what ran. The exceptions follow.

Each task has its own module: `fastforks.stereo`, `fastforks.flow`, `fastforks.depth`, `fastforks.classification`, `fastforks.segmentation`,
`fastforks.features`, `fastforks.pose`, `fastforks.detection`, `fastforks.promptable_segmentation`,
`fastforks.multiview`, `fastforks.matching`, `fastforks.matting`, `fastforks.tracking`, `fastforks.interpolation`,
`fastforks.retrieval`, `fastforks.calibration`, `fastforks.restoration`, `fastforks.volume`, `fastforks.edges` and `fastforks.ocr`.
`multiview` models differ in what they need: PatchmatchNet also takes `depth_range=(near, far)`; MVSAnywhere and
PatchmatchNet return the reference view only. AnySplat, DepthSplat, MVSplat and ReSplat also return 3D Gaussians:
`result.gaussians.save("scene.ply")` writes a standard 3DGS PLY, and `result.gaussians.render(cam_to_world, intrinsics,
height, width)` draws the scene from any camera (RGB in `[0, 1]`). See the [API pages](api/index.md) for every result's fields.

The photos of a scene normally have one size. VGGT, VGGT-Omega, Pi3, Pi3X, LoopMap and MapAnything also take a
list of photos of different sizes, e.g. with some taken upright, as long as you pass no intrinsics or depth maps. Each
photo is scaled to fit the largest height and width of the scene and centred on white. In the result, photo `i` starts at the top left of map `i`:
pixel coordinates and `intrinsics` are those of the photo, and `mask` is false outside it. On five DTU scans this gave
4 to 45 % less depth error than cutting all photos to one common size.

Pi3X works with RGB alone. You can also supply camera intrinsics, camera-to-world poses or z-depth maps
as priors. The Pi3X code ships in `fastforks-core`. Its checkpoint is for noncommercial use.
Set `FASTFORKS_NONCOMMERCIAL=1` to allow the download.

```python
# Set FASTFORKS_NONCOMMERCIAL=1 for the Pi3X checkpoint download.
from fastforks import multiview

model = multiview.load("pi3x", device="cuda", mode="portable", head_chunk_size=2)
images = ["a.jpg", "b.jpg", "c.jpg"]
scene = model(images)
print(scene.depth.shape, scene.cam_to_world.shape)
```

For depth priors, pass `model(images, depths=z)` with a finite, nonnegative array of shape
`[views, height, width]` at the input resolution. Use zero for missing pixels. Pi3X refines supplied
poses and estimates the scene scale. Check the scale against known distances before taking measurements.
Smaller `head_chunk_size` values limit the number of views decoded together.

LoopMap requires the non-commercial model package and approved access to
[facebook/loopmap](https://huggingface.co/facebook/loopmap). Once approved, sign in with `hf auth login`
and set `FASTFORKS_NONCOMMERCIAL=1` for the download. FastForks loads Meta's pinned checkpoint via
`huggingface_hub`. You can also pass your local checkpoint with `weights=...`.

```python
# needs: pip install "fastforks-core[nc]"
# After Meta approves access, sign in with hf auth login and set FASTFORKS_NONCOMMERCIAL=1.
from fastforks import multiview

model = multiview.load("loopmap", device="cuda", mode="portable")
images = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
for scene in model.reconstruct_groups(images, [(0, 1, 2), (1, 2, 3)], cache_mb=128):
    print(scene.depth.shape, scene.cam_to_world.shape)
```

For full-graph compilation or ONNX export, load LoopMap with a fixed refinement budget, for example
`max_steps=2, cutoff=0.0`. The usual adaptive stopping rule depends on the input. A fixed budget may change
the output and each additional step enlarges the exported graph.

Groups can overlap in any order. Each group estimates its own cameras. The cache holds independent image
features for this iterator only. Use `cache_mb=0` to disable reuse. The resident CUDA kernels for VGGT and
VGGT-Omega can also reuse image features across groups and overlapping video windows. VGGT skips the
point head when stitching video windows because alignment needs only depth and cameras. Ordinary scene
calls and `reconstruct_groups` still compute the full outputs.

In `kernels` mode, LoopMap samples its global attention once a scene has more than 53,248 tokens (about 80 views of
512x336), as its authors' code does: each query reads about 1 % of the image tokens. That is about three times as fast
at 185 views. Poses and depth stay as accurate, but repeated runs can differ slightly.

For larger LoopMap scenes in `portable` mode, try `chunk_tokens=16384` to split the encoder, frame blocks and attention queries
into smaller batches on the GPU. If you still need more space, add `offload=True` to keep image tokens, the
latent state and cached dense features in system RAM. Transfers cost time. The weights, active features and
global attention keys and values still use GPU memory.

The default `chunk_tokens=0` runs ordinary inference, or uses 65,536 tokens when offloading. Explicit chunk
sizes must be at least 8,192. Changing chunk size can affect rounding. Both memory-saving modes disable
feature reuse between groups and video windows.

Every result has `.to(device)` and `.cpu()` (same type, so `save`, `top`, ... keep working; tensors already there are not copied), and `.numpy()` for a dict of arrays.

Load once, call many times: weights and (for `kernels`) kernels are loaded by `load`, so a call only runs the network.
The rest of this guide uses stereo in its examples; everything applies to every task.

### Caption, read and ground with Florence-2

Install `fastforks-core[tokenizers]` and use the same encoder
output for multiple prompts on one image.

```python
# needs: pip install "fastforks-core[tokenizers]"
import fastforks

model = fastforks.vision_language.load("florence-2-base")
image = model.encode_image("photo.jpg")
print(model(image).parsed["<CAPTION>"])
print(model(image, prompt="<OCR>").parsed["<OCR>"])
boxes = model(image, prompt="<OPEN_VOCABULARY_DETECTION>red car").parsed
region = "<loc_10><loc_10><loc_900><loc_900>"
description = model(image, prompt="<REGION_TO_DESCRIPTION>" + region).parsed
```

You can also pass the original image directly. Use `num_beams=1` for greedy
decoding. The default uses three beams and generates up to 1024 new tokens.
Shorter limits may cut off a box or polygon. The result contains `token_ids`,
raw `text` including special tokens and the task-keyed `parsed` answer.
The portable `module()` maps preprocessed 768 × 768 pixels to image features.
It excludes tokenization and autoregressive generation.

| What to append to the task token | Task tokens |
| --- | --- |
| Nothing | `<CAPTION>`, `<DETAILED_CAPTION>`, `<MORE_DETAILED_CAPTION>`, `<OCR>`, `<OCR_WITH_REGION>`, `<OD>`, `<DENSE_REGION_CAPTION>`, `<REGION_PROPOSAL>` |
| A caption, expression or object name | `<CAPTION_TO_PHRASE_GROUNDING>`, `<REFERRING_EXPRESSION_SEGMENTATION>`, `<OPEN_VOCABULARY_DETECTION>` |
| Four location tokens | `<REGION_TO_CATEGORY>`, `<REGION_TO_DESCRIPTION>`, `<REGION_TO_OCR>`, `<REGION_TO_SEGMENTATION>` |

Location tokens use values 0 through 999 in left, top, right, bottom order.
Parsed coordinates are in original image pixels. As in Transformers, resizing
a CUDA tensor can round pixels differently from resizing a PIL image. Keep the
input type consistent when comparing generated answers.

## Calibrated stereo in one call

Raw (unrectified, possibly distorted) pairs with a calibration go in as they are; `rig=` takes a calibration file
(any format of [`read_calib`](stereo_geometry.md#calibration-files)) or a `StereoRig` you built:

```python
from fastforks import stereo

model = stereo.load("fast-acvnet-generalization")
result = model("left.png", "right.png", rig="calib.yaml")  # rectify -> match -> back to the left image
result.depth()  # [H, W] metres at the left image's pixels, NaN where no source pixel exists
result.valid()  # the mask of depth(): [H, W] at the left image's pixels
depth = result.depth().cpu().numpy()  # depth() / valid() are torch tensors on the model's device
result.save("scene.ply")  # point cloud in the left camera's frame, coloured by the left image
```

- `result.depth(euclidean=False)`, `.points(frame="camera")`, `.disparity`, `.confidence` and `.extras` belong to the
  main view; `euclidean=True` returns the distance along each pixel's ray instead of the depth `z`. `views="right"` or
  `"both"` also runs the right camera; `result.left` and `result.right` are the per-view results with the same
  methods (each in its own camera frame), and `result.view` names the main one (the left for `"both"`). The views run
  one after the other and share the decoded images, the rectification maps and the compiled plans. A view that was
  not run raises `InputError`. Batches (`[B, 3, H, W]`) give `[B, H, W]` maps.
- `fastforks.save(path, thing)` writes a result, a `PointCloud` or an `[H, W]` map; the suffix selects the format
  (`.tif`, `.npy`, `.pfm`, `.ply`, `.las` / `.laz` for clouds). `result.save(path, key=None)` and
  `result.right.save(...)` are the shortcuts for a result; `.png` (KITTI 16-bit disparity) only through a stereo
  result's `save`.
- `size=(height, width)` and `focal=` set the rectified image (default: the input size and the left camera's `fx`;
  the principal point is the image centre), the same as `g.rectify(rig)`.
- Holes (no source pixel, invalid disparity) are NaN everywhere.
- Two pixel grids: `depth()` and `valid()` are at the original (input) pixels; `disparity`, `confidence`, `extras` and
  `points()` are on the rectified grid (`size=`). Mask those with `valid(grid="rectified")` (or `cloud.valid`), not
  `valid()`. Without `rig` or with a `RectifiedRig` the grids are the same.
- `depth()` is cached; `numpy()` (and `run_many`'s numpy maps) are read-only arrays, so an edit cannot leave the cache
  stale: `.copy()` to edit. The shared `Rectification`'s matrices are read-only too.
- The maps are built once per (calibration, size, device) and cached, so a second call only runs the network; a plain
  `model(left, right)` is unchanged.
- `model.run_many(lefts, rights, rig=..., views=..., size=..., focal=...)` applies the calibration to every pair;
  with `save_to=` the right view is saved as `<name>_right<suffix>`.
- Directory inputs (`run_many`, `stereo run`) are not recursive (use a glob such as `'dir/**/*.jpg'`); an unreadable
  entry or broken symlink is a failed pair (`--skip-errors` reports it and the command exits 1).
- Several rigs: load the model once in Python and call `run_many` once per calibration.

Already rectified pairs (Middlebury, KITTI) work the same: `rig=read_calib("calib.txt")` (a `RectifiedRig`, see
[calibration files](stereo_geometry.md#calibration-files)), then `result.depth()`.

Principal points follow OpenCV: pixel centres at integer coordinates, image centre `((W - 1) / 2, (H - 1) / 2)`;
resizing uses `c' = (c + 0.5) s - 0.5` and COLMAP's `cx` is read as `cx - 0.5`.

Process-global state: CUDA and MPS calls of all models run one at a time per process (see [Threads](deployment.md#threads)); `kernels` runs on
one CUDA device per process (a second device raises `BackendUnavailableError`: use one process per GPU); and `load`
temporarily sets `torch.get_default_dtype()` to float32 and patches the `torch.nn.init` initialisers while it builds
the network (restored afterwards, but visible to other threads running at that moment).

## Choosing a backend: `mode`

Four things differ and are reported separately: a model is *installed* when its package and card are present (`fastforks list`); its
dependencies are *available* when the optional libraries it needs (`timm`, `torchvision`, `tokenizers`, ... ; `runnable=True` in
`list_models`) are present, else `load` raises; a backend is *supported* when the card lists the mode and this device and
architecture fit it (kernels: see [platforms](#supported-platforms)); and a model is *validated* when golden parity against the
reference code is recorded (the "Parity" rows of the model pages).

| `mode` | runs on | what you get |
|---|---|---|
| `"portable"` | CPU, CUDA, Apple silicon ([MPS](apple.md#apple-silicon-mps)), other PyTorch devices where the network's ops exist | the original network in plain PyTorch, checked against the reference |
| `"kernels"` (CUDA) | NVIDIA RTX 20 series, T4 or newer, [driver 525 or newer, on Windows 580](OTHER_GPUS.md#what-runs-where) | our CUDA kernels, faster than portable ([benchmarks](benchmarks.md) per model), usually with less memory. Raises `BackendUnavailableError` (its subclass `KernelUnavailableError` for a missing GPU or binary) with the reason if it cannot run here; never falls back silently |
| `"kernels"` (AMD) | RX 7000 series (RDNA 3) or newer, ROCm PyTorch, [Linux x86-64 or WSL2](OTHER_GPUS.md#amd-gpus) | the same kernels built for AMD GPUs; same error behaviour |
| `"kernels"` (Metal) | Apple silicon, macOS, the families listed under [Apple silicon](apple.md#apple-silicon-mps) | Metal kernels, compiled on the device on first use; same error behaviour: a family without them raises `BackendUnavailableError` on `device="mps"`, it is never replaced by MLX |
| either, with `device="mlx"` | Apple silicon, the `mlx` extra, the families with an [MLX port](apple.md#apple-silicon-mlx) | the same network through Apple's MLX instead of PyTorch MPS; `kernels` adds Metal kernels run by MLX. A family without a port raises `BackendUnavailableError` |
| `"auto"` (default) | anywhere | `kernels` if it can run and the recorded measurements prefer it for this model, else `portable` (a few plain ViT classifiers gain nothing from kernels); on `device="mps"` it may also take the model's MLX port ([what auto picks on a Mac](apple.md#what-auto-picks-on-a-mac)). The choice is logged once per load (WARNING if kernels fails on a CUDA device, else INFO) and recorded in `result.backend` |

`mode` selects the backend; the result's `result.backend` (and `.mode`) reports which one ran. An explicit
`"portable"` or `"kernels"` is strict: it runs exactly that on the device you named, or raises. Only `"auto"`
chooses.

`fastforks bench MODEL` times all of this on your machine (see below).

## Compute dtype: `dtype`

- `None` (default): the model's tested precision (`fastforks info MODEL`): float16 / bfloat16 on CUDA where the model supports it,
  float32 on the CPU, always reduced precision for `kernels`. On Apple MPS `mode="auto"` takes float16 where the
  model is validated in it and it was measured faster or leaner ([below](apple.md#what-auto-picks-on-a-mac)); an explicit
  `mode="portable"` computes in float32.
- `"float32"`: float32 everywhere, portable only (`kernels` raises `OptionsError`). This is the reference-accurate path:
  the closest to the original implementation, slower and with more memory. CUDA convolutions then use PyTorch's
  default TF32; `torch.backends.cudnn.allow_tf32 = False` makes them full float32 and the output CPU-identical
  (slower: HITNet 720x1280 70 -> 230 ms).
- `"float16"` / `"bfloat16"`: need CUDA and a dtype the model code implements (portable) or the kernels' own dtype
  (`kernels`; `mode="auto"` then falls back to portable), or MPS where the card lists float16 (see
  [below](apple.md#apple-silicon-mps)); anything else raises `OptionsError` naming the dtypes available.
  A dtype other than the tested one is logged and not covered by the reference checks.

Precision of `kernels` (CUDA): the card's `kernels` dtype (float16; bfloat16 for one family; see the
[table](OTHER_GPUS.md#what-each-family-runs-on)); some heads and box / mask steps stay float32 (noted on the card).
Our convolution and matrix kernels sum in float16 with a correction every few steps, which is fast on GeForce and nearly
as exact as float32 sums. Each family's GPU golden tolerances ("Parity" on the model pages) bound the error. On MPS the Metal `kernels`
run float16 for stereo and float32 for MoGe-3 and VGGT.

Every model is checked against reference outputs: saved results of the original code at a pinned commit, which the
portable (CPU, float32) and CUDA backends must match. `fastforks info MODEL` shows the pinned commit.
`"<id>@N"` is an assertion against revision drift: it checks that the installed package has revision N of the model and
raises `ModelNotFoundError` otherwise (e.g. after an upgrade that changed the model's outputs); it does not fetch older code or weights (weights are pinned per revision by URL and SHA-256). To reproduce a run, pin the package and the
revision together: `pip install fastforks==<version>` and `stereo.load("las2-s@1")`; `fastforks info MODEL` shows the revision,
weight URLs and SHA-256.

Pin a deployment: (1) `pip install fastforks==<version>`; (2) load `model@rev`; (3) record `fastforks list --format json`
(`weights_sha256` per model) as the lock record; (4) `fastforks download MODEL --check` verifies the files offline;
(5) set `FASTFORKS_OFFLINE=1` in production.

## Options

`fastforks info MODEL` lists a model's load options with their validated defaults, e.g. the number of refinement
iterations:

```python
from fastforks import stereo

model = stereo.load("raft-stereo-middlebury", iters=16)
result = model("left.png", "right.png")
result.options  # {"iters": 16}: non-default options are recorded in every result
```

Fewer iterations are the easiest way to a faster stereo model: half of them costs little accuracy (994 x 1482 on an
RTX 5060 Ti; Middlebury at half size: pixels more than 2 px off, ETH3D: more than 1 px off).

| Model | `iters` | Time | Middlebury | ETH3D |
|---|---|---|---|---|
| `foundationstereo-vit-l` | 32 (default) | 1261 ms | 2.47 % | 0.65 % |
| | 24 | 1085 ms | 2.49 % | 0.66 % |
| `igev-stereo-sceneflow` | 32 (default) | 264 ms | 11.92 % | 4.04 % |
| | 16 | 154 ms | 12.12 % | 4.15 % |
| | 8 | 102 ms | 12.69 % | 4.38 % |
| `fast-foundationstereo` | 8 (default) | 112 ms | 7.18 % | 1.72 % |
| | 4 | 91 ms | 7.70 % | 1.84 % |

One name per concept across families; the old (upstream) names are accepted as aliases (giving both is an
`OptionsError`):

| Concept | Option | Old names |
|---|---|---|
| Longer side of the network input, px | `long_side` | `process_res` (Depth Anything 3), `processing_res` (Marigold), `resolution` (MapAnything) |
| Shorter side (lower bound) of the network input, px | `short_side` | `input_size` (Depth Anything V2), `resolution` and `detect_resolution` (edges) |
| Side of a square with the network input's area, px | `area_side` | `resolution` (VGGT-Omega) |
| Resolution level 0 to 9 (not pixels) | `resolution_level` | |
| Recurrent refinement iterations | `iters` | |
| Diffusion denoising steps | `steps` | |

Options are checked at load (`OptionsError`) against the bounds and choices on the card, the same ones
`fastforks info MODEL` and the model pages list (e.g. MoGe `resolution_level` 0 to 9). Options marked "speed only"
(`cuda_graphs`) give the same results up to floating-point rounding, "precision only" (`fp16_accumulate`)
trade accuracy against speed; all others change the outputs.

What a model takes and returns, without loading weights: `depth.model_card("moge-2-vitl-normal").contract()` lists the
inputs (required, optional or unused: e.g. `intrinsics`, `depth_range`, prompts), the outputs with units and pixel /
camera conventions, the options with their bounds, the dtypes per mode and device (implemented and validated), and what
an export contains (stages inside and outside the graph, dynamic sizes); `.to_dict()` gives plain JSON-ready data.
Intrinsics of every task use OpenCV pixel centres (see [Pixel coordinates](#pixel-coordinates)); `contract().camera`
says so.

## Licences and commercial use

fastforks separates three things; none of this is legal advice.

- **Code** is installed per licence class: `pip install fastforks-core` has the models with permissive code,
  `fastforks-core[nc]` (and `fastforks`) adds non-commercial and copyleft (GPL) code. Our own code and kernels are Apache-2.0. Permissive code
  alone does not allow commercial use: some of these models have non-commercial weights (see below).
- **Weights are never shipped.** They are downloaded from the authors' hosts (for a few models a mirror of the same
  files) at pinned revisions and checked against a
  SHA-256, so the weights licence belongs to the authors, not to fastforks. Weights with a non-commercial licence
  are only downloaded with `FASTFORKS_NONCOMMERCIAL=1`, in every install (`LicenceError` otherwise); local copies
  (`weights=PATH`, `FASTFORKS_WEIGHTS_PATH`, the cache) always load.
- **Every variant has an effective commercial status** that needs the code AND the weights licence to allow
  commercial use: `yes`, `no` (the code or weights licence forbids it) or `unclear` (a custom licence, treat as `no`).
  The training data does not change the status, it is listed next to it: datasets with research-only, unclear or
  unstated terms are a caveat you should read (whether weights inherit them is legally unsettled). Weights without a
  licence of their own are assumed to carry the code licence. The model pages list the status and
  add a licence note where the reason is not obvious (inherited non-commercial terms, unclear dataset terms).

```python
# needs: pip install "fastforks-core[nc]"
import fastforks
from fastforks import stereo

fastforks.list_models(commercial="yes")  # all tasks
fastforks.stereo.list_models(commercial="unclear")  # one task
stereo.model_card("foundationstereo-vit-s").licence_notes
print(stereo.model_card("hitnet-eth3d"))  # readable summary: licences and commercial status per variant
print(fastforks.describe_models(stereo.list_models("hitnet*")))  # table: licences, commercial, what blocks a "yes"
```

The flag is decided by the code and weights licences only. GPL code counts as `yes` (with copyleft obligations: see `fastforks info MODEL`); training data is a note, not part of the flag.

Most variants are `yes`; the others are `no` or `unclear` (`fastforks list --commercial no` shows them). A `yes` can still depend on training data
with research-only or unstated terms, or on weights whose licence is only assumed from the code: check
`fastforks info MODEL` (licence notes) before shipping.

## Already have the weights?

```python
from fastforks import stereo

model = stereo.load("igev-stereo-sceneflow", weights="runs/igev_finetuned.pth")  # your own weights, e.g. a fine-tune
```

- `weights=PATH`: the file, or for a variant with several files (e.g. Marigold's diffusers layout) a directory that
  holds them as `<dir>/<name>`; for weights shipped inside an archive, the extracted file. It must have the same file
  format, keys and shapes as the original. It is not hash-checked, so the reference checks of the model id no longer
  apply (one WARNING log line says so; `model.weights` holds the files and the model's `repr` shows them), but it
  is loaded strictly: missing, unexpected or reshaped keys raise `CheckpointMismatchError` (a `WeightsError`) listing
  them, and a missing or unreadable file (another format, empty, truncated) a `WeightsError` naming it. Floating-point
  tensors in another precision than the original (e.g. a float32 fine-tune of Depth Pro's float16 checkpoint) are
  cast to the model's.
- `class_names=` (classification): `classification.load("resnet50", weights="ft.pth", class_names=["cat", "dog"])` loads
  your fine-tune: the `state_dict` file of the timm (or torchvision, as the card says) network of that name with any
  number of classes. `class_names` names them (a list of non-empty strings, in logit order, one per logit of the head,
  else `OptionsError`); without it they are `"0"`, `"1"`, ... The input handling stays the family's. The document,
  NSFW and tagger families keep their own head size.
- `FASTFORKS_WEIGHTS_PATH`: directories (`os.pathsep`-separated) holding the original files as
  `<dir>/<family>/<file>` or `<dir>/<file>` (e.g. a shared network drive); they are used in place and hash-checked,
  a copy that does not match is skipped.
- Hugging Face hub cache: weights hosted on Hugging Face (`huggingface.co/<repo>/resolve/<rev>/<file>`) are taken
  from `HF_HUB_CACHE` (else the older `HUGGINGFACE_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`) if a snapshot there matches the recorded
  SHA-256; the torch hub cache (`TORCH_HOME/hub/checkpoints`, else `~/.cache/torch/hub/checkpoints`) likewise by
  file name. Both are only read; a copy that does not match, or a cache directory that cannot be read, is skipped and
  the file is downloaded.
- `fastforks download MODEL` (`--kernels` for the kernel binaries) fetches everything into the user cache ahead of
  time, e.g. before going offline. A model that fails (e.g. gated without a token) does not stop the others: it is
  listed as `MISSING ...` at the end and the command exits 1. `--arch sm_89` fetches the binaries of a GPU you do not have, `--check` verifies the
  cache offline. Matching file identity, size and timestamps let it skip re-hashing. `--dry-run` lists
  the download size (the archive, once) and licence classes. `FASTFORKS_OFFLINE=1` (or `HF_HUB_OFFLINE=1`)
  forbids every download; a missing file then raises an error naming it and the command that fetches it. For
  containers see [Docker images](docker.md).
  `fastforks download MODEL --kernels-only --arch sm_120 --dry-run` lists the CUDA binaries and their total size
  in an empty cache. Shared files count once. Omit `--dry-run` to fetch them without weights. Omit `MODEL` for all
  installed models. Use `--all-archs` instead of `--arch sm_120` for all GPU targets on this platform.
  Files land in `FASTFORKS_CACHE` (default: the platform user cache, `~/.cache/fastforks` on
  Linux). The cache is content-addressed (`blobs/sha256/<ab>/<sha256>`; lookups use that path). Next to it,
  `<family>/<file name as on the card>` (kernels: `<lib>/<lib>-<hash>-<arch>.fatbin`) are relative symlinks to the blobs,
  so the folder is browsable and has the `FASTFORKS_WEIGHTS_PATH` / `FASTFORKS_KERNEL_PATH` layout (the cache folder
  itself works as either); they are made whenever a file is resolved or downloaded, `fastforks cache link` rebuilds them
  for everything already cached, and they are skipped where symlinks are not allowed (Windows without Developer Mode: `cache link` says so). Copy a cache with a tool that follows
  or keeps links (`cp -a`, `rsync -a`), or only `blobs`; a copy of `blobs` alone is not a
  `FASTFORKS_KERNEL_PATH`: that wants the manifest's file names, `<dir>/<lib>/<lib>-<hash>-<arch>.fatbin` (or `.so`;
  `<dir>/<name>` also works), e.g. `kernels/fs/fs-f6f8de2cca1e-sm_80.fatbin` (names: `fastforks/kernels/<lib>/manifest.toml`).
  `fastforks download --kernels --arch sm_80` prints `<lib>-<hash>:<arch>: <cache path>` per file; copy each path to that
  name. Files are hash-checked on use. To move everything instead, copy the whole cache and set `FASTFORKS_CACHE` to
  the copy (with `FASTFORKS_OFFLINE=1` it may be read-only). `--check` verifies offline.

## Inputs and outputs

- Images: file paths, PIL images, numpy arrays (`HWC` / `BHWC`, RGB; convert OpenCV's BGR first) and torch tensors
  (`CHW` / `BCHW`). Integer images are scaled by their dtype's maximum; float images must be in `[0, 1]`. Divide 10- and
  12-bit camera data in uint16 arrays by 1023 or 4095 yourself.
- Paths are a convenience for standard images (PNG, JPEG, BMP, WebP, 8/16-bit grayscale TIFF / PNG), read with Pillow.
  Files Pillow would read lossily (16-bit colour PNG / TIFF, float or 32-bit integer images) raise `InputError`. For
  anything else (scientific TIFF, EXR, raw, `.npy`, OpenCV), load it yourself and pass a numpy array (`HWC`, RGB;
  e.g. `cv2.imread(path, cv2.IMREAD_UNCHANGED)` then BGR to RGB, uint16 or float in `[0, 1]`) or a torch tensor
  (`CHW`).
- Files (paths, URLs, bytes) are read upright: the EXIF orientation tag (phone photos) is applied, so width and height
  swap for orientations 5-8 and pixel coordinates (SAM prompts, `K`) are those of the upright photo. For the stored
  pixels set `FASTFORKS_EXIF_ORIENTATION=0` (or `decode_image(path, exif=False)`). Arrays, tensors and PIL images are
  never rotated. In `localize`, COLMAP keypoints of rotated reference photos are rotated with them; the model camera
  is then not reused for a query of the other orientation (the focal length is searched). CMYK / YCbCr JPEGs: pass
  `Image.open(path).convert("RGB")`.
- Classifiers resize the shorter side (to `resize`, e.g. 256) and centre-crop (`crop`, e.g. 224), so content near the
  border is cut off; probabilities are a softmax over the model's fixed label set (not calibrated, they sum to 1 even
  for an image of no class). Steps, as `data_config` lists them: float image in `[0, 1]` resized with torch
  (antialiased, the card's interpolation), centre crop, mean / std normalisation. The original PIL uint8 resize (and so
  `timm.data.create_transform(**model.data_config)` on a PIL image) gives different pixels: logits can move by
  ~0.5 and close top-5 ranks can swap. Compare against timm with the same float tensor input, not a PIL image.
- MoGe `intrinsics=`: used only as the focal length `fx`; `fy` within 1 % of `fx` and a principal point within 5 % of the
  centre, else `InputError`. Use the result's `intrinsics` (the camera the points really use) afterwards.
- Segmentation labels: class 0 is a class like any other (ADE20K `wall`), there is no ignore / background mask.
- Grayscale (`HW`, `1HW`, mode `L`) and RGBA images are accepted and converted to RGB (grayscale is repeated to three
  channels, alpha is dropped).
- Stereo pairs are not checked for swapped left / right images: the result is finite but wrong (disparity is
  `x_left - x_right`, so pass the left camera's image first).
- Prompt points outside the image or the video frame (x and y swapped) and boxes `(x0, y0, x1, y1)` with `x1 < x0` or
  `y1 < y0` raise `InputError`.
- Embedding search (`features`): `pooler_output` is not unit-length. CLIP, SigLIP 2, BioCLIP and PE-Core resize every
  image to the square they were trained at (`size=` changes it); for the other models gallery and queries must have the
  same size (the size changes the embedding):
  ```python
  import torch.nn.functional as F

  g = F.normalize(model(gallery_images).pooler_output, dim=-1)  # [N, D]; same-size images, one batched call
  q = F.normalize(model(query_images).pooler_output, dim=-1)  # same size as the gallery
  scores = q @ g.T  # cosine similarity [Q, N]; scores.topk(5, dim=-1) for the best matches
  ```
- A list of images gives a list of results, one call per image (pair tasks: two lists of the same length). On CUDA,
  detectors with a fixed input size (YOLOX, RTMDet, D-FINE, DEIM, RT-DETR, LW-DETR, RF-DETR) run several images of a
  list at once (4 in `kernels` mode, up to 8 in `portable`).
  Arguments that come one per image (depth `intrinsics` and `prompt_depth`, pose `boxes`, matting `trimap` / `mask`,
  restoration `mask`, the prompts of promptable segmentation) are then `list`s of the same length (a tuple, array or tensor is
  one value shared by every image, as are all other arguments). Stack same-size images into one array or tensor for one batched call. Multi-view models, point tracking
  and volumes take one list (views, frames) as one input.
- Any size above the model's minimum: resizing or padding to what the network needs and back happen inside the call, so
  dense maps (disparity, depth, labels) have the input's resolution. Classifiers resize and crop as the model expects.
- Batches: pass `[B, 3, H, W]` tensors (or `BHWC` arrays) to get `[B, H, W]` maps (`[B, classes]` logits).
- Exceptions to batching: detection and pose return a `list` of results (one per image; pose takes a list of box
  arrays, one per image); promptable segmentation
  calls take one image (batch the image encoder with `get_image_embeddings`, then prompt per image); multi-view models
  take the `N` views of one scene as the leading dimension (not independent images). Stereo, depth, classification,
  segmentation and features return tensors with a leading `B`.
- Outputs are tensors on the model's device; `result.numpy()` returns them as a dict of NumPy arrays by name (`None`
  fields left out, `extras` flattened in, bfloat16 as float32). Some models also return
  `result.confidence` or `result.extras` (see the model page).
- NumPy results: `model(image, outputs="numpy")` returns the same result type with NumPy arrays in every field (CPU,
  float32 where the tensors are float32 or float16; masks stay `bool`, labels integer). `fastforks.set_outputs("numpy")`
  (or `FASTFORKS_OUTPUTS=numpy`) makes that the default of every call in the process; `outputs="torch"` asks for
  tensors in one call. The values are the same either way. On CUDA, MPS and the CPU the network still runs in torch
  and the arrays are copied out at the end; on [MLX](apple.md#apple-silicon-mlx) ports that compute on arrays a run with NumPy
  outputs needs no torch at all.
- Results are snapshots you own: frozen dataclasses with new tensors per call (never buffers a later call reuses, also
  with CUDA graphs). `.to(device)` / `.cpu()` return new results. `numpy()` arrays of CPU tensors share their memory;
  arrays of cached values (calibrated stereo `depth()`, `run_many`'s numpy maps, rig matrices) are read-only:
  `.copy()` to edit.

### Pixel coordinates

Intrinsics, cameras and rigs (depth, multi-view, stereo) use OpenCV pixel centres and axes: the top-left pixel's centre
is `(0, 0)`, the image centre `((W - 1) / 2, (H - 1) / 2)`, x right, y down, z forward, `cam_to_world` maps camera to
world. Models whose original code uses another grid are converted inside. From a corner-origin matrix (COLMAP, MoGe,
nerfstudio): `cx_colmap = cx_opencv + 0.5` (same for `cy`); `read_calib(..., "colmap")` does it for you.

### Saving maps

`save` exists on results that hold dense maps: stereo, depth, multi-view, segmentation (`labels`), promptable
segmentation (`masks`), matting and edges; classification and features results have none (use `result.numpy()` or the
fields). Restoration and interpolation results write their image (`.png` / `.jpg` 8-bit, `.npy` float32), flow results
`.flo` (Middlebury) or `.npy`, volume results `.nii.gz` (on the input file's grid: call with `meta=`) or `.npy`; a
batch of these takes `{i}` in the path (`"out_{i}.png"`). Instance results (detection, concept segmentation, pose:
`PoseResult` is an `Instances` with keypoints) write `to_list()` as `.json` (masks as COCO run lengths, `segmentation: {size, counts}`). `result.save(path)` writes the primary map (`disparity`, `depth` or `inverse_depth`, `labels`, `masks`;
`key="confidence"` or an `extras` name picks another) as one `[H, W]` file; the suffix selects the format, and an
unknown suffix raises with the list this result accepts. Batches are not split (pass one image per call; leading
dimensions of size 1 are dropped; for several masks write one, `fastforks.save("m.png", r.masks[i])`); a multi-view
result with several views takes `view=` (the input view index). `.npy` and `.png` keep integer and bool maps exact
(their dtype); `fastforks.save` of a result without `save` raises and names the arrays to `np.save`. A calibrated
stereo result's `.tif` / `.npy` / `.pfm` hold the depth (`key="disparity"` for the disparity) and its `.png` the KITTI
disparity. Maps are written as they are: invalid pixels keep their finite values, so mask them first
(`np.where(result.valid(), depth, np.nan)`; depth results: their `mask`). A `.tif` carries one ImageDescription tag (model, map, kind / unit).
`torch.save(result, path)` works; `torch.load(path)` in a fresh process needs the result's class imported first (e.g.
`from fastforks.classification import ClassificationResult`; importing `fastforks.<task>` is enough), and an
`ImageEmbeddings` also `torch.serialization.safe_globals([ImageEmbeddings])` (or `weights_only=False` for your own
files). Result tensors are inference tensors: `.clone()` one before an in-place edit.

| suffix | content |
|---|---|
| `.tif` / `.tiff` | float32 TIFF, deflate + floating-point predictor; opens in tifffile, OpenCV, Pillow, GDAL |
| `.npy` | raw float32; bool and integer maps (labels, masks) keep their dtype (`bool`, `int64`, ...) |
| `.pfm` | raw float32, bottom row first (Middlebury) |
| `.png` | integer and bool maps (labels, masks): 1-bit for bool, 8-bit for 0..255, 16-bit for 0..65535; float maps are refused, except a stereo disparity or a depth result (`depth`, `inverse_depth`): uint16, 0 = invalid, value x 256 clipped at 255.996 (KITTI convention; metric depth keeps 1/256 m), or stretched to 1..65535 for relative depth (run_many / `stereo run` with `rig=` write depth: not `.png`) |
| `.ply`, `.las` / `.laz` | point clouds: stereo with `rig=`, multi-view (all views merged; without `world_points`: depth unprojected with `intrinsics` and `cam_to_world`, header units: those of the given `cam_to_world`), depth results with `points` or metric `depth` + `intrinsics` (the finite points inside `mask`), coloured; see below |

Point clouds (`.ply`, `.las` / `.laz`) are metric in OpenCV axes (x right, y down, z forward) unless `axes=` says
otherwise:

- `axes=` (stereo, depth, multi-view results and `fastforks.save`): `"opencv"` (default, RDF), `"opengl"` / `"blender"`
  (RUB), `"ros"` (FLU), `"pytorch3d"` (LUF) or any 3-letter code with one of R/L, U/D, F/B (the directions of x, y, z),
  e.g. `"RFU"`; anything else raises `OptionsError` listing the presets. The PLY header comments (and the LAS
  VLR, system id `fastforks`) name the version, units, axes, frame and the pixel convention. A LAS / LAZ is a local
  frame without CRS.
- `max_depth=` (metres, z in OpenCV axes) drops points beyond it; the default keeps every finite point. There is no
  other masking: stereo points are the finite ones, depth and multi-view clouds keep the model's `mask`.
- Colours: stereo uses the rectified image; depth and multi-view results colour from the input image they were called
  with (the result keeps a reference, no copy). A metric depth result without `points` but with `intrinsics` (e.g.
  `da3metric`) writes its unprojected depth; without intrinsics call the model with `intrinsics=K`.
- A multi-view result saves the merged, masked cloud of all views in the world frame; `view=` writes one view;
  `save_scene` writes cameras, images and points as a COLMAP or nerfstudio scene (below).
- Unposed multi-view models (no `cam_to_world=` given) use the frame of view 0 as the world; `cam_to_world` is OpenCV
  camera-to-world. For MapAnything `world_points` is the primary output; `depth` + `intrinsics` + `cam_to_world` is its
  pinhole approximation (intrinsics are fitted to the predicted rays), so they differ slightly; its `metric_scale` is in
  `extras`.

To COLMAP / nerfstudio: `r.save_scene(folder, "colmap")` writes the views' input images losslessly
(`images/frame_00001.png`, numbered by input view; `image_names=` references your own files, relative to `folder`)
and a text model in `sparse/0` (PINHOLE, pixel centres at +0.5, world-to-camera poses, points without tracks);
`"nerfstudio"` writes `transforms.json` (camera-to-world in OpenGL axes, `cx` / `cy` +0.5) and `sparse_pc.ply`. The points
are the masked points of all views, at most `max_points=100_000` (fixed seed); both formats can share one folder.

```bash
python examples/simple_trainer.py default --data_dir scene --data_factor 1  # gsplat
ns-train splatfacto --data scene  # nerfstudio: reads transforms.json and sparse_pc.ply
```

Colored PNG for viewing (numpy only; `matplotlib.cm` works too if installed):

```python
import numpy as np
from PIL import Image

d = result.disparity.cpu().numpy()  # or result.depth() with rig=, inverse_depth for depth
ok = np.isfinite(d)
t = np.zeros_like(d)
t[ok] = (d[ok] - d[ok].min()) / max(np.ptp(d[ok]), 1e-9)
stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)  # viridis
rgb = np.stack([np.interp(t, np.linspace(0, 1, 5), stops[:, c]) for c in range(3)], -1).astype(np.uint8)
rgb[~ok] = 0
Image.fromarray(rgb).save("depth_color.png")
# label map (segmentation): result.save("labels.png") (8-bit up to 255 classes, else 16-bit) or result.save("labels.npy")
```

A TIFF is about 1.9x smaller than raw float32 and bit-exact. `bits=10` first rounds the mantissa to 10 bits (relative
error at most `2**-11`, 0.05 % for normal floats; values that would overflow or flush to 0 stay exact) and gives 7-10x; any `bits` in 1..23 works. Writing takes about 5-15 ms for a 1.4 MP
map (strips are compressed in parallel with `isal`; without it the standard `zlib` writes the same file more slowly).

```python
result.save("disparity.tif")  # lossless
result.save("disparity.tif", bits=10)  # 7-10x smaller than raw, error <= 0.05 %
```

## Video and repeated sizes

Every video method takes the frames as a list of images, a `[T, H, W, 3]` / `[T, 3, H, W]` batch, a folder of images
(in natural order) or any object with `len(video)` and `video[i]`. fastforks does not decode video files. Read them with
another library, for example OpenCV, which is about ten times as fast as going through a folder of PNG files:

```python
import cv2


class Video:
    def __init__(self, path):
        self.file, self.next = cv2.VideoCapture(path), 0

    def __len__(self):
        return int(self.file.get(cv2.CAP_PROP_FRAME_COUNT))

    def __getitem__(self, i):
        if i != self.next:  # seeking is slow, and only some methods need it
            self.file.set(cv2.CAP_PROP_POS_FRAMES, i)
        self.next = i + 1
        return self.file.read()[1][..., ::-1]  # BGR -> RGB
```

The trackers of `promptable_segmentation` (SAM 2, EdgeTAM, SAM 3) also take a long video or a camera frame by frame, without
holding the clip or its masks in memory. `iter_video` accepts any iterator of images and returns the masks of each
frame while it runs:

```python
def camera():
    video = cv2.VideoCapture(0)
    while (read := video.read())[0]:
        yield read[1][..., ::-1]


model = promptable_segmentation.load("sam2.1-hiera-tiny")
for result in model.iter_video(camera(), input_boxes=[[425, 600, 700, 875]]):
    result.masks  # [1, H, W] bool, the object of the box in this frame
```

Point tracking has the same for TAPNext and Track-On (`tapnext`, `tapnext-pp`, `track-on2`, `track-on-r`):

```python
model = tracking.load("tapnext")
for result in model.iter_video(camera(), [[0, 120.0, 80.0]]):  # (t, x, y) per point
    result.tracks, result.visible  # [1, 2] (x, y) and [1] bool in this frame
```

On CUDA, small models spend more time launching GPU work from Python than computing. When you call a model
repeatedly with the same input size, FastForks records that work once as a CUDA graph and replays it. Small detectors,
classifiers and encoders often run 2 to 3 times faster this way, with the same outputs.

On Linux each model decides this while it runs, for every input size:

1. The first calls run normally, and two of them are timed.
2. If the GPU was waiting for the launches, the next call records a graph. That call is slower.
3. The graph stays if replaying it saves at least 5 % and its memory is at most a tenth of the GPU's.

So keep the frame size fixed, or use a few sizes: a small model keeps a graph for up to 8 of them, for example for the
batch sizes of a server. Give a new size about 15 calls before you measure it. Sizes that keep changing run normally.
`model.release_graphs()` frees the memory of the graphs, `FASTFORKS_CUDA_GRAPHS=0` turns them off for the process, and
`cuda_graphs=False` for one model where the card lists the option. Graphs are also off, with one warning, while
deterministic algorithms, deterministic cuDNN or a changed attention backend are set in PyTorch.

Stereo models also have `model.run_many(lefts, rights)` for a stream of pairs; it returns a pipeline that starts working at once, a bounded `prefetch` pairs ahead (with `save_to=`, files may appear before the first iteration). Iterate it (`for r in ...`, or `list(...)` with `save_to=`) to drain it; to stop early use `with model.run_many(...) as p: for r in p: ...` or `p.close()` (it finishes the writes in progress and drops the other queued pairs); a plain `break` does not close a pipeline that is still referenced. Outputs for the same input are
bitwise equal between calls and processes, except portable Fast-ACVNet on CUDA (differences of 1-3 px on
single pixels; set `torch.backends.cudnn.deterministic = True` to remove them, at about 5 % speed). Batched calls can
differ from single calls in the last bits.

## torch.compile, torch.export, ONNX and TensorRT

Every model has `model.module()`, the traceable part of the portable model (what it covers per task: [API](api/index.md#what-modelmodule-covers); stereo and depth include scaling, padding, network and cropping) as an `nn.Module`
(inputs and outputs as the task's runner takes and returns them; see the API pages): for stereo RGB `[B, 3, H, W]`
float32 in `[0, 1]` for both views in, disparity `[B, H, W]` float32 out; depth one image in, its main map out. Call
it under `torch.inference_mode()`. ONNX and TensorRT export and `TensorRTEngine` work the same way for every
task.

```python
import torch

from fastforks import stereo

model = stereo.load("las2-m", mode="portable")
module = model.module()
compiled = torch.compile(module, fullgraph=True)
program = torch.export.export(module, model.example_inputs(384, 1248))
```

A `kernels` model called inside your own `torch.compile`d function is a graph break: the kernels run eagerly, the
code around them is compiled. TorchScript (`torch.jit.trace` / `script`) is not supported (deprecated upstream): use
`torch.export` of the portable `module()`; kernels-patched models (`load(mode="kernels")`, `patch`) do not export.

Or keep the high-level API and compile in place (`kernels` raises `BackendUnavailableError`), or export:

```python
model.compile()  # every task call now runs compiled; again with other arguments replaces it
model.export_onnx("m.onnx", 384, 1248)
model.export_tensorrt(
    "m.engine", 384, 1248
)  # on the target GPU; then fastforks.TensorRTEngine("m.engine")(left, right)
```

```
# needs: pip install "fastforks-core[nc]" "fastforks-core[onnx]"
# S2M2's code and weights are non-commercial: its weights download only with FASTFORKS_NONCOMMERCIAL=1
fastforks export s2m2-s --format onnx --size 384x1248          # float32 ONNX of the portable backend
fastforks export s2m2-s --format trt --fp16 --size 704x1280    # stereo / depth / segmentation / detection need --size; engine + check
fastforks export depth-anything-v2-s --format trt --fp16 --size 518x770
```

From Python: `model.export_onnx(path[, height, width])` and `model.export_tensorrt(path[, height, width])`; run an
engine with `fastforks.TensorRTEngine(path)(left, right)` (or `(image)`). Exports have one fixed
size and batch by default (size ranges: see [export](export.md)); the size must lie in `model.size_range()` (stereo, depth, segmentation and detection have no default size;
classification and features default to `model.size_range().export_size`). **A TensorRT engine only runs on the GPU model and
TensorRT version it was built with: build it on the target machine.** Install the exporters with
`pip install "fastforks-core[onnx]"` / `"fastforks-core[tensorrt]"`. See [export](export.md) for inputs and outputs per task,
what works per model and how TensorRT compares with `kernels`.

## Patching your own timm / torchvision / transformers model

`fastforks.patch(model, mode="auto")` speeds up an image network you built yourself (weights loaded) in place and returns
a `FastModel` (fp32 NCHW in and out; `.backend`, `.report`, `.original`). `base_type(module)` returns the class a patched
module had before the override. Both are for models outside the fastforks registry; the registry models use `load`.
Your own weights for a network the registry has (any number of classes) also load with
`classification.load(name, weights=..., class_names=...)`, which adds the image preprocessing.

Rewritten: timm / torchvision CNNs (ResNet, RegNet, EfficientNet, MobileNetV2-V4, DenseNet, VGG, ShuffleNetV2, HGNetV2,
...), hybrids (CoAtNet, MaxViT, TinyViT, EfficientFormer, DaViT, FocalNet, ...), ConvNeXt, Swin, timm ViT `Block` (packed
qkv), `EvaBlock` and HF `SiglipEncoderLayer` (the full list: `fastforks._optimize.COVERED`).

Any other image network (e.g. HF `Dinov2Model`, torchvision's ViT, your own U-Net) gets on CUDA what does not depend on
its classes: fused convolutions (in its torch.fx graph where it can be traced, else conv by conv), fused linear layers,
and our attention, norms, pooling and resizes in place of PyTorch's. It keeps them only if its outputs on up to five
test images, a batch of two and a wide image among them, are about as close to float32 as `torch.autocast` is
(`.report["kernels_check"]`). Otherwise, also if a pass fails or no test image fits the network, `patch` logs a WARNING
and the network runs portable; `mode="kernels"` raises. The test images cannot show what another input or a further
argument does: compare the outputs on your own data. Kernels have no backward: for gradients use `mode="portable"`,
which gives such a network BatchNorm folding, the dtype cast and channels-last.

On CUDA a patched model runs as a `load` model does:

- `patch` compares its float16 outputs with float32 on three test images. If a network leaves the range of float16, it
  runs in portable float32 with a WARNING (`mode="kernels"` raises). `.report["fp16_check"]` holds the result.
- A repeated input shape replays a [CUDA graph](#video-and-repeated-sizes) where that is faster. A portable model does so under
  `torch.no_grad()` or `torch.inference_mode()`. Changed weights, buffers, attributes and hooks are noticed.
  Networks that change their own state in `forward` run without graphs, and so do calls with further arguments;
  `.report["cuda_graphs"]` appears with the reason if the graphs were turned off. `release_graphs()` frees their memory.
- The caller's `torch.autocast` and current CUDA device change nothing.

A patched model's device and dtype are fixed by `patch` (`.half()` / `.to()` raise, by design): patch a
`copy.deepcopy` of the original again for another device or dtype. Modules with forward or backward hooks are not
rewritten (their hooks keep running; `mode="kernels"` refuses such a model). Activations run channels-last (CUDA, and
CNNs on the CPU): in a forward that torch.fx cannot trace, a `.view()` of a conv output can raise; use `.reshape()` or
`.flatten()`.

## Training and gradients

fastforks is for inference. Task calls (`model(x)`) run without autograd. For gradients use the portable backend:
`load(..., mode="portable").module()` and a `patch(model, mode="portable")` model are plain PyTorch (eval mode,
BatchNorm folded) and backpropagate to the input and the weights. `kernels` have no backward: a `FastModel` in
`kernels` mode raises for an input that requires grad, and `module()` raises `BackendUnavailableError`. Train the
original model; `patch` modifies it in place, so patch a copy. A fine-tuned `module()` state dict loads back with
`load(..., weights=)` (the `module()` key prefix is accepted), except classification, whose `module()` has folded
BatchNorm: fine-tune the timm / torchvision model and pass its `state_dict` file as `weights=`.

## Command line helpers

`fastforks env` prints versions, GPU and kernel binaries (paste it into bug reports); `fastforks <command> --help`
lists every flag.

## Speed check

```
fastforks bench las2-m                                           # portable and kernels side by side, median of 10 runs
fastforks bench las2-m --mode portable --dtype float32 --size 544x960
fastforks bench depth-anything-v2-s --device cpu --size 518x518
```

`bench` works for any model, with synthetic input of the right kind (an image; a pair for stereo). It prints time
and peak memory in MiB. On CUDA: "allocated" is what tensors use (weights included), "reserved" is what PyTorch's allocator holds
from the driver (roughly what `nvidia-smi` shows for the process, without the CUDA context). On MPS it prints the Metal driver's
allocation (GPU buffers only); on the CPU no memory.

## Tiers

`fastforks list` shows a tier per model: `stable` (tested and measured), `experimental` (works, less tested) or
`deprecated` (kept for old code, will be removed). `--tier` filters by it.

## Supported platforms

Per GPU generation and system, AMD included: [none, portable or kernels](OTHER_GPUS.md#overview-none-portable-or-kernels).

| | portable | kernels (CUDA) |
|---|---|---|
| OS | Linux, macOS (Apple silicon, [MPS](apple.md#apple-silicon-mps)), any PyTorch platform | Linux x86-64 (glibc >= 2.28), [Windows](windows.md#windows) x64; [driver 525 or newer, on Windows 580](OTHER_GPUS.md#what-runs-where) |
| GPU | CPU, CUDA, MPS (validated); other PyTorch devices untested | NVIDIA with tensor cores: RTX 20, 30, 40, 50 series, T4, A100, H100, B200 |
| GTX 16 and older | works | none: `auto` uses portable, `mode="kernels"` raises |
| Python / PyTorch | 3.10-3.14, torch >= 2.8 | same |

The `kernels` column is the CUDA kernels; on Apple silicon the Metal kernels run for some families ([Apple silicon](apple.md#apple-silicon-mps)), and a few families also run through Apple's MLX ([MLX](apple.md#apple-silicon-mlx): Apple silicon, the `mlx` extra). Kernels were tuned and measured on an RTX 5060 Ti only; see [Other GPUs](OTHER_GPUS.md). Before Ampere, bfloat16 is
emulated, so models that use it compute in float32 there.

## Troubleshooting

- `BackendUnavailableError` / `KernelUnavailableError`: `mode="kernels"` cannot run here. The message names the
  reason (GPU too old, no binary, driver). `mode="auto"` falls back to portable instead. `fastforks env` shows the
  binaries your GPU would use, `fastforks doctor` which models run without their kernels on this machine and why,
  `fastforks doctor MODEL` what `load` picks for one model.
- A kernel or weight download fails: check the network, or fetch ahead with `fastforks download MODEL --kernels` and
  copy the cache (see [Docker images](docker.md)). `FASTFORKS_OFFLINE=1` forbids downloads.
- Gated weights (for example VGGT-Omega, DINOv3): fastforks never handles your Hugging Face token; gated downloads go
  through `huggingface_hub` (`pip install huggingface_hub`). Accept the licence on the model's Hugging Face page, log in
  (`hf auth login`, or `huggingface_hub.login()` in Python), then load again. By hand:
  `hf download <repo> <file> --revision <rev>` (the error prints it) puts the file in the hub cache, or use a copy on
  `FASTFORKS_WEIGHTS_PATH` or `weights=PATH`.
- `CUDA out of memory`: a batch that does not fit is split by itself. For one image use a smaller input, `tile=512` for
  restoration models, `model.release_graphs()`, or set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before the
  start.
- Models run on the CPU although the machine has an NVIDIA GPU: PyTorch has no CUDA or needs a newer driver, see
  [Install](index.md#install).
- A model fails in `load` naming a missing package: install the extra it names, for example `fastforks-core[timm]`.

### SAM 3D Body and Objects

Use `fastforks.sam3d` inside the corresponding Meta environment with your authorized original checkpoint. Each loader returns Meta's inference object, so the upstream options and output types are available. For Body, both the ViT-H and DINOv3 snapshot layouts include `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt`.

```python
from fastforks.sam3d import load_body, load_objects

body = load_body(body_snapshot)
people = body.process_one_image(rgb_image, bboxes=person_boxes)
faces = body.faces

# In the SAM 3D Objects environment, with Meta's checkout installed
objects = load_objects(pipeline_yaml, checkout=objects_checkout)
result = objects(rgb_image, foreground_mask, seed=42)
mesh = result["glb"]
```

These adapters run upstream inference. Checkpoint-backed parity and performance measurements are pending for both. See the upstream installation instructions for [Body](https://github.com/facebookresearch/sam-3d-body/blob/main/INSTALL.md) and [Objects](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md).
