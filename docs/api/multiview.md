# Multi-view API

One call is one scene: `model(images)` takes the `N` views of one scene (all the same size), plus the cameras the
model uses. Two kinds of model share one result type:

| kind | families | inputs | predicts |
|---|---|---|---|
| feed-forward | VGGT-1B, VGGT-Omega, MapAnything | images only | every view (`V = N`), cameras estimated in the frame of view `reference` |
| calibrated MVS | MVSAnywhere, PatchmatchNet | images, `intrinsics`, `cam_to_world`, `depth_range` (PatchmatchNet: required; MVSAnywhere: optional, else its heuristic) | the reference view(s) (`V = len(reference)`) |

A model that does not use an input rejects it (`InputError`), as it rejects a missing required one.
`MultiViewResult` fields have a leading view dim `V`: `depth` `[V, H, W]`, `world_points` `[V, H, W, 3]` (world
frame), `confidence`, `mask` (bool), `intrinsics` `[V, 3, 3]`, `cam_to_world` `[V, 4, 4]`, model-specific `extras`;
`views` lists the input view of each entry, `kind` says what depth means (`metric` or `scale_invariant`: one unknown
scale shared by depth, points and translations). `multiview.unproject(depth, intrinsics, cam_to_world)` gives world
points for models without a point head.

`model.module()` (portable backends) takes `images` `[N, 3, H, W]` in `[0, 1]` and the cameras the model requires, in
the order `intrinsics`, `cam_to_world`, `depth_range` (`[2]`), and returns the dict of maps the model call is built
from (before the result's casts). `export_onnx(path, h, w, batch=N)` exports it at a fixed size and view count (`batch`
is the number of views; the ONNX outputs are named after the dict keys). Checked with ONNX Runtime on the CPU for every
family; `TensorRTEngine` returns only the first output (`depth`) and is not yet tested on multi-view graphs.

`load`, `list_models` and `model_card` have the signatures documented under [task functions](index.md#task-functions).

## Dense mesh

`multiview.fuse(result)` turns posed depth maps into one coloured mesh: it drops pixels that fewer than `min_agree`
neighbour views confirm (1 % depth `tolerance`), fuses the rest into a truncated signed-distance grid (TSDF, chunked,
on the depth's device) and runs [marching cubes](../stereo_geometry.md#meshes) on it. It takes a `MultiViewResult` or
plain arrays (`depth`, `intrinsics`, `cam_to_world`, optional `images`, `mask`):

```python
import fastforks
from fastforks import multiview

model = fastforks.load("multiview", "mapanything-apache")
result = model(images)                      # list of views of one scene
mesh = multiview.fuse(result)               # Mesh: vertices, faces, colors
mesh.save("scene.ply")                      # .ply / .obj / .stl / .glb
```

The default grid covers the kept points (0.5 % to 99.5 % per axis) with 256 voxels on the longest side; set
`voxel_size` and `bounds` for finer or partial meshes (up to 2^27 voxels, 20 bytes each). Voxels seen by fewer than
`min_weight` views are not meshed, so unobserved space leaves holes instead of invented surfaces. Sharp convex edges
bulge by up to `truncation` voxels (3 by default), as in every projective TSDF.

DTU scan 24, 10 views at 640x512, RTX 5060 Ti: `fuse` takes 0.18 s on the GPU (3.7 s on the CPU) for a 256^3 grid.
The VGGT-1B mesh lies within 3.6 mm (median) of the structured-light scan after a similarity fit of the cameras, the
mesh fused from the scan's own depth within 0.5 mm.

## Video to posed scene

`multiview.video_scene(model, frames)` poses a video of any length: `multiview.keyframes` keeps the sharpest frame
per `step` of image motion (default 10 % of the image width, at most `max_gap` frames apart), the model runs on windows
of `window` keyframes that share `overlap` with the previous one, and each window is moved into the first window's
frame by a similarity fit on the shared keyframes' depth. Video files are not decoded: extract the frames first.

```python
from fastforks import multiview

# ffmpeg -i clip.mp4 frames/%05d.png
model = multiview.load("vggt-1b", device="cuda")
scene = multiview.video_scene(model, "frames/")   # MultiViewResult, one entry per keyframe; views = frame indices
scene.save_scene("scene", "colmap")                # images + sparse/0 for gsplat / nerfstudio / COLMAP MVS
mesh = multiview.fuse(scene)                       # or a dense mesh
```

The result's maps stay on the CPU, so memory on the GPU is that of one window. Windows drift: TUM RGB-D `fr1_room`
(1362 frames, 640x480, 229 keyframes) has an absolute trajectory error of 9.1 cm with VGGT-1B (windows of 24, overlap
12; 44 s and 4.6 GB on an RTX 5060 Ti), against 6.4 cm for lingbot-map on all keyframes at once (12 GB). With
lingbot-map, which takes up to 1024 views, `window` can cover the whole video. For calibrated, globally consistent
poses, [structure from motion](../sfm.md) on the keyframe images (`fastforks sfm`) is the alternative.

::: fastforks.multiview
