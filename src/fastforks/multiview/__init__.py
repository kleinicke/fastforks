"""Multi-view depth: `load(model_id)` returns a callable `MultiViewModel` producing a `MultiViewResult`.

```python
from fastforks import multiview

model = multiview.load("vggt-1b", mode="kernels")
result = model(["a.jpg", "b.jpg", "c.jpg"])  # one scene; cameras estimated in the frame of view 0
result.depth, result.cam_to_world  # [3, H, W], [3, 4, 4]

model = multiview.load("mvsanywhere", mode="kernels")  # calibrated MVS: depth of the reference view
result = model(images, intrinsics=k, cam_to_world=c2w, reference=0)
```

Cameras: `intrinsics` are OpenCV pixel matrices (pixel centres at integer coordinates), `cam_to_world` camera-to-world
matrices with OpenCV axes (x right, y down, z forward); `MultiViewResult.extrinsics` gives world-to-camera `[R | t]`
(the VGGT / COLMAP convention).

`multiview.mvs_views("scene/out")` chooses the source views and the depth range of every photo of a COLMAP model for
calibrated MVS: `model(view.images, **view.cameras)`.
`multiview.fuse(result)` fuses the posed depth maps into one coloured `Mesh` (TSDF + marching cubes; `.save("m.ply")`).
`multiview.video_scene(model, "frames/")` poses a video's keyframes in overlapping windows (then `.save_scene`).

Feed-forward splatting models (e.g. `anysplat`) also return `result.gaussians` (`Gaussians`; `.save("scene.ply")`).
Image-to-3D models (e.g. `triposr`) take one object view and return `result.mesh` (`.save("object.glb")`);
`multiview.object_view(rgba)` centres the object of an RGBA image (or `alpha=` a matting mask) on grey as they expect.
"""

from fastforks.multiview._api import (
    MultiViewKind,
    MultiViewModel,
    MultiViewResult,
    list_models,
    load,
    model_card,
    unproject,
)
from fastforks.multiview._fuse import fuse
from fastforks.multiview._gaussians import Gaussians
from fastforks.multiview._mvs import MVSView, mvs_views
from fastforks.multiview._object import object_view
from fastforks.multiview._video import keyframes, video_scene

__all__ = [
    "Gaussians",
    "MVSView",
    "MultiViewKind",
    "MultiViewModel",
    "MultiViewResult",
    "fuse",
    "keyframes",
    "list_models",
    "load",
    "model_card",
    "mvs_views",
    "object_view",
    "unproject",
    "video_scene",
]
