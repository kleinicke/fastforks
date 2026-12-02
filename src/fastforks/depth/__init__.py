"""Monocular depth: `load(model_id)` returns a callable `DepthModel` producing a `DepthResult`.

```python
from fastforks import depth

model = depth.load("depth-anything-v2-s")  # mode="auto": the kernels on CUDA, portable elsewhere
result = model("room.jpg")
result.inverse_depth  # [H, W] float32, relative (result.kind says what the maps mean)
depth.measure("shelf.jpg", mask).height  # metric sizes of a masked object (MoGe-2 points)
depth.refocus("dog.jpg", focus=(320, 240)).image  # depth-of-field blur; also depth.relight, depth.parallax
```
"""

from fastforks._core.arguments import renamed_attributes
from fastforks._core.shared_types import OLD_TASK_NAMES
from fastforks.depth._api import DepthKind, DepthModel, DepthResult, list_models, load, model_card
from fastforks.depth.effects import ParallaxClip, Refocused, Relit, parallax, refocus, relight
from fastforks.depth.measure import Measurement, measure

__all__ = [
    "DepthKind",
    "DepthModel",
    "DepthResult",
    "Measurement",
    "ParallaxClip",
    "Refocused",
    "Relit",
    "list_models",
    "load",
    "measure",
    "model_card",
    "parallax",
    "refocus",
    "relight",
]

__getattr__ = renamed_attributes(__name__, OLD_TASK_NAMES)  # the shared types: `fastforks.<Name>`
