"""LightGlue, the sparse feature matcher (cvg/LightGlue, vendored in `net/`).

`LightGlue(features=None, **conf)` builds the matcher; `load_weights(state_dict)` loads a checkpoint (the upstream
renames, strict apart from the unused `confidence_thresholds` buffer). The call takes upstream's dict of `image0` /
`image1` features (`keypoints` in pixels, `descriptors`, `image_size`) and returns its `matches` / `scores` lists.
`match_many(net, features, prepare(net))` matches many pairs in one packed forward (`batched.py`; `prepare(net,
half=True)`: float16 GEMM operands on CUDA). `resize_long(image, long_side)` is upstream's image resize before
feature detection.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = ["LightGlue", "match_many", "prepare", "resize_long"]

# lazy: the PyTorch parts import torch, and `fastforks.shared.lightglue.mlx` (torch-free) lives in this package
_ORIGIN = {"LightGlue": ".net.lightglue", "match_many": ".batched", "prepare": ".batched", "resize_long": ".resize"}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - the named object
    if name in _ORIGIN:
        return getattr(import_module(_ORIGIN[name], __name__), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
