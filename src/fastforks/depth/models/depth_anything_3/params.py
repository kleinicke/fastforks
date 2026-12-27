"""Depth Anything 3 variants, options and network size: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

PATCH = 14
HEAD_DIM = 64
_FOCAL = 300.0  # fixed: upstream metric depth is for a 300 px focal length (metres = output * focal / 300)
_SKY = 0.3  # fixed: upstream compute_sky_mask threshold (non-sky = sky < 0.3)
_MIN_PIXELS = 10  # fixed: upstream needs more than 10 sky and non-sky pixels to fill the sky
_SKY_QUANTILE = 0.99  # fixed: upstream sky depth = this quantile of the non-sky depth
_SKY_MAX = 200.0  # fixed: upstream nested sky depth cap (metres)
_MIN_DEPTH, _MIN_METRIC = 1e-3, 1e-2  # fixed: upstream compute_alignment_mask thresholds
_POS_RATIO = 0.1  # fixed: upstream DualDPT._add_pos_embed ratio

Arch = Literal["mono", "metric", "small", "base", "large", "giant", "nested"]


@dataclass(frozen=True)
class _Config:
    vit: str  # DINOv2 size
    layers: tuple[int, ...]  # blocks whose tokens feed the head
    alt: int  # first block with camera token, alternating global attention, qk-norm and RoPE (-1: none)
    dual: bool  # DualDPT (depth + confidence) and camera decoder, else DPT with sky head
    features: int = 256  # head width
    channels: tuple[int, ...] = (256, 512, 1024, 1024)  # head channels per level


_DPT_L = _Config("vitl", (4, 11, 17, 23), -1, dual=False)  # upstream da3mono-large / da3metric-large.yaml
_CONFIGS = {
    "mono": (_DPT_L,),
    "metric": (_DPT_L,),
    "small": (
        _Config("vits", (5, 7, 9, 11), 4, dual=True, features=64, channels=(48, 96, 192, 384)),
    ),  # da3-small.yaml
    "base": (
        _Config("vitb", (5, 7, 9, 11), 4, dual=True, features=128, channels=(96, 192, 384, 768)),
    ),  # da3-base.yaml
    "large": (_Config("vitl", (11, 15, 19, 23), 8, dual=True),),  # da3-large.yaml
    "giant": (_Config("vitg", (19, 27, 33, 39), 13, dual=True),),  # da3-giant.yaml
}
_CONFIGS["nested"] = (_CONFIGS["giant"][0], _DPT_L)  # da3nested-giant-large.yaml: any-view + metric
_EMBED = {"vits": 384, "vitb": 768, "vitl": 1024, "vitg": 1536}


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: Arch
    long_side: int  # longer side of the network input before rounding to multiples of 14
    stream: bool = False


def _rename(key: str, nested: bool) -> str | None:  # noqa: FBT001 - internal
    """Checkpoint key (without `model.`) -> `_Net` key; None for the modules left out."""
    if nested:
        branch, _, rest = key.partition(".")
        key = {"da3": "main", "da3_metric": "metric"}.get(branch, branch) + "." + rest  # else unexpected
    else:
        key = "main." + key
    part = key.split(".")[1]
    if part in {"cam_enc", "gs_head", "gs_adapter"} or "_aux." in key:
        return None
    return key


def network_size(h: int, w: int, long_side: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Upstream `upper_bound_resize` then `_make_divisible_by_resize`: `(h1, w1)` after the first resize, `(h2, w2)`.

    A side upstream makes 1 (not a patch multiple; aspect ratio above ~70) is one patch (stretched).
    """
    if max(h, w) == long_side:
        h1, w1 = h, w
    else:
        s = long_side / max(h, w)
        h1, w1 = max(1, round(h * s)), max(1, round(w * s))

    def nearest(x: int) -> int:
        down = x // PATCH * PATCH
        return max(PATCH, down + PATCH if down + PATCH - x <= x - down else down)

    return (h1, w1), (nearest(h1), nearest(w1))


def _input_use(params: Params) -> dict[str, Any]:
    return {"intrinsics": "optional" if params.arch == "metric" else "unused"}
