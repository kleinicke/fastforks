"""Depth Anything 3 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

`model._prepare` / `_finish` on NumPy arrays (OpenCV-exact resizes by `cv2_resize_np`, bilinear upsampling in MLX); the
network is `mlx_net`'s, its arrays from the conversion cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import OptionsError
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner
from fastforks.shared import cv2_resize_np

from .params import (
    _CONFIGS,
    _FOCAL,
    _MIN_DEPTH,
    _MIN_METRIC,
    _MIN_PIXELS,
    _SKY,
    _SKY_MAX,
    _SKY_QUANTILE,
    Arch,
    Params,
    _input_use,
    _rename,
    network_size,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.depth._runner import Context


def _quantile(v: np.ndarray, valid: np.ndarray, q: float) -> np.ndarray:
    """Per row of `v` `[B, N]`: the linear quantile of the `valid` entries (inf if none); `[B]` float32."""
    out = np.full(v.shape[0], np.inf, np.float32)
    for i in range(v.shape[0]):
        x = v[i][valid[i]]
        if x.size:
            out[i] = np.quantile(x, q)
    return out


def _fill_sky(depth: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Upstream `_process_mono_sky_estimation` per image: `[B, h, w]`."""
    d, ns = depth.reshape(depth.shape[0], -1), sky.reshape(sky.shape[0], -1) < _SKY
    n = ns.sum(1)
    apply = (n > _MIN_PIXELS) & (ns.shape[1] - n > _MIN_PIXELS)
    q = _quantile(d, ns, _SKY_QUANTILE)
    return np.where(ns | ~apply[:, None], d, q[:, None]).reshape(depth.shape).astype(np.float32)


def _fov_intrinsics(fov: np.ndarray, h: int, w: int) -> np.ndarray:
    """Upstream `pose_encoding_to_extri_intri`: `[B, 2]` (fov_h, fov_w) -> `[B, 3, 3]` for an `h x w` image."""
    k = np.zeros((fov.shape[0], 3, 3), np.float32)
    k[:, 0, 0] = (w / 2) / np.maximum(np.tan(fov[:, 1] / 2), 1e-6)
    k[:, 1, 1] = (h / 2) / np.maximum(np.tan(fov[:, 0] / 2), 1e-6)
    k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (w - 1) / 2, (h - 1) / 2, 1.0  # OpenCV pixel centres
    return k


def _nested(main: dict, metric: dict, hw: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Upstream `NestedDepthAnything3Net` alignment: (metric depth, confidence) at the network size."""
    k = _fov_intrinsics(main["fov"], *hw)
    focal = (k[:, 0, 0] + k[:, 1, 1]) / 2
    b = main["depth"].shape[0]
    m = (metric["depth"] * (focal / _FOCAL)[:, None, None]).reshape(b, -1)
    d, conf = main["depth"].reshape(b, -1), main["conf"].reshape(b, -1)
    ns = metric["sky"].reshape(b, -1) < _SKY
    ns = ns | (ns.sum(1, keepdims=True) <= _MIN_PIXELS)
    med = _quantile(conf, ns, 0.5)
    align = (conf >= med[:, None]) & ns & (m > _MIN_METRIC) & (d > _MIN_DEPTH)
    da = np.where(align, d, 0)
    s = (da * m).sum(1) / np.maximum((da * da).sum(1), 1e-12)
    d = d * s[:, None]
    cap = np.minimum(_quantile(d, ns, _SKY_QUANTILE), _SKY_MAX)
    d = np.where(ns, d, cap[:, None])
    conf = np.where(ns, conf, 1.0)
    shape = main["depth"].shape
    return d.reshape(shape).astype(np.float32), conf.reshape(shape).astype(np.float32)


def _upsample(m: np.ndarray, size: Sequence[int]) -> np.ndarray:
    """Bilinear (`align_corners=False`) `[B, h, w]` -> `[B, *size]`."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
    from fastforks.shared import mlx_bilinear  # noqa: PLC0415 - imports mlx

    return np.array(mlx_bilinear.resize(mx.array(m.astype(np.float32))[..., None], (int(size[0]), int(size[1]))))[
        ..., 0
    ]


def _finish(
    arch: Arch, outs: list[dict], k: np.ndarray | None, size: Sequence[int], hw: Sequence[int]
) -> dict[str, np.ndarray]:
    """Branch outputs at the network size `hw` -> the runner's maps at the input `size`."""
    (h, w), (hh, ww) = size, hw
    main = outs[0]
    res: dict[str, np.ndarray] = {}
    if arch == "nested":
        d, conf = _nested(main, outs[1], hw)
        sky = _upsample(outs[1]["sky"], size)
        res = {"depth": _upsample(d, size), "confidence": _upsample(conf, size), "mask": sky < _SKY, "sky": sky}
    elif arch not in {"mono", "metric"}:
        res = {"depth": _upsample(main["depth"], size), "confidence": _upsample(main["conf"], size)}
    else:
        d = _fill_sky(main["depth"], main["sky"])
        if arch == "metric":
            if k is None:
                k = np.zeros((d.shape[0], 3, 3), np.float32)
                k[:, 0, 0], k[:, 1, 1] = _FOCAL * w / ww, _FOCAL * h / hh
                k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (w - 1) / 2, (h - 1) / 2, 1.0
                res["intrinsics"] = k
            focal = (k[:, 0, 0] * ww / w + k[:, 1, 1] * hh / h) / 2
            d = d * (focal / _FOCAL)[:, None, None]
        sky = _upsample(main["sky"], size)
        res |= {"depth": _upsample(d, size), "mask": sky < _SKY, "sky": sky}
    if main.get("fov") is not None:
        res["intrinsics"] = _fov_intrinsics(main["fov"], h, w)
    return res


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): encoder, head and camera decoder in MLX array operations (`mlx_net`).

    float32, or float16 with the 1x1 output convolutions, the activations and the camera decoder in float32.
    """

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params
    intrinsics = "optional"  # Metric; set per variant in __init__

    @classmethod
    def input_use(cls, params: Params) -> dict[str, Any]:
        """Intrinsics: `"optional"` for the metric variants, else `"unused"`.

        Args:
            params: The variant's `Params`.
        """
        return _input_use(params)

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX branches."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        self.arch: Arch = ctx.params.arch
        self.intrinsics = self.input_use(ctx.params)["intrinsics"]  # ty: ignore[invalid-attribute-access] - per variant
        self.assumed_camera = "a 300 px focal length" if self.intrinsics == "optional" else ""  # ty: ignore[invalid-attribute-access]
        if ctx.params.stream:
            msg = "stream=True requires CUDA for host-to-device block transfers"
            raise OptionsError(msg)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"depth_anything_3: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = norm
        cfgs = dict(zip(("main", "metric"), _CONFIGS[self.arch], strict=False))

        def build() -> dict:
            state = ctx.state_arrays(strip="model.")
            sd = {}
            for k in list(state):
                name = _rename(k, self.arch == "nested")
                v = state.pop(k)
                if name is not None:
                    sd[name] = v
            return mlx_net.prepare(sd, cfgs)

        p32 = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.branches = []
        for name, cfg in cfgs.items():
            part = {k.removeprefix(name + "."): p32.pop(k) for k in list(p32) if k.startswith(name + ".")}
            self.branches.append(mlx_net.Branch(part, cfg, ctx.dtype))
        self._outputs = mlx_net.outputs

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        """`[B, 3, H, W]` in `[0, 1]` -> resized, normalised network input (float32), as upstream's OpenCV steps."""
        h, w = image.shape[-2:]
        long_side = self.ctx.params.long_side
        (h1, w1), (h2, w2) = network_size(h, w, long_side)
        x = np.round(image.astype(np.float32) * 255)
        if (h1, w1) != (h, w):
            x = cv2_resize_np.resize(x, h1, w1, "cubic" if long_side > max(h, w) else "area")
        if (h2, w2) != (h1, w1):
            x = cv2_resize_np.resize(x, h2, w2, "cubic" if h2 > h1 or w2 > w1 else "area")
        mean, std = (np.asarray(v, np.float32)[:, None, None] for v in self.norm)
        return ((x / 255 - mean) / std).astype(np.float32)

    def __call__(self, image: np.ndarray, intrinsics: np.ndarray | None) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Depth (and mask / confidence / intrinsics) of a batch."""
        x = self._prepare(image)
        outs = [self._outputs(br, x) for br in self.branches]
        return _finish(self.arch, outs, intrinsics, image.shape[-2:], x.shape[-2:])


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
