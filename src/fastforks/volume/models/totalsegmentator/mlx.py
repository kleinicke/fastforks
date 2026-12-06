"""TotalSegmentator 2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The pipeline of `model.Portable` (and `fastforks.volume._nnunet.Predictor`) for the catalogue's TotalSegmentator 2
variants on one fold network per part, written in NumPy (`fastforks.volume._host`, bit for bit the torch glue) and
MLX (`_host_mlx`): the isotropic spacing change (`zoom_linear`), per part nnU-Net's crop to nonzero, CT normalisation
and sliding window, the parts merged through their label tables (later parts win), and the order-0 zoom back to the
input grid.

Everything else is the PyTorch glue (`model.MLX_FALLBACK`, chosen by the constructor raising `RunnerFallback`): a
user's `weights=`, checkpoints other than the pickled fold 0 (safetensors, embedded plans), several folds, mirroring,
TotalSegmentator 3's cubic input resampling, plans that resample (spacing other than the card's `spacing`), regions,
non-CT normalisation and networks `mlx_net` does not run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError, OptionsError, WeightsError
from fastforks._core.runner import RunnerFallback
from fastforks.volume import _host
from fastforks.volume._nnunet_params import _FILES
from fastforks.volume._plan import MAX_RESAMPLED_VOXELS, read_plan
from fastforks.volume._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fastforks.volume._plan import Plan
    from fastforks.volume._runner import Context

__all__ = ["RUNNERS"]

# one small window: a bigger buffer cache only slowed the first call (2.9 s against 0.5 s); the others take 2 GB
_COARSE = ("totalsegmentator-total-3mm", "totalsegmentator-total-6mm")


def _json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _names(params: Params, labels: Sequence[Mapping[int, str]]) -> dict[int, str]:
    """`model.Portable._names`: the class file's, else every part's names numbered in order of appearance."""
    if params.classes is not None:
        lines = (Path(__file__).parent / params.classes).read_text(encoding="utf-8").splitlines()
        return {k: n for k, n in enumerate(lines, start=1) if n}
    if len(labels) == 1:
        return dict(labels[0])
    out: dict[int, str] = {}
    for lab in labels:
        for _, n in sorted(lab.items()):
            if n not in out.values():
                out[len(out) + 1] = n
    return out


def _covered(plan: Plan, spacing: float) -> bool:
    """Whether the host pipeline runs `plan` on a volume already at `spacing` (else: the PyTorch glue)."""
    return (
        plan.dims == 3  # noqa: PLR2004
        and plan.regions is None
        and all(n.scheme == "CTNormalization" and not n.use_mask for n in plan.norms)
        and all(s == spacing for s in plan.spacing)
    )


class MlxPortable(Runner):
    """Every part's fold network as an `MlxUNet` (`mlx_net`) from the conversion cache; the glue in NumPy."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Read the plans, then build the part networks from the conversion cache (checkpoints and torch on a miss).

        Raises:
            RunnerFallback: The load is not one the host pipeline covers (module docstring).
            OptionsError: `stream=True`, which needs CUDA.
        """
        super().__init__(ctx)
        p: Params = ctx.params
        if p.stream:
            msg = "stream=True requires CUDA for nnU-Net part transfers"
            raise OptionsError(msg)
        if (
            ctx.user_weights is not None
            or p.spacing <= 0
            or p.input_resampling != "plans"
            or p.embedded
            or p.mirror
            or len(p.folds) != 1
            or p.checkpoint.lower().endswith(".safetensors")
        ):
            raise RunnerFallback
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.volume import mlx_net  # noqa: PLC0415 - imports mlx

        files = ctx.weights()
        self.spacing, self.step = p.spacing, p.step
        self.plans: list[Plan] = []
        self.nets: list[Any] = []
        labels: list[Mapping[int, str]] = []
        i = 0
        for part in p.parts:
            plans, ds = _json(files[i]), _json(files[i + 1])
            plan = read_plan(plans, ds, p.configuration or part.rsplit("__", 1)[-1])
            if not (_covered(plan, p.spacing) and mlx_net.supported(plan)):
                raise RunnerFallback
            index = i + len(_FILES)
            i = index + 1
            self.channels = len(ds.get("channel_names", ds.get("modality", {"0": ""})))
            self.plans.append(plan)
            self.nets.append(self._net(index, plan))
            labels.append(plan.labels)
        self.class_names = _names(p, labels)
        index_of = {n: k for k, n in self.class_names.items()}
        self._dtype = np.uint8 if max(self.class_names, default=0) <= 255 else np.int16  # noqa: PLR2004
        self._luts: list[np.ndarray | None] = []
        for plan, lab in zip(self.plans, labels, strict=True):
            lut = np.zeros(plan.n_labels, dtype=np.int16)
            for k, n in lab.items():
                if n not in index_of:
                    msg = f"{ctx.variant.ref}: class {n!r} is not in the class list"
                    raise WeightsError(msg)
                lut[k] = index_of[n]
            identity = np.array_equal(lut, np.arange(lut.size, dtype=lut.dtype))
            self._luts.append(None if identity else lut.astype(self._dtype))
        request_cache(self, 256 if ctx.variant.id in _COARSE else 2048)

    def _net(self, index: int, plan: Plan) -> Any:  # noqa: ANN401 - an `MlxUNet`
        """The `MlxUNet` of weight file `index` from the conversion cache (the checkpoint and torch only on a miss)."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.volume import mlx_net  # noqa: PLC0415 - imports mlx

        ctx = self.ctx

        def build() -> dict[str, Any]:
            from fastforks.volume._nnunet import UNet  # noqa: PLC0415 - imports torch: a miss only
            from fastforks.volume._nnunet_runner import network_state  # noqa: PLC0415 - imports torch: a miss only

            return mlx_net.params(UNet.state_dict_of(network_state(ctx, index), plan.dims), plan)

        arrays = converted(ctx, mlx_net.LAYOUT, build, weights=index, dtype=ctx.dtype, fp32=mlx_net.fp32)
        return mlx_net.MlxUNet(arrays, plan, ctx.dtype)

    def networks(self) -> tuple[()]:
        """No PyTorch networks."""
        return ()

    def _part(self, plan: Plan, net: Any, x: np.ndarray) -> np.ndarray:  # noqa: ANN401 - an MlxUNet
        """`Predictor.__call__` of one part for a volume on the plan's grid: labels `[D, H, W]`."""
        from fastforks.volume._host_mlx import accumulate  # noqa: PLC0415 - imports mlx

        forward = (0, *(t + 1 for t in plan.transpose_forward))
        xt = x.transpose(forward)
        box = _host.nonzero_box(xt)
        cropped = xt[(slice(None), *box)]
        voxels = math.prod(cropped.shape[1:]) * cropped.shape[0]
        if voxels > MAX_RESAMPLED_VOXELS:
            msg = (
                f"the {tuple(x.shape[1:])} volume gives {voxels} voxels ({voxels * 4 / 2**30:.0f} GiB as float32): "
                "is the spacing in mm and in (D, H, W) order? Crop the volume or pass a coarser grid if it is right"
            )
            raise InputError(msg)
        padded, keep = _host.pad(_host.ct_normalise(cropped, plan.norms), plan.patch_size)
        seg = accumulate(net, plan, self.step, padded)[keep]
        out = np.zeros(xt.shape[1:], dtype=seg.dtype)
        out[box] = seg
        return out.transpose(plan.transpose_backward)

    def segment(self, x: np.ndarray) -> np.ndarray:
        """The merged labels of every part on the grid of `x`."""
        out: np.ndarray | None = None
        for plan, net, lut in zip(self.plans, self.nets, self._luts, strict=True):
            labels = self._part(plan, net, x)
            labels = labels.astype(self._dtype) if lut is None else lut[labels]
            out = labels if out is None else np.where(labels != 0, labels, out)
        assert out is not None  # noqa: S101 - a runner loads at least one plan
        return out

    def __call__(self, volume: np.ndarray, spacing: Sequence[float]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Labels of one float32 `[C, D, H, W]` volume on its grid."""
        shape = volume.shape[1:]
        x = volume
        if not np.array_equal(np.asarray(spacing, dtype=np.float32), np.full(3, self.spacing)):
            zoom = np.asarray(spacing, dtype=np.float32).astype(np.float64) / self.spacing
            new = tuple(round(n * float(z)) for n, z in zip(shape, zoom, strict=True))
            if min(new) < 1 or math.prod(new) * x.shape[0] > MAX_RESAMPLED_VOXELS:
                msg = (
                    f"resampling the {tuple(shape)} volume from {tuple(spacing)} mm to the model's {self.spacing} mm "
                    f"gives {new} voxels: is the spacing in mm and in (D, H, W) order? "
                    "Crop the volume or pass a coarser grid if it is right"
                )
                raise InputError(msg)
            x = np.stack([_host.zoom_linear(c, new) for c in volume])
        out = self.segment(x)
        if out.shape != tuple(shape):
            out = _host.zoom_nearest(out, shape)
        return {"labels": out}


RUNNERS = {"portable_mlx": MlxPortable}
