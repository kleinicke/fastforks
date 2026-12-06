"""nnU-Net v2 plans without torch: `Plan` / `Norm`, `plans.json` + `dataset.json` readers and the window starts.

`fastforks.volume._nnunet` (the PyTorch networks and predictor) re-exports these; MLX routes import them from here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastforks._core.errors import WeightsError
from fastforks.volume import _resample

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["MAX_RESAMPLED_VOXELS", "Norm", "Plan", "configuration_of", "depth_slices", "read_plan", "sliding_steps"]

_DNA = "dynamic_network_architectures.architectures.unet."
_ARCHS = {_DNA + "PlainConvUNet": "plain", _DNA + "ResidualEncoderUNet": "resenc"}
_NORMS = (
    "CTNormalization",
    "ZScoreNormalization",
    "NoNormalization",
    "RescaleTo01Normalization",
    "RGBTo0_1Normalization",
)
_2D = 2
MAX_RESAMPLED_VOXELS = 10**9  # 4 GB as float32: above it a wrong spacing is far likelier than a real scan


@dataclass(frozen=True)
class Norm:
    """Intensity normalisation of one input channel (nnU-Net's `normalization_schemes` + intensity properties)."""

    scheme: str
    use_mask: bool = False
    mean: float = 0.0
    std: float = 1.0
    lower: float = 0.0  # percentile_00_5
    upper: float = 0.0  # percentile_99_5


@dataclass(frozen=True)
class Plan:
    """What inference needs from `plans.json` + `dataset.json` (one configuration, e.g. `3d_fullres`).

    2D configurations are stored lifted to 3D: patch `(1, y, x)`, kernels and strides `(1, k, k)`, spacing
    `(None, y, x)` (the first axis keeps the input's spacing).
    """

    patch_size: tuple[int, int, int]
    spacing: tuple[float | None, float, float]
    norms: tuple[Norm, ...]
    features: tuple[int, ...]
    kernel_sizes: tuple[tuple[int, ...], ...]
    strides: tuple[tuple[int, ...], ...]
    n_conv_encoder: tuple[int, ...]  # convs per stage (plain) or residual blocks per stage (resenc)
    n_conv_decoder: tuple[int, ...]
    labels: Mapping[int, str]  # output label -> name
    network: str = "plain"  # "plain" (PlainConvUNet) or "resenc" (ResidualEncoderUNet)
    dims: int = 3
    stem: int | None = None  # resenc stem channels (None: features[0])
    regions: tuple[int, ...] | None = None  # region-based training: the label of each sigmoid head, in order
    transpose_forward: tuple[int, ...] = (0, 1, 2)
    transpose_backward: tuple[int, ...] = (0, 1, 2)
    conv_bias: bool = True
    norm_eps: float = 1e-5
    slope: float = 0.01
    resample_data: tuple[str, Mapping[str, Any]] = ("resample_data_or_seg_to_shape", {"order": 3, "order_z": 0})
    resample_logits: tuple[str, Mapping[str, Any]] = ("resample_data_or_seg_to_shape", {"order": 1, "order_z": 0})
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def n_outputs(self) -> int:
        """Segmentation heads: one per region, or background + the labels."""
        return len(self.regions) if self.regions is not None else len(self.labels) + 1

    @property
    def n_labels(self) -> int:
        """Largest output label + 1."""
        return max(self.labels, default=0) + 1


def _ints(v: Sequence[Any]) -> tuple[int, ...]:
    return tuple(int(i) for i in v)


def _per_stage(v: Any, n: int) -> list[Any]:  # noqa: ANN401 - an int or a list in the plans
    return list(v) if isinstance(v, (list, tuple)) else [v] * n


def _network(conf: Mapping[str, Any]) -> dict[str, Any]:
    """The `Plan` fields of the network: type, features, kernels, strides, convs / blocks, bias, eps, slope."""
    if "architecture" in conf:
        arch = conf["architecture"]
        name = arch.get("network_class_name")
        if name not in _ARCHS:
            msg = f"nnU-Net network {name!r}: only {', '.join(_ARCHS)} are supported"
            raise WeightsError(msg)
        a = arch["arch_kwargs"]
        n = int(a.get("n_stages", len(a["features_per_stage"])))
        kind = _ARCHS[name]
        enc = a["n_conv_per_stage"] if kind == "plain" else a["n_blocks_per_stage"]
        if kind == "resenc" and "BottleneckD" in str(a.get("block", "")):
            msg = "nnU-Net ResidualEncoderUNet with BottleneckD blocks is not supported"
            raise WeightsError(msg)
        nonlin = str(a.get("nonlin"))
        if "InstanceNorm" not in str(a.get("norm_op")) or not ("LeakyReLU" in nonlin or nonlin.endswith(".ReLU")):
            msg = f"nnU-Net {name} with {a.get('norm_op')} / {nonlin}: only InstanceNorm + (Leaky)ReLU"
            raise WeightsError(msg)
        slope = float((a.get("nonlin_kwargs") or {}).get("negative_slope", 0.01)) if "Leaky" in nonlin else 0.0
        return {
            "network": kind,
            "features": _ints(_per_stage(a["features_per_stage"], n)),
            "kernel_sizes": _per_stage(a["kernel_sizes"], n),
            "strides": _per_stage(a["strides"], n),
            "n_conv_encoder": _ints(_per_stage(enc, n)),
            "n_conv_decoder": _ints(_per_stage(a["n_conv_per_stage_decoder"], n - 1)),
            "conv_bias": bool(a.get("conv_bias", kind == "plain")),
            "norm_eps": float((a.get("norm_op_kwargs") or {}).get("eps", 1e-5)),
            "slope": slope,
            "stem": a.get("stem_channels"),
        }
    if conf.get("UNet_class_name") == "PlainConvUNet":  # legacy plans (nnU-Net < 2.3): fixed norm / nonlin
        kernels = conf["conv_kernel_sizes"]
        base, top = int(conf["UNet_base_num_features"]), int(conf["unet_max_num_features"])
        return {
            "network": "plain",
            "features": tuple(min(base * 2**i, top) for i in range(len(kernels))),
            "kernel_sizes": kernels,
            "strides": conf["pool_op_kernel_sizes"],
            "n_conv_encoder": _ints(conf["n_conv_per_stage_encoder"]),
            "n_conv_decoder": _ints(conf["n_conv_per_stage_decoder"]),
        }
    msg = f"nnU-Net network {conf.get('UNet_class_name')!r}: only PlainConvUNet / ResidualEncoderUNet are supported"
    raise WeightsError(msg)


def configuration_of(plans: Mapping[str, Any], configuration: str) -> dict[str, Any]:
    """One configuration of `plans.json` with nnU-Net's inheritance resolved (the child's keys win).

    Raises:
        WeightsError: No such configuration.
    """
    confs = plans.get("configurations", {})
    if configuration not in confs:
        msg = f"plans.json has no configuration {configuration!r} (has: {', '.join(confs)})"
        raise WeightsError(msg)
    conf = dict(confs[configuration])
    while "inherits_from" in conf:
        parent = dict(confs[conf.pop("inherits_from")])
        conf = {**parent, **conf}
    return conf


def _labels(dataset: Mapping[str, Any]) -> tuple[dict[int, str], tuple[int, ...] | None, int]:
    """Output label -> name, the region class order (or `None`), and the number of heads."""
    labels = {k: v for k, v in dict(dataset["labels"]).items() if k != "ignore"}
    if any(isinstance(v, (list, tuple)) and len(v) > 1 for v in labels.values()):
        order = dataset.get("regions_class_order")
        regions = [k for k, v in labels.items() if v not in (0, [0])]
        if order is None or len(order) != len(regions):
            msg = f"region-based nnU-Net labels need one regions_class_order entry per region ({len(regions)})"
            raise WeightsError(msg)
        return {int(c): r for c, r in zip(order, regions, strict=True)}, _ints(order), len(regions)
    ids = sorted(int(v[0] if isinstance(v, (list, tuple)) else v) for v in labels.values())
    if ids != list(range(len(ids))):
        msg = f"nnU-Net labels must be 0 .. n - 1, got {ids}"
        raise WeightsError(msg)
    named = {int(v[0] if isinstance(v, (list, tuple)) else v): k for k, v in labels.items()}
    return {k: n for k, n in named.items() if k}, None, len(ids)


def _lift(v: Sequence[Any], dims: int) -> tuple[int, ...]:
    return (1, *_ints(v)) if dims == _2D else _ints(v)


def read_plan(plans: Mapping[str, Any], dataset: Mapping[str, Any], configuration: str = "3d_fullres") -> Plan:
    """The `Plan` of one configuration of an nnU-Net v2 export (legacy and current plans formats).

    Raises:
        WeightsError: No such configuration, a cascade stage, an unsupported network, normalisation or resampling.
    """
    conf = configuration_of(plans, configuration)
    if conf.get("previous_stage"):
        msg = f"{configuration!r} is a cascade stage (needs the {conf['previous_stage']!r} prediction): not supported"
        raise WeightsError(msg)
    net = _network(conf)
    labels, regions, heads = _labels(dataset)
    dims = len(conf["patch_size"])
    if dims not in {2, 3}:
        msg = f"nnU-Net {dims}D configurations are not supported"
        raise WeightsError(msg)
    props = plans.get("foreground_intensity_properties_per_channel", {})
    masks = conf.get("use_mask_for_norm", [False] * len(conf["normalization_schemes"]))
    norms = []
    for c, (scheme, mask) in enumerate(zip(conf["normalization_schemes"], masks, strict=True)):
        if scheme not in _NORMS:
            msg = f"nnU-Net normalisation {scheme!r} is not supported ({', '.join(_NORMS)})"
            raise WeightsError(msg)
        p = props.get(str(c), {})
        norms.append(
            Norm(
                scheme,
                bool(mask),
                float(p.get("mean", 0.0)),
                float(p.get("std", 1.0)),
                float(p.get("percentile_00_5", 0.0)),
                float(p.get("percentile_99_5", 0.0)),
            )
        )
    resampling = []
    for key in ("resampling_fn_data", "resampling_fn_probabilities"):
        fn = conf.get(key, "resample_data_or_seg_to_shape")
        if fn not in _resample.RESAMPLERS:
            msg = f"nnU-Net {key} {fn!r} is not supported ({', '.join(_resample.RESAMPLERS)})"
            raise WeightsError(msg)
        resampling.append((fn, dict(conf.get(key + "_kwargs") or {})))
    spacing = tuple(float(s) for s in conf["spacing"])
    plan = Plan(
        patch_size=_lift(conf["patch_size"], dims),  # ty: ignore[invalid-argument-type]
        spacing=(None, *spacing) if dims == _2D else spacing,  # ty: ignore[invalid-argument-type]
        norms=tuple(norms),
        features=net.pop("features"),
        kernel_sizes=tuple(_lift(k, dims) for k in net.pop("kernel_sizes")),
        strides=tuple(_lift(s, dims) for s in net.pop("strides")),
        n_conv_encoder=net.pop("n_conv_encoder"),
        n_conv_decoder=net.pop("n_conv_decoder"),
        labels=labels,
        dims=dims,
        regions=regions,
        transpose_forward=_ints(plans.get("transpose_forward", (0, 1, 2))),
        transpose_backward=_ints(plans.get("transpose_backward", (0, 1, 2))),
        resample_data=resampling[0],
        resample_logits=resampling[1],
        **net,
    )
    if plan.n_outputs != heads:  # pragma: no cover - _labels guarantees it
        msg = f"nnU-Net heads: {plan.n_outputs} != {heads}"
        raise WeightsError(msg)
    return plan


def sliding_steps(size: Sequence[int], patch: Sequence[int], step: float) -> list[list[int]]:
    """nnU-Net's window starts per axis (`compute_steps_for_sliding_window`, `size` >= `patch`; patch 1: all slices)."""
    out = []
    for i, k in zip(size, patch, strict=True):
        if k == 1:  # the slice axis of a 2D configuration
            out.append(list(range(i)))
            continue
        n = math.ceil((i - k) / (k * step)) + 1
        actual = (i - k) / (n - 1) if n > 1 else 99999999999
        out.append([round(actual * j) for j in range(n)])
    return out


def depth_slices(start: int, length: int, capacity: int) -> tuple[tuple[slice, slice], ...]:
    """Pair each physical ring-buffer span with its corresponding span in the incoming window."""
    at = start % capacity
    lead = min(length, capacity - at)
    first = (slice(at, at + lead), slice(0, lead))
    if lead == length:
        return (first,)
    return first, (slice(0, length - lead), slice(lead, length))
