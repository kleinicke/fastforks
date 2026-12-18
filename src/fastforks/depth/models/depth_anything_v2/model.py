"""Depth Anything V2 runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `infer_image`: resize so that both sides are at least `short_side` and multiples of 14 (keeping
the aspect ratio, bicubic), normalise with the ImageNet mean / std, run, ReLU, and upsample the relative inverse depth
back to the input size (bilinear, `align_corners=True`). Upstream resizes with OpenCV's `INTER_CUBIC` on the CPU;
PyTorch's bicubic uses the same kernel (a = -0.75, replicated borders) on the device.

Metric checkpoints (`max_depth > 0`, upstream `metric_depth/`) end the head in a sigmoid instead of the ReLU and scale
it by `max_depth`: metric depth in metres. Distill-Any-Depth checkpoints are the same network; its Large ships the
authors' `DepthAnything` layout (`layout = "dam"`: `backbone.*` keys with chunked blocks), renamed on load.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from fastforks._core.lazy import lazy
from fastforks._core.netsize import check_network_size
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner, scale
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableImageStage

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    import torch
    import torch.nn.functional as F
    from torch import nn

    from fastforks.depth._runner import Context
    from fastforks.shared.depth_anything_v2 import DepthAnythingV2
else:  # the MLX runners run without torch
    torch = lazy("torch")
    F = lazy("torch.nn.functional")
    nn = lazy("torch.nn")

_Maps = TypeVar("_Maps", "torch.Tensor", np.ndarray)

PATCH = 14  # fixed: the DINOv2 ViT-*/14 patch; upstream hard-codes ensure_multiple_of=14
_CONFIGS = {  # upstream run.py model_configs
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"features": 256, "out_channels": [256, 512, 1024, 1024]},
}


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits", "vitb" or "vitl"
    short_side: int  # lower bound of both resized sides
    max_depth: float  # metric head: sigmoid * max_depth (metres); 0: relative inverse depth (ReLU head)
    layout: str  # checkpoint keys: "dav2" (upstream DepthAnythingV2) or "dam" (Distill-Any-Depth's DepthAnything)
    cuda_graphs: bool  # option: kernels replays CUDA graphs for repeated input shapes


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `Resize(keep_aspect_ratio=True, ensure_multiple_of=14, resize_method="lower_bound")` for `h x w`."""
    s = max(short_side / h, short_side / w)

    def multiple(x: float) -> int:
        y = round(x / PATCH) * PATCH  # numpy's round: half to even, like Python's
        return y if y >= short_side else math.ceil(x / PATCH) * PATCH

    return check_network_size(h, w, multiple(s * h), multiple(s * w))


def _state_dict(ctx: Context) -> dict[str, torch.Tensor]:
    """The checkpoint with upstream DepthAnythingV2 keys.

    `dam` (one chunk of DINOv2 blocks): `backbone.blocks.0.<i>.` -> `pretrained.blocks.<i>.`, `backbone.` ->
    `pretrained.`.
    """
    sd = ctx.state_dict()
    if ctx.params.layout == "dav2":
        return sd
    if ctx.params.layout != "dam":
        msg = f"depth_anything_v2: unknown checkpoint layout {ctx.params.layout!r}"
        raise ValueError(msg)
    return {re.sub(r"^backbone\.(blocks\.)(?:0\.)?|^backbone\.", r"pretrained.\1", k): v for k, v in sd.items()}


def _cpu_net(ctx: Context) -> DepthAnythingV2:
    """The network on the CPU in float32; a metric head ends in a sigmoid (upstream `metric_depth` DPTHead)."""
    from fastforks.shared.depth_anything_v2 import DepthAnythingV2  # noqa: PLC0415 - torch runners only

    with ctx.checkpoint_build() as apply_state:
        net = DepthAnythingV2(encoder=ctx.params.arch, **_CONFIGS[ctx.params.arch])
        apply_state(net, _state_dict(ctx))
    if ctx.params.max_depth > 0:
        net.depth_head.scratch.output_conv2[3] = nn.Sigmoid()  # the shared net's final ReLU is then a no-op
    return net.eval()


def _net(ctx: Context) -> DepthAnythingV2:
    return _cpu_net(ctx).to(ctx.device)


def _key(ctx: Context) -> str:
    return "depth" if ctx.params.max_depth > 0 else "inverse_depth"


def _scaled(ctx: Context, d: _Maps) -> _Maps:
    """Restored network output -> metric depth (`sigmoid * max_depth`), or the relative inverse depth as it is."""
    return d * ctx.params.max_depth if ctx.params.max_depth > 0 else d


def _prepare(ctx: Context, image: torch.Tensor) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> resized, normalised network input (float32)."""
    h, w = network_size(*image.shape[-2:], ctx.params.short_side)
    return scale(F.interpolate(image, (h, w), mode="bicubic", align_corners=False), ctx.io)


def _restore(d: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Network output `[B, h, w]` -> float32 `[B, H, W]` at the input size."""
    return F.interpolate(d[:, None].float(), size, mode="bilinear", align_corners=True)[:, 0]


class Portable(TunableImageStage["torch.Tensor"], Runner):
    """Plain PyTorch with fused SDPA attention: float32, or on CUDA the network in fp16 (channels-last convs).

    The fp16 network has no autocast: weights are cast once, the 1-channel output conv runs in fp32 (depth precision).
    """

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        from fastforks._core.half import pure_half  # noqa: PLC0415 - torch runners only
        from fastforks.shared.depth_anything_v2 import fold_layer_scale, use_sdpa_attention  # noqa: PLC0415

        super().__init__(ctx)
        self.net = _net(ctx)
        use_sdpa_attention(self.net)
        fold_layer_scale(self.net)
        self.half = ctx.dtype == "float16"
        if self.half:
            pure_half(self.net, fp32=[self.net.depth_head.scratch.output_conv2[2]])

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return _scaled(self.ctx, _restore(self._net(_prepare(self.ctx, image)), image.shape[-2:]))

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth (metric depth for metric checkpoints) of a batch."""
        return {_key(self.ctx): self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> inverse (metric) depth `[B, H, W]`."""
        from fastforks.depth._runner import Forward  # noqa: PLC0415 - a torch class, made at first use

        return Forward(self.net, lambda _net, image: self._run(image))


# flash attention variant per encoder (fastbb `flash64_*`): fp16 QK^T accumulation ("hh") keeps ViT-S / L within
# 1.3e-3 / 2.4e-3 rel p99 of the fp32 reference, ViT-B needs fp32 QK^T ("fh": 5.6e-3 -> 2.6e-3, +0.9 ms at 518x770)
_KERNELS_ATTN = {"vitb": "fh"}


# CUDA graphs (kernels): the ~120-launch pass is launch-bound on Windows at the default short side; the network size,
# not the image's, sets the cost and the graph pool. ViT-S, ms: network 518x518 5.2 -> 3.1, 518x770 5.2 -> 4.7 (the GPU
# time), 728x728 7.0 -> 6.6, 728x1082 10.9 -> 10.6: above ~640k pixels a graph only costs memory
_GRAPH_PIXELS = 640_000  # fixed: batch x network H x W; the default short side up to a 2.4:1 aspect ratio, 728x728
_GRAPH_IMAGE_PIXELS = 2048 * 2048  # fixed: batch x image H x W; a graph keeps a copy of the image and the output map
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Runner):
    """dpt_fused kernels: fused-epilogue CUTLASS GEMMs / convs (fp16 accumulation), flash attention, NHWC fp16 head.

    The input resize + normalisation, the patch embedding and the position embedding are fused too; the 1-channel
    output conv runs in fp32. Weights are converted on the CPU, so the GPU holds only the fp16 network. A repeated
    input shape up to `_GRAPH_PIXELS` network pixels replays a CUDA graph (`fastforks.shared.cuda_graphs`).
    """

    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network on the CPU, convert it, move it to the device."""
        from fastforks.kernels.dpt_fused import load as load_dpt_fused  # noqa: PLC0415 - torch runners only
        from fastforks.shared.depth_anything_v2.fused import FusedHead, FusedViT  # noqa: PLC0415

        super().__init__(ctx)
        net = _cpu_net(ctx)
        k = load_dpt_fused(ctx.device)
        self.vit = FusedViT(net.pretrained, ctx.device, k, _KERNELS_ATTN.get(ctx.params.arch, "hh"))
        self.head = FusedHead(net.depth_head, ctx.device, k)
        self.layers = net.intermediate_layer_idx[net.encoder]
        self._graphs = SmallShapeGraphs(
            self._run, pixels=_GRAPH_PIXELS, graphs=_GRAPHS, enabled=ctx.params.cuda_graphs, size=self._size
        )

    def _size(self, image: torch.Tensor, *_tables: torch.Tensor) -> int:
        """The graph size of a call: batch x network H x W (images above `_GRAPH_IMAGE_PIXELS`: too large)."""
        b, _, hh, ww = image.shape
        if b * hh * ww > _GRAPH_IMAGE_PIXELS:
            return sys.maxsize
        h, w = network_size(hh, ww, self.ctx.params.short_side)
        return b * h * w

    def _run(self, image: torch.Tensor, pos: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        """The output map of `image` with the position tables of its grid (graph inputs: they outlive the cache)."""
        h, w = network_size(*image.shape[-2:], self.ctx.params.short_side)
        with torch.autocast("cuda", enabled=False):
            feats = self.vit.features(image, (h, w), self.layers, (pos, cls))
            d = self.head(feats, h // PATCH, w // PATCH)
        return _scaled(self.ctx, _restore(d, image.shape[-2:]))

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Relative inverse depth (metric depth for metric checkpoints) of a batch."""
        h, w = network_size(*image.shape[-2:], self.ctx.params.short_side)
        pos, cls = self.vit._pos_tables(h // PATCH, w // PATCH)  # noqa: SLF001 - the fused ViT's own tables
        return {_key(self.ctx): self._graphs(image, pos, cls)}

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): encoder and head in MLX array operations, float32 or fp16 (fp32 output conv).

    NumPy in and out (`arrays`): the input resize + normalisation and the output resize run as torch's CPU
    `F.interpolate` computes them, bit for bit (`fastforks.shared.mlx_resize`), on the GPU.
    """

    arrays = "numpy"
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.depth_anything_v2 import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx, mlx_net.LAYOUT, lambda: mlx_net.prepare(_state_dict(ctx)), dtype=ctx.dtype, fp32=mlx_net.fp32
        )
        self.engine = mlx_net.Engine(
            p32, ctx.params.arch, ctx.dtype, sigmoid=ctx.params.max_depth > 0, up=self._resize() or mlx_net.resize
        )
        norm = mean_std(ctx.io)
        if norm is None:
            msg = (
                f"depth_anything_v2: the MLX runners normalise with a mean / std, the card has input = {ctx.io.input!r}"
            )
            raise ValueError(msg)
        self.norm = norm

    def _resize(self) -> Callable[..., Any] | None:
        """The head's bilinear resize, if not MLX's own operations."""
        return None

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        intrinsics: np.ndarray | None,  # noqa: ARG002 - unused
    ) -> dict[str, np.ndarray]:
        """Relative inverse depth (metric depth for metric checkpoints) of a `[B, 3, H, W]` float32 batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415

        size = image.shape[-2:]
        x = mlx_resize.bicubic(mx.array(image), network_size(*size, self.ctx.params.short_side), *self.norm)
        d = mlx_resize.bilinear_aligned(self.engine(x)[:, None], size)[:, 0]
        mx.eval(d)
        return {_key(self.ctx): _scaled(self.ctx, np.asarray(d))}


class MlxKernels(MlxPortable):
    """Apple MLX: as `MlxPortable`, with the head's bilinear resizes as one Metal kernel run by MLX (`dpt_mlx`)."""

    def _resize(self) -> Callable[..., Any] | None:
        """The `dpt_mlx` resize kernel."""
        from fastforks.kernels.dpt_mlx import ops  # noqa: PLC0415 - needs the mlx extra

        return ops.resize


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxKernels,
}
