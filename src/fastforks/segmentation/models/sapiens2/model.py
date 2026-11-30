"""Sapiens2 segmentation runner: the Sapiens2 ViT + `SegHead` network (`net.py`) with the released safetensors.

Test-time protocol of upstream `sapiens/dense/tools/vis/vis_seg.py` (config `test_pipeline`): resize the uint8 image
to 1024 x 768 without keeping the aspect ratio (OpenCV `INTER_AREA` when the width shrinks, else `INTER_CUBIC`;
`fastforks.shared.cv2_resize`), RGB normalised with the ImageNet mean / std on the 0-255 scale, one forward pass,
logits (input size) resized bilinearly to the image size.

`portable` (friendly) is plain PyTorch: SDPA attention, cuDNN convolutions, the decoder channels-last with the
InstanceNorm statistics in fp32 and the normalisation fused with the SiLU in place; fp16 on CUDA. The RoPE rotation
runs in bfloat16 in every dtype, as upstream's `pos_embed_rope_dtype="bf16"` does.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.segmentation.models.sapiens2.net import IN_EPS, PATCH, Arch, Sapiens2, rope_tables
from fastforks.shared.cv2_resize import cv2_resize
from fastforks.shared.seginfer import upsample, upsample_argmax

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's large maps are reused, not allocated zeroed per call
LEVELS = 255.0  # fixed: upstream resizes the uint8 image (levels 0..255)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` (the network shape and its 1024 x 768 input grid)."""


def _prepare(image: torch.Tensor, ctx: Context) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> the normalised network input at the grid's size (float32)."""
    gh, gw = ctx.params.grid
    h, w = gh * PATCH, gw * PATCH
    kind = "area" if w < image.shape[-1] else "cubic"
    x = cv2_resize(image * LEVELS, h, w, kind) / LEVELS
    return scale(x, ctx.io)


def _load(ctx: Context) -> Sapiens2:
    with torch.device("meta"):
        net = Sapiens2(ctx.params)
    net.load_state_dict(ctx.state_dict(strip=""), strict=True, assign=True)
    return net.eval().requires_grad_(requires_grad=False)


def inorm_silu_(x: torch.Tensor) -> torch.Tensor:
    """InstanceNorm (no affine) + SiLU in place on a fresh map (statistics in fp32)."""
    v, m = torch.var_mean(x, dim=(2, 3), keepdim=True, unbiased=False)
    a = (v.float() + IN_EPS).rsqrt()
    b = (-m.float() * a).to(x.dtype)
    return F.silu(torch.addcmul(b, x, a.to(x.dtype), out=x), inplace=True)


class Portable(Runner):
    """Plain PyTorch (friendly): SDPA attention, float32, or fp16 / bf16 on CUDA."""

    batch = None
    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Weights on the device in the compute dtype (decoder channels-last), RoPE tables of the grid."""
        super().__init__(ctx)
        net = _load(ctx)
        periods = net.backbone.rope_embed.periods
        dtype = ctx.torch_dtype
        net.to(device=ctx.device, dtype=dtype, memory_format=torch.channels_last)  # ty: ignore[no-matching-overload]
        self.rope = rope_tables(periods.to(ctx.device), *ctx.params.grid)  # from the bf16 checkpoint buffer  # ty: ignore[invalid-argument-type]
        head = net.decode_head
        cl = torch.channels_last
        self.deconv = [m.weight.contiguous(memory_format=cl) for m in head.deconvs]
        self.convs = [(m.weight.contiguous(memory_format=cl), m.bias) for m in head.convs]
        self.seg_w = head.conv_seg.weight.contiguous(memory_format=cl)
        self.net = net
        self.dtype = dtype

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised float32 input -> logits at the input size (compute dtype, NCHW)."""
        bb = self.net.backbone
        t = bb.patch_embed.projection(x.to(self.dtype))
        b, c, gh, gw = t.shape
        t = t.flatten(2).transpose(1, 2)
        extra = torch.cat((bb.cls_token, bb.storage_tokens), dim=1).expand(b, -1, -1)
        t = torch.cat((extra, t), dim=1)
        for layer in bb.blocks:
            t = layer(t, self.rope)
        f = bb.ln1(t)[:, -gh * gw :].reshape(b, gh, gw, c).permute(0, 3, 1, 2)
        del t
        for w in self.deconv:
            f = inorm_silu_(F.conv_transpose2d(f, w, None, 2, 1))
        for w, bias in self.convs:
            f = inorm_silu_(F.conv2d(f, w, bias))
        return F.conv2d(f, self.seg_w, self.net.decode_head.conv_seg.bias).contiguous()

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return upsample(self._logits(_prepare(image, self.ctx)), (tuple(image.shape[-2:]),))

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 29, H, W]` of a batch."""
        return {"logits": self._run(image)}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits, class chunk by chunk (no full-size logits)."""
        return upsample_argmax(self._logits(_prepare(image, self.ctx)), (tuple(image.shape[-2:]),))

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, 29, H, W]`."""
        return Forward(self.net, lambda _net, image: self._run(image))


class Mlx(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`); the labels' resize and argmax are one kernel."""

    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def skeleton() -> Sapiens2:
            return Sapiens2(ctx.params)

        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Network(net, ctx.dtype, ctx.params.grid),
            real=lambda: _load(ctx),
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def _low(self, image: torch.Tensor) -> mx.array:
        """Logits `[B, H, W, 29]` (float32, MLX) of the resized, normalised batch."""
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - imports mlx

        return self.net(to_mx(_prepare(image, self.ctx))).astype(mx.float32)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 29, H, W]` of a batch."""
        from fastforks._core.mlx import to_torch  # noqa: PLC0415 - imports mlx

        scores = to_torch(self._low(image).transpose(0, 3, 1, 2))
        return {"logits": upsample(scores, (tuple(image.shape[-2:]),))}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the scores stay on MLX up to the argmax."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.resize_argmax(self._low(image), image.shape[-2:])


RUNNERS = {"portable": Portable, "portable_mlx": Mlx}


class _GraphMlx(Portable):
    """FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the network by the exported-graph translation."""

    def __init__(self, ctx: Context) -> None:
        """Build the PyTorch network in float32 on the CPU, then export it to MLX."""
        from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only (imports mlx)

        super().__init__(dataclasses.replace(ctx, dtype="float32"))
        self.ctx = ctx
        self._mlx = MlxModule(self.net, ctx.dtype)

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        return self._mlx(x)


# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": _GraphMlx}
