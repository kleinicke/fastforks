"""Sapiens2 normal runner: the Sapiens2 ViT + `NormalHead` network (`net.py`) with the released safetensors.

Test-time protocol of upstream `sapiens/dense/tools/vis/vis_normal.py` (config `test_pipeline`,
`NormalResizePadImage`): resize the uint8 image into 1024 x 768 keeping the aspect ratio (scale
min(768 / w, 1024 / h), sides truncated, OpenCV `INTER_LINEAR`: half-pixel bilinear, no antialiasing, rounded to
uint8 levels), pad it centred with 0 to 1024 x 768, RGB normalised with the ImageNet mean / std on the 0-255 scale,
one forward pass, normals scaled to unit length (norm clamped at 1e-8), the padding cropped, resized bilinearly to the
image size (not normalised again, as upstream). Sapiens2's normals point x right, y up, z towards the camera
(measured on 8 COCO people: silhouette outlines and the mean z, dev-repo results 2026-11-28_nm11_sapiens2.md); they are
returned in the camera frame (x right, y down, z forward).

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

from fastforks._core.upload import device_tensor
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.depth.models.sapiens2_normal.net import (
    EXTRA_TOKENS,
    IN_EPS,
    PATCH,
    RMS_EPS,
    Arch,
    Sapiens2,
    rope_tables,
)
from fastforks.kernels.sapiens2_ops import FastBlocks

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.depth._runner import Context

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's large maps are reused, not allocated zeroed per call
LEVELS = 255.0  # fixed: upstream resizes the uint8 image (levels 0..255)
NORM_EPS = 1e-8  # fixed: vis_normal.py clamps the norm before the division
_CAMERA = (1.0, -1.0, -1.0)  # fixed: Sapiens2's (x right, y up, z to the viewer) -> camera (x right, y down, z forward)


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` (the network shape and its 1024 x 768 input grid)."""


def fit(h: int, w: int, gh: int, gw: int) -> tuple[int, int, int, int]:
    """Upstream `NormalResizePadImage`: resized size and (top, left) padding of an `h` x `w` image in the grid."""
    th, tw = gh * PATCH, gw * PATCH
    s = min(tw / w, th / h)
    nh, nw = int(h * s), int(w * s)
    return nh, nw, (th - nh) // 2, (tw - nw) // 2


def _prepare(image: torch.Tensor, ctx: Context) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """`[B, 3, H, W]` in `[0, 1]` -> the padded, normalised network input (float32) and the resized box."""
    gh, gw = ctx.params.grid
    nh, nw, top, left = fit(*image.shape[-2:], gh, gw)
    x = image.float()
    if (nh, nw) != tuple(x.shape[-2:]):
        x = F.interpolate(x * LEVELS, (nh, nw), mode="bilinear").round_().clamp_(0, LEVELS) / LEVELS
    x = F.pad(x, (left, gw * PATCH - nw - left, top, gh * PATCH - nh - top))  # 0 before the normalisation
    return scale(x, ctx.io), (top, left, nh, nw)


def _load(ctx: Context) -> Sapiens2:
    with torch.device("meta"):
        net = Sapiens2(ctx.params)
    net.load_state_dict(ctx.state_dict(strip=""), strict=True, assign=True)
    return net.eval().requires_grad_(requires_grad=False)


def _inorm_silu_(x: torch.Tensor) -> torch.Tensor:
    """InstanceNorm (no affine) + SiLU in place on a fresh map (statistics in fp32)."""
    v, m = torch.var_mean(x, dim=(2, 3), keepdim=True, unbiased=False)
    a = (v.float() + IN_EPS).rsqrt()
    b = (-m.float() * a).to(x.dtype)
    return F.silu(torch.addcmul(b, x, a.to(x.dtype), out=x), inplace=True)


def finish(n: torch.Tensor, box: tuple[int, int, int, int], size: tuple[int, ...]) -> torch.Tensor:
    """Network normals `[B, 3, 1024, 768]` -> unit normals `[B, H, W, 3]` in the camera frame (float32)."""
    top, left, nh, nw = box
    n = n.float()
    n = n / torch.linalg.vector_norm(n, dim=1, keepdim=True).clamp(min=NORM_EPS)
    n = F.interpolate(n[:, :, top : top + nh, left : left + nw], size, mode="bilinear")
    return (n * device_tensor(_CAMERA, device=n.device, dtype=n.dtype)[:, None, None]).permute(0, 2, 3, 1)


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
        self.rope = rope_tables(periods.to(ctx.device), *ctx.params.grid)  # from the checkpoint buffer  # ty: ignore[invalid-argument-type]
        head = net.decode_head
        cl = torch.channels_last
        self.input_conv = (head.input_conv[0].weight.contiguous(memory_format=cl), head.input_conv[0].bias)  # ty: ignore[call-non-callable]
        self.ups = [(m.weight.contiguous(memory_format=cl), m.bias) for m in head.ups]
        self.convs = [(m.weight.contiguous(memory_format=cl), m.bias) for m in head.convs]
        self.out = (head.conv_normal.weight.contiguous(memory_format=cl), head.conv_normal.bias)
        self.net = net
        self.dtype = dtype

    def _block(self, layer: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
        """One transformer block."""
        return layer(t, self.rope)

    def _norm_act(self, x: torch.Tensor) -> torch.Tensor:
        """The decoder's InstanceNorm + SiLU."""
        return _inorm_silu_(x)

    def _normals(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised float32 input -> raw normals at the input size (compute dtype, NCHW)."""
        bb = self.net.backbone
        t = bb.patch_embed.projection(x.to(self.dtype))
        b, c, gh, gw = t.shape
        t = t.flatten(2).transpose(1, 2)
        extra = torch.cat((bb.cls_token, bb.storage_tokens), dim=1).expand(b, -1, -1)
        t = torch.cat((extra, t), dim=1)
        for layer in bb.blocks:
            t = self._block(layer, t)
        f = bb.ln1(t)[:, -gh * gw :].reshape(b, gh, gw, c).permute(0, 3, 1, 2)
        del t
        f = self._norm_act(F.conv2d(f, *self.input_conv, padding=1))  # ty: ignore[no-matching-overload]
        for w, bias in self.ups:
            f = self._norm_act(
                F.pixel_shuffle(F.conv2d(f, w, bias, padding=1), 2).contiguous(memory_format=torch.channels_last)
            )
        for w, bias in self.convs:
            f = self._norm_act(F.conv2d(f, w, bias, padding=1))
        return F.conv2d(f, *self.out)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        x, box = _prepare(image, self.ctx)
        return finish(self._normals(x), box, tuple(image.shape[-2:]))

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Unit surface normals `[B, H, W, 3]` of a batch (camera frame)."""
        return {"normals": self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> normals `[B, H, W, 3]`."""
        return Forward(self.net, lambda _net, image: self._run(image))


class Mlx(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`); the pre- and post-processing stay on torch."""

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

    def _normals(self, x: torch.Tensor) -> mx.array:
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - imports mlx

        return self.net(to_mx(x)).astype(mx.float32)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Unit surface normals `[B, H, W, 3]` of a batch (camera frame)."""
        from fastforks._core.mlx import to_torch  # noqa: PLC0415 - imports mlx

        x, box = _prepare(image, self.ctx)
        n = to_torch(self._normals(x)).permute(0, 3, 1, 2)
        return {"normals": finish(n, box, tuple(image.shape[-2:]))}


class Kernels(Portable):
    """fp16 on CUDA: the fused attention input, SwiGLU and decoder normalisation of `kernels.sapiens2_ops`."""

    dtypes = ("float16",)

    def __init__(self, ctx: Context) -> None:
        """Portable's network, with each block's q / k / v weights packed into one matrix."""
        super().__init__(ctx)
        self.fast = FastBlocks(ctx.device, self.net.backbone.blocks, self.rope, EXTRA_TOKENS, RMS_EPS)

    def _block(self, layer: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
        return self.fast.block(layer, t)

    def _norm_act(self, x: torch.Tensor) -> torch.Tensor:
        return self.fast.norm_act(x, IN_EPS)


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": Mlx}


class _GraphMlx(Portable):
    """FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the network by the exported-graph translation."""

    def __init__(self, ctx: Context) -> None:
        """Build the PyTorch network in float32 on the CPU, then export it to MLX."""
        from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only (imports mlx)

        super().__init__(dataclasses.replace(ctx, dtype="float32"))
        self.ctx = ctx
        self._mlx = MlxModule(self.net, ctx.dtype)

    def _normals(self, x: torch.Tensor) -> torch.Tensor:
        return self._mlx(x)


GRAPH_RUNNERS = {"portable_mlx": _GraphMlx}
