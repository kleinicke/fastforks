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
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks.kernels import cudnn_hacc
from fastforks.kernels.sapiens2_ops import FastBlocks
from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.segmentation.models.sapiens2.net import IN_EPS, PATCH, Sapiens2, rope_tables
from fastforks.segmentation.models.sapiens2.params import EXTRA_TOKENS, RMS_EPS, Params
from fastforks.shared.cv2_resize import cv2_resize
from fastforks.shared.sapiens import SapiensStage, features
from fastforks.shared.seginfer import upsample, upsample_argmax

if TYPE_CHECKING:
    from fastforks.segmentation._runner import Context

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's large maps are reused, not allocated zeroed per call
LEVELS = 255.0  # fixed: upstream resizes the uint8 image (levels 0..255)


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


class Portable(SapiensStage, Runner):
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
        self.deconvs = head.deconvs  # channels-last, no biases
        self.convs = [(m.weight.contiguous(memory_format=cl), m.bias) for m in head.convs]
        self.seg_w = head.conv_seg.weight.contiguous(memory_format=cl)
        self.net = net
        self.dtype = dtype

    def _block(self, layer: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
        """One transformer block."""
        return layer(t, self.rope)

    def _norm_act(self, x: torch.Tensor) -> torch.Tensor:
        """The decoder's InstanceNorm + SiLU."""
        return inorm_silu_(x)

    def _deconv(self, x: torch.Tensor, m: torch.nn.ConvTranspose2d) -> torch.Tensor:
        """The decoder's transposed convolution."""
        return F.conv_transpose2d(x, m.weight, None, 2, 1)

    def _conv(self, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """A decoder 1 x 1 convolution."""
        return F.conv2d(x, w, bias)

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised float32 input -> logits at the input size (compute dtype, NCHW)."""
        f = features(self.net.backbone, x.to(self.dtype), self._block)
        for m in self.deconvs:
            f = self._norm_act(self._deconv(f, m))
        for w, bias in self.convs:
            f = self._norm_act(self._conv(f, w, bias))
        return self._conv(f, self.seg_w, self.net.decode_head.conv_seg.bias).contiguous()

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return upsample(self._grid(_prepare(image, self.ctx)), (tuple(image.shape[-2:]),))

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 29, H, W]` of a batch."""
        return {"logits": self._run(image)}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits, class chunk by chunk (no full-size logits)."""
        return upsample_argmax(self._grid(_prepare(image, self.ctx)), (tuple(image.shape[-2:]),))

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, 29, H, W]`."""
        return Forward(self.net, lambda _net, image: self._run(image))


class Kernels(Portable):
    """fp16 on CUDA.

    One fused q / k / v GEMM, q / k RMSNorm + RoPE + repeated heads in one kernel, the SwiGLU, LayerScale and
    residuals in the GEMMs' epilogues (`vit_gemm`), and the decoder's InstanceNorm + SiLU in three launches
    (`kernels.sapiens2_ops`).
    """

    def __init__(self, ctx: Context) -> None:
        """Portable's network, with each block's q / k / v weights packed into one matrix."""
        super().__init__(ctx)
        self.fast = FastBlocks(ctx.device, self.net.backbone.blocks, self.rope, EXTRA_TOKENS, RMS_EPS)
        self._flash_probe = self.fast.flash
        for m in self.deconvs:
            cudnn_hacc.fuse_deconv(m)

    def _block(self, layer: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
        return self.fast.block(layer, t)

    def _norm_act(self, x: torch.Tensor) -> torch.Tensor:
        return self.fast.norm_act(x, IN_EPS)

    def _deconv(self, x: torch.Tensor, m: torch.nn.ConvTranspose2d) -> torch.Tensor:
        return cudnn_hacc.module_deconv(m, x)

    def _conv(self, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return self.fast.conv(x, w, bias)


RUNNERS = {"portable": Portable, "kernels": Kernels}


class _GraphMlx(Portable):
    """FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the network by the exported-graph translation."""

    def __init__(self, ctx: Context) -> None:
        """Build the PyTorch network in float32 on the CPU, then export it to MLX."""
        from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only (imports mlx)

        super().__init__(dataclasses.replace(ctx, dtype="float32"))
        self.ctx = ctx
        self._mlx = MlxModule(self.net, ctx.dtype)

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self._mlx(x)


# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": _GraphMlx}
