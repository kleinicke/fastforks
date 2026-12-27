"""DINOv2 linear runners: the DINOv2 ViT (`fastforks.shared.depth_anything_v2`) with the authors' ADE20K linear heads.

Test-time protocol of `dinov2_vit*14_ade20k_linear_config.py` (mmseg, as the authors' segmentation notebook builds
it): keep-ratio resize of the shorter side to 512 (bilinear), ImageNet normalisation, mmseg `slide_inference` with
512 x 512 crops at stride 341; each crop is zero-padded to a multiple of 14 (centred, the notebook's `CenterPadding`
pre-hook of the backbone), the last block's normalised patch tokens go through the head's batch norm and 1x1 conv,
and the logits are resized bilinearly to the (unpadded) crop size. The averaged windows are resized to the image size.

The head's batch norm is folded into the classifier (one `[150, C]` matrix applied to the tokens). `portable` runs the
ViT with SDPA attention (fp16 on CUDA); `kernels` with the fast fp16 path (flash attention with fp32 softmax,
fused GEMMs) between one pass from the image to the patches of all windows and one from the patch scores to the labels.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import mismatch_details
from fastforks._core.errors import CheckpointMismatchError
from fastforks._core.preprocess import mean_std
from fastforks.kernels import slide_seg
from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.shared.depth_anything_v2 import DINOv2, use_sdpa_attention
from fastforks.shared.seginfer import resize, slide, target_size, upsample, upsample_argmax

from . import kernels
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.segmentation._runner import Context

_HEAD_KEYS = frozenset(
    f"decode_head.{k}"
    for k in (
        "conv_seg.weight",
        "conv_seg.bias",
        "bn.weight",
        "bn.bias",
        "bn.running_mean",
        "bn.running_var",
        "bn.num_batches_tracked",
    )
)


def _check_head(sd: dict[str, torch.Tensor], what: str) -> dict[str, torch.Tensor]:
    """`sd` if it holds exactly the linear head (1x1 conv + BatchNorm) this family folds, else a clear error.

    Raises:
        CheckpointMismatchError: Missing or unexpected keys (another head type, extra layers), or tensors whose shapes
            do not fit one linear head.
    """
    missing = sorted(_HEAD_KEYS - sd.keys())
    unexpected = sorted(sd.keys() - _HEAD_KEYS)
    shapes = []
    if not missing:
        w = sd["decode_head.conv_seg.weight"]
        for k, want in (
            ("decode_head.conv_seg.weight", (w.shape[0], w.shape[1], 1, 1)),
            ("decode_head.conv_seg.bias", (w.shape[0],)),
            *((f"decode_head.bn.{n}", (w.shape[1],)) for n in ("weight", "bias", "running_mean", "running_var")),
        ):
            if tuple(sd[k].shape) != want:
                shapes.append((k, str(list(sd[k].shape)), str(list(want))))
    if missing or unexpected or shapes:
        raise CheckpointMismatchError(what, mismatch_details(missing, unexpected, shapes))
    return sd


def _head(ctx: Context) -> tuple[torch.Tensor, torch.Tensor]:
    sd = _check_head(ctx.state_dict(1, key="state_dict", strip=""), f"{ctx.variant.ref} head checkpoint")
    bn = {k: sd[f"decode_head.bn.{k}"].double() for k in ("weight", "bias", "running_mean", "running_var")}
    w = sd["decode_head.conv_seg.weight"].double().flatten(1)
    s = bn["weight"] / torch.sqrt(bn["running_var"] + 1e-5)  # SyncBN default eps
    b = sd["decode_head.conv_seg.bias"].double() + w @ (bn["bias"] - bn["running_mean"] * s)
    return (w * s).float(), b.float()


def build(ctx: Context) -> tuple[Any, torch.Tensor, torch.Tensor]:
    """The ViT and the folded head's weight `[150, C]` and bias, float32, on the device."""
    with ctx.checkpoint_build() as apply_state:
        vit = DINOv2(ctx.params.arch)
        apply_state(vit, ctx.state_dict(0))
    vit.eval().requires_grad_(requires_grad=False).to(ctx.device)
    weight, bias = _head(ctx)
    return vit, weight.to(ctx.device), bias.to(ctx.device)


class _Net(torch.nn.Module):
    """ViT + folded linear head: a normalised crop `[B, 3, h, w]` -> logits `[B, 150, h, w]`."""

    cls_w: torch.Tensor
    cls_b: torch.Tensor

    def __init__(self, ctx: Context) -> None:
        super().__init__()
        vit, weight, bias = build(ctx)
        self.patch_size = vit.patch_size
        self.vit = vit
        self.dtype = ctx.torch_dtype
        use_sdpa_attention(vit)
        vit.to(self.dtype)
        self.register_buffer("cls_w", weight.to(self.dtype), persistent=False)
        self.register_buffer("cls_b", bias.to(self.dtype), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised crop -> logits at the crop size (in the network dtype)."""
        h, w = x.shape[-2:]
        p = self.patch_size
        ph, pw = math.ceil(h / p) * p - h, math.ceil(w / p) * p - w
        y = F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)).to(self.dtype)
        (t,) = self.vit.get_intermediate_layers(y, n=1)
        s = F.linear(t.to(self.dtype), self.cls_w, self.cls_b)
        # NCHW before the resize: a channels-last result makes `slide`'s accumulation into NCHW scores ~6x slower
        s = s.unflatten(1, ((h + ph) // p, (w + pw) // p)).permute(0, 3, 1, 2).contiguous()
        return F.interpolate(s, (h, w), mode="bilinear", align_corners=False)


class Portable(Runner):
    """Plain PyTorch: SDPA attention, float32, or fp16 on CUDA."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _Net(ctx)

    def _scores(self, image: torch.Tensor) -> torch.Tensor:
        """Logits `[B, 150, h, w]` at the network input size (sliding window)."""
        p = self.ctx.params
        h, w = image.shape[-2:]
        x = scale(resize(image, target_size(h, w, p.resize)), self.ctx.io)
        # windows resized and averaged in the network dtype (fp16 on CUDA: half the bytes, as the fork's fp16 sums)
        return slide(self.net, x, (p.crop, p.crop), (p.stride, p.stride), self.net.dtype)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return upsample(self._scores(image), (tuple(image.shape[-2:]),)).float()

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 150, H, W]` of a batch."""
        return {"logits": self._run(image)}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits, class chunk by chunk (no image-size logits)."""
        return upsample_argmax(self._scores(image), (tuple(image.shape[-2:]),))

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, 150, H, W]`."""
        return Forward(self.net.eval(), lambda _net, image: self._run(image))


class Kernels(Portable):
    """Fast fp16 ViT (`kernels.Net`), the resizes, windows and argmax in one pass at each end (`slide_seg`)."""

    uint8_input = True

    def __init__(self, ctx: Context) -> None:  # noqa: D107 - see Portable
        Runner.__init__(self, ctx)
        vit, *head = build(ctx)
        norm = cast("tuple[tuple[float, ...], tuple[float, ...]]", mean_std(ctx.io))  # the card has imagenet
        self.fast = kernels.Net(vit, (head[0], head[1]), norm, cuda_graphs=ctx.params.cuda_graphs)

    def _windows(self, image: torch.Tensor) -> slide_seg.Windows:
        """The windows of `slide`."""
        p = self.ctx.params
        size = target_size(*image.shape[-2:], p.resize)
        ys, xs = (tuple(min(i * p.stride, n - p.crop) for i in range(-(-(n - p.crop) // p.stride) + 1)) for n in size)
        return slide_seg.Windows((size[0], size[1]), ys, xs, p.crop, self.fast.patch)

    def _out(self, image: torch.Tensor, make: Callable[..., torch.Tensor]) -> torch.Tensor:
        win, (b, _, h, w) = self._windows(image), image.shape
        return make(self.fast(image, win), win, self.fast.classes, b, (h, w))

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 150, H, W]` of a batch, RGB in 0..1 or uint8 levels."""
        return {"logits": self._out(image, slide_seg.logits)}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits."""
        return self._out(image, slide_seg.labels)

    def release_graphs(self) -> None:
        """Free the graphs of the ViT."""
        self.fast.graphs.release()

    module = Runner.module


RUNNERS = {"portable": Portable, "kernels": Kernels}
