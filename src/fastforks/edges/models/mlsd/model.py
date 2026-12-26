"""M-LSD runners: weights -> network, the portable forward pass, segment decoding and the line rasterizer.

Inference as controlnet_aux's `MLSDdetector` (ComfyUI's "M-LSD Lines"): the image resized to the detect size
(`edges._runner.to_detect`), RGB levels plus a ones channel scaled to `x / 127.5 - 1`, the network's half-resolution
center and displacement maps decoded as upstream's `pred_lines` (sigmoid, 3x3 max-pool NMS, top 200 centers, kept if
the score is above `thr_v` and the displacement length above `thr_d`), the segments truncated to integers and drawn
1 px wide (`cv2.line`, `LINE_8`, exact) at the detect size, then the map resized to the input size (bilinear). The
segments are also returned (`lines`, input pixels, before the truncation).

`portable`: upstream's modules in plain PyTorch, fp32 or fp16 (channels-last on CUDA); decoding and drawing in
float32 / int64 on the device, without host syncs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.layout import conv_layout
from fastforks._core.patch import override
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.edges._runner import Forward, Runner, to_detect, to_detect_cuda, to_input
from fastforks.shared import mlx_wrap
from fastforks.shared.cnn_kernels import conv_ep, conv_residual, prepare_generic
from fastforks.shared.cuda_graphs import SmallShapeGraphs

from .net import MobileV2_MLSD_Large
from .net.mbv2_mlsd_large import BlockTypeB, ConvBNReLU, InvertedResidual
from .params import TOPK, Params

if TYPE_CHECKING:
    from fastforks.edges._runner import Context


def decode(maps: torch.Tensor, thr_v: float, thr_d: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `pred_lines`' decoding, batched: `[B, 9, h, w]` -> segments `[B, K, 4]` float64 and `keep` `[B, K]`.

    Segments are `2 * (center + displacement)` (x0, y0, x1, y1) in detect pixels, computed in float64 as numpy.
    """
    b, _, h, w = maps.shape
    maps = maps.float()
    heat = torch.sigmoid(maps[:, 0])
    heat = heat * (F.max_pool2d(heat, 3, stride=1, padding=1) == heat)
    scores, idx = heat.flatten(1).topk(min(TOPK, h * w), dim=1)
    disp = maps[:, 1:5].flatten(2).gather(2, idx[:, None].expand(b, 4, -1)).transpose(1, 2)  # [B, K, 4]
    dist = (disp[..., :2] - disp[..., 2:]).square().sum(-1).sqrt()
    keep = (scores > thr_v) & (dist > thr_d)
    xy = torch.stack((idx % w, idx // w), -1).repeat(1, 1, 2)
    return 2 * (xy.double() + disp.double()), keep


def _clip(seg: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, ...]:
    """OpenCV `clipLine` of int64 segments `[N, 4]` (its double divisions truncated) -> x1, y1, x2, y2, inside."""
    x1, y1, x2, y2 = seg.unbind(1)
    right, bottom = w - 1, h - 1

    def code(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x < 0).long() + (x > right).long() * 2 + (y < 0).long() * 4 + (y > bottom).long() * 8

    def move(a: torch.Tensor, a0: torch.Tensor, b0: torch.Tensor, db: torch.Tensor, da: torch.Tensor) -> torch.Tensor:
        """OpenCV's `b0 + (int64)((double)(a - a0) * db / da)`."""
        return b0 + torch.trunc((a - a0).double() * db.double() / da.double()).long()

    def shared_outside() -> torch.Tensor:
        """Both endpoints lie beyond the same border (the outcodes have a common bit)."""
        return (
            ((x1 < 0) & (x2 < 0))
            | ((x1 > right) & (x2 > right))
            | ((y1 < 0) & (y2 < 0))
            | ((y1 > bottom) & (y2 > bottom))
        )

    c1, c2 = code(x1, y1), code(x2, y2)
    todo = ~shared_outside() & ((c1 != 0) | (c2 != 0))
    m = todo & ((y1 < 0) | (y1 > bottom))  # y clipping of point 1, then point 2
    a = torch.where(c1 < 8, 0, bottom)  # noqa: PLR2004 - OpenCV's outcode bits
    x1, y1 = torch.where(m, move(a, y1, x1, x2 - x1, torch.where(m, y2 - y1, 1)), x1), torch.where(m, a, y1)
    c1 = torch.where(m, (x1 < 0).long() + (x1 > right).long() * 2, c1)
    m = todo & ((y2 < 0) | (y2 > bottom))
    a = torch.where(c2 < 8, 0, bottom)  # noqa: PLR2004 - OpenCV's outcode bits
    x2, y2 = torch.where(m, move(a, y2, x2, x2 - x1, torch.where(m, y2 - y1, 1)), x2), torch.where(m, a, y2)
    c2 = torch.where(m, (x2 < 0).long() + (x2 > right).long() * 2, c2)
    todo = todo & ~shared_outside() & ((c1 != 0) | (c2 != 0))
    m = todo & (c1 != 0)  # x clipping
    a = torch.where(c1 == 1, 0, right)
    x1, y1, c1 = (
        torch.where(m, a, x1),
        torch.where(m, move(a, x1, y1, y2 - y1, torch.where(m, x2 - x1, 1)), y1),
        torch.where(m, 0, c1),
    )
    m = todo & (c2 != 0)
    a = torch.where(c2 == 1, 0, right)
    x2, y2, c2 = (
        torch.where(m, a, x2),
        torch.where(m, move(a, x2, y2, y2 - y1, torch.where(m, x2 - x1, 1)), y2),
        torch.where(m, 0, c2),
    )
    return x1, y1, x2, y2, (c1 == 0) & (c2 == 0)


def draw(seg: torch.Tensor, keep: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """`cv2.line(thickness=1, LINE_8)` of int64 segments `[B, K, 4]` (where `keep`) -> `[B, h, w]` float32 0 / 1.

    Bresenham in closed form: along the major axis (`big` steps), after `k` steps the minor axis has moved
    `max(0, ceil((2 small k - big) / (2 big)))`, OpenCV's error-term walk after its clipping and left-to-right swap.
    """
    b, k = keep.shape
    x1, y1, x2, y2, inside = _clip(seg.reshape(-1, 4), h, w)
    swap = x2 < x1
    x1, x2, y1, y2 = (
        torch.where(swap, x2, x1),
        torch.where(swap, x1, x2),
        torch.where(swap, y2, y1),
        torch.where(swap, y1, y2),
    )
    dx, dy = x2 - x1, y2 - y1
    sy = torch.where(dy < 0, -1, 1)[:, None]
    dy = dy.abs()
    ymaj = (dy > dx)[:, None]
    big, small = torch.maximum(dx, dy)[:, None], torch.minimum(dx, dy)[:, None]
    step = torch.arange(max(h, w), device=seg.device)[None]  # big <= max(h, w) - 1 after clipping
    num = 2 * small * step - big
    minor = torch.where(num > 0, -torch.div(-num, 2 * big.clamp(min=1), rounding_mode="floor"), 0)
    px = x1[:, None] + torch.where(ymaj, minor, step)
    py = y1[:, None] + sy * torch.where(ymaj, step, minor)
    valid = (step <= big) & (inside & keep.reshape(-1))[:, None]
    image = torch.arange(b, device=seg.device).repeat_interleave(k)[:, None].expand_as(px)
    flat = torch.where(valid, (image * h + py.clamp(0, h - 1)) * w + px.clamp(0, w - 1), b * h * w)
    out = torch.zeros(b * h * w + 1, device=seg.device)
    out.index_fill_(0, flat.flatten(), 1)  # a Python value: an index_put of 1 copies it from the host
    return out[:-1].view(b, h, w)


class Portable(Runner):
    """Upstream's network in plain PyTorch, float32 or float16 (channels-last on CUDA)."""

    Params = Params
    dtypes = ("float32", "float16")
    compiled_methods = ("_net",)  # the line decoding (data-dependent segment counts) stays eager

    _detect = staticmethod(to_detect)

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = MobileV2_MLSD_Large()
        net.load_state_dict(ctx.state_dict())
        fmt = conv_layout(ctx.device)
        self.cl = fmt is torch.channels_last
        self.net = net.eval().to(ctx.device, self.dtype).to(memory_format=fmt)

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def _edges_and_segments(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Compute the line map and fixed-size segment candidates before filtering."""
        x = self._detect(image, self.ctx.params.short_side)
        hd, wd = x.shape[-2:]
        edges, seg, keep = self._detect_lines(x)
        return to_input(edges.to(image.device), image), seg, keep, hd, wd

    def _detect_lines(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Line map `[B, hd, wd]`, segment candidates `[B, K, 4]` and `keep` `[B, K]` of `x` at the detect size."""
        p = self.ctx.params
        hd, wd = x.shape[-2:]
        x = torch.cat((x, torch.ones_like(x[:, :1])), 1) / 127.5 - 1
        if self.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        maps = self._net(x.to(self.dtype))
        if maps.device.type == "mps":  # the decoding and drawing are float64 / int64 maths, which MPS lacks
            maps = maps.cpu()
        seg, keep = decode(maps, p.thr_v, p.thr_d)
        return draw(seg.trunc().long(), keep, hd, wd), seg, keep

    @host
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Line map `[B, H, W]` and segments (`B` x `[N, 4]`, input pixels) of `[B, 3, H, W]` RGB in `[0, 1]`."""
        edges, seg, keep, hd, wd = self._edges_and_segments(image)
        scale = device_tensor([image.shape[-1] / wd, image.shape[-2] / hd], device=seg.device, dtype=seg.dtype).repeat(
            2
        )
        lines = [(s[k] * scale).float().to(image.device) for s, k in zip(seg, keep, strict=True)]
        return {"edges": edges, "lines": lines}

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self._edges_and_segments(image)[0])


# kernels replays a CUDA graph up to this many images x H x W at the detect size: the fixed-size line decoding is
# ~400 tiny kernels, launch bound (RTX 5060 Ti, Windows, fp16, ms per image: 512 px 11.3 -> 3.0, 1024 x 768
# 11.7 -> 3.9; +160 MB reserved)
GRAPH_PIXELS = 4 * 512 * 512  # fixed: a speed threshold, not the architecture


def _residual_block(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `BlockTypeB`
    """`conv2(relu(conv1(x)) + x)`; x are outputs of relus, so another relu behind the sum changes nothing."""
    c = m.conv1[0]
    return m.conv2(conv_ep(c.conv, x, c.s, c.t, c.act, r=x, after=True))


def _inverted_residual(m: InvertedResidual, x: torch.Tensor) -> torch.Tensor:
    return conv_residual(m.conv, x, x)


def _fold_pad(m: Any) -> None:  # noqa: ANN401 - a stride-2 `ConvBNReLU`
    """The zeros right of and below an even-sized map, for a depthwise conv: as zero rows and columns of its weight."""
    conv = m[0]
    if conv.groups == 1:
        return
    m.stride = 1  # its forward pads for stride 2
    conv.weight = torch.nn.Parameter(F.pad(conv.weight, (2, 0, 2, 0)), requires_grad=False)
    conv.kernel_size, conv.padding = (5, 5), (2, 2)


class Kernels(Portable):
    """Run the convolution blocks with fused CUDA kernels, the detect-size resize as `cv_resample`."""

    module = Runner.module
    # OpenCV's area / cubic resize on the GPU (Jetson Orin Nano 1080 x 1920 -> 512 x 896: 8.0 -> 1.7 ms, equal levels)
    _detect = staticmethod(to_detect_cuda)

    def __init__(self, ctx: Context) -> None:
        """Prepare the convolution blocks for inference."""
        super().__init__(ctx)
        for m in self.net.modules():
            if isinstance(m, ConvBNReLU) and m.stride == 2:  # noqa: PLR2004
                _fold_pad(m)
            elif isinstance(m, BlockTypeB):
                override(m, _residual_block)
            elif isinstance(m, InvertedResidual) and m.use_res_connect:
                override(m, _inverted_residual)
        prepare_generic(self.net, ctx.device)
        forward = super()._detect_lines
        self.graphs = SmallShapeGraphs(forward, pixels=GRAPH_PIXELS, enabled=ctx.params.cuda_graphs)

    def release_graphs(self) -> None:
        """Release the CUDA graphs and their pool."""
        self.graphs.release()

    def _detect_lines(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`Portable._detect_lines`, from a CUDA graph for a small repeated shape (the decoding is fixed-size)."""
        return self.graphs(x)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
