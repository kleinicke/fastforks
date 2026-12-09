"""Sapiens2 pose runner: person crops -> 308 Goliath keypoint heatmaps -> keypoints in the image.

Test-time protocol of upstream `sapiens/pose/tools/vis/vis_pose.py` (config `test_pipeline`, codec `UDPHeatmap`), per
person box (`x0, y0, x1, y1`):

- crop (`PoseGetBBoxCenterScale` + `PoseTopdownAffine`, `use_udp=True`): the box centre, its size x 1.25 with the
  shorter side widened to 3 : 4 (`fastforks.shared.topdown.crop_boxes`); the UDP warp maps the crop's `S` source
  pixels onto its `n - 1` pixel steps (x and y each); sampled as OpenCV 5 `warpAffine` does (the float32 matrix
  inverted in float64, float32 source coordinates and tap weights, pixels outside the image 0, rounded to uint8;
  measured: 1-level differences on < 0.1 % of the pixels of a noise image): bicubic when the crop enlarges
  (`INTER_CUBIC`), bilinear when it shrinks (`INTER_AREA`, which `warpAffine` runs as `INTER_LINEAR`); RGB
  normalised with the ImageNet means / stds in 0..255. OpenCV <= 4.10 rounded source coordinates to 1/32 px (up to
  8 levels apart on noise: `fastforks.shared.topdown`)
- decode (`UDPHeatmap.decode`, DARK-UDP): the maximum of each heatmap (its value is the keypoint score); the heatmap
  blurred (11 x 11 Gaussian, sigma 2, zero border) and rescaled to its old maximum, clipped to [1e-3, 50], its log's
  gradient and Hessian at the maximum (edge-padded) give one Newton step, at most 5 heatmap pixels per axis, the blur
  radius (`fastforks.shared.topdown.dark_step`; upstream's unbounded step throws flat / singular low-confidence peaks
  hundreds to thousands of pixels away, upstream bf16 vs its own fp32 8852 px); heatmap pixels map to the crop as
  `p / (n - 1) * size` and back to the image as `p / crop * box + centre - box / 2`
- `flip_test` (option, off by default as in our other pose families; on in the config's `val_cfg` and the demo): the
  heatmaps of the mirrored crop, mirrored back with left / right keypoints swapped (no column shift: UDP), averaged
  with the plain ones
- `scores`: the mean keypoint score (the reference gives none)

The reference marks keypoints whose score is <= 0 with -1 before refining them; here they keep their argmax: the score
says they were not found. The network runs `CHUNK` people at a time (308 float32 heatmaps of 256 x 192 are 61 MB per
person). `portable` is plain PyTorch: SDPA attention, cuDNN convolutions, the head channels-last with the
InstanceNorm statistics in fp32; fp16 on CUDA. The RoPE rotation runs in bfloat16 in every dtype, as upstream.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from fastforks.kernels import pose_heatmap
from fastforks.kernels.pose_heatmap import DECODE_MAX_WIDTH, heatmap_decode, udp_gather
from fastforks.kernels.sapiens2_ops import FastBlocks
from fastforks.pose._runner import Forward, TopDown
from fastforks.segmentation.models.sapiens2.model import inorm_silu_
from fastforks.segmentation.models.sapiens2.net import rope_tables
from fastforks.segmentation.models.sapiens2.params import EXTRA_TOKENS, IN_EPS, RMS_EPS
from fastforks.shared.topdown import CUBIC_A, FLIP, MEAN, STD, crop_boxes, dark_step

from .net import Sapiens2Pose
from .params import BLUR, CHUNK, CLIP, PATCH, STRIDE, Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.pose._runner import Context


def _cubic(t: torch.Tensor) -> torch.Tensor:
    """OpenCV's bicubic tap weight (A = -0.75) at distance `t` (float64)."""
    t, a = t.abs(), CUBIC_A
    near = ((a + 2) * t - (a + 3)) * t * t + 1
    far = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    return torch.where(t <= 1, near, torch.where(t < 2, far, 0.0))  # noqa: PLR2004 - kernel support


def _source(centre: torch.Tensor, size: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, ...]:
    """(source x `[P, w]`, y `[P, h]` float32, bicubic `[P]`) of the UDP warp, as `warpAffine` computes them."""
    c, s = centre.float(), size.float()
    n = torch.tensor([width - 1, height - 1], dtype=torch.float32, device=c.device)
    m = n / s  # get_udp_warp_matrix in float32: scale, then scale * (-centre + size / 2)
    off = m * (-c + 0.5 * s)
    step = 1.0 / m.double()  # invertAffineTransform in float64 (no rotation), then float32
    start = (-step * off.double()).float()
    step = step.float()
    u = torch.arange(width, dtype=torch.float32, device=c.device)
    v = torch.arange(height, dtype=torch.float32, device=c.device)
    x, y = step[:, :1] * u + start[:, :1], step[:, 1:] * v + start[:, 1:]
    return x, y, m.min(1).values >= 1


def _weights(x: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(first tap `[P, m]` int64, float32 weights `[n, P, m]`) of source coordinates `x` for `n` taps."""
    x0 = x.floor()
    f = (x - x0).double()
    bilinear = n == 2  # noqa: PLR2004
    w = torch.stack([1 - f, f]) if bilinear else torch.stack([_cubic(f - (k - 1)) for k in range(n)])
    return x0.long() - (n // 2 - 1), w.float()


def udp_crop(  # noqa: PLR0913 - the crop and its sampler
    image: torch.Tensor,
    centre: torch.Tensor,
    size: torch.Tensor,
    height: int,
    width: int,
    *,
    gather: Callable[..., None] | None = None,
) -> torch.Tensor:
    """Crops `[P, 3, height, width]` in 0..255 (integers, float32) of `image` `[1, 3, H, W]` in [0, 1] (docstring).

    `gather(pixels, x0, wx, y0, wy, sel, out, (H, W))` replaces the tap loop (`pose_heatmap.udp_gather` signature).
    """
    ih, iw = image.shape[-2:]
    # coordinates and tap weights need float64, which MPS does not have: they are computed on the CPU there
    calc = torch.device("cpu") if image.device.type == "mps" else image.device
    xs, ys, cubic = _source(centre.to(calc), size.to(calc), height, width)
    pixels = (image[0] * 255).round_().flatten(1)  # [3, H * W]
    out = torch.empty(centre.shape[0], 3, height, width, device=image.device)
    for n in (2, 4):
        sel = (cubic if n == 4 else ~cubic).nonzero()[:, 0]  # noqa: PLR2004 - bicubic
        if not len(sel):
            continue
        x0, wx = (t.to(image.device) for t in _weights(xs[sel], n))
        y0, wy = (t.to(image.device) for t in _weights(ys[sel], n))
        sel = sel.to(image.device)
        if gather is not None:
            gather(pixels, x0.contiguous(), wx.contiguous(), y0.contiguous(), wy.contiguous(), sel, out, (ih, iw))
            continue
        acc = torch.zeros(3, len(sel), height, width, device=image.device)
        for ky in range(n):
            yy = y0 + ky
            row = (yy.clamp(0, ih - 1) * iw)[:, :, None]
            wrow = (wy[ky] * ((yy >= 0) & (yy < ih)))[:, :, None]  # pixels outside the image count as 0
            for kx in range(n):
                xx = x0 + kx
                w = wrow * (wx[kx] * ((xx >= 0) & (xx < iw)))[:, None, :]
                acc += pixels[:, row + xx.clamp(0, iw - 1)[:, None, :]] * w
        out[sel] = acc.transpose(0, 1).round_().clamp_(0, 255)
    return out


@functools.cache
def _gauss() -> tuple[float, ...]:
    """cv2.getGaussianKernel(11, 2.0, CV_32F): float64 weights, normalised, rounded to float32."""
    r, sigma = BLUR // 2, 0.3 * ((BLUR - 1) * 0.5 - 1) + 0.8
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return tuple(float(v) for v in (g / g.sum()).astype(np.float32))


_POINTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))  # (dx, dy) of the values DARK reads


def decode(hm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(crop coordinates `[P, K, 2]` x, y in heatmap pixels, scores `[P, K]`) of float32 heatmaps `[P, K, h, w]`."""
    p, k, h, w = hm.shape
    score, idx = hm.flatten(2).max(-1)
    x, y = idx % w, idx // w
    g = torch.tensor(_gauss(), device=hm.device)
    r = BLUR // 2
    b = F.conv2d(hm.reshape(p * k, 1, h, w), g.view(1, 1, 1, -1), padding=(0, r))  # rows, then columns (cv2)
    b = F.conv2d(b, g.view(1, 1, -1, 1), padding=(r, 0)).view(p, k, h * w)
    at = [(y + dy).clamp(0, h - 1) * w + (x + dx).clamp(0, w - 1) for dx, dy in _POINTS]  # edge-padded
    return refine(b.gather(-1, torch.stack(at, -1)), b.amax(-1), score, x, y)


def refine(
    near: torch.Tensor, peak: torch.Tensor, score: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """DARK-UDP's step from the blurred values `near` `[P, K, 7]` at `_POINTS` around the maximum `x`, `y`.

    `peak` `[P, K]` is the blurred map's maximum: the values are rescaled to the old maximum `score`, clipped, logged.
    """
    v = (near * (score / peak)[..., None]).clamp_(*CLIP).log_()
    i, xp, xm, yp, ym, pp, mm = v.unbind(-1)
    dx, dy = 0.5 * (xp - xm), 0.5 * (yp - ym)
    dxx, dyy = xp - 2 * i + xm, yp - 2 * i + ym
    dxy = 0.5 * (pp - xp - yp + i + i - xm - ym + mm)
    ox, oy = dark_step(dx, dy, dxx, dyy, dxy)
    return torch.stack([x - ox, y - oy], -1), score


def _load(ctx: Context) -> Sapiens2Pose:
    with torch.device("meta"):
        net = Sapiens2Pose(ctx.params)
    net.load_state_dict(ctx.state_dict(strip=""), strict=True, assign=True)
    return net.eval().requires_grad_(requires_grad=False)


class _Crops(TopDown):
    """The crops, the heatmap decoding and the people loop around a network's `forward` (`Portable`, `Mlx`)."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The crop grid, the normalisation constants, the flip order and the heatmap steps."""
        super().__init__(ctx)
        a: Params = ctx.params
        self.height, self.width = a.grid[0] * PATCH, a.grid[1] * PATCH
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)
        self.flip = torch.tensor(FLIP[ctx.variant.output_info["label_set"]], device=ctx.device)
        # heatmap steps across the crop (UDP: n - 1 between the first and the last pixel)
        self.steps = torch.tensor([self.width // STRIDE - 1, self.height // STRIDE - 1], device=ctx.device).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of normalised float32 crops."""
        raise NotImplementedError

    def heatmaps(self, crops: torch.Tensor) -> torch.Tensor:
        """float32 heatmaps of crops `[P, 3, h, w]` in 0..255 (flip test: averaged with the mirrored crop's)."""
        x = (crops - self.mean) / self.std
        hm = self.forward(x)
        if self.ctx.params.flip_test:
            hm = (hm + self.forward(x.flip(-1)).flip(-1).index_select(1, self.flip)) * 0.5
        return hm

    def regions(self, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop centres and sizes of the person boxes."""
        return crop_boxes(boxes, self.height, self.width)

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """UDP crops in 0..255 at the network size."""
        return udp_crop(image, centre, size, self.height, self.width)

    def decode(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`decode` of the heatmaps of crops `[P, 3, h, w]` in 0..255."""
        return decode(self.heatmaps(crops))

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """Heatmaps and decoding `CHUNK` people at a time, mapped back to the input."""
        parts = [self.decode(c) for c in crops.split(CHUNK)]
        coords, score = torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts])
        kp = coords / self.steps * size[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp, "keypoint_scores": score, "scores": score.mean(1)}


class Portable(_Crops):
    """Plain PyTorch (friendly): SDPA attention, float32, or fp16 / bf16 on CUDA; float32 crops and decoding."""

    def __init__(self, ctx: Context) -> None:
        """Weights on the device in the compute dtype (head channels-last), RoPE tables of the crop grid."""
        super().__init__(ctx)
        a: Params = ctx.params
        net = _load(ctx)
        periods = net.backbone.rope_embed.periods
        cl = torch.channels_last
        net.to(device=ctx.device, dtype=ctx.torch_dtype, memory_format=cl)  # ty: ignore[no-matching-overload]
        self.rope = rope_tables(periods.to(ctx.device), *a.grid)  # from the bf16 checkpoint buffer  # ty: ignore[invalid-argument-type]
        head = net.decode_head
        self.deconv = [m.weight.contiguous(memory_format=cl) for m in head.deconvs]
        self.convs = [(m.weight.contiguous(memory_format=cl), m.bias) for m in head.convs]
        self.pose_w = head.conv_pose.weight.contiguous(memory_format=cl)  # ty: ignore[call-non-callable, unresolved-attribute]
        self.net = net

    def _block(self, layer: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
        """One transformer block."""
        return layer(t, self.rope)

    def _norm_act(self, x: torch.Tensor) -> torch.Tensor:
        """The decoder's InstanceNorm + SiLU."""
        return inorm_silu_(x)

    def _deconv(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """The decoder's transposed convolution."""
        return F.conv_transpose2d(x, w, None, 2, 1)

    def _conv(self, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """A decoder 1 x 1 convolution."""
        return F.conv2d(x, w, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of normalised float32 crops (compute dtype inside)."""
        return self.logits(x).float().contiguous()

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """The head's heatmaps of normalised float32 crops in the compute dtype (channels-last)."""
        bb = self.net.backbone
        t = bb.patch_embed.projection(x.to(self.ctx.torch_dtype))
        b, c, gh, gw = t.shape
        t = torch.cat((torch.cat((bb.cls_token, bb.storage_tokens), 1).expand(b, -1, -1), t.flatten(2).mT), 1)
        for layer in bb.blocks:
            t = self._block(layer, t)
        f = bb.ln1(t)[:, -gh * gw :].reshape(b, gh, gw, c).permute(0, 3, 1, 2)
        del t
        for w in self.deconv:
            f = self._norm_act(self._deconv(f, w))
        for w, bias in self.convs:
            f = self._norm_act(self._conv(f, w, bias))
        return F.conv2d(f, self.pose_w, self.net.decode_head.conv_pose.bias)  # ty: ignore[no-matching-overload, unresolved-attribute]

    def module(self) -> torch.nn.Module:
        """The network: crops `[B, 3, h, w]` RGB in [0, 1] at the network size -> heatmaps `[B, K, h / 4, w / 4]`."""

        def fn(_net: Any, crops: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - the network
            return self.heatmaps(crops * 255)

        return Forward(self.net, fn)


class Kernels(Portable):
    """fp16 on CUDA: `kernels.sapiens2_ops`' fused blocks and decoder normalisation; `pose_heatmap` crops, decoding.

    The crops are bit-identical; the heatmaps are decoded from the head's fp16 output (no float32 copy), the blur in
    float32 FMA.
    """

    def __init__(self, ctx: Context) -> None:
        """Portable's network, with each block's q / k / v weights packed into one matrix."""
        super().__init__(ctx)
        self.fast = FastBlocks(ctx.device, self.net.backbone.blocks, self.rope, EXTRA_TOKENS, RMS_EPS)
        self.gauss = torch.tensor(_gauss(), device=ctx.device)
        self.heat = pose_heatmap.load(ctx.device)

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """`udp_crop` with the taps summed by `pose_heatmap.udp_gather` (bit-identical)."""
        return udp_crop(image, centre, size, self.height, self.width, gather=functools.partial(udp_gather, self.heat))

    def decode(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`decode` by `pose_heatmap.heatmap_decode` of the head's output."""
        flip = self.ctx.params.flip_test  # the float32 average of both passes, as portable
        hm = self.heatmaps(crops) if flip else self.logits((crops - self.mean) / self.std)
        if hm.shape[-1] > DECODE_MAX_WIDTH:
            return decode(hm.float().contiguous())
        score, idx, peak, near = heatmap_decode(self.heat, hm, self.gauss)
        w = hm.shape[-1]
        return refine(near, peak, score, idx % w, idx // w)

    def _block(self, layer: torch.nn.Module, t: torch.Tensor) -> torch.Tensor:
        return self.fast.block(layer, t)

    def _norm_act(self, x: torch.Tensor) -> torch.Tensor:
        return self.fast.norm_act(x, IN_EPS)

    def _deconv(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.fast.deconv(x, w)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float32 heatmaps of normalised crops."""
        return self._mlx(x).float().contiguous()


GRAPH_RUNNERS = {"portable_mlx": _GraphMlx}
