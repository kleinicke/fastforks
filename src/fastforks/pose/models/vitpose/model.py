"""ViTPose runners: person crops -> heatmaps -> DARK-refined keypoints in the image (HF `VitPoseImageProcessor`).

Per person box (`x0, y0, x1, y1`; the reference takes COCO `x, y, w, h`):

- crop: the box centre and size, the shorter side widened to the network's 3 : 4 aspect, x 1.25; the crop maps output
  pixel `(u, v)` to `centre - size / 2 + (u, v) * size / (out - 1)` (the unbiased warp of Huang et al.), bilinear,
  0 for points outside `[0, n - 1]` of the image (scipy `affine_transform`, order 1, constant mode: no blending at
  the border); then ImageNet normalisation
- decode: argmax per heatmap (score = its maximum), then DARK: the heatmap blurred with a Gaussian (sigma 0.8, radius
  5, scipy's half-sample `reflect` border), clipped to [0.001, 50], log, edge padded by 1; one Newton step from the
  argmax with central differences, at most 5 heatmap pixels per axis, the blur radius
  (`fastforks.shared.topdown.dark_step`: the reference's unbounded step throws flat / singular low-confidence peaks
  far away); mapped back with `centre - size / 2 + p * size / (heatmap - 1)`
- `scores`: the mean keypoint score (the reference gives none)

The reference marks keypoints whose heatmap maximum is <= 0 with -1 before the DARK step (and then reads neighbours of
another keypoint's heatmap); here they keep their argmax: the score says they were not found.
"""

from __future__ import annotations

import functools
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import OptionsError
from fastforks._core.half import cublas_gemms, fp16_accumulate
from fastforks._core.patch import override
from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks._core.sampling import grid_sample
from fastforks.pose._runner import BUCKETS, Forward, Runner, TunableTopDown, direct_capture, in_buckets
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.host_blocks import StreamedModuleList
from fastforks.shared.topdown import dark_step

from .net import Block, ViTPose, convert
from .params import CLIP, PADDING, PATCH, PATCH_PAD, RADIUS, SIGMA, UPSAMPLE, Arch, Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.pose._runner import Context

UPSAMPLE_OUT = 4  # fixed: architecture (heatmaps at 1/4 of the network input)
GELU = 5  # fixed: fused-GEMM epilogue code of the exact (erf) GELU (`fastforks._optimize.transformer`)
_MAPPED_CHECKPOINTS = frozenset(("vitpose-plus-large@1", "vitpose-plus-huge@1"))


def crop_boxes(boxes: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(centres `[P, 2]`, crop sizes `[P, 2]` w, h in pixels) of `x0, y0, x1, y1` boxes for a `height x width` net."""
    wh = boxes[:, 2:] - boxes[:, :2]
    centre = boxes[:, :2] + wh * 0.5
    aspect = width / height
    w, h = wh.unbind(1)
    w, h = torch.where(w > aspect * h, w, h * aspect), torch.where(w > aspect * h, w / aspect, h)
    return centre, torch.stack([w, h], 1) * PADDING


def crop(image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Crops `[P, 3, height, width]` of `image` `[1, 3, H, W]` (see the module docstring)."""
    ih, iw = image.shape[-2:]
    dev, dt = image.device, torch.float32
    u = torch.arange(width, device=dev, dtype=dt) / (width - 1)
    v = torch.arange(height, device=dev, dtype=dt) / (height - 1)
    x0 = centre - size * 0.5
    x = x0[:, 0, None] + u[None] * size[:, 0, None]  # [P, w] source pixel columns
    y = x0[:, 1, None] + v[None] * size[:, 1, None]  # [P, h]
    gx = (x * (2 / (iw - 1)) - 1)[:, None, :].expand(-1, height, -1)
    gy = (y * (2 / (ih - 1)) - 1)[:, :, None].expand(-1, -1, width)
    p = centre.shape[0]
    grid = torch.stack([gx, gy], -1).reshape(1, p * height, width, 2)  # all crops from the one image: no P copies
    out = grid_sample(image.float(), grid, align_corners=True, padding_mode="zeros")
    out = out.view(3, p, height, width).transpose(0, 1)
    inside = ((x >= 0) & (x <= iw - 1))[:, None, :] & ((y >= 0) & (y <= ih - 1))[:, :, None]
    return out * inside[:, None].to(out.dtype)


def _blurred_around(hm: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The 3 x 3 pixels `[P, K, 3, 3]` around `(x, y)` `[P, K]` of the blurred heatmaps `[P, K, h, w]` (decode).

    Scipy `gaussian_filter(sigma=SIGMA, radius=RADIUS)`, `reflect` (half-sample) border, rows first; a neighbour outside
    the map is the border pixel. Only the nine values DARK reads (`shared.topdown.host.blurred_around`).
    """
    h, w = hm.shape[-2:]
    t = torch.arange(-RADIUS, RADIUS + 1, device=hm.device)  # on the device: no copy in a graph
    k = torch.exp(-0.5 * (t.float() / SIGMA) ** 2)
    k = k / k.sum()
    step = torch.arange(-1, 2, device=hm.device)

    def taps(c: torch.Tensor, n: int) -> torch.Tensor:  # [P, K, 3, taps]: reflected source of each neighbour's taps
        i = (c[..., None] + step).clamp(0, n - 1)[..., None] + t
        return torch.where(i < 0, -i - 1, torch.where(i >= n, 2 * n - 1 - i, i))

    maps = torch.arange(x.numel(), device=hm.device).view(*x.shape, 1, 1, 1, 1) * (h * w)
    ys, xs = taps(y, h), taps(x, w)
    idx = maps + ys[..., None, None] * w + xs[:, :, None, None]  # [P, K, dy, ty, dx, tx]
    rows = (hm.flatten()[idx] * k).sum(-1)  # [P, K, dy, ty, dx]
    return (rows.transpose(-1, -2) * k).sum(-1)  # [P, K, dy, dx]


def decode(hm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(heatmap coordinates `[P, K, 2]` x, y after DARK, scores `[P, K]`) of float32 heatmaps `[P, K, h, w]`."""
    w = hm.shape[-1]
    score, idx = hm.flatten(2).max(-1)
    xi, yi = idx % w, idx // w
    lg = _blurred_around(hm, xi, yi).clamp(*CLIP).log()

    def at(dx: int, dy: int) -> torch.Tensor:
        return lg[:, :, dy + 1, dx + 1]

    i0 = at(0, 0)
    dx = 0.5 * (at(1, 0) - at(-1, 0))
    dy = 0.5 * (at(0, 1) - at(0, -1))
    dxx = at(1, 0) - 2 * i0 + at(-1, 0)
    dyy = at(0, 1) - 2 * i0 + at(0, -1)
    dxy = 0.5 * (at(1, 1) - at(1, 0) - at(0, 1) + 2 * i0 - at(-1, 0) - at(0, -1) + at(-1, -1))
    ox, oy = dark_step(dx, dy, dxx, dyy, dxy)
    coords = torch.stack([xi.float() - ox, yi.float() - oy], -1)
    return coords, score


class Portable(TunableTopDown):
    """Plain PyTorch: crops on the device, float16 network on CUDA, float32 decode."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network with the checkpoint (HF keys converted, BatchNorm folded) on the device."""
        super().__init__(ctx)
        a: Params = ctx.params
        if a.stream and ctx.device.type != "cuda":
            msg = "ViTPose stream=True requires CUDA for weight transfers"
            raise OptionsError(msg)
        assign = (
            ctx.device.type == "cuda"
            and not a.stream
            and ctx.variant.ref in _MAPPED_CHECKPOINTS
            and ctx.user_weights is None
            and ctx.user_state is None
        )
        with torch.device("meta") if assign else nullcontext():
            net = ViTPose(a)
        # Resident (assign): each tensor goes to the device in the inference dtype before packing (no host copy).
        put = (lambda t: t.to(ctx.device, ctx.torch_dtype)) if assign else None
        sd = convert(ctx.state_dict(strip=""), a, put)
        if assign:
            load_strict(net, sd, f"{ctx.variant.ref} checkpoint", assign=True, dtype=ctx.torch_dtype)
        else:
            net.load_state_dict(sd)
        del sd
        if a.stream:
            net.eval().to(ctx.torch_dtype)
            if ctx.mode == "kernels":
                for block in net.blocks:
                    override(block, _staged_kernel_block)
            net.blocks = StreamedModuleList(net.blocks, ctx.device)  # ty: ignore[invalid-assignment]
        self.net = net.eval().to(ctx.device, ctx.torch_dtype)
        self.mean = torch.tensor(IMAGENET_MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=ctx.device).view(1, 3, 1, 1)

    def heatmaps(self, crops: torch.Tensor) -> torch.Tensor:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of crops `[P, 3, h, w]` in [0, 1]."""
        x = ((crops - self.mean) / self.std).to(self.ctx.torch_dtype)
        return self.net(x).float()

    def regions(self, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop centres and sizes of the person boxes."""
        return crop_boxes(boxes, self.ctx.params.height, self.ctx.params.width)

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """Crops in [0, 1] at the network size."""
        return crop(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def _forward_crop(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return decode(self.heatmaps(crops))

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """DARK heatmap decoding, mapped back to the input."""
        coords, score = self._forward_crop(crops) if self.ctx.params.stream else self._net(crops)
        h, w = self.ctx.params.height // UPSAMPLE_OUT, self.ctx.params.width // UPSAMPLE_OUT
        scale = torch.stack([size[:, 0] / (w - 1), size[:, 1] / (h - 1)], 1)  # no host copy
        kp = coords * scale[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp, "keypoint_scores": score, "scores": score.mean(1)}

    def module(self) -> torch.nn.Module:
        """The network: crops `[B, 3, h, w]` RGB in [0, 1] at the network size -> heatmaps `[B, K, h / 4, w / 4]`."""
        if self.ctx.params.stream:
            msg = "Export requires resident weights; reload with stream=False"
            raise NotImplementedError(msg)

        def fn(_net: Any, crops: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - the wrapped network
            return self.heatmaps(crops)

        return Forward(self.net, fn)


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _shifted_upsample(n: int, device: torch.device) -> torch.Tensor:
    """`[3, n * UPSAMPLE, n]`: the 1-D bilinear upsample (align_corners False) as a matrix, its rows shifted by tap - 1.

    Rows outside the map are zero: the 3 x 3 conv's zero padding of the upsampled map.
    """
    eye = torch.eye(n, device=device)[None]
    u = F.interpolate(eye, scale_factor=UPSAMPLE, mode="linear", align_corners=False)[0].t()
    z = F.pad(u, (0, 0, 1, 1))
    return torch.stack([z[t : t + n * UPSAMPLE] for t in range(3)])


def _simple_head(
    f: torch.Tensor, w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """The simple decoder (ReLU, 4x bilinear upsample, 3 x 3 conv) of a channels-last `[P, C, gh, gw]` map, float32.

    Both the upsample and the conv are linear, so the conv's 9 taps run first as one 1 x 1 GEMM on the coarse grid
    (`w`: `[C, K * 9]`) and the upsample + tap shift + zero padding contract as `a` (rows `[3, 4 gh, gh]`) and `b`
    (columns `[3, 4 gw, gw]`). Orin Nano, 15 crops of ViT-B: 0.9 ms vs 16.7 ms (the NHWC upsample alone: 13 ms).
    """
    p, _, gh, gw = f.shape
    k = bias.shape[1]
    y = (f.permute(0, 2, 3, 1).relu() @ w).float().view(p, gh, gw, k, 3, 3)
    z = torch.einsum("phwkyx,xjw->pkyhj", y, b)
    return torch.einsum("pkyhj,yih->pkij", z, a) + bias


def _block(
    b: Block, w: tuple[torch.Tensor, ...], x: torch.Tensor, attn: Callable[..., torch.Tensor] | None = None
) -> torch.Tensor:
    """`Block.forward` with the token GEMMs fused with their bias / GELU / residual epilogues (fvm_conv).

    `w`: the qkv, proj, fc1, fc2 weights as `_w4` filters. `attn`: the attention of `[B, H, N, d]` q, k, v (SDPA).
    """
    from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    bsz, n, c = x.shape
    h = b.heads
    y = b.norm1(x)  # `torch_ln` when the card lists it
    w_qkv, w_proj, w_fc1, w_fc2 = w
    q, k, v = lin(y, w_qkv, b.qkv.bias).view(bsz, n, 3, h, c // h).permute(2, 0, 3, 1, 4).unbind(0)
    o = (attn or F.scaled_dot_product_attention)(q, k, v).transpose(1, 2).reshape(bsz, n, c)
    x = lin(o, w_proj, b.proj.bias, res=x)
    y = lin(b.norm2(x), w_fc1, b.fc1.bias, act=GELU)
    return lin(y, w_fc2, b.fc2.bias, res=x)


def _staged_kernel_block(block: Block, x: torch.Tensor) -> torch.Tensor:
    # Each packed weight is contiguous FP16. These 1x1 filters share its storage.
    filters = tuple(_w4(layer.weight) for layer in (block.qkv, block.proj, block.fc1, block.fc2))
    return _block(block, filters, x)


class Kernels(Portable):
    """Our kernels: fused fp16 GEMMs, flash attention, a CUDA graph per crop batch size.

    fvm_conv token GEMMs with bias / GELU / residual epilogues (fp16 accumulation; option `fp32_accumulate`: cuBLAS
    with fp32), flash attention, the cuDNN fp16 channels-last decoder; network + heatmap decoding replay from a CUDA
    graph per crop batch size (`in_buckets`). Cropping and the mapping to the image run eagerly (one launch each).
    """

    def __init__(self, ctx: Context) -> None:
        """The portable network in fp16 with the fused-GEMM filters attached; the graph cache."""
        super().__init__(ctx)
        self.blocks = [] if ctx.params.stream else [b for b in self.net.blocks if isinstance(b, Block)]
        self.w4 = [tuple(_w4(getattr(b, n).weight) for n in ("qkv", "proj", "fc1", "fc2")) for b in self.blocks]
        pw = self.net.patch.weight.detach()
        self.patch_w = F.pad(pw, (0, 0, 0, 0, 0, 1)).contiguous(memory_format=torch.channels_last)  # C 3 -> 4
        self.net.head.to(memory_format=torch.channels_last)
        self.gemm = cublas_gemms if ctx.params.fp32_accumulate else fp16_accumulate
        libs = () if ctx.params.stream or ctx.params.fp32_accumulate else ctx.card.kernel_libs_on(ctx.device)
        self.attn = None
        b0 = self.blocks[0] if self.blocks else None
        if "flash_hacc" in libs and b0 is not None:  # fp16-accumulate P V on its native head dims (padded 32: slower)
            from fastforks.kernels import flash_hacc  # noqa: PLC0415 - kernels only

            if b0.qkv.in_features // b0.heads in flash_hacc.NATIVE_DIMS:
                flash_hacc.load(ctx.device)
                self.attn = functools.partial(flash_hacc.attention, tiles=1)
        self.deconvs = []
        after = 1
        head = self.net.head
        if isinstance(head[0], torch.nn.ConvTranspose2d) and "cudnn_hacc" in libs:
            from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

            for layer in (head[0], head[2]):
                if (
                    not isinstance(layer, torch.nn.ConvTranspose2d)
                    or layer.bias is None
                    or isinstance(layer.padding, str)
                ):
                    msg = "ViTPose classic decoder needs two biased deconvolutions with numeric padding"
                    raise ValueError(msg)
                self.deconvs.append((layer.weight, layer.bias[:, None, None], layer.padding, layer.stride))
            cudnn_hacc.load(ctx.device)
            after = cudnn_hacc.capture_after()
        self.simple: tuple[torch.Tensor, ...] | None = None
        if not self.deconvs and isinstance(head[1], torch.nn.Upsample):  # `_simple_head`
            conv, dev = head[2], ctx.device
            if not isinstance(conv, torch.nn.Conv2d) or conv.bias is None:
                msg = "ViTPose simple decoder needs a biased output convolution"
                raise ValueError(msg)
            w9 = conv.weight.detach().half().permute(0, 2, 3, 1).reshape(conv.out_channels * 9, -1)
            a, b = _shifted_upsample(self.net.gh, dev), _shifted_upsample(self.net.gw, dev)
            self.simple = (w9.t().contiguous(), a, b, conv.bias.detach().float().view(1, -1, 1, 1))
        self.graphs = SmallShapeGraphs(
            self._decoded,
            pixels=BUCKETS[-1] * ctx.params.height * ctx.params.width,
            enabled=not ctx.params.stream,
            capture_after=after,
            capture_warmup=not direct_capture(ctx),
        )

    def _tokens(self, crops: torch.Tensor) -> torch.Tensor:
        """`ViTPose.tokens` of the normalized crops: the patch conv on a zero 4th channel, channels-last.

        cuDNN runs the C = 3 conv at half that speed (16 crops: 358 / 275 us NCHW / NHWC vs 183 us, fp32 accumulate).
        """
        p, _, h, w = crops.shape
        x = crops.new_empty((p, h, w, 4), dtype=torch.half).permute(0, 3, 1, 2)
        x[:, 3].zero_()
        x[:, :3] = (crops - self.mean) / self.std
        net = self.net
        return F.conv2d(x, self.patch_w, net.patch.bias, PATCH, PATCH_PAD).flatten(2).transpose(1, 2) + net.pos

    def _head(self, f: torch.Tensor) -> torch.Tensor:
        """The decoder on `cudnn_hacc` deconvolutions (+ bias, ReLU) when on, else the module's."""
        if self.simple is not None:
            return _simple_head(f, *self.simple)
        if not self.deconvs:
            return self.net.head(f)
        from fastforks.kernels.cudnn_hacc import deconv_half_acc  # noqa: PLC0415 - kernels only

        for weight, bias, padding, stride in self.deconvs:
            f = deconv_half_acc(f, weight, padding, stride).add_(bias).relu_()
        return self.net.head[4](f)

    def _decoded(self, crops: torch.Tensor) -> torch.Tensor:
        """`[P, K, 3]` float32 (x, y in heatmap pixels after DARK, score) of crops in [0, 1] at the network size."""
        with self.gemm():
            if self.ctx.params.stream:
                t = self.net.tokens(((crops - self.mean) / self.std).half())
                for block in self.net.blocks:
                    t = block(t)
            else:
                t = self._tokens(crops)
                for b, w in zip(self.blocks, self.w4, strict=True):
                    t = _block(b, w, t, self.attn)
            hm = self._head(self.net.feature_map(t).contiguous(memory_format=torch.channels_last)).float()
        coords, score = decode(hm)
        return torch.cat([coords, score[..., None]], -1)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self.graphs.release()

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """The graphed network and decoding per crop batch size, mapped back to the input."""
        a: Params = self.ctx.params
        out = in_buckets(self.graphs, crops)
        h, w = a.height // UPSAMPLE_OUT, a.width // UPSAMPLE_OUT
        scale = torch.stack([size[:, 0] / (w - 1), size[:, 1] / (h - 1)], 1)  # no host copy
        kp = out[..., :2] * scale[:, None] + (centre - size * 0.5)[:, None]
        score = out[..., 2]
        return {"keypoints": kp, "keypoint_scores": score, "scores": score.mean(1)}


class MetalKernels(Portable):
    """Apple MPS: the portable network with its memory-bound parts as PyTorch GEMMs + Metal kernels (`pose_metal`).

    - patch embedding: the 16 x 16 stride-16 convolution as a reshape + GEMM (MPS's strided convolution is ~4x slower);
    - classic decoder: each transposed convolution as one GEMM of the tokens (channels last) + a Metal overlap-add
      with bias and ReLU (`deconv4s2_relu`), the 1 x 1 convolution as a GEMM; the simple decoder runs as portable;
    - DARK decoding: one Metal kernel (argmax, the blur at the 3 x 3 neighbourhood only, the Newton step).

    Same math as portable (float32 decode; fp16 GEMMs accumulate in float32 on MPS).
    """

    module = Runner.module  # the Metal kernels are not exportable

    def __init__(self, ctx: Context) -> None:
        """The portable network; the GEMM forms of its convolutions; the Metal library."""
        super().__init__(ctx)
        from fastforks.kernels import pose_metal  # noqa: PLC0415 - needs the kernel library

        self.lib = pose_metal.load(ctx.device)
        net = self.net
        self.patch_w = net.patch.weight.reshape(net.patch.weight.shape[0], -1)  # [C, 3 * 16 * 16]: (c, ky, kx)
        self.deconvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        if ctx.params.decoder == "classic":
            layers = [m for m in net.head.modules() if isinstance(m, torch.nn.ConvTranspose2d | torch.nn.Conv2d)]
            w, b = [m.weight for m in layers], [cast("torch.Tensor", m.bias) for m in layers]  # all with biases
            for i in range(2):  # the transposed convolutions: [in, out, 4, 4] -> [in, (ky, kx, out)]
                self.deconvs.append((w[i].permute(0, 2, 3, 1).reshape(w[i].shape[0], -1).contiguous(), b[i]))
            self.final = w[2][:, :, 0, 0], b[2]  # the 1 x 1 convolution

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        """`ViTPose.tokens` with the patch convolution as reshape + GEMM (its padding: the zero rows / columns)."""
        net, b = self.net, x.shape[0]
        gh, gw = net.gh, net.gw
        x = F.pad(x, (PATCH_PAD,) * 4)[..., : gh * PATCH, : gw * PATCH]
        p = x.reshape(b, 3, gh, PATCH, gw, PATCH).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, -1)
        return F.linear(p, self.patch_w, net.patch.bias) + net.pos

    def _decoded(self, crops: torch.Tensor) -> torch.Tensor:
        """`[P, K, 3]` float32 (x, y in heatmap pixels after DARK, score) of crops in [0, 1] at the network size."""
        from fastforks.kernels import pose_metal  # noqa: PLC0415 - loaded in __init__

        net = self.net
        t = self._tokens(((crops - self.mean) / self.std).to(self.ctx.torch_dtype))
        for blk in net.blocks:
            t = blk(t)
        k = self.ctx.params.keypoints
        if not self.deconvs:  # the simple decoder: bilinear upsampling + 3 x 3 convolution, as portable
            hm = net.head(net.feature_map(t)).float()
            return pose_metal.dark_decode(self.lib, hm, k, channels_last=False, sigma=SIGMA, radius=RADIUS, clip=CLIP)
        t, h, w = net.norm(t), net.gh, net.gw
        for wt, bias in self.deconvs:
            t = pose_metal.deconv4s2_relu(self.lib, t @ wt, bias, h, w)  # [P, 2h * 2w, 256]
            h, w = 2 * h, 2 * w
        hm = F.linear(t, *self.final).float().view(-1, h, w, k)
        return pose_metal.dark_decode(self.lib, hm, k, channels_last=True, sigma=SIGMA, radius=RADIUS, clip=CLIP)

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """The network and DARK decoding with the Metal kernels, mapped back to the input."""
        a: Params = self.ctx.params
        out = self._decoded(crops)
        h, w = a.height // UPSAMPLE_OUT, a.width // UPSAMPLE_OUT
        scale = torch.stack([size[:, 0] / (w - 1), size[:, 1] / (h - 1)], 1)  # no host copy
        kp = out[..., :2] * scale[:, None] + (centre - size * 0.5)[:, None]
        score = out[..., 2]
        return {"keypoints": kp, "keypoint_scores": score, "scores": score.mean(1)}


def _skeleton(a: Arch) -> ViTPose:
    """The network of `a` without weights."""
    return ViTPose(a)


def _network(ctx: Context) -> ViTPose:
    """The network with the checkpoint (HF keys converted, BatchNorm folded): float32, CPU."""
    net = ViTPose(ctx.params)
    net.load_state_dict(convert(ctx.state_dict(strip=""), ctx.params))
    return net.eval()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
