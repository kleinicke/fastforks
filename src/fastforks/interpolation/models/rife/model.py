"""RIFE runners: Practical-RIFE's `IFNet_HDv3` (releases 4.25 / 4.26) and its `inference` call.

As upstream `RIFE_HDv3.Model.inference`: the two frames in `[0, 1]` are concatenated, five IFBlocks refine the
bidirectional flow and the fusion mask from 1/16 (lite: 1/32) to full resolution (`scale` 1), and the frame is the
mask-weighted blend of both frames warped to the time. Upstream's `inference_video.py` pads to a multiple of 128 with
zeros at the right and bottom; the card's `[io] pad` does the same.

`_interpolate` is `IFNet.forward` reordered, not changed: an IFBlock only reads its input bilinearly downscaled by an
even `s`, i.e. the mean of the 2 x 2 pixels around each output pixel. So the warps and the upsampled mask / features
are evaluated at those pixels only (full resolution only for the last two blocks), each side's image and features are
warped by one `grid_sample`, and the flow is accumulated in float32. The kernels backend does all of that between two
blocks in one launch (`_interpolate_fused`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.patch import override
from fastforks._core.preprocess import Crop, pad_widths
from fastforks._core.sampling import grid_sample
from fastforks._optimize.conv_ops import LEAKY, deconv_weight
from fastforks.interpolation._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, ema_warp
from fastforks.shared.cuda_graphs import plan_graphs

from .net import IFNet
from .net.IFNet_HDv3 import ResConv
from .params import Params

if TYPE_CHECKING:
    from fastforks.interpolation._runner import Context

_TRAINING_ONLY = ("teacher.", "caltime.")  # in the checkpoints, unused at inference (upstream loads with strict=False)


def _points(n: int, s: int, device: torch.device) -> torch.Tensor:
    """Pixel indices (of `n`) a bilinear 1/`s` downscale reads: 2 per output pixel (all `n` for `s` <= 2)."""
    if s == 1:
        return torch.arange(n, device=device, dtype=torch.float32)
    i = torch.arange(n // s, device=device, dtype=torch.float32)[:, None] * s + (s // 2 - 1)
    return (i + torch.arange(2, device=device)).flatten()


def _at_points(x: torch.Tensor, s: int) -> torch.Tensor:
    """Full-resolution `x` `[B, C, H, W]` at the `_points` rows and columns: `[B, C, 2H/s, 2W/s]` (`x` for `s` <= 2)."""
    if s <= 2:  # noqa: PLR2004 - every pixel
        return x
    b, c, h, w = x.shape
    k = s // 2 - 1
    return x.view(b, c, h // s, s, w // s, s)[:, :, :, k : k + 2, :, k : k + 2].reshape(b, c, 2 * h // s, 2 * w // s)


def _pool(x: torch.Tensor, s: int) -> torch.Tensor:
    """The 1/`s` bilinear downscale of the full-resolution field sampled at the `_points` (the same 2 x 2 means)."""
    return x if s == 1 else F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)


def _units(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Pixels per `grid_sample` unit (x, y) of an `h` x `w` image (upstream `warp`'s flow scale)."""
    # filled on the device: `d[0] = x` copies a CPU scalar, which a CUDA graph capture rejects
    d = torch.empty(2, device=device)
    d[0].fill_((w - 1.0) / 2.0)
    d[1].fill_((h - 1.0) / 2.0)
    return d


def _warp(src: torch.Tensor, flow: torch.Tensor, base: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Upstream `warp` of both sides `[2B, C, H, W]` (side-major) by their flows `[B, 4, h, w]` at `base` (`_units` d).

    One `grid_sample` (bilinear, border, align_corners) -> `[2B, C, h, w]`.
    """
    b, _, fh, fw = flow.shape
    fp = flow.view(b, 2, 2, fh, fw).transpose(0, 1).reshape(2 * b, 2, fh, fw).permute(0, 2, 3, 1)
    return grid_sample(src, torch.addcdiv(base, fp, d), mode="bilinear", padding_mode="border", align_corners=True)


def _upsampled(x: torch.Tensor, s: int, grid: torch.Tensor | None, size: tuple[int, int]) -> torch.Tensor:
    """`x` bilinearly upsampled to `size` (upstream `IFBlock`'s output resize) at the sampled pixels."""
    if s <= 2 or grid is None:  # noqa: PLR2004 - every pixel: the resize itself
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    g = grid.expand(x.shape[0], -1, -1, -1)
    return grid_sample(
        x.float(), g, mode="bilinear", padding_mode="border", align_corners=False
    )  # border = the resize's edge clamp


def _sources(net: IFNet, x: torch.Tensor) -> torch.Tensor:
    """Both sides' image + features (`net.encode`, per image as upstream: faster than batched), side-major, float32."""
    b, _, h, w = x.shape
    f0 = net.encode(x[:, :3])
    src = torch.empty(2 * b, 3 + f0.shape[1], h, w, device=x.device)
    src.view(2, b, *src.shape[1:])[:, :, :3].copy_(x[:, :6].unflatten(1, (2, 3)).transpose(0, 1))
    src[:b, 3:].copy_(f0)
    del f0
    src[b:, 3:].copy_(net.encode(x[:, 3:6]))
    return src


Grids = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]  # warp grid, upsample grid (s > 2), pixel units
GridCache = dict[int, Grids]  # scale -> grids, for one resolution and stream


def _mesh(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)


def _grids(h: int, w: int, s: int, device: torch.device, cache: GridCache | None) -> Grids:
    """The warp and resize grids at the pixels a block of scale `s` reads."""
    if cache is not None and s in cache:
        return cache[s]
    x = torch.linspace(-1.0, 1.0, w, device=device)
    y = torch.linspace(-1.0, 1.0, h, device=device)
    resize = None
    if s > 2:  # noqa: PLR2004 - scales 1 and 2 read every pixel
        px, py = _points(w, s, device), _points(h, s, device)
        x, y = x[px.long()], y[py.long()]
        resize = _mesh((px + 0.5) * (2 / w) - 1, (py + 0.5) * (2 / h) - 1)
    grids = (_mesh(x, y), resize, _units(h, w, device))
    if cache is not None:
        cache[s] = grids
    return grids


def _interpolate(  # noqa: PLR0913 - upstream's forward, one loop over the blocks
    net: IFNet,
    x: torch.Tensor,
    timestep: float | torch.Tensor,
    scales: list[int],
    *,
    channels_last: bool = False,
    cache: GridCache | None = None,
    sources: torch.Tensor | None = None,
) -> torch.Tensor:
    """`IFNet.forward(x, timestep, scales)[2][-1]` (fastmode, no ensemble), evaluated where the blocks read it.

    `cache` keeps the shape-only grids between calls (eager only: not while exporting or capturing a CUDA graph).
    """
    dtype, dev = x.dtype, x.device
    b, _, h, w = x.shape
    if torch.compiler.is_exporting():  # no fake tensors in the cache
        cache = None
    src = _sources(net, x) if sources is None else sources  # both sides' image + features, side-major, float32
    nf = src.shape[1] - 3
    flow = tmp = None
    prev = 1
    blocks = [net.block0, net.block1, net.block2, net.block3, net.block4]
    full = _grids(h, w, 1, dev, cache)  # reused by the last blocks and the final RGB warp
    for block, s in zip(blocks, scales, strict=True):
        hs, ws = h // s, w // s
        if flow is None:  # no warp or previous prediction for the first block
            warped, up_grid = src, None
        else:
            grid, up_grid, units = full if s <= 2 else _grids(h, w, s, dev, cache)  # noqa: PLR2004
            warped = _warp(src, _at_points(flow, s), grid, units)
        side = _pool(_at_points(warped, s) if flow is None else warped, s).view(2, b, 3 + nf, hs, ws).transpose(0, 1)
        extra = 0 if tmp is None else tmp.shape[1]  # mask + features (9), flow (4)
        inp = torch.empty(b, 7 + 2 * nf + extra, hs, ws, device=dev, dtype=dtype)  # the block input, cast once
        inp[:, :6].view(b, 2, 3, hs, ws).copy_(side[:, :, :3])  # image 1, image 2
        inp[:, 6 : 6 + 2 * nf].view(b, 2, nf, hs, ws).copy_(side[:, :, 3:])  # features 1, features 2
        del side, warped
        c = 6 + 2 * nf
        if isinstance(timestep, torch.Tensor):
            inp[:, c : c + 1].copy_(timestep.expand(b, 1, hs, ws))
        else:
            inp[:, c : c + 1].fill_(timestep)
        if tmp is not None and flow is not None:  # mask and features of the last block, its flow (block scale units)
            inp[:, c + 1 : c + extra - 3].copy_(_pool(_upsampled(tmp[:, 4:], s, up_grid, (h, w)), s))
            # At full resolution the pooled tensor aliases flow. Skip the in-place division by one.
            inp[:, c + extra - 3 :].copy_(flow if s == 1 else _pool(_at_points(flow, s), s).div_(s))
        # Release the full-resolution inputs once the strided stem has consumed them.
        block_input = block.conv0(inp.contiguous(memory_format=torch.channels_last) if channels_last else inp)
        del inp
        block_input = block.convblock(block_input)
        tmp = block.lastconv(block_input)
        del block_input
        # The final add into float32 flow promotes its other operand. Avoid a full-frame float32 copy.
        up = tmp[:, :4] if s == 1 and flow is not None else tmp[:, :4].float()
        if s > 1:
            up = F.interpolate(up, scale_factor=s, mode="bilinear", align_corners=False)
        flow = (up * s).contiguous() if flow is None else flow.add_(up, alpha=s)
        del up
        prev = s
    if tmp is None or flow is None:
        msg = "RIFE needs at least one block scale"
        raise ValueError(msg)
    return _blend(src, flow, tmp[:, 4:5].float(), prev, full).to(dtype)


def _blend(src: torch.Tensor, flow: torch.Tensor, mask: torch.Tensor, scale: int, full: Grids) -> torch.Tensor:
    """Warp only the RGB channels for the final full-resolution blend."""
    if scale > 1:
        mask = F.interpolate(mask, scale_factor=scale, mode="bilinear", align_corners=False)
    grid, _, units = full
    warped = _warp(src[:, :3], flow, grid, units)
    first, second = warped.chunk(2)
    return torch.lerp(second, first, torch.sigmoid(mask))


def _scales(p: Params) -> tuple[int, ...]:
    """The blocks' downscale factors: upstream's `scale_list` divided by its `scale`."""
    return tuple(round(s / p.flow_scale) for s in p.scales)


def _net(ctx: Context) -> IFNet:
    """Upstream's network with the variant's checkpoint (float32, CPU)."""
    net = IFNet(c4=ctx.params.c4)
    sd = {k: v for k, v in ctx.state_dict().items() if not k.startswith(_TRAINING_ONLY)}
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net


class Portable(Runner):
    """Plain PyTorch in the card's dtype (the whole network; the warps sample in float32)."""

    dtypes = ("float32", "float16")
    Params = Params
    compiled_methods = ("__call__", "frames")
    batch = None
    # pixels (pairs x H x W) per network call: the eager call is launch bound at small sizes (RTX 5060 Ti, Windows,
    # fp16, 8 pairs 480 x 640: 9.6 -> 3.8 ms per pair, 4 a call), not from 720p on (11.8 ms either way, 2.2 GB)
    batch_pixels = 1_300_000
    channels_last = False  # the blocks' input layout
    # cuDNN's default transposed convs accumulate with atomics, and the warps amplify the last bits: two calls on the
    # same 720 x 1280 pair differed by up to 0.009 (smooth frames; 0.95 on noise). Deterministic costs ~3 % there.
    deterministic_cudnn = True

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        if ctx.device.type == "cuda":
            # residual scales folded into their convs (in float32, before the cast): one launch fewer per ResConv,
            # 40 per frame; the eager call is launch bound (RTX 5060 Ti, Windows, fp16 384 x 384: 10.0 -> 9.3 ms)
            _fold_res_convs(self.net)
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype))
        if ctx.device.type == "cuda" and ctx.dtype == "float16":
            # channels-last blocks and weights: cuDNN otherwise converts NCHW <-> NHWC around each fp16 conv (~120
            # extra kernels per call). RTX 5060 Ti 384 x 384 11.0 -> 10.0 ms, 720p 14.1 -> 12.2, 1080p 27.4 -> 25.1
            # (82 dB from NCHW, less memory); float32 is slower and larger channels-last, so it stays NCHW
            self.channels_last = True
            self.net.to(memory_format=torch.channels_last)
        self._grids: tuple[tuple, GridCache] | None = None

    def _grid_cache(self, x: torch.Tensor) -> GridCache | None:
        """Keep one pair of frame dimensions on the producing stream. Graphs own their coordinates."""
        if torch.compiler.is_compiling() or torch.jit.is_tracing():
            return None
        h, w = x.shape[-2:]
        stream = 0
        if x.is_cuda:
            with torch.cuda.device(x.device):
                if torch.cuda.is_current_stream_capturing():
                    return None
                stream = torch.cuda.current_stream(x.device).cuda_stream
        key = (h, w, x.device, stream, torch.get_default_dtype())
        entry = self._grids
        if entry is None or entry[0] != key:
            entry = (key, {})
            self._grids = entry
        return entry[1]

    def _forward(
        self, x: torch.Tensor, timestep: float | torch.Tensor, sources: torch.Tensor | None = None
    ) -> torch.Tensor:
        return _interpolate(
            self.net,
            x,
            timestep,
            list(_scales(self.ctx.params)),
            channels_last=self.channels_last,
            cache=self._grid_cache(x),
            sources=sources,
        )

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, timestep: float) -> dict[str, torch.Tensor]:
        """The frame at `timestep` of a padded batch."""
        dtype = getattr(torch, self.ctx.dtype)
        return {"frame": self._forward(torch.cat((image1, image2), 1).to(dtype), timestep)}

    def frames(self, image1: torch.Tensor, image2: torch.Tensor, timesteps: tuple[float, ...]) -> list[torch.Tensor]:
        """Encode the pair once, then estimate and blend the flow for each time."""
        x = torch.cat((image1, image2), 1).to(getattr(torch, self.ctx.dtype))
        src = _sources(self.net, x)
        return [self._forward(x, t, src) for t in timesteps]

    def module(self) -> torch.nn.Module:
        """The network; returns the middle frame (time 0.5)."""
        scales, dtype = list(_scales(self.ctx.params)), getattr(torch, self.ctx.dtype)
        return Forward(
            self.net,
            lambda net, image1, image2: _interpolate(net, torch.cat((image1, image2), 1).to(dtype), 0.5, scales),
        )


def _res_conv(m: ResConv, x: torch.Tensor) -> torch.Tensor:
    return m.relu(m.conv(x) + x)  # beta folded into the conv


def _leaky_res(m: ResConv, x: torch.Tensor) -> torch.Tensor:
    return cudnn_hacc.module_conv(m.conv, x, res=x, act=LEAKY)  # beta folded into the conv


def _parity_weight(w: torch.Tensor) -> torch.Tensor:
    """The `[4K, C, 2, 2]` conv weight of a `[C, K, 4, 4]` stride-2 padding-1 transposed conv.

    Output channel `(2a + b) K + o` of that conv (padding 1) at `(i + a, j + b)` is the transposed conv's at
    `(2i + a, 2j + b)`.
    """
    odd_rows_first = deconv_weight(w, (2, 2))
    return odd_rows_first.unflatten(0, (4, -1)).flip(0).flatten(0, 1).contiguous(memory_format=torch.channels_last)


def _last_parity(m: torch.nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """IFBlock `lastconv` up to its transposed conv's four phases, for `ema_warp.flow_prediction` / `flow_blend`."""
    conv: Any = m[0]
    return cudnn_hacc.conv_half_acc(x, conv.weight, conv.parity_bias, (1, 1), (1, 1))


def _encode_into(head: Any, x: torch.Tensor, out: torch.Tensor) -> None:  # noqa: ANN401 - a `Head`
    """`out[:, 3:7].copy_(head(x))`, the other channels zero (`Kernels` pads the last weight)."""
    x = head.relu(head.cnn0(x))
    for conv in (head.cnn1, head.cnn2):
        x = cudnn_hacc.module_conv(conv, x, act=LEAKY)
    head.cnn3._deconv(x, head.cnn3.bias, out=out)  # noqa: SLF001 - `cudnn_hacc.fuse_deconv`


# Lane of `ema_warp.flow_input` that holds each input channel of an IFBlock: images, features (first, second frame of
# each), time, mask, features, flow.
_LANES = (0, 1, 2, 8, 9, 10, 3, 4, 5, 6, 11, 12, 13, 14, 7, 15, *range(16, 28))


def _to_lanes(conv: torch.nn.Conv2d) -> None:
    """Reorder an IFBlock's first conv to the lanes of `ema_warp.flow_input`, zero weights for the empty ones."""
    k, c = conv.weight.shape[:2]
    conv.in_channels = 16 if c <= 16 else 32  # noqa: PLR2004 - the first block has no prediction before it
    w = conv.weight.new_zeros(k, conv.in_channels, *conv.kernel_size)
    w[:, _LANES[:c]] = conv.weight.data
    conv.weight.data = w.contiguous(memory_format=torch.channels_last)


def _frames(net: IFNet, x: torch.Tensor) -> torch.Tensor:
    """Both sides' image + features (`_sources`) as `ema_warp.flow_input` reads them: float16 `[2B, 8, H, W]`."""
    b, _, h, w = x.shape
    src = torch.empty((2 * b, 8, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    for side, image in enumerate(x.split(3, 1)):
        dest = src[side * b : (side + 1) * b]
        _encode_into(net.encode, image, dest)
        dest[:, :3].copy_(image)
    return src


def _interpolate_fused(net: IFNet, src: torch.Tensor, timestep: torch.Tensor, scales: tuple[int, ...]) -> torch.Tensor:
    """`_interpolate` with everything between two blocks in one kernel (`ema_warp.flow_input`, `flow_blend`).

    No flow field is stored: the kernels sum the earlier blocks' predictions at the pixels they read.
    """
    blocks = (net.block0, net.block1, net.block2, net.block3, net.block4)
    predictions: list[ema_warp.Prediction] = []
    for block, s in zip(blocks[:-1], scales[:-1], strict=True):
        z = block.lastconv(block.convblock(block.conv0(ema_warp.flow_input(src, timestep, predictions, s))))
        predictions.append((ema_warp.flow_prediction(z), s))
    x = ema_warp.flow_input(src, timestep, predictions, scales[-1])
    z = net.block4.lastconv(net.block4.convblock(net.block4.conv0(x)))
    if scales[-1] == 1:
        return ema_warp.flow_blend(src, z, predictions)
    predictions.append((ema_warp.flow_prediction(z), scales[-1]))  # `flow_scale`: no block at full size
    (h, w), flow = src.shape[-2:], None
    for y, s in predictions:
        up = F.interpolate(y[:, :4].float(), scale_factor=s, mode="bilinear", align_corners=False)
        flow = up.mul_(s) if flow is None else flow.add_(up, alpha=s)
    assert flow is not None  # noqa: S101 - five blocks
    full = _grids(h, w, 1, src.device, None)
    return _blend(src[:, :3].float(), flow, predictions[-1][0][:, 4:5].float(), scales[-1], full)


def _fold_res_convs(net: torch.nn.Module) -> None:
    """Fold each `ResConv`'s `beta` into its conv's weight and bias (`conv(x) * beta` -> `conv'(x)`)."""
    for m in net.modules():
        if isinstance(m, ResConv):
            beta = m.beta.data.view(-1)
            m.conv.weight.data.mul_(beta.view(-1, 1, 1, 1))
            m.conv.bias.data.mul_(beta)  # ty: ignore[unresolved-attribute]
            beta.fill_(1)  # a saved state dict already includes the scale, even when reloaded into a fresh ResConv
            override(m, _res_conv)


class Kernels(Portable):
    """float16, channels-last, fused convs with their activations, one kernel between two blocks.

    One CUDA graph per shape.
    """

    module = Runner.module  # our kernels are not exportable operators
    # one pair per graph replay: batched pairs are not faster (480 x 640: 3.3 vs 3.1 ms, 720p 8.6 vs 10.4); eagerly
    # `batch_pixels` (7 pairs 480 x 854, Linux, no graph: 27 vs 54 ms)
    graph_batch = 1
    deterministic_cudnn = False  # its transposed convs are our kernel's, without atomics

    def __init__(self, ctx: Context) -> None:
        """Build the network (residual scales folded), route the convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        ema_warp.load(ctx.device)
        net = self.net
        up: Any = net.encode.cnn3
        up.weight.data, up.bias.data = F.pad(up.weight.data, (0, 0, 0, 0, 3, 1)), F.pad(up.bias.data, (3, 1))
        last = []
        for block in (net.block0, net.block1, net.block2, net.block3, net.block4):
            _to_lanes(cast("torch.nn.Conv2d", block.conv0.get_submodule("0.0")))
            conv: Any = block.lastconv[0]
            conv.weight.data, conv.parity_bias = _parity_weight(conv.weight.data), conv.bias.data.repeat(4)
            last.append(conv)
            override(block.lastconv, _last_parity)
        # the 3-channel stem convs stay cuDNN's: `cudnn_hacc` runs them as a generic implicit GEMM (RTX 5060 Ti 1080p:
        # 0.63 ms for the two, 18.66 -> 18.24 ms per frame)
        convs = (m for m in net.modules() if getattr(m, "in_channels", 8) >= 8 and m not in last)  # noqa: PLR2004
        cudnn_hacc.route_convs(convs)
        for m in net.modules():
            if isinstance(m, ResConv):
                override(m, _leaky_res)
        self.graphs = plan_graphs(self._eager, cudnn_hacc.capture_after(), enabled=ctx.params.cuda_graphs)

    def _eager(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return _interpolate_fused(self.net, _frames(self.net, x), timestep, _scales(self.ctx.params))

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, Crop]:
        """The crop alone: `_pair` pads while it converts, which saves a full-size float32 copy of each frame."""
        h, w = x.shape[-2:]
        left, _, top, _ = pad_widths(h, w, self.pad_io(h, w))
        return x, Crop(top, left, h, w)

    def _pair(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        b, _, h, w = image1.shape
        left, right, top, bottom = pads = pad_widths(h, w, self.pad_io(h, w))
        # NCHW: the batched cat kernel (channels-last `out` is a strided copy), contiguous image slices for `_frames`
        size = (b, 6, h + top + bottom, w + left + right)
        x = torch.empty(size, dtype=torch.float16, device=image1.device)
        if not any(pads):
            torch.cat((image1, image2), dim=1, out=x)
            return x
        x.zero_()
        for i, image in enumerate((image1, image2)):
            x[:, 3 * i : 3 * i + 3, top : top + h, left : left + w] = image
        return x

    @staticmethod
    def _time(x: torch.Tensor, timestep: float) -> torch.Tensor:
        return torch.full((x.shape[0], 1, 1, 1), timestep, dtype=x.dtype, device=x.device)

    def frames(self, image1: torch.Tensor, image2: torch.Tensor, timesteps: tuple[float, ...]) -> list[torch.Tensor]:
        """Keep the half-precision stem and time inputs identical to the single-frame path."""
        x = self._pair(image1, image2)
        src = _frames(self.net, x)
        return [_interpolate_fused(self.net, src, self._time(x, t), _scales(self.ctx.params)) for t in timesteps]

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, timestep: float) -> dict[str, torch.Tensor]:
        """The frame at `timestep` of a padded batch. One graph handles every timestep of the same shape."""
        x = self._pair(image1, image2)
        t = self._time(x, timestep)
        out = None if self.graphs is None else self.graphs.run((x.device, tuple(x.shape)), x, t)
        return {"frame": self._eager(x, t) if out is None else out}

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        if self.graphs is not None:
            self.graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}
