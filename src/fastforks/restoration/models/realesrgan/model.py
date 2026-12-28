"""Real-ESRGAN runners: BasicSR's `RRDBNet` and the call of upstream `RealESRGANer.enhance`.

As upstream (`inference_realesrgan.py`, no tiling, `pre_pad` 0): the RGB image in `[0, 1]` goes through the network
(x2: reflect-padded at the bottom and right to even sizes, then pixel-unshuffled), the output is cropped and clamped to
`[0, 1]`. Upstream runs float16 by default (`--fp32` for float32).
"""

from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import WeightsError
from fastforks._core.layout import conv_layout
from fastforks._core.patch import override
from fastforks._optimize.conv_ops import LEAKY, Deconv
from fastforks.kernels import cudnn_hacc, sr_conv, sr_ops
from fastforks.restoration._runner import Crop, Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableUpscaler
from fastforks.shared.up_deconv import up_deconv_weight

from .net import RRDBNet
from .net.rrdbnet_arch import RRDB, ResidualDenseBlock
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


_TAIL_TILE_BYTES = 56 * 1024**2  # upper target per high-resolution 64-channel feature map


_Ups = list[tuple[Deconv, torch.Tensor]]  # each nearest 2x + conv as a transposed conv, its bias


def _upsample(m: RRDBNet, feature: torch.Tensor, ups: _Ups | None = None) -> torch.Tensor:
    y = feature
    if ups is None:
        for conv in m.ups():
            y = m.lrelu(conv(F.interpolate(y, scale_factor=2, mode="nearest")))
    else:
        for up, b in ups:
            y = up(y, b, act=LEAKY)
        return m.conv_last(cudnn_hacc.module_conv(m.conv_hr, y, act=LEAKY))
    return m.conv_last(m.lrelu(m.conv_hr(y)))


def _upsample_stripes(m: RRDBNet, feature: torch.Tensor, ups: _Ups | None = None) -> torch.Tensor:
    """Any number of 2x upconvolutions and the two output convolutions need two input halo rows on either side."""
    b, c, h, w = feature.shape
    s = 2**m.num_up
    rows = max(1, _TAIL_TILE_BYTES // (b * c * s * s * w * feature.element_size()))
    if rows >= h:
        return _upsample(m, feature, ups)
    out = torch.empty(
        (b, m.conv_last.out_channels, s * h, s * w),
        device=feature.device,
        dtype=feature.dtype,
        memory_format=torch.channels_last,
    )
    for start in range(0, h, rows):
        end = min(start + rows, h)
        lo, hi = max(0, start - 2), min(h, end + 2)
        tile = _upsample(m, feature[:, :, lo:hi], ups)
        out[:, :, s * start : s * end].copy_(tile[:, :, s * (start - lo) : s * (end - lo)])
    return out


_Layer = tuple[torch.Tensor, torch.Tensor]  # 3x3 weight and bias


class _Block(NamedTuple):
    growth: tuple[_Layer, ...]
    projection: _Layer
    last: bool  # end of an RRDB


_Blocks = list[_Block]


def _blocks(m: RRDBNet) -> _Blocks:
    """Collect parameter references once. The channel slices depend on the input size and live for one call."""
    blocks = []
    for rrdb in m.body:
        for rdb in (rrdb.rdb1, rrdb.rdb2, rrdb.rdb3):
            growth = tuple((cv.weight, cv.bias) for cv in (rdb.conv1, rdb.conv2, rdb.conv3, rdb.conv4))
            blocks.append(_Block(growth, (rdb.conv5.weight, rdb.conv5.bias), rdb is rrdb.rdb3))
    return blocks


def _stripe_forward(
    m: RRDBNet, x: torch.Tensor, ups: _Ups | None = None, *, blocks: _Blocks | None = None
) -> torch.Tensor:
    feature = F.pixel_unshuffle(x, m.unshuffle) if m.unshuffle > 1 else x
    feature = m.conv_first(feature)
    feature = _fused_trunk(m, feature, blocks) if blocks is not None else feature + m.conv_body(m.body(feature))
    return _upsample_stripes(m, feature, ups)


def _skeleton(p: Params) -> RRDBNet:
    """The network of `p` without weights."""
    return RRDBNet(
        3, 3, scale=p.scale, num_feat=p.num_feat, num_block=p.num_block, num_grow_ch=p.num_grow, num_up=p.stages
    )


def _network(ctx: Context) -> RRDBNet:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(key="params_ema"), f"{ctx.variant.ref} checkpoint")
    return net.eval()


class Portable(TunableUpscaler[RRDBNet], Runner):
    """Plain PyTorch in the card's dtype, channels-last on CUDA.

    cuDNN's float16 convolutions at 512²: 631 -> 470 ms, 2.2 -> 1.2 GB. On the CPU, channels-last changes the float32
    rounding (4e-5 against the golden's 1e-5), so the layout stays.
    """

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _network(ctx)
        self.fmt = conv_layout(ctx.device)
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype)).to(memory_format=self.fmt)

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, Crop]:
        """Pixel-unshuffled input: reflect padding, bottom and right, to its multiples (`RealESRGANer.pre_process`)."""
        h, w = x.shape[-2:]
        mod = self.net.unshuffle
        if h % mod or w % mod:
            x = F.pad(x, (0, -w % mod, 0, -h % mod), mode="reflect")
        return x, Crop(0, 0, h, w)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(getattr(torch, self.ctx.dtype)).contiguous(memory_format=self.fmt)
        return {"image": self._net(x)}

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return _stripe_forward(self.net, x) if x.is_cuda else self.net(x)

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype."""
        dtype, fmt = getattr(torch, self.ctx.dtype), self.fmt
        return Forward(self.net, lambda net, image: net(image.to(dtype).contiguous(memory_format=fmt)))


def _dense(m: ResidualDenseBlock, x: torch.Tensor) -> torch.Tensor:
    """Write each growth convolution directly into its final channel slice instead of rebuilding dense prefixes."""
    b, c, h, w = x.shape
    packed = torch.empty(
        (b, m.conv5.in_channels, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last
    )
    packed[:, :c].copy_(x)
    for conv in (m.conv1, m.conv2, m.conv3, m.conv4):
        out = packed[:, c : c + conv.out_channels]
        cudnn_hacc.conv_half_acc(packed[:, :c], conv.weight, conv.bias, (1, 1), (1, 1), act=LEAKY, out=out)
        c += conv.out_channels
    return sr_ops.residual(m.conv5(packed), x)


def _rrdb(m: RRDB, x: torch.Tensor) -> torch.Tensor:
    return sr_ops.residual(m.rdb3(m.rdb2(m.rdb1(x))), x)


def _dense_blocks(feature: torch.Tensor, blocks: _Blocks) -> torch.Tensor:
    """Every dense block in one packed buffer, no copies between blocks.

    Two packed buffers take turns: a block reads its input from the first channels of one, its growth convs append to
    it, and conv5 writes the block output (with the scaled residuals) into the other. `start` keeps each RRDB's input
    for its residual; the RRDB's last conv5 also writes its output there (each element read right before).
    """
    lib = sr_conv.load(feature.device)
    b, c, h, w = feature.shape
    width = blocks[0].projection[0].shape[1]  # conv5 reads the entire packed buffer
    pair = [
        torch.empty((b, width, h, w), device=feature.device, dtype=feature.dtype, memory_format=torch.channels_last)
        for _ in range(2)
    ]
    pair[0][:, :c].copy_(feature)
    start = feature.clone(memory_format=torch.channels_last)
    # All blocks have the same four growth shapes. Bind each packed prefix and its destination just once per
    # buffer, then reuse them for up to 69 blocks. No channel slices or stream handles survive this call.
    first = [packed[:, :c] for packed in pair]
    shapes = [weight.shape[:2] for weight, _ in blocks[0].growth]
    layers = [[lib.bind_leaky(packed[:, :k], packed[:, k : k + g]) for g, k in shapes] for packed in pair]
    i = 0
    for growth, projection, last in blocks:
        for launch, (weight, bias) in zip(layers[i], growth, strict=True):
            launch(weight, bias)
        skip = start if last else None
        lib.conv(pair[i], *projection, first[1 - i], residual=first[i], outer=skip, copy=skip)
        i = 1 - i
    return first[i]


def _planar_blocks(feature: torch.Tensor, blocks: _Blocks) -> torch.Tensor:
    """`_dense_blocks` for AMD GPUs, by PyTorch's convolutions on NCHW tensors, one image at a time.

    MIOpen has a Winograd convolution for NCHW only, up to 2.6 times as fast as ours from 192 channels on. The channel
    slices of one image are contiguous there: nothing is concatenated, nothing converted between the blocks.
    """
    _, c, h, w = feature.shape
    out = torch.empty_like(feature, memory_format=torch.channels_last)
    size = (1, blocks[0].projection[0].shape[1], h, w)
    pair = [torch.empty(size, device=feature.device, dtype=feature.dtype) for _ in range(2)]
    for image, to in zip(feature.split(1), out.split(1), strict=True):
        pair[0][:, :c].copy_(image)
        start = pair[0][:, :c].clone()
        i = 0
        for growth, projection, last in blocks:
            packed, x, y = pair[i], pair[i][:, :c], pair[1 - i][:, :c]
            k = c
            for weight, bias in growth:
                grown = F.conv2d(packed[:, :k], weight, bias, padding=1)
                torch._C._nn.leaky_relu(grown, 0.2, out=packed[:, k : k + len(weight)])  # noqa: SLF001 - F's has no `out`
                k += len(weight)
            torch.add(x, F.conv2d(packed, *projection, padding=1), alpha=0.2, out=y)
            if last:
                torch.add(start, y, alpha=0.2, out=y)
                start.copy_(y)
            i = 1 - i
        to.copy_(pair[i][:, :c])
    return out


def _fused_trunk(m: RRDBNet, feature: torch.Tensor, blocks: _Blocks) -> torch.Tensor:
    # Let the temporary views and the other packed buffer go before allocating the final convolution output.
    planar = blocks[0].projection[0].is_contiguous()  # the weights' layout says which
    last_out = (_planar_blocks if planar else _dense_blocks)(feature, blocks)
    lib = sr_conv.load(feature.device)
    out = torch.empty_like(feature, memory_format=torch.channels_last)
    return lib.conv(last_out, m.conv_body.weight, m.conv_body.get_parameter("bias"), out, residual=feature, scale=1.0)


def _fusable(m: RRDBNet) -> bool:
    """`_fused_trunk` takes 3x3 convolutions with channel counts in multiples of 8 (the 16-byte vector loads)."""
    convs = [m.conv_body, *(cv for blk in m.body for rdb in (blk.rdb1, blk.rdb2, blk.rdb3) for cv in rdb.children())]
    return all(
        cv.kernel_size == (3, 3)
        and cv.padding == (1, 1)
        and cv.stride == (1, 1)
        and cv.dilation == (1, 1)
        and cv.groups == 1
        and cv.bias is not None
        and cv.in_channels % 8 == 0
        and cv.out_channels % 8 == 0
        for cv in convs
        if isinstance(cv, torch.nn.Conv2d)
    )


class Kernels(Portable):
    """float16, channels-last, fused convolutions (`cudnn_hacc`)."""

    module = Runner.module  # our kernels are not exportable operators
    # AMD: `_planar_blocks` from this size of the feature maps on. RX 7900 XTX, x4plus, ms (`_dense_blocks`): 128² 14.7
    # (12.4), 192² 19.1 (26.1), 339 x 510 63 (128), 512² 116 (194)
    _PLANAR_PIXELS = 160 * 160
    # fixed: launch-bound x2 patches before pixel unshuffle; without it the forwards are GPU-bound at this size
    _GRAPH_PIXELS = 192 * 256

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        sr_ops.load(ctx.device)
        # the dense blocks on sr_conv: growth convs read their packed input in place, with bias + LeakyReLU, conv5 with
        # both residuals in the epilogue
        self.blocks = _blocks(self.net) if _fusable(self.net) else None
        if self.blocks is not None:
            sr_conv.load(ctx.device)
        self.planar: _Blocks | None = None
        if self.blocks is not None and torch.version.hip:
            self.planar = [
                _Block(tuple((w.contiguous(), b) for w, b in g), (p[0].contiguous(), p[1]), last)
                for g, p, last in self.blocks
            ]
        # 4 instead of 9 multiply-adds per pixel and no upsampled maps
        self.ups: _Ups = [
            (Deconv(up_deconv_weight(c.weight.detach()), (1, 1), (2, 2)), c.get_parameter("bias"))
            for c in self.net.ups()
        ]
        for m in self.net.modules():
            if isinstance(m, ResidualDenseBlock):
                override(m, _dense)
            elif isinstance(m, RRDB):
                override(m, _rrdb)
        cudnn_hacc.route_convs(self.net.modules())
        self._upscale_graphs = SmallShapeGraphs(
            self._upscale,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs and (self.net.unshuffle > 1 or sys.platform == "linux"),
            capture_after=cudnn_hacc.capture_after(),
            one_shape=True,
        )

    def _upscale(self, image: torch.Tensor) -> torch.Tensor:
        large = image.shape[-2] * image.shape[-1] >= self._PLANAR_PIXELS * self.net.unshuffle**2
        return _stripe_forward(self.net, image, self.ups, blocks=self.planar if large and self.planar else self.blocks)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(torch.float16).contiguous(memory_format=self.fmt)
        return {"image": self._upscale_graphs(x)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph ports the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(Portable),
    # the cache is resident memory: each variant gets the smallest one that keeps its speed (survey, 512x512 float16)
    "kernels_mlx": mlx_wrap.port(
        Portable,
        kernels_fp16_only=True,
        cache_mb={"realesrgan-x2plus": 128, "realesrgan-x4plus": 768, "realesrgan-x4plus-anime-6b": 512},
        chunk_mb={"realesrgan-x2plus": 1024, "realesrgan-x4plus": 1024, "realesrgan-x4plus-anime-6b": 1024},
    ),
}

_RDB = (  # the dense blocks of the older key layouts (`_named`)
    re.compile(r"model\.1\.sub\.(\d+)\.RDB(\d)\.conv(\d)\.0\."),
    re.compile(r"RRDB_trunk\.(\d+)\.RDB(\d)\.conv(\d)\."),
)
_SCALES = {4: "realesrgan-x4plus", 2: "realesrgan-x2plus"}  # scale -> the variant a file is loaded as


def _named(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Files of older ESRGAN code under BasicSR's names; keys of other layers stay as they are.

    ESRGAN's first releases number the layers (`model.N`, most community files, e.g. 4x-UltraSharp): the upsampling
    convs are 3, 6, ..., the output convs the last two. ESRGAN, RealSR and BSRGAN then used `RRDB_trunk`.
    """
    names = {"RRDB_trunk.": "body.", "trunk_conv.": "conv_body.", "HRconv.": "conv_hr."}
    names |= {f"upconv{i}.": f"conv_up{i}." for i in (1, 2, 3)}
    if "model.0.weight" in sd:
        last = max(int(k.split(".")[1]) for k in sd if k.startswith("model."))
        trunk = max(int(k.split(".")[3]) for k in sd if k.startswith("model.1.sub."))
        names = {"model.0.": "conv_first.", f"model.1.sub.{trunk}.": "conv_body."}
        names |= {f"model.{3 * i}.": f"conv_up{i}." for i in range(1, (last - 4) // 3 + 1)}
        names |= {f"model.{last - 2}.": "conv_hr.", f"model.{last}.": "conv_last."}
    out = {}
    for k, v in sd.items():
        if m := next((m for r in _RDB if (m := r.match(k))), None):
            out[f"body.{m[1]}.rdb{m[2]}.conv{m[3]}.{k[m.end() :]}"] = v
            continue
        old = next((p for p in names if k.startswith(p)), "")
        out[names.get(old, "") + k[len(old) :]] = v
    return out


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: an RRDBNet (Real-ESRGAN, ESRGAN, BSRGAN, RealSR; `_named`) as a variant, params, keys."""
    if "model.1.sub.0.RDB1.conv1.0.weight" in sd or "RRDB_trunk.0.RDB1.conv1.weight" in sd:
        sd = _named(sd)
    elif "body.0.rdb1.conv1.weight" not in sd:
        return None
    blocks = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    stages = len({k.split(".")[0] for k in sd if k.startswith("conv_up")})
    first, grow = sd["conv_first.weight"], sd["body.0.rdb1.conv1.weight"]
    unshuffle = {3: 1, 12: 2, 48: 4}.get(first.shape[1], 0)
    params = {"stages": stages, "num_block": blocks, "num_feat": first.shape[0], "num_grow": grow.shape[0]}
    params["scale"] = scale = 2**stages // unshuffle if unshuffle else 0
    problems = []
    if not scale:
        problems.append(f"input channels {first.shape[1]} with {stages} x2 upsampling stages")
    if (last := sd.get("conv_last.weight")) is None or last.shape[0] != 3:  # noqa: PLR2004 - RGB
        problems.append(f"output channels {None if last is None else last.shape[0]} (fastforks: 3)")
    with torch.device("meta"):
        other = sorted(sd.keys() ^ _skeleton(Params(**params, cuda_graphs=False)).state_dict().keys()) if scale else []
    if other:
        problems.append(f"other layers ({', '.join(other[:3])}{', ...' if len(other) > 3 else ''})")  # noqa: PLR2004
    if problems:
        msg = f"RRDBNet (ESRGAN) checkpoint with {', '.join(problems)}: not supported"
        raise WeightsError(msg)
    return _SCALES.get(scale, "realesrgan-x4plus"), params, dict(sd)
