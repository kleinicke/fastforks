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
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import is_base, override
from fastforks.kernels import cudnn_hacc, sr_conv, sr_ops
from fastforks.restoration._runner import Crop, Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableUpscaler
from fastforks.shared.up_deconv import parity_weight, up_deconv_weight

from .net import RRDBNet
from .net.rrdbnet_arch import RRDB, ResidualDenseBlock
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


_TAIL_TILE_BYTES = 56 * 1024**2  # upper target per high-resolution 64-channel feature map


_Ups = list[tuple[torch.Tensor, torch.Tensor]]  # parity-conv weight and bias of each nearest 2x + conv


def _upsample(m: RRDBNet, feature: torch.Tensor, ups: _Ups | None = None) -> torch.Tensor:
    if ups is None:
        y = m.lrelu(m.conv_up1(F.interpolate(feature, scale_factor=2, mode="nearest")))
        y = m.lrelu(m.conv_up2(F.interpolate(y, scale_factor=2, mode="nearest")))
    else:  # kernels: each nearest 2x + conv as one fp16-accumulate 2x2 parity conv, then gather + bias + LeakyReLU
        y = feature
        for w, b in ups:
            y = sr_ops.deconv_gather(cudnn_hacc.conv_half_acc(y, w, None, (1, 1), (1, 1)), b, leaky=True)
        # conv_hr's bias (where cuDNN's plan has none) and LeakyReLU in one pass: the broadcast add_ alone took 3 ms
        # per 64-channel 464 x 1024 band on the Orin; same fp16 roundings as add_ + leaky_relu_
        c = m.conv_hr
        y = cudnn_hacc.conv_half_acc(
            y, c.weight, c.bias, (1, 1), c.stride, c.dilation, fuse_bias=True, epilogue=_bias_lrelu
        )
        return m.conv_last(y)
    return m.conv_last(m.lrelu(m.conv_hr(y)))


def _bias_lrelu(y: torch.Tensor, bias: torch.Tensor | None) -> None:
    if bias is None:
        F.leaky_relu_(y, 0.2)
    else:
        sr_ops.bias_activation(y, bias)


def _upsample_stripes(m: RRDBNet, feature: torch.Tensor, ups: _Ups | None = None) -> torch.Tensor:
    """The two 2x upconvolutions and two output convolutions need just two input halo rows on either side."""
    b, c, h, w = feature.shape
    rows = max(1, _TAIL_TILE_BYTES // (b * c * 16 * w * feature.element_size()))
    if rows >= h:
        return _upsample(m, feature, ups)
    out = torch.empty(
        (b, m.conv_last.out_channels, 4 * h, 4 * w),
        device=feature.device,
        dtype=feature.dtype,
        memory_format=torch.channels_last,
    )
    for start in range(0, h, rows):
        end = min(start + rows, h)
        lo, hi = max(0, start - 2), min(h, end + 2)
        tile = _upsample(m, feature[:, :, lo:hi], ups)
        out[:, :, 4 * start : 4 * end].copy_(tile[:, :, 4 * (start - lo) : 4 * (end - lo)])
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
    feature = F.pixel_unshuffle(x, 4 // m.scale) if m.scale in (1, 2) else x
    feature = m.conv_first(feature)
    feature = _fused_trunk(m, feature, blocks) if blocks is not None else feature + m.conv_body(m.body(feature))
    return _upsample_stripes(m, feature, ups)


def _skeleton(p: Params) -> RRDBNet:
    """The network of `p` without weights."""
    return RRDBNet(3, 3, scale=p.scale, num_feat=p.num_feat, num_block=p.num_block, num_grow_ch=p.num_grow)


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
        self.fmt = torch.channels_last if torch.device(ctx.device).type == "cuda" else torch.contiguous_format
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype)).to(memory_format=self.fmt)

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, Crop]:
        """x2 / x1: reflect padding at the bottom and right to multiples of 2 / 4 (`RealESRGANer.pre_process`)."""
        h, w = x.shape[-2:]
        mod = {2: 2, 1: 4}.get(self.ctx.params.scale)
        if mod and (h % mod or w % mod):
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
    backend = cudnn_hacc.load(x.device)
    # the conv writes a contiguous temporary (cuDNN would copy a strided destination); one kernel adds bias + LeakyReLU
    # while storing it into its slice
    grown = torch.empty(
        (b, m.conv1.out_channels, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last
    )
    for conv in (m.conv1, m.conv2, m.conv3, m.conv4):
        backend.conv_into(packed[:, :c], conv.weight, grown, padding=1, stride=1)
        sr_ops.bias_leaky_store(grown, packed[:, c : c + conv.out_channels], conv.get_parameter("bias"))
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


def _fused_trunk(m: RRDBNet, feature: torch.Tensor, blocks: _Blocks) -> torch.Tensor:
    # Let the temporary views and the other packed buffer go before allocating the final convolution output.
    last_out = _dense_blocks(feature, blocks)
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
    """float16, channels-last, fp16-accumulate convolutions (`cudnn_hacc`)."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators
    _GRAPH_PIXELS = 192 * 256  # fixed: launch-bound x2 patches before pixel unshuffle
    _GRAPH_SCALE = 2  # fixed: the x4 forwards are already GPU-bound at this size

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        sr_ops.load(ctx.device)
        # the dense blocks on sr_conv: growth convs read their packed input in place (cuDNN copied it first) with bias +
        # LeakyReLU, conv5 with both residuals in the epilogue (x4plus 512^2: 324.9 -> 255.4 ms)
        self.blocks = _blocks(self.net) if _fusable(self.net) else None
        if self.blocks is not None:
            sr_conv.load(ctx.device)
        # 4 instead of 9 multiply-adds per pixel and no upsampled maps (anime-6b 512^2: 129.7 -> 119.9 ms, error against
        # float32 unchanged); the transposed conv as its 2x2 parity conv + gather (cuDNN's 64-channel transposed convs
        # run 1.3-1.5x slower)
        self.ups: _Ups = [
            (parity_weight(up_deconv_weight(c.weight.detach())), c.get_parameter("bias"))
            for c in (self.net.conv_up1, self.net.conv_up2)
        ]
        for m in self.net.modules():
            if isinstance(m, ResidualDenseBlock):
                override(m, _dense)
            elif isinstance(m, RRDB):
                override(m, _rrdb)
            if is_base(m, torch.nn.Conv2d):
                override(m, cudnn_hacc.module_conv_fused_bias)
        self._upscale_graphs = SmallShapeGraphs(
            self._upscale,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs and (ctx.params.scale == self._GRAPH_SCALE or sys.platform == "linux"),
            capture_after=cudnn_hacc.capture_after(),
            one_shape=True,
        )

    def _upscale(self, image: torch.Tensor) -> torch.Tensor:
        with fp16_accumulate():
            return _stripe_forward(self.net, image, self.ups, blocks=self.blocks)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(torch.float16).contiguous(memory_format=self.fmt)
        return {"image": self._upscale_graphs(x)}

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        self._upscale_graphs.release()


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

# ESRGAN's original `model.N` layout (old-arch ESRGAN files, e.g. 4x-UltraSharp) -> BasicSR's RRDBNet names
_OLD = {"model.0.": "conv_first.", "model.3.": "conv_up1.", "model.6.": "conv_up2.", "model.8.": "conv_hr."}
_OLD_RDB = re.compile(r"model\.1\.sub\.(\d+)\.RDB(\d)\.conv(\d)\.0\.")
_SCALES = {3: 4, 12: 2, 48: 1}  # conv_first input channels -> scale (x2, x1: pixel-unshuffled input)
_VARIANTS = {4: "realesrgan-x4plus", 2: "realesrgan-x2plus"}


def _new_keys(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The old ESRGAN layout under RRDBNet's keys (x4 with two upsampling convs; others keep a `model.` key)."""
    blocks = {int(m.group(1)) for k in sd if (m := _OLD_RDB.match(k))}
    trunk = f"model.1.sub.{len(blocks)}."
    out = {}
    for k, v in sd.items():
        if m := _OLD_RDB.match(k):
            out[f"body.{m.group(1)}.rdb{m.group(2)}.conv{m.group(3)}.{k[m.end() :]}"] = v
            continue
        prefix = next((p for p in (*_OLD, trunk, "model.10.") if k.startswith(p)), None)
        name = {trunk: "conv_body.", "model.10.": "conv_last.", **_OLD}.get(prefix) if prefix else None
        out[name + k[len(prefix) :] if name and prefix else k] = v
    return out


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: an RRDBNet (Real-ESRGAN / ESRGAN; BasicSR or old `model.N` keys) as a variant, params, keys."""
    if "model.1.sub.0.RDB1.conv1.0.weight" in sd:
        sd = _new_keys(sd)
    elif "body.0.rdb1.conv1.weight" not in sd:
        return None
    blocks = len({k.split(".")[1] for k in sd if k.startswith("body.")})
    first, grow = sd["conv_first.weight"], sd["body.0.rdb1.conv1.weight"]
    last = sd.get("conv_last.weight")
    problems = [
        f"{what} {got} (fastforks: {want})"
        for what, got, want in (("output channels", None if last is None else last.shape[0], 3),)
        if got != want
    ]
    if first.shape[1] not in _SCALES:
        problems.append(f"input channels {first.shape[1]} (fastforks: 3 for x4, 12 for x2, 48 for x1)")
    if "conv_up2.weight" not in sd or any(k.startswith("model.") for k in sd):
        problems.append("not two x2 upsampling stages (fastforks: x4, or x2 / x1 with a pixel-unshuffled input)")
    if problems:
        msg = f"RRDBNet (ESRGAN) checkpoint with {', '.join(problems)}: not supported"
        raise WeightsError(msg)
    scale = _SCALES[first.shape[1]]
    params = {"scale": scale, "num_block": blocks, "num_feat": first.shape[0], "num_grow": grow.shape[0]}
    return _VARIANTS.get(scale, "realesrgan-x4plus"), params, dict(sd)
