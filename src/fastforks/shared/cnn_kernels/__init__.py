"""Kernels-mode building blocks for CNNs: fp16 channels-last convolutions with an fp32 per-channel epilogue.

Shared by the kernels backends of the CNN stereo families (IGEV-Stereo and the cost-volume nets). The rules, measured in
our forks (v8, IGEV `cuda-kernels`, the stereo zoo `zoo_fastgen`):

- weights pure fp16, channels-last (NHWC / NDHWC); activations stay channels-last through every patched module
- BatchNorm is kept as an fp32 per-channel affine `(s, t)` applied in the conv epilogue: folding it into fp16 weights
  loses precision
- a conv, transposed or not, with its bias / affine / residual / activation is one kernel (`fvm_conv`); a conv's output
  channels are padded to a multiple of 8 and dropped again by `conv_ep`
- the convs it does not take run as cuDNN graphs (`cudnn_hacc`) with one pass for their epilogue behind them
- a conv can write into channel slices of the next inputs, a GRU's do their gate math on the way (`igev.gru_step`)

Use: `load(device)` (raises if a library is unusable), compute BN affines with `bn_affine` while the model is fp32,
then `prepare_convs(model)`; or `prepare_generic(model, device)` for plain `Sequential(conv, BN, act)` nets.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type, is_base, override
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc, fvm_conv, halo_conv
from fastforks.kernels import igev as igev_kernels
from fastforks.kernels.cudnn_hacc import conv_half_acc
from fastforks.shared.bn_fold import bn_scale_shift, fold_bn  # noqa: F401 - fold_bn: re-exported (callers import it here)
from fastforks.shared.up_deconv import up_deconv_weight

if TYPE_CHECKING:
    from fastforks._core.kernels import CubinModule

# A module this file patches: it carries our attributes (`_s`, `_bias32`, `_fused`, ...) and a replaced `forward`;
# torch types every attribute of an `nn.Module` as `Tensor | Module`, which cannot describe that.
Patched: TypeAlias = Any
CL = torch.channels_last
# `conv_ops`' activation codes
ACT = {"none": 0, "relu": 1, "relu6": 2, "silu": 3, "gelu": 5, "gelu_tanh": 6, "sigmoid": 9, "tanh": 10}
ACT |= {"leaky02": 7, "leaky": 8}  # LeakyReLU(0.2) and torch's default slope 0.01
ACT |= {"mish": conv_ops.MISH}
CONVS = (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)
BATCH_NORMS = (nn.BatchNorm2d, nn.BatchNorm3d)
_ACT_MODULES = {
    nn.ReLU: ACT["relu"],
    nn.ReLU6: ACT["relu6"],
    nn.SiLU: ACT["silu"],
    nn.Sigmoid: ACT["sigmoid"],
    nn.Tanh: ACT["tanh"],
}
_KERNELS: dict[int | None, CubinModule] = {}  # device index -> igev kernels (filled by load)


def load(device: torch.device) -> None:
    """Load the kernel libraries on `device`.

    Raises:
        KernelUnavailableError: A library has no usable binary, or cuDNN is unusable: there is no silent
            fallback to PyTorch convs.
    """
    fvm_conv.load(device)
    cudnn_hacc.load(device)
    k = igev_kernels.load(device)
    _KERNELS[k.device.index] = k


def kernels(device: torch.device) -> CubinModule:
    """The `igev` kernel library loaded on `device` by `load`."""
    return _KERNELS[device.index]


def memory_format(dim: int) -> torch.memory_format:
    """Channels-last format for a 4-D or 5-D tensor."""
    return CL if dim == 4 else torch.channels_last_3d  # noqa: PLR2004 - 4-D: NCHW


def epilogue(  # noqa: PLR0913 - the terms
    y: torch.Tensor,
    s: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    act: int = 0,
    r: torch.Tensor | None = None,
    *,
    after: bool = False,
) -> torch.Tensor:
    """`act(y * s + t + r)`, in place for a packed channels-last `y`; `after`: `relu(act(...) + r)`.

    fp16, `s` / `t` fp32 `[C]` (more of them: `bn_affine`'s padding, not used), `r` like `y`.
    """
    y = y.contiguous(memory_format=memory_format(y.dim()))
    s, t = (None if v is None else v[: y.shape[1]] for v in (s, t))
    return conv_ops.epilogue(y, None, r, act, scale=s, shift=t, after=after, out=y)


def conv_ep(  # noqa: PLR0913 - conv module, input and the epilogue terms
    m: Patched,
    x: torch.Tensor,
    s: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    act: int = 0,
    *,
    r: torch.Tensor | None = None,
    after: bool = False,
    keep_pad: bool = False,
    out: torch.Tensor | None = None,
    copy: torch.Tensor | None = None,
    extra: torch.Tensor | None = None,
) -> torch.Tensor:
    """`act(conv(x) * s + t + r)` for a prepared conv module (Conv / ConvTranspose 2d / 3d, any groups), `x` as fp16.

    `t` defaults to the conv bias; with `s` (BatchNorm) pass `t = shift + bias * s` (`bn_affine` does). `after`:
    `relu(act(...) + r)`. `keep_pad` keeps the zero output channels the weights were padded with. `out`: written and
    returned, padded channels included; the channels from a multiple of 8 on of a channels-last buffer. `copy`: a second
    one of these. `extra`: a map for the first padded channel of `out`.
    """
    if t is None and s is None:
        t = m._bias32  # noqa: SLF001 - set by prepare_convs
    x, deconv = x.half(), getattr(m, "_deconv", None)
    k = m.weight.shape[0] if deconv is None else deconv.k
    if extra is not None and k == m.out_channels:
        msg = "conv_ep: no padded channel for the extra map"
        raise ValueError(msg)
    if out is not None:
        out, copy = out[:, :k], None if copy is None else copy[:, :k]
    if (
        getattr(m, "_halo", False)
        and s is None
        and act <= ACT["relu"]
        and halo_conv.supported(x, m.weight, m.stride, m.padding)
        and (r is None or (r.shape == (x.shape[0], k, *x.shape[2:]) and not after))
        and out is None
    ):
        return halo_conv.conv3(x, m.weight, t, r, act)
    fused = getattr(m, "_fused", False)
    b, t = (m.bias, None) if (fused or deconv is not None) and s is None and t is m._bias32 else (None, t)  # noqa: SLF001
    mish = act == ACT["mish"]  # a second pass behind a transposed or a depthwise conv
    if deconv is not None:
        s, t = (None if v is None else v[:k] for v in (s, t))
        y = deconv(x, b, r, 0 if mish else act, scale=s, shift=t, after=after, out=out)
        y = conv_ops.epilogue(y, act=act, after=after, out=y) if mish else y
        y = _put(y, k, None, None, copy)
    elif fused:
        at = {"padding": m.padding, "stride": m.stride, "dilation": m.dilation}
        put = {"out": out, "copy": copy}
        if extra is not None:
            put["extra"] = (m.out_channels, extra.float().contiguous())
        y = conv_ops.conv_fused(_pad_in(m, x), m.weight, b, r, act=act, scale=s, shift=t, after=after, **at, **put)
    else:
        if (taps := getattr(m, "_taps", None)) is not None:
            code, act = (act, 0) if r is None and not mish else (0, act)
            s, t = (None if v is None else v[: m.out_channels] for v in (s, t))
            y = conv_ops.dwconv(x, taps, None, m.stride, m.padding, code, m.dilation, scale=s, shift=t)
            s = t = None
        else:
            y = conv_raw(m, x)
        if s is not None or t is not None or act or r is not None:
            y = epilogue(y, s, t, act, r, after=after)
        y = _put(y, m.out_channels, extra, out, copy)
    return y if keep_pad or out is not None else cudnn_hacc.first_channels(y, m.out_channels)


def _put(
    y: torch.Tensor, at: int, extra: torch.Tensor | None, out: torch.Tensor | None, copy: torch.Tensor | None
) -> torch.Tensor:
    if extra is not None:
        y[:, at : at + 1] = extra
    if copy is not None:
        copy.copy_(y)
    return y if out is None else out.copy_(y)


def _pad_in(m: Patched, x: torch.Tensor) -> torch.Tensor:
    """`x` with the zero channels of `m`'s padded weights (a stem's, `_mark`)."""
    return x if x.shape[1] == m.weight.shape[1] else cudnn_hacc.pad8(x)


def conv_raw(m: Patched, x: torch.Tensor) -> torch.Tensor:
    """The convolution of a prepared conv module without bias, channels-last (padded output channels included)."""
    if getattr(m, "_hacc", False):
        return conv_half_acc(_pad_in(m, x), m.weight, None, list(m.padding), list(m.stride), list(m.dilation))
    mf = memory_format(x.dim())
    if isinstance(m, (nn.ConvTranspose2d, nn.ConvTranspose3d)):
        f = F.conv_transpose2d if x.dim() == 4 else F.conv_transpose3d  # noqa: PLR2004
        return f(x, m.weight, None, m.stride, m.padding, m.output_padding, m.groups, m.dilation).contiguous(
            memory_format=mf
        )
    f = F.conv2d if x.dim() == 4 else F.conv3d  # noqa: PLR2004
    return f(x, m.weight, None, m.stride, m.padding, m.dilation, m.groups).contiguous(memory_format=mf)


# ------------------------------------------------------------------------------------------------ norms
def bn_affine(bn: Patched, conv: Patched = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Eval BatchNorm as an fp32 affine `(s, t)` (call before the fp16 cast).

    With `conv`, its bias goes into `t` and both are zero-padded to a multiple of 8, like the conv's output.
    """
    s, t = bn_scale_shift(bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
    if conv is not None and conv.bias is not None:
        t = t + conv.bias.float() * s
    if conv is not None:
        s, t = (F.pad(v, (0, -v.shape[0] % 8)) for v in (s, t))
    return s.contiguous(), t.contiguous()


_STATS_CHUNK_BYTES = 1 << 25  # fp32 temporary of one statistics pass: 32 MiB


_STATS_BLOCKS = 288  # in_stats8 blocks per sample (8 per SM of a 36-SM GPU), fixed: the sums do not depend on the GPU
_STATS_MAX_C = 2048  # in_stats8: 8 channels per thread, 256 threads


def _stats_kernel(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`igev.in_stats8` + `in_finish` on a dense channels-last fp16 `x`: fp32 `[N, C]` pairs, else None.

    eps >= 0: the instance-norm affine (rstd, -mean * rstd); eps < 0: (mean, biased variance). One read of `x`, no fp32
    copy (the torch path below converts the map, 2 full passes + a 2x-sized temporary).
    """
    k = _KERNELS.get(x.device.index) if x.is_cuda and x.dtype == torch.float16 else None
    n, c = x.shape[:2]
    if k is None or c % 8 or c > _STATS_MAX_C or x.data_ptr() % 16:
        return None
    if not x.is_contiguous(memory_format=memory_format(x.dim())):
        return None
    p = x.numel() // (n * c)
    nblk = min(_STATS_BLOCKS, -(-p // (256 // (c // 8))))
    part = torch.empty((n, nblk, 2 * c), device=x.device, dtype=torch.float64)
    k.launch("in_stats8", (nblk, n, 1), (256, 1, 1), x, p, c, part)
    s = torch.empty((n, c), device=x.device, dtype=torch.float32)
    t = torch.empty_like(s)
    k.launch("in_finish", *linear(n * c), x, part, nblk, p, c, n * c, eps, s, t)
    return s, t


def instance_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample, per-channel mean and (biased) variance over the spatial dims, fp32 `[N, C, 1, ...]`."""
    dims = tuple(range(2, x.dim()))
    got = _stats_kernel(x, -1.0)
    if got is not None:
        view = (*x.shape[:2],) + (1,) * len(dims)
        return got[0].view(view), got[1].view(view)
    if x.dtype == torch.float32 or x.numel() * 4 <= _STATS_CHUNK_BYTES:
        var, mean = torch.var_mean(x.float(), dim=dims, keepdim=True, unbiased=False)
        return mean, var
    # a full fp32 copy of a large fp16 map is the peak of the network (268 MB of 1.7 GB for a 1x128x1024x1024 map): the
    # statistics are per channel, so channel slices (a bounded fp32 temporary) give the same result
    c = x.shape[1]
    step = max(1, c * _STATS_CHUNK_BYTES // (x.numel() * 4))
    parts = [
        torch.var_mean(x[:, i : i + step].float(), dim=dims, keepdim=True, unbiased=False) for i in range(0, c, step)
    ]
    return torch.cat([m for _, m in parts], 1), torch.cat([v for v, _ in parts], 1)


def instance_affine(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """InstanceNorm's per-sample, per-channel `(rstd, -mean * rstd)` (no affine) of a channels-last `x`, fp32."""
    got = _stats_kernel(x, eps)
    if got is not None:
        return got
    mean, var = instance_stats(x)
    rstd = torch.rsqrt(var + eps)
    return rstd, -mean * rstd


def instance_norm(
    x: torch.Tensor, eps: float, act: int = 0, r: torch.Tensor | None = None, *, after: bool = False
) -> torch.Tensor:
    """`epilogue` of InstanceNorm (no affine), in place on a packed channels-last `x`."""
    x = x.contiguous(memory_format=memory_format(x.dim()))
    rstd, shift = instance_affine(x, eps)
    for i in range(x.shape[0]):  # the epilogue's scale / shift are per channel
        s, t = (v[i].view(-1).contiguous() for v in (rstd, shift))
        epilogue(x[i : i + 1], s, t, act, None if r is None else r[i : i + 1], after=after)
    return x


def _instance_norm_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    return instance_norm(x, self.eps, getattr(self, "_act", 0))


def _bn_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    y = epilogue(x, self._s, self._t, self._act)
    return y if self._post is None else self._post(y)


def act_code(m: Patched) -> int | None:
    """Epilogue code of an activation module (None: not implemented by the kernels)."""
    if m is None or isinstance(m, nn.Identity):
        return 0
    if isinstance(m, nn.LeakyReLU):
        return {0.2: ACT["leaky02"], 0.01: ACT["leaky"]}.get(m.negative_slope)
    if isinstance(m, nn.GELU):  # `InplaceGELU` too
        return ACT["gelu"] if m.approximate == "none" else ACT["gelu_tanh"]
    if isinstance(m, nn.Mish):
        return ACT["mish"]
    return _ACT_MODULES.get(base_type(m))


def _plain_instance_norm(m: Patched) -> bool:
    return is_base(m, nn.InstanceNorm2d) and not m.affine and not m.track_running_stats


def patch_norms(model: Patched) -> None:
    """BatchNorm and InstanceNorm2d (no affine) as layout-preserving kernels, timm's BatchNormAct2d in its conv's.

    A BatchNorm whose `_s` is already set keeps it (the caller fused it). Call while the model is fp32.
    """
    _fuse_norm_acts(model)
    for m in model.modules():
        if isinstance(m, BATCH_NORMS):
            if not hasattr(m, "_s"):
                m._s, m._t = bn_affine(m)  # noqa: SLF001
            a = getattr(m, "act", None)  # BatchNormAct2d: the activation lives in the BN module
            code = act_code(a)
            m._act, m._post = (0, a) if code is None else (code, None)  # noqa: SLF001
            override(m, _bn_forward)
        elif _plain_instance_norm(m):
            override(m, _instance_norm_forward)  # torch's returns NCHW for an NHWC input


def _fuse_norm_acts(model: Patched) -> None:
    """Timm's `conv, BatchNormAct2d` neighbours as one `FusedConvBN`; a skip behind the last one joins its epilogue."""
    for m in list(model.modules()):
        for (name, conv), (bn_name, bn) in itertools.pairwise(list(m.named_children())):
            timm = isinstance(bn, nn.BatchNorm2d) and hasattr(bn, "act")
            if not timm or base_type(conv) not in CONVS or conv.padding_mode != "zeros":
                continue
            if (code := act_code(bn.act)) is not None:
                m._modules[name], m._modules[bn_name] = FusedConvBN(conv, bn, code), nn.Identity()  # noqa: SLF001
        if getattr(m, "has_skip", False):
            *_, last = _steps(m)
            if isinstance(last, FusedConvBN) and not last.act:
                override(m, _skip_forward)


def _steps(m: nn.Module) -> list[nn.Module]:
    return [c for c in m.children() if not isinstance(c, nn.Identity)]


def _skip_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    """A timm block, whose children run in order: `last(...first(x)) + x`."""
    *head, last = _steps(self)
    y = x
    for m in head:
        y = m(y)
    return conv_ep(last.conv, y, last.s, last.t, r=x)


# ------------------------------------------------------------------------------------------------ padding
REFLECT_MIN_CHANNELS = 8  # fixed: measured (RTX 5060 Ti): below it torch's kernel wins (3 channels: 0.03 / 0.23 ms)


def reflect_pad(x: torch.Tensor, pad: tuple[int, int, int, int]) -> torch.Tensor:
    """`F.pad(x, pad, mode="reflect")` of a 4-D `x` as a channels-last tensor (the same values).

    torch's reflection pad returns NCHW for a channels-last input, so a channels-last conv after it converts back: two
    full copies (64 x 512 x 512 fp16, pad 3: 1.83 ms) where this writes the interior once (0.21 ms).
    """
    left, right, top, bottom = pad
    n, c, h, w = x.shape
    out = torch.empty((n, c, h + top + bottom, w + left + right), device=x.device, dtype=x.dtype, memory_format=CL)
    out[:, :, top : top + h, left : left + w] = x
    if left:
        out[:, :, top : top + h, :left] = x[..., 1 : left + 1].flip(3)
    if right:
        out[:, :, top : top + h, left + w :] = x[..., w - right - 1 : w - 1].flip(3)
    if top:
        out[:, :, :top] = out[:, :, top + 1 : 2 * top + 1].flip(2)
    if bottom:
        out[:, :, top + h :] = out[:, :, top + h - bottom - 1 : top + h - 1].flip(2)
    return out


def _reflect_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 4 and x.shape[1] >= REFLECT_MIN_CHANNELS and x.is_contiguous(memory_format=CL):  # noqa: PLR2004 - NCHW
        return reflect_pad(x, self.padding)
    return F.pad(x, self.padding, mode="reflect")


def patch_reflection_pads(model: Patched) -> None:
    """Every `ReflectionPad2d` keeps a channels-last input channels-last (`reflect_pad`)."""
    for m in model.modules():
        if is_base(m, nn.ReflectionPad2d):
            override(m, _reflect_forward)


# ------------------------------------------------------------------------------------------------ convs
def _conv_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    return conv_ep(self, x, act=getattr(self, "_act", 0))


def _mark(m: Patched) -> None:
    """Choose how `conv_ep` runs a conv.

    `_fused`, `_deconv`: `fvm_conv` with the epilogue inside, `_taps`: `dw_conv`, `_hacc`: `cudnn_hacc`. Dense convs
    get their output channels zero-padded to a multiple of 8, `conv_ep` drops them;
    wide stems their input channels too.
    """
    m._bias32 = None if m.bias is None else m.bias.float().contiguous()  # noqa: SLF001
    w, zeros = m.weight.data, m.padding_mode == "zeros" and not isinstance(m.padding, str)
    kind = base_type(m)
    if kind is nn.Conv2d and zeros and cudnn_hacc.fuse_depthwise(m):
        return
    if kind in {nn.ConvTranspose2d, nn.ConvTranspose3d} and cudnn_hacc.fuse_deconv(m):
        return
    if kind in {nn.Conv2d, nn.Conv3d} and zeros and m.groups == 1:
        pad = -w.shape[0] % 8
        padded = torch.cat([w, w.new_zeros(pad, *w.shape[1:])], 0)
        if padded.shape[1] % 8 and cudnn_hacc.pads_to_fused(padded.shape, m.padding, more=True):
            padded = cudnn_hacc.pad8(padded)
        m._fused = cudnn_hacc.fits_fused(padded.shape, m.dilation, m.padding, m.stride)  # noqa: SLF001
        if m._fused or all(d == 1 for d in m.dilation):  # noqa: SLF001 - cuDNN's first plan of a dilated one can be slow
            m._hacc, w = True, padded  # noqa: SLF001
            if m.bias is not None:
                m.bias.data, m._bias32 = F.pad(m.bias.data, (0, pad)), F.pad(m._bias32, (0, pad))  # noqa: SLF001
    m.weight.data = w.contiguous(memory_format=memory_format(w.dim()))


def prepare_convs(model: Patched) -> None:
    """Cast `model` to fp16 and route every conv through `conv_ep`.

    Keeps an fp32 copy of each conv bias (`_bias32`). Convs with a padding mode other than zeros keep PyTorch.
    """
    model.half()
    for m in model.modules():
        if isinstance(m, CONVS):
            _mark(m)
            if base_type(m) in CONVS and m.padding_mode == "zeros":
                override(m, _conv_forward)


def use_halo(model: Patched, device: torch.device) -> int:
    """Route the prepared 3x3 stride-1 convs with C = K = 32 / 48 through `halo_conv` (`conv_ep` without BN affine).

    A gated library: call only when the card lists `halo_conv` (after `prepare_convs`); returns how many. It runs the
    maps big enough for it (`halo_conv.supported`), any batch, with a residual in the epilogue.
    """
    halo_conv.load(device)
    n = 0
    for m in model.modules():
        if (
            base_type(m) is nn.Conv2d
            and m.padding_mode == "zeros"
            and m.groups == 1
            and tuple(m.dilation) == (1, 1)
            and (m.in_channels, m.out_channels) in halo_conv.SHAPES
            and m.weight.shape[2:] == (3, 3)
            and tuple(m.stride) == (1, 1)
            and tuple(m.padding) == (1, 1)
        ):
            m._halo = True  # noqa: SLF001
            n += 1
    return n


# ------------------------------------------------------------------------------------------------ generic nets
class FusedConvBN(nn.Module):
    """`act(bn(conv(x)))` as `conv_ep(conv, x, s, t, act)`: same math, the BN affine in fp32 in the epilogue.

    Build it on the target device: the affine is not a buffer, so `.to()` does not move it.
    """

    def __init__(self, conv: Patched, bn: Patched, act: int) -> None:
        """Fuse `conv`, eval-mode `bn` and the activation code `act` (call while the modules are fp32)."""
        super().__init__()
        self.conv = conv
        self.act = act
        self.s, self.t = bn_affine(bn, conv)  # plain attributes: the fp16 cast must not reach the fp32 affine

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fused conv -> BN -> activation."""
        return conv_ep(self.conv, x, self.s, self.t, self.act)


def fuse_sequentials(model: Patched) -> int:
    """Replace `conv -> BatchNorm [-> activation]` runs inside every `nn.Sequential` by `FusedConvBN`.

    The BN and activation slots become `nn.Identity` (indices and state-dict keys of the conv are unchanged). Only
    plain BatchNorm modules fuse (BatchNormAct2d: `patch_norms`). Inner Sequentials go first, so a ReLU, ReLU6 or Mish
    right after a nested `Sequential(conv, BN)` (upstream's `Sequential(convbn_3d(...), nn.ReLU())`) joins its
    epilogue too: exact for the first two, which commute with the fp16 rounding. Returns the number of fused runs.
    """
    n = 0
    for seq in reversed([m for m in model.modules() if isinstance(m, nn.Sequential)]):
        children = list(seq._modules.items())  # noqa: SLF001 - in-place slot replacement
        i = 0
        while i < len(children):
            name, m = children[i]
            if _join_act(m, children[i + 1][1] if i + 1 < len(children) else None):
                seq._modules[children[i + 1][0]] = nn.Identity()  # noqa: SLF001
                i += 2
                continue
            if not (
                isinstance(m, CONVS)
                and m.padding_mode == "zeros"
                and i + 1 < len(children)
                and base_type(children[i + 1][1]) in BATCH_NORMS
            ):
                i += 1
                continue
            act, j = 0, i + 2
            if j < len(children) and (code := act_code(children[j][1])):
                act, j = code, j + 1
            seq._modules[name] = FusedConvBN(m, children[i + 1][1], act)  # noqa: SLF001
            for k in range(i + 1, j):
                seq._modules[children[k][0]] = nn.Identity()  # noqa: SLF001
            n += 1
            i = j
    return n


def fuse_acts(model: Patched) -> None:
    """`conv -> activation` and `InstanceNorm2d -> activation` inside every `nn.Sequential`: one kernel each.

    The activation joins the epilogue of the module before it (`prepare_convs`, `patch_norms`), its slot becomes
    `nn.Identity`. Exact for ReLU, one rounding to fp16 less for the others.
    A conv whose `forward` is replaced afterwards must apply its `_act` itself, or the activation is lost.
    """
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        for (_, m), (name, nxt) in itertools.pairwise(list(seq._modules.items())):  # noqa: SLF001
            conv = base_type(m) in CONVS and m.padding_mode == "zeros"
            if (conv or _plain_instance_norm(m)) and (code := act_code(nxt)):
                m._act = code  # noqa: SLF001
                seq._modules[name] = nn.Identity()  # noqa: SLF001


def _join_act(m: nn.Module, nxt: nn.Module | None) -> bool:
    """Make a ReLU, ReLU6 or Mish `nxt` the activation of `m`, a nested Sequential that ends in a `FusedConvBN`."""
    last: nn.Module | None = m
    while isinstance(last, nn.Sequential):
        last = next((c for c in reversed(last) if not isinstance(c, nn.Identity)), None)
    code = None if nxt is None else act_code(nxt)
    if code not in {ACT["relu"], ACT["relu6"], ACT["mish"]}:
        return False
    if m is last or not isinstance(last, FusedConvBN) or last.act:
        return False
    last.act = code
    return True


def _leaves(m: nn.Module) -> list[nn.Module]:
    if isinstance(m, nn.Sequential):
        return [leaf for c in m for leaf in _leaves(c)]
    return [] if isinstance(m, nn.Identity) else [m]


def conv_residual(seq: nn.Module, x: torch.Tensor, r: torch.Tensor | None, act: int = 0) -> torch.Tensor:
    """`act(seq(x) + r)` with the residual add and the activation in the epilogue of `seq`'s last conv run.

    `r` None: no residual. `seq`: a (nested) Sequential after `fuse_sequentials` that ends in a `FusedConvBN` without
    activation. One rounding to fp16 instead of two (`seq`'s output, then the sum), and no separate add / activation
    pass.

    Raises:
        TypeError: `seq` does not end in such a `FusedConvBN`.
    """
    *head, last = _leaves(seq) or [seq]
    if not isinstance(last, FusedConvBN) or last.act:
        msg = f"conv_residual: needs a Sequential ending in a FusedConvBN without activation, got {seq}"
        raise TypeError(msg)
    for m in head:
        x = m(x)
    return conv_ep(last.conv, x, last.s, last.t, act, r=r)


def basic_block(m: Patched, x: torch.Tensor) -> torch.Tensor:
    """The forward of PSMNet's 2-D `BasicBlock` (`conv1`, `conv2`, `downsample`), the skip in `conv2`'s epilogue."""
    y = m.conv1(x)
    return conv_residual(m.conv2, y, x if m.downsample is None else m.downsample(x))


def stereo_hourglass(hg: Patched, x: torch.Tensor) -> torch.Tensor:
    """GwcNet's 3D `hourglass` forward (`conv1`..`conv6`, `redir1`, `redir2`) with both skips in the conv epilogues.

    Upstream: `relu(conv5(bottom) + redir2(low))`, then `relu(conv6(up) + redir1(x))`.
    """
    low = hg.conv2(hg.conv1(x))
    up = conv_residual(hg.conv5, hg.conv4(hg.conv3(low)), hg.redir2(low), ACT["relu"])
    del low
    return conv_residual(hg.conv6, up, hg.redir1(x), ACT["relu"])


# ------------------------------------------------------------------------------------------------ upsampling
def up_deconv(conv: nn.Conv2d) -> nn.ConvTranspose2d:
    """`conv(nearest_2x(x))` (3x3, padding 1, stride 1) as one transposed conv of `x` (exact up to rounding).

    4 instead of 9 multiply-adds per output pixel and input channel, and no upsampled input map.

    Raises:
        ValueError: `conv` is not a plain 3x3 stride-1 padding-1 convolution.
    """
    plain = conv.padding_mode == "zeros" and conv.groups == 1 and conv.dilation == (1, 1)
    if conv.kernel_size != (3, 3) or conv.stride != (1, 1) or conv.padding != (1, 1) or not plain:
        msg = f"up_deconv: needs a 3x3 stride-1 padding-1 conv, got {conv}"
        raise ValueError(msg)
    w = conv.weight.detach()
    d = nn.ConvTranspose2d(
        conv.in_channels,
        conv.out_channels,
        4,
        stride=2,
        padding=1,
        bias=conv.bias is not None,
        device=w.device,
        dtype=w.dtype,
    )
    with torch.no_grad():
        d.weight.copy_(up_deconv_weight(w))
        if conv.bias is not None and d.bias is not None:
            d.bias.copy_(conv.bias.detach())
    return d


def prepare_generic(model: Patched, device: torch.device) -> int:
    """Kernels path for a plain CNN on `device` (fp32, eval): fused conv-BN-act runs, norm kernels, fp16 convs.

    The model code must then feed fp16 channels-last inputs and keep softmax / regression in fp32 itself. Returns the
    number of fused `Sequential` runs.

    Raises:
        KernelUnavailableError: See `load`.
    """
    load(device)
    model.eval()
    n = fuse_sequentials(model)
    patch_norms(model)
    prepare_convs(model)
    return n
