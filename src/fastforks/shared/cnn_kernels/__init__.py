"""Kernels-mode building blocks for CNNs: fp16 channels-last convolutions with an fp32 per-channel epilogue.

Shared by the kernels backends of the CNN stereo families (IGEV-Stereo and the cost-volume nets). The rules, measured in
our forks (v8, IGEV `cuda-kernels`, the stereo zoo `zoo_fastgen`):

- weights pure fp16, channels-last (NHWC / NDHWC); activations stay channels-last through every patched module
- BatchNorm is kept as an fp32 per-channel affine `(s, t)` applied in the conv epilogue: folding it into fp16 weights
  loses precision
- convs run as fp16-accumulate cuDNN graphs (`cudnn_hacc`, ConvTranspose as conv_dgrad); output channels are padded
  to a multiple of 8 and dropped again by `conv_ep`; bias / affine / residual / activation are one `igev` epilogue
- conv + epilogue as one CUTLASS kernel (`cutlass_conv`) for >= 128 output channels (64/96-channel convs are as fast
  or faster on cuDNN + a separate pass); a geometry CUTLASS does not support falls back to cuDNN for that module

Use: `load(device)` (raises if a library is unusable), compute BN affines with `bn_affine` while the model is fp32,
then `prepare_convs(model)`; or `prepare_generic(model, device)` for plain `Sequential(conv, BN, act)` nets. `tune`
(fixed-size models): the cuDNN convs, dilated ones included, run the fastest plan timed per geometry (`cudnn_hacc`).
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import cuda_device, linear
from fastforks._core.patch import base_type, is_base, override
from fastforks.kernels import cudnn_hacc, cutlass_conv, halo_conv, seg_conv
from fastforks.kernels import igev as igev_kernels
from fastforks.kernels.cudnn_hacc import conv_half_acc, deconv_half_acc
from fastforks.kernels.cutlass_conv import ConvEpiArgs, narrow_cfg
from fastforks.shared.bn_fold import bn_scale_shift
from fastforks.shared.up_deconv import up_deconv_weight

if TYPE_CHECKING:
    from fastforks._core.kernels import CubinModule

# A module this file patches: it carries our attributes (`_s`, `_bias32`, `_fuse`, ...) and a replaced `forward`;
# torch types every attribute of an `nn.Module` as `Tensor | Module`, which cannot describe that.
Patched: TypeAlias = Any
CL = torch.channels_last
# activation codes of the epilogue kernels (affine_act / cutlass_conv)
ACT = {"none": 0, "relu": 1, "leaky": 2, "tanh": 3, "sigmoid": 4, "relu6": 5, "silu": 6, "gelu": 7}
CONVS = (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)
BATCH_NORMS = (nn.BatchNorm2d, nn.BatchNorm3d)
FUSE_MIN_CHANNELS = 128
_CUTLASS_ACT = {ACT["none"]: 0, ACT["relu"]: 1, ACT["gelu"]: 4}  # ACT -> the cutlass_conv epilogue's act code
_ACT_MODULES = {nn.ReLU: ACT["relu"], nn.ReLU6: ACT["relu6"], nn.Sigmoid: ACT["sigmoid"], nn.Tanh: ACT["tanh"]}
_HALO_ACT = {ACT["none"]: 0, ACT["relu"]: 1}  # ACT -> halo_conv's act code
_LEAKY_SLOPE = 0.01  # the only LeakyReLU slope the kernels implement
_KERNELS: dict[int | None, CubinModule] = {}  # device index -> igev kernels (filled by load)
_CUTLASS: dict[int | None, cutlass_conv.FusedConvs] = {}  # device index -> cutlass_conv library
_HACC: dict[int | None, cudnn_hacc.CudnnHalfConv] = {}  # device index -> cudnn_hacc instance
_SEG: dict[int | None, seg_conv.SegConv] = {}  # device index -> seg_conv library (dilated convs; prepare_generic)


def load(device: torch.device) -> None:
    """Load the kernel libraries on `device`.

    Raises:
        KernelUnavailableError: A library has no usable binary, or cuDNN is unusable: there is no silent
            fallback to PyTorch convs.
    """
    k, fc = igev_kernels.load(device), cutlass_conv.load(device)
    _HACC[k.device.index] = cudnn_hacc.load(device)
    _KERNELS[k.device.index], _CUTLASS[k.device.index] = k, fc


def kernels(device: torch.device) -> CubinModule:
    """The `igev` kernel library loaded on `device` by `load`."""
    return _KERNELS[device.index]


def memory_format(dim: int) -> torch.memory_format:
    """Channels-last format for a 4-D or 5-D tensor."""
    return CL if dim == 4 else torch.channels_last_3d  # noqa: PLR2004 - 4-D: NCHW


def fused_cfg(pixels: int) -> int:
    """CUTLASS tile config, fixed size rule (RTX 5060 Ti): 128x128x32/3 stages, 64x128x64/4 for small problems."""
    return 0 if pixels >= 7000 else 1  # noqa: PLR2004 - measured crossover


def _rows(x: torch.Tensor) -> tuple[int, int, int] | None:
    """(pixels, channels, row stride) of a dense channels-last fp16 tensor, else None."""
    if x.dim() not in {4, 5} or not x.is_contiguous(memory_format=memory_format(x.dim())) or x.dtype != torch.float16:
        return None
    c = x.shape[1]
    return x.numel() // c, c, c


def epilogue(
    y: torch.Tensor,
    s: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    act: int = 0,
    r: torch.Tensor | None = None,
) -> torch.Tensor:
    """In place `y = act(y * s + t + r)`; `y` channels-last fp16, `s` / `t` fp32 `[C]` or None, `r` like `y` or None.

    Other layouts / dtypes run the same math in PyTorch (fp32, then cast back).
    """
    ry = _rows(y)
    if ry is None or (r is not None and (_rows(r) is None or r.shape != y.shape)):
        return _epilogue_torch(y, s, t, act, r)
    p, c, stride = ry
    vec = c % 8 == 0
    n = p * (c // 8) if vec else p * c
    rc = 0 if r is None else c
    name = ("affine_act8" if vec else "affine_act") + (
        "x" if act > ACT["relu6"] else ""
    )  # silu / gelu: extended kernels
    kernels(y.device).launch(name, *linear(n), y, stride, s, t, r, rc, p, c, act)
    return y


def _epilogue_torch(
    y: torch.Tensor, s: torch.Tensor | None, t: torch.Tensor | None, act: int, r: torch.Tensor | None
) -> torch.Tensor:
    shape = (1, -1) + (1,) * (y.dim() - 2)
    yf = y.float()
    if s is not None:
        yf = yf * s.view(shape)
    if t is not None:
        yf = yf + t.view(shape)
    if r is not None:
        yf = yf + r.float()
    acts = (
        lambda v: v,
        F.relu,
        lambda v: F.leaky_relu(v, _LEAKY_SLOPE),
        torch.tanh,
        torch.sigmoid,
        F.relu6,
        F.silu,
        F.gelu,
    )
    return y.copy_(acts[act](yf))


def _fusable(m: Patched, x: torch.Tensor, act: int, r: torch.Tensor | None) -> bool:
    return (
        getattr(m, "_fuse", False)
        and r is None
        and (act in {ACT["none"], ACT["relu"]} or (act in _CUTLASS_ACT and getattr(m, "_wave", False)))
        and x.dim() == 4  # noqa: PLR2004 - 2-D convs only
        and x.dtype == torch.float16
        and x.shape[0] == 1
        and x.is_contiguous(memory_format=CL)
    )


def conv_ep(  # noqa: PLR0913 - conv module, input and the epilogue terms
    m: Patched,
    x: torch.Tensor,
    s: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    act: int = 0,
    *,
    r: torch.Tensor | None = None,
    keep_pad: bool = False,
) -> torch.Tensor:
    """`act(conv(x) * s + t + r)` for a prepared conv module (Conv / ConvTranspose 2d / 3d, any groups).

    `t` defaults to the conv bias; with `s` (BatchNorm) pass `t = shift + bias * s` (`bn_affine` does). `keep_pad`
    keeps the zero output channels the weights were padded with.
    """
    if t is None and s is None:
        t = m._bias32  # noqa: SLF001 - set by prepare_convs
    if (
        getattr(m, "_halo", False)
        and s is None
        and act in _HALO_ACT
        and halo_conv.supported(x, m.weight, m.stride, m.padding)
        and (r is None or r.shape == (x.shape[0], m.out_channels, *x.shape[2:]))
    ):
        return halo_conv.conv3(x, m.weight, t, r, _HALO_ACT[act], 0)
    if _fusable(m, x, act, r):
        y = conv_fused(m, x, s, t, _CUTLASS_ACT[act])
        if y is not None:
            return y if y.shape[1] == m.out_channels or keep_pad else y[:, : m.out_channels]
    if getattr(m, "_seg", False) and act in {ACT["none"], ACT["relu"]}:
        y = conv_dilated(m, x, s, t, act, r)
        if y is not None:
            return y
    y = conv_raw(m, x)
    if s is not None or t is not None or act or r is not None:
        y = epilogue(y, s, t, act, r)
    if y.shape[1] != m.out_channels and not keep_pad:
        y = y[:, : m.out_channels]
    return y


def conv_relu_add(m: Patched, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """`relu(conv(x) + bias) + r` for a prepared conv module and a non-negative `r` (e.g. another ReLU's output).

    One CUTLASS kernel for a conv marked for it: its residual epilogue rounds the ReLU to fp16 and adds `r` in fp16,
    the result of `conv_ep(m, x, act=ACT["relu"]) + r` (its final ReLU is the identity for `r >= 0`); other convs run
    exactly that.
    """
    if _fusable(m, x, ACT["relu"], None) and r.shape[1] == m.weight.shape[0] and _rows(r) and r.data_ptr() % 16 == 0:
        y = conv_fused(m, x, None, m._bias32, 3, res=r)  # noqa: SLF001 - set by prepare_convs
        if y is not None:
            return y
    return conv_ep(m, x, act=ACT["relu"]) + r


def conv_ep_into(  # noqa: PLR0913 - conv module, input, destination and the epilogue terms
    m: Patched,
    x: torch.Tensor,
    dest: torch.Tensor,
    c0: int,
    *,
    s: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    act: int = 0,
) -> None:
    """`conv_ep(m, x, s, t, act, keep_pad=True)` written into `dest[:, c0 : c0 + K]` (K: the padded output channels).

    The same conv plan and epilogue as `conv_ep`, without its output tensor and the copy into `dest`: the CUTLASS
    kernel stores into the slice (`conv_fused`'s `out`), a cuDNN conv writes it (`cudnn_hacc` `conv_into`) and the
    epilogue runs on it at `dest`'s row stride. `dest`: a channels-last fp16 `[1, C, H, W]` buffer, `c0` a multiple
    of 8. Other convs (dilated, transposed, 3-D) run `conv_ep` and copy.
    """
    if t is None and s is None:
        t = m._bias32  # noqa: SLF001 - set by prepare_convs
    k = m.weight.shape[0]
    aligned = c0 % 8 == 0 and k % 8 == 0 and dest.data_ptr() % 16 == 0
    if aligned and _fusable(m, x, act, None) and conv_fused(m, x, s, t, _CUTLASS_ACT[act], out=(dest, c0)) is not None:
        return
    y = dest[:, c0 : c0 + k]
    pad, st, dil = m.padding, m.stride, m.dilation
    plain = (
        getattr(m, "_hacc", False)
        and x.dim() == 4  # noqa: PLR2004 - 2-D convs
        and x.is_contiguous(memory_format=CL)
        and len(set(pad)) == 1
        and len(set(st)) == 1
        and set(dil) == {1}
        and dest.is_contiguous(memory_format=CL)
        and dest.shape[0] == 1
        and dest.dtype == torch.float16
        and aligned
    )
    if not plain:
        y.copy_(conv_ep(m, x, s, t, act, keep_pad=True))
        return
    _HACC[x.device.index].conv_into(x, m.weight, y, pad[0], st[0], tune=getattr(m, "_hacc_tune", False))
    if s is not None or t is not None or act:
        p, c = y.shape[2] * y.shape[3], dest.shape[1]
        name = "affine_act8" + ("x" if act > ACT["relu6"] else "")
        kernels(y.device).launch(name, *linear(p * (k // 8)), y, c, s, t, None, 0, p, k, act)


def conv_raw(m: Patched, x: torch.Tensor) -> torch.Tensor:
    """The convolution of a prepared conv module without bias, channels-last (padded output channels included)."""
    if getattr(m, "_hacc", False):
        tune = getattr(m, "_hacc_tune", False)
        return conv_half_acc(x, m.weight, None, list(m.padding), list(m.stride), list(m.dilation), tune=tune)
    if getattr(m, "_hacc_t", False):
        return deconv_half_acc(x, m.weight, list(m.padding), list(m.stride), list(m.output_padding))
    mf = memory_format(x.dim())
    if isinstance(m, (nn.ConvTranspose2d, nn.ConvTranspose3d)):
        f = F.conv_transpose2d if x.dim() == 4 else F.conv_transpose3d  # noqa: PLR2004
        return f(x, m.weight, None, m.stride, m.padding, m.output_padding, m.groups, m.dilation).contiguous(
            memory_format=mf
        )
    f = F.conv2d if x.dim() == 4 else F.conv3d  # noqa: PLR2004
    return f(x, m.weight, None, m.stride, m.padding, m.dilation, m.groups).contiguous(memory_format=mf)


def conv_dilated(  # noqa: PLR0913, PLR0917 - conv module, input and the epilogue terms
    m: Patched,
    x: torch.Tensor,
    s: torch.Tensor | None,
    t: torch.Tensor | None,
    act: int,
    r: torch.Tensor | None,
) -> torch.Tensor | None:
    """`act(conv(x) * s + t + r)` of a dilated conv (`_seg`) as one `seg_conv` CUTLASS kernel (fp16 accumulation).

    Only for `act` none / relu, a dense 16-byte aligned channels-last fp16 `x` (and `r` of the output's shape); else
    None and the caller runs the conv + epilogue.
    """
    if x.dim() != 4 or _rows(x) is None or x.data_ptr() % 16:  # noqa: PLR2004 - 2-D convs
        return None
    n, _, h, w = x.shape
    k = m.weight.shape[0]
    (kh, kw), (ph, pw), (sh, sw), (dh, dw) = m.kernel_size, m.padding, m.stride, m.dilation
    ho, wo = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1, (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if r is not None and (r.shape != (n, k, ho, wo) or _rows(r) is None or r.data_ptr() % 16):
        return None
    y = torch.empty((n, k, ho, wo), device=x.device, dtype=x.dtype, memory_format=CL)
    geo = {"padding": (ph, pw), "stride": (sh, sw), "dilation": (dh, dw), "act": act}
    return y if _SEG[x.device.index].conv(x, m.weight, y, s, t, r, **geo) else None


def cutlass(  # noqa: PLR0913, PLR0917 - the kernel's argument list
    cfg: int,
    x: torch.Tensor,
    w: torch.Tensor,
    hw: tuple[int, int],
    e: ConvEpiArgs,
    padding: tuple[int, int] | None = None,
    stride: int = 1,
) -> bool:
    """One CUTLASS launch; `w` is the channels-last `[K, C, R, S]` weight. False: geometry not supported."""
    return _CUTLASS[x.device.index].conv(cfg, x, w.permute(0, 2, 3, 1), hw, e, stride=stride, padding=padding)


def conv_fused(  # noqa: PLR0913, PLR0917 - conv module, input, epilogue terms and destinations
    m: Patched,
    x: torch.Tensor,
    s: torch.Tensor | None,
    t: torch.Tensor | None,
    act: int,
    out: tuple[torch.Tensor, int] | None = None,
    out2: tuple[torch.Tensor, int] | None = None,
    res: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """2-D conv + epilogue as one CUTLASS kernel; None if the geometry is unsupported (the module then uses cuDNN).

    The decision is per input size: a size the kernel rejected is remembered on the module and goes straight to
    cuDNN; other sizes keep the kernel (`fuse_ok`).

    `res` (with the kernel's `act` 3, not `ACT`): the ResidualBlock tail `relu(res + relu(conv * s + t))`, `res` a
    dense channels-last fp16 tensor of the output's shape.

    `out` / `out2`: `(buffer, channel offset)` destinations inside wider channels-last fp16 buffers (`out2`: a second
    copy with the same shape); the offset is a multiple of 8 and the output's channels fit behind it.

    A batch runs as one launch per image (the kernel convolves one image).

    Raises:
        RuntimeError: `out` / `out2` / `res` do not fit the output, or `res` is combined with `out`.
    """
    n, _, h, w = x.shape
    bad = m.__dict__.get("_fuse_bad")
    if bad is not None and (h, w) in bad:
        return None
    k = m.weight.shape[0]
    (kh, kw), (ph, pw), (st, _) = m.kernel_size, m.padding, m.stride
    ho, wo = (h + 2 * ph - kh) // st + 1, (w + 2 * pw - kw) // st + 1
    if out is None:
        y = torch.empty((n, k, ho, wo), device=x.device, dtype=x.dtype, memory_format=CL)
        yp, ys = y.data_ptr(), k
    else:
        y, c0 = out
        _check_dest(out, n, k, (ho, wo), "out")
        if res is not None:  # the kernel reads the residual at the output's row stride
            msg = "conv_fused: `res` with `out` is not supported"
            raise RuntimeError(msg)
        yp, ys = y.data_ptr() + 2 * c0, y.shape[1]
    y2p = None
    if out2 is not None:
        _check_dest(out2, n, k, (ho, wo), "out2")
        if out2[0].shape != y.shape:
            msg = f"conv_fused: out2 {tuple(out2[0].shape)} must have the shape of out {tuple(y.shape)}"
            raise RuntimeError(msg)
        y2p = out2[0].data_ptr() + 2 * out2[1]
    if res is not None and (res.shape != (n, k, ho, wo) or _rows(res) is None or res.data_ptr() % 16):
        msg = f"conv_fused: res must be dense channels-last fp16 ({n}, {k}, {ho}, {wo}) tensor, got {tuple(res.shape)}"
        raise RuntimeError(msg)
    sp, tp = 0 if s is None else s.data_ptr(), 0 if t is None else t.data_ptr()
    rp = 0 if res is None else res.data_ptr()
    wave = k < FUSE_MIN_CHANNELS or getattr(m, "_wave", False)
    cfg = narrow_cfg(ho * wo, k, x.device) if wave else fused_cfg(ho * wo)
    step = 2 * ho * wo * ys  # bytes per image of `y` / `out2` (fp16); `res` has the row stride of `y`
    for i in range(n):
        o = i * step
        e = ConvEpiArgs(2, act, rp and rp + o, ys, yp + o, ys, None, ys, y2p and y2p + o, None, sp, tp)
        if not cutlass(cfg, x[i : i + 1], m.weight, (h, w), e, padding=(ph, pw), stride=st):
            m.__dict__.setdefault("_fuse_bad", set()).add((h, w))  # this input size runs on cuDNN from now on
            return None
    return y


def fuse_ok(m: Patched, h: int, w: int) -> bool:
    """`m` is marked for the CUTLASS kernel and an `h` x `w` input was not rejected by it before."""
    return getattr(m, "_fuse", False) and (h, w) not in m.__dict__.get("_fuse_bad", ())


def _check_dest(dest: tuple[torch.Tensor, int], n: int, k: int, hw: tuple[int, int], name: str) -> None:
    """`dest = (y, c0)` can take `n` `k`-channel outputs of size `hw` at channel offset `c0` (16-byte stores)."""
    (y, c0), (ho, wo) = dest, hw
    if not (
        y.dim() == 4  # noqa: PLR2004 - NCHW
        and y.dtype == torch.float16
        and y.is_contiguous(memory_format=CL)
        and tuple(y.shape[2:]) == (ho, wo)
        and y.shape[0] == n
        and y.data_ptr() % 16 == 0
    ):
        msg = f"conv_fused: {name} must be a channels-last fp16 ({n}, C, {ho}, {wo}) buffer, got {tuple(y.shape)}"
        raise RuntimeError(msg)
    if c0 < 0 or c0 % 8 or c0 + k > y.shape[1]:
        msg = f"conv_fused: {name} channel offset {c0} must be a multiple of 8 with {c0} + {k} <= {y.shape[1]}"
        raise RuntimeError(msg)


# ------------------------------------------------------------------------------------------------ norms
def bn_affine(bn: Patched, conv: Patched = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Eval BatchNorm as an fp32 affine `(s, t)`; with `conv`, its bias goes into `t` (call before the fp16 cast)."""
    s, t = bn_scale_shift(bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
    if conv is not None and conv.bias is not None:
        t = t + conv.bias.float() * s
    return s.contiguous(), t.contiguous()


def fold_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> None:
    """Fold an eval BatchNorm into the conv before it, in place (call before the fp16 cast; `bn` is then a no-op).

    The conv then outputs the BatchNorm's scale: an unnormalised conv output can exceed float16 where the normalised
    one does not, also when `conv_ep` applies the BatchNorm in its epilogue (the raw conv is stored as float16 first).
    """
    s, t = bn_affine(bn, conv)
    with torch.no_grad():
        conv.weight.mul_(s.to(conv.weight.dtype).view(-1, *[1] * (conv.weight.dim() - 1)))
    conv.bias = nn.Parameter(t.to(conv.weight.dtype))
    for name, v in (("running_mean", 0.0), ("running_var", 1.0 - bn.eps), ("weight", 1.0), ("bias", 0.0)):
        getattr(bn, name).data.fill_(v)


_STATS_CHUNK_BYTES = 1 << 25  # fp32 temporary of one statistics pass: 32 MiB


_STATS_BLOCKS = 288  # in_stats8 blocks per sample (8 per SM of a 36-SM GPU), fixed: the sums do not depend on the GPU
_STATS_MAX_C = 2048  # in_stats8: 8 channels per thread, 256 threads


def _stats_kernel(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`igev.in_stats8` + `in_finish` on a dense channels-last fp16 `x`: fp32 `[N, C]` pairs, else None.

    eps >= 0: the instance-norm affine (rstd, -mean * rstd); eps < 0: (mean, biased variance). One read of `x`, no fp32
    copy (the torch path below converts the map, 2 full passes + a 2x-sized temporary).
    """
    rows = _rows(x)
    k = _KERNELS.get(x.device.index) if x.is_cuda else None
    if rows is None or k is None or x.shape[1] % 8 or x.shape[1] > _STATS_MAX_C or x.data_ptr() % 16:
        return None
    n, c = x.shape[:2]
    p = rows[0] // n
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


def instance_norm(x: torch.Tensor, eps: float, act: int = 0) -> torch.Tensor:
    """`act(InstanceNorm(x))` (no affine) in place on a channels-last `x`, one epilogue per sample."""
    got = _stats_kernel(x, eps)
    if got is not None:
        rstd, shift = got
    else:
        mean, var = instance_stats(x)
        rstd = torch.rsqrt(var + eps)
        shift = -mean * rstd
    if x.shape[0] == 1:
        return epilogue(x, rstd.view(-1).contiguous(), shift.view(-1).contiguous(), act)
    for i in range(x.shape[0]):  # the epilogue's scale / shift are per channel
        epilogue(x[i : i + 1], rstd[i].view(-1).contiguous(), shift[i].view(-1).contiguous(), act)
    return x


def _instance_norm_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    return instance_norm(x.contiguous(memory_format=CL), self.eps)


def _bn_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    y = epilogue(x, self._s, self._t, self._act)
    return y if self._post is None else self._post(y)


def act_code(m: Patched) -> int | None:
    """Epilogue code of an activation module (None: not implemented by the kernels)."""
    if m is None or isinstance(m, nn.Identity):
        return 0
    if isinstance(m, nn.LeakyReLU):
        return ACT["leaky"] if abs(m.negative_slope - _LEAKY_SLOPE) < 1e-12 else None  # noqa: PLR2004
    return _ACT_MODULES.get(base_type(m))


def patch_norms(model: Patched) -> None:
    """Standalone BatchNorm (incl. timm's BatchNormAct2d) and InstanceNorm2d (no affine) as layout-preserving kernels.

    A BatchNorm whose `_s` is already set keeps it (the caller fused it). Call while the model is fp32.
    """
    for m in model.modules():
        if isinstance(m, BATCH_NORMS):
            if not hasattr(m, "_s"):
                m._s, m._t = bn_affine(m)  # noqa: SLF001
            a = getattr(m, "act", None)  # BatchNormAct2d: the activation lives in the BN module
            code = act_code(a)
            m._act, m._post = (0, a) if code is None else (code, None)  # noqa: SLF001
            override(m, _bn_forward)
        elif is_base(m, nn.InstanceNorm2d) and not m.affine and not m.track_running_stats:
            override(m, _instance_norm_forward)  # torch's returns NCHW for an NHWC input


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
    return conv_ep(self, x)


HACC_DECONV_CHANNELS = 64  # `hacc_padded_deconvs`: at most this many input channels


def hacc_padded_deconvs(model: nn.Module, max_in_channels: int = HACC_DECONV_CHANNELS) -> int:
    """Run a prepared model's output-padded `ConvTranspose3d`s (groups and dilation 1) through `cudnn_hacc` too.

    `prepare_convs` leaves them on torch's fp32-accumulate data gradient; a model opts in where its goldens validate it.
    Only those with at most `max_in_channels` input channels: the stride-2 3x3x3 stereo-hourglass upsampling on an RTX
    5060 Ti, 64 -> 32 at 24 x 68 x 120: 3.61 -> 1.35 ms, but 128 -> 64 at 12 x 34 x 60: 0.37 -> 1.01 ms (cuDNN's first
    half-compute plan). Returns the number of convs marked.
    """
    n = 0
    for m in model.modules():
        if (
            base_type(m) is nn.ConvTranspose3d
            and any(m.output_padding)
            and m.groups == 1
            and all(d == 1 for d in m.dilation)
            and m.in_channels <= max_in_channels
        ):
            m.weight.data = m.weight.data.contiguous(memory_format=memory_format(m.weight.dim()))
            m._hacc_t = True  # noqa: SLF001
            n += 1
    return n


def _mark_hacc(model: Patched, *, tune: bool = False) -> None:
    """Mark the fp16 convs cuDNN's fp16-accumulate graphs support.

    Groups 1, dilation 1 (any with `tune`: the first heuristic plan of a dilated conv can be several times slower than
    torch's), zero padding, no output padding; conv output channels are zero-padded to a multiple of 8 (`conv_ep` drops
    them).
    """
    for m in model.modules():
        if (
            base_type(m) in {nn.ConvTranspose2d, nn.ConvTranspose3d}
            and m.groups == 1
            and all(d == 1 for d in m.dilation)
            and not any(m.output_padding)
        ):
            m.weight.data = m.weight.data.contiguous(memory_format=memory_format(m.weight.dim()))
            m._hacc_t = True  # noqa: SLF001
        if (
            base_type(m) in {nn.Conv2d, nn.Conv3d}
            and m.groups == 1
            and (tune or all(d == 1 for d in m.dilation))
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
        ):
            w = m.weight.data
            if w.shape[0] % 8:
                pad = torch.zeros((8 - w.shape[0] % 8, *w.shape[1:]), dtype=w.dtype, device=w.device)
                w = torch.cat([w, pad], 0)
                if m._bias32 is not None:  # noqa: SLF001
                    m._bias32 = torch.cat([m._bias32, m._bias32.new_zeros(pad.shape[0])]).contiguous()  # noqa: SLF001
            m.weight.data = w.contiguous(memory_format=memory_format(w.dim()))
            m._hacc = True  # noqa: SLF001
            m._hacc_tune = tune  # noqa: SLF001


def _fuse_rule(m: Patched, min_channels: int = FUSE_MIN_CHANNELS) -> bool:
    return (
        is_base(m, nn.Conv2d)
        and m.groups == 1
        and tuple(m.dilation) == (1, 1)
        and m.stride[0] == m.stride[1]
        and m.weight.shape[0] >= min_channels
        and m.weight.shape[0] % 8 == 0
        and m.weight.shape[1] % 8 == 0
        and isinstance(m.padding, tuple)
        and m.padding_mode == "zeros"
    )


def _seg_rule(m: Patched) -> bool:
    return (
        is_base(m, nn.Conv2d)
        and m.groups == 1
        and tuple(m.dilation) != (1, 1)
        and m.out_channels % 8 == 0
        and m.in_channels % 8 == 0
        and isinstance(m.padding, tuple)
        and m.padding_mode == "zeros"
    )


def prepare_convs(model: Patched, *, fuse: bool = True, tune: bool = False) -> None:
    """Cast `model` to fp16 and route every conv through `conv_ep`.

    Keeps an fp32 copy of each conv bias (`_bias32`), makes weights channels-last, marks the fp16-accumulate cuDNN
    convs (`tune`: see the module docstring) and (with `fuse`) the CUTLASS-fused ones. Convs with a padding mode other
    than zeros keep PyTorch.
    """
    model.half()
    for m in model.modules():
        if isinstance(m, CONVS):
            m._bias32 = None if m.bias is None else m.bias.float().contiguous()  # noqa: SLF001
            m.weight.data = m.weight.data.contiguous(memory_format=memory_format(m.weight.dim()))
    _mark_hacc(model, tune=tune)
    for m in model.modules():
        if base_type(m) in CONVS and m.padding_mode == "zeros":
            override(m, _conv_forward)
            m._fuse = fuse and _fuse_rule(m)  # noqa: SLF001


def fuse_narrow(model: Patched, min_channels: int = 64) -> int:
    """Also route the convs with `min_channels <= out < 128` through the CUTLASS kernel (narrow tiles).

    Call after `prepare_convs`; returns how many. For the BatchNorm context encoders, where it beats cuDNN + a separate
    pass.
    """
    n = 0
    for m in model.modules():
        if (
            base_type(m) in CONVS
            and m.padding_mode == "zeros"
            and not getattr(m, "_fuse", False)
            and _fuse_rule(m, min_channels)
        ):
            m._fuse = True  # noqa: SLF001
            n += 1
    return n


def use_halo(model: Patched, device: torch.device) -> int:
    """Route the prepared 3x3 stride-1 convs with C = K = 32 / 48 through `halo_conv` (`conv_ep` without BN affine).

    A gated library: call only when the card lists `halo_conv` (after `prepare_convs`); returns how many. Any batch, a
    residual in the epilogue; without residual the bits of the CUTLASS narrow kernel (`conv_fused`), else those of a
    float32 epilogue over an fp16-accumulated conv (no longer cuDNN's sum order).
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


class FirstChannels(nn.Module):
    """`x[:, :n]`."""

    def __init__(self, n: int) -> None:
        """Keep the first `n` channels."""
        super().__init__()
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The first `n` channels of `x` (a view)."""
        return x[:, : self.n]


def pad_deconv_out(m: nn.Module) -> nn.Module:
    """`m` with its output channels zero-padded to a multiple of 8, the padding sliced off after it (call while fp32).

    cuDNN's fp16 NHWC transposed-conv kernels need 8 | output channels; with 9 channels (the superpixel upsampling
    weights of LAS2) a layout transform of the full-resolution output runs around the conv.

    Raises:
        TypeError: `m` is not a `ConvTranspose2d` with groups 1.
    """
    if not isinstance(m, nn.ConvTranspose2d) or m.groups != 1:
        msg = f"pad_deconv_out: needs a ConvTranspose2d with groups 1, got {m}"
        raise TypeError(msg)
    k = -(-m.out_channels // 8) * 8
    if k == m.out_channels:
        return m
    d = copy.deepcopy(m)
    w = m.weight.detach()
    d.weight = nn.Parameter(torch.cat((w, w.new_zeros(w.shape[0], k - m.out_channels, *w.shape[2:])), 1))
    if m.bias is not None:
        b = m.bias.detach()
        d.bias = nn.Parameter(torch.cat((b, b.new_zeros(k - m.out_channels))))
    d.out_channels = k
    return nn.Sequential(d, FirstChannels(m.out_channels))


def fuse_sequentials(model: Patched) -> int:
    """Replace `conv -> BatchNorm [-> activation]` runs inside every `nn.Sequential` by `FusedConvBN`.

    The BN and activation slots become `nn.Identity` (indices and state-dict keys of the conv are unchanged). Only
    plain BatchNorm modules fuse (BatchNormAct has its own activation). Inner Sequentials go first, so a ReLU / ReLU6
    right after a nested `Sequential(conv, BN)` (upstream's `Sequential(convbn_3d(...), nn.ReLU())`) joins its
    epilogue too: exact, both commute with the fp16 rounding. Returns the number of fused runs.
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


def _join_act(m: nn.Module, nxt: nn.Module | None) -> bool:
    """Make a ReLU / ReLU6 `nxt` the activation of `m`, a nested Sequential whose output is a plain `FusedConvBN`."""
    last: nn.Module | None = m
    while isinstance(last, nn.Sequential):
        last = next((c for c in reversed(last) if not isinstance(c, nn.Identity)), None)
    code = None if nxt is None else act_code(nxt)
    if m is last or not isinstance(last, FusedConvBN) or last.act or code not in {ACT["relu"], ACT["relu6"]}:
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


def stereo_hourglass(hg: Patched, x: torch.Tensor) -> torch.Tensor:
    """GwcNet's 3D `hourglass` forward (`conv1`..`conv6`, `redir1`, `redir2`) with both skips in the conv epilogues.

    Upstream: `relu(conv5(bottom) + redir2(low))`, then `relu(conv6(up) + redir1(x))`.
    """
    low = hg.conv2(hg.conv1(x))
    up = conv_residual(hg.conv5, hg.conv4(hg.conv3(low)), hg.redir2(low), ACT["relu"])
    del low
    return conv_residual(hg.conv6, up, hg.redir1(x), ACT["relu"])


def fuse_selective(model: Patched, ratio: int = 4) -> int:
    """Keep the CUTLASS conv + epilogue only for stride > 1 convs and 1x1 expansions (out >= `ratio` x in channels).

    Call after `prepare_convs` / `prepare_generic`. The kept convs choose tiles by wave count (`narrow_cfg`, also for
    >= 128 channels) and may fuse GELU; every other conv runs on cuDNN fp16-accumulate + the epilogue pass. Rule from
    per-conv GPU times (CUDA graphs) on LAS2 at 384x1248 and 994x1482: the 128-wide tile configs of `fused_cfg` were up
    to 2x slower than the wave rule, and cuDNN beat every config on 1x1 projections and stride-1 3x3 convs by up to
    1.5x. Returns the number of convs kept on CUTLASS.
    """
    n = 0
    for m in model.modules():
        if getattr(m, "_fuse", False):
            k, c, kh, kw = m.weight.shape
            keep = m.stride[0] > 1 or (kh == kw == 1 and k >= ratio * c)
            m._fuse = m._wave = keep  # noqa: SLF001
            n += keep
    return n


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


def prepare_generic(
    model: Patched, device: torch.device, *, fuse: bool = True, tune: bool = False, dilated: bool = False
) -> int:
    """Kernels path for a plain CNN on `device` (fp32, eval): fused conv-BN-act runs, norm kernels, fp16 convs.

    The model code must then feed fp16 channels-last inputs and keep softmax / regression in fp32 itself. Returns the
    number of fused `Sequential` runs. `dilated` (the card lists `seg_conv`): dilated 2-D convs with 8-aligned channels
    run with their epilogue as one `seg_conv` CUTLASS kernel (`conv_dilated`) instead of cuDNN + a separate pass.

    Raises:
        KernelUnavailableError: See `load`.
    """
    load(device)
    model.eval()
    n = fuse_sequentials(model)
    patch_norms(model)
    prepare_convs(model, fuse=fuse, tune=tune)
    if dilated:
        _SEG[cuda_device(device).index] = seg_conv.load(device)
        for m in model.modules():
            if _seg_rule(m):
                m._seg = True  # noqa: SLF001
    return n
