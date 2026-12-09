"""Compare every shipped BatchNorm-fold arithmetic with `shared/bn_fold.fold_conv_bn` (random fp32 tensors, CPU).

Run: PYTHONPATH=src python tools/fold_core/measure.py > tools/fold_core/measure.txt   (capped unit, see survey.md)
Variants re-state the op order of the quoted shipped code (file list in survey.md); `torch_fuse` and `cnn_kernels` call
the real functions. ulp = spacing of the float32 / float16 neighbour of the core value.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from fastforks.shared.bn_fold import fold_conv_bn

EPS = 1e-5


def _ulp(a: torch.Tensor, b: torch.Tensor, dt: torch.dtype) -> tuple[int, float]:
    """(# elements that differ, max |a-b| in ulps of the dtype at b's magnitude)."""
    a, b = a.to(dt), b.to(dt)
    d = a != b
    if not d.any():
        return 0, 0.0
    sp = (torch.nextafter(b, torch.full_like(b, float("inf"))) - b).abs().float()
    return int(d.sum()), float(((a.float() - b.float()).abs() / sp)[d].max())


def _mk(kind: str) -> tuple[nn.Module, nn.BatchNorm2d]:
    g = torch.Generator().manual_seed(0)
    n = 256
    conv = {
        "conv": nn.Conv2d(32, n, 3), "conv_nobias": nn.Conv2d(32, n, 3, bias=False),
        "depthwise": nn.Conv2d(n, n, 3, groups=n, bias=False), "convT": nn.ConvTranspose2d(32, n, 3),
    }[kind]  # fmt: skip
    for p in conv.parameters():
        p.data.normal_(0, 0.1, generator=g)
    bn = nn.BatchNorm2d(n, eps=EPS)
    bn.running_mean.normal_(0, 2, generator=g)
    bn.running_var.copy_(torch.rand(n, generator=g) * 3 + 0.01)
    bn.weight.data.normal_(1, 0.5, generator=g)
    bn.bias.data.normal_(0, 1, generator=g)
    return conv.eval(), bn.eval()


def _shape(conv: nn.Module, w: torch.Tensor) -> list[int]:
    s = [1] * w.dim()
    s[1 if isinstance(conv, nn.ConvTranspose2d) else 0] = -1
    return s


def v_core(conv: nn.Module, bn: nn.BatchNorm2d, dt: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    cb = None if conv.bias is None else conv.bias.data
    return fold_conv_bn(conv.weight.data, cb, bn.weight.data, bn.bias.data, bn.running_mean, bn.running_var, bn.eps,
                        transposed=isinstance(conv, nn.ConvTranspose2d), dtype=dt)  # fmt: skip


def _gen(conv: nn.Module, bn: nn.BatchNorm2d, *, dbl: bool, div: bool, order: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generic re-statement: precision (fp32 / fp64), g / sqrt vs g * rsqrt, bias order."""
    f = (lambda t: t.double()) if dbl else (lambda t: t.float())
    g, beta, m, v = f(bn.weight.data), f(bn.bias.data), f(bn.running_mean), f(bn.running_var)
    s = g / torch.sqrt(v + bn.eps) if div else g * torch.rsqrt(v + bn.eps)
    w = f(conv.weight.data) * s.view(_shape(conv, conv.weight))
    cb = f(conv.bias.data) if conv.bias is not None else torch.zeros_like(s)
    if order == "t_plus_cb_s":  # t = beta - m*s ; b = cb*s + t   (core order)
        b = cb * s + (beta - m * s)
    elif order == "cb_minus_m_s_beta":  # b = (cb - m) * s + beta
        b = (cb - m) * s + beta
    else:  # cb*s accumulated onto double t (rtmo / _fold64 style), same as t_plus_cb_s in exact math
        b = (beta - m * s) + cb * s
    return w, b


def v_torch_fuse(conv: nn.Module, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    f = fuse_conv_bn_eval(conv, bn, transpose=isinstance(conv, nn.ConvTranspose2d))
    return f.weight.data, f.bias.data


def v_mobile_sam(conv: nn.Module, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    w = bn.weight.data / (bn.running_var + bn.eps) ** 0.5
    w = conv.weight.data * w[:, None, None, None]
    return w, bn.bias.data - bn.running_mean * bn.weight.data / (bn.running_var + bn.eps) ** 0.5


def v_cnn_kernels(conv: nn.Module, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    from fastforks.shared.cnn_kernels import fold_bn  # noqa: PLC0415

    c = nn.Conv2d(conv.in_channels, conv.out_channels, 3, bias=conv.bias is not None, groups=conv.groups)
    c.load_state_dict(conv.state_dict())
    fold_bn(c, copy.deepcopy(bn))
    return c.weight.data, c.bias.data


def _err(w: torch.Tensor, truth: torch.Tensor) -> float:
    """Mean |w - truth| in float32 ulps of the float64 truth."""
    sp = torch.nextafter(truth.float(), torch.full_like(truth.float(), 9e9)) - truth.float()
    return float(((w.double() - truth).abs() / sp.double().abs()).mean())


VARIANTS = {
    # name: (fn, shipped in)
    "fp32 g*rsqrt, b=cb*s+t (core order)": (
        lambda c, b: _gen(c, b, dbl=False, div=False, order="t_plus_cb_s"),
        (
            "foundationstereo net+kernels, ppocrv5, bisenet, cnn_kernels.bn_affine/fold_bn,"
            " mocha/igev/great/monster*/selective bn_affine"
        ),
    ),
    "fp32 g/sqrt, b=cb*s+t": (
        lambda c, b: _gen(c, b, dbl=False, div=True, order="t_plus_cb_s"),
        (
            "_optimize/fold.py apply, _optimize/cnn.py, defom kernels, c_foundationstereo, zipdepth, lvface,"
            " patchmatchnet, lama"
        ),
    ),
    "fp32 g*rsqrt, b=(cb-m)*s+beta": (
        lambda c, b: _gen(c, b, dbl=False, div=False, order="cb_minus_m_s_beta"),
        "raft_stereo net",
    ),
    "fp32 g/sqrt, b=(cb-m)*s+beta": (
        lambda c, b: _gen(c, b, dbl=False, div=True, order="cb_minus_m_s_beta"),
        "recover, raft_stereo/sea_raft/raft_engine engines (dev CUDA tensors)",
    ),
    "fp64 g/sqrt, one cast": (
        lambda c, b: _gen(c, b, dbl=True, div=True, order="t_plus_cb_s"),
        (
            "_optimize/blocks _fold64, rtmo, vitpose, hrnet, cspnext, segformer, segnext, dinov2_linear,"
            " ppocrv5/net, rcnn, mmseg*"
        ),
    ),
    "fp64 g*rsqrt, one cast": (
        lambda c, b: _gen(c, b, dbl=True, div=False, order="t_plus_cb_s"),
        "detection/_fold.py (rtdetrv2, detr, dfine sd)",
    ),
    "torch fuse_conv_bn_eval": (
        v_torch_fuse,
        (
            "cfnet, las2, cas_gwcnet, psmnet, nlf, lwdetr, dedode, romav1/v2, loma, omni_dc, dat,"
            " _optimize/fold _fuse, mmseg, zipdepth net"
        ),
    ),
    "mobile_sam (g/(v+eps)**0.5)": (v_mobile_sam, "mobile_sam tiny_vit_sam"),
    "cnn_kernels.fold_bn (real fn)": (v_cnn_kernels, "cnn_kernels.fold_bn (real function)"),
}


def main() -> None:
    print(
        "kind | variant | fp32: #diff of N, max ulp vs core | fp16: #diff, max ulp"
        " | mean |err| vs fp64 truth in fp32 ulps (core / variant)"
    )
    for kind in ("conv", "conv_nobias", "depthwise", "convT"):
        conv, bn = _mk(kind)
        cw, cb = v_core(conv, bn)
        truth, _ = _gen(conv, bn, dbl=True, div=True, order="t_plus_cb_s")
        for name, (fn, _where) in VARIANTS.items():
            if (name.startswith("cnn_kernels") and kind in ("convT", "depthwise")) or (
                name.startswith("mobile_sam") and kind == "convT"
            ):
                continue
            vw, vb = fn(conv, bn)
            r = []
            for dt in (torch.float32, torch.float16):
                nw, uw = _ulp(vw, cw, dt)
                nb, ub = _ulp(vb, cb, dt)
                r.append(f"w {nw}/{vw.numel()} {uw:.1f}u, b {nb}/{vb.numel()} {ub:.1f}u")
            print(f"{kind} | {name} | {r[0]} | {r[1]} | {_err(cw, truth):.3f} / {_err(vw, truth):.3f}")


if __name__ == "__main__":
    main()
