"""Prototype (O49): InSPyReNet context (PAA_e) and decoder (PAA_d) channels-last, no cuDNN layout transposes.

install(runner, variant): variant bits: 1 = PAA_e, 2 = PAA_d, 4 = 3x3 dense convs on sr_conv instead of fvm_conv,
8 = the dilated conv3 on cuDNN (F.conv2d) instead of cudnn_hacc.
"""
import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import cudnn_hacc, fvm_conv, sr_conv
from fastforks.matting.models.inspyrenet import model as im
from fastforks.matting.models.inspyrenet.net.modules.attention_module import SICA
from fastforks.matting.models.inspyrenet.net.modules.context_module import PAA_e
from fastforks.matting.models.inspyrenet.net.modules.decoder_module import PAA_d

CL = torch.channels_last
ST = {}


def _rows(x):
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b * h * w, c)


def _cl(y, b, h, w):
    return y.view(b, h, w, -1).permute(0, 3, 1, 2)


def _stack(blocks, scales=None):
    ws, bs = [], []
    for i, blk in enumerate(blocks):
        s = 1.0 if scales is None else scales[i]
        ws.append(blk.conv.weight.detach().float().flatten(1) * s)
        bs.append(blk.conv.bias.detach().float() * s)
    return torch.cat(ws).half().contiguous(), torch.cat(bs).half().contiguous()


def _conv(blk, x, res=None, act=0):
    c = blk.conv
    if ST["sr"] and c.kernel_size == (3, 3) and c.dilation == (1, 1) and res is None and act == 0:
        b, _, h, w = x.shape
        out = torch.empty((b, c.out_channels, h, w), device=x.device, dtype=x.dtype, memory_format=CL)
        return ST["srlib"].conv(x, c.weight, c.bias, out, scale=1.0)
    return conv_fused(x, c.weight, c.bias, res, c.padding, c.stride, act)


def _attn2(k, a):
    """Hattn(a) + Wattn(a) of channels-last `a` (square): 2 a + gamma_h O_h + gamma_w O_w."""
    b, c, n, n2 = a.shape
    assert n == n2
    z = torch.addmm(k._bz, _rows(a), k._wz.t()).view(b, n, n, -1)
    d = k._dq
    qk = z[..., : 4 * d].reshape(b, n, n, 4, d).permute(0, 3, 2, 1, 4).reshape(b, 4, n, n * d)
    out = torch.empty_like(a, memory_format=CL)
    o = out.permute(0, 2, 3, 1)
    av = a.permute(0, 2, 3, 1)
    v0 = 4 * d
    for i in range(b):
        ah = torch.softmax(torch.mm(qk[i, 0], qk[i, 1].t()), -1)
        aw = torch.softmax(torch.mm(qk[i, 2], qk[i, 3].t()), -1)
        torch.baddbmm(av[i], ah.expand(n, n, n), z[i, :, :, v0 : v0 + c], beta=2, out=o[i])
        o[i].baddbmm_(aw.expand(n, n, n), z[i, :, :, v0 + c : v0 + 2 * c])
    return out


def _prep_attn(k):
    h, w = k.Hattn, k.Wattn
    k._dq = h.query_conv.conv.out_channels
    k._wz, k._bz = _stack(
        [h.query_conv, h.key_conv, w.query_conv, w.key_conv, h.value_conv, w.value_conv],
        [1, 1, 1, 1, float(h.gamma), float(w.gamma)],
    )


def _paa_e(m, x):
    x = x.contiguous(memory_format=CL)
    b, _, h, w = x.shape
    X = _rows(x)
    yc = _cl(torch.addmm(m._b0, X, m._w0.t()), b, h, w)
    res = _cl(torch.addmm(m._br, X, m._wr.t()), b, h, w)
    d = m._d
    for i, k in enumerate((m.branch1, m.branch2, m.branch3)):
        sl = yc[:, d * (i + 1) : d * (i + 2)]
        t = _conv(k.conv2, _conv(k.conv1, sl))
        s = _attn2(k, t)
        c3 = k.conv3.conv
        if ST["torch3"]:
            sl.copy_(F.conv2d(s, c3.weight, c3.bias, c3.stride, c3.padding, c3.dilation))
        else:
            sl.copy_(ST["hacc"].conv(s, c3.weight, c3.bias, c3.padding, c3.stride, c3.dilation, fuse_bias=True))
    return _conv(m.conv_cat, yc, res, 1)


def _paa_d(m, fs):
    fx = fs[0]
    fs = [fx] + [F.interpolate(f, size=fx.shape[-2:], mode="bilinear", align_corners=True) for f in fs[1:]]
    fx = torch.cat([f.contiguous(memory_format=CL) for f in fs[::-1]], dim=1)
    fx = _conv(m.conv1, fx)
    fx = _conv(m.conv2, _attn2(m, fx))
    fx = _conv(m.conv4, _conv(m.conv3, fx))
    return fx, m.conv5(fx)


def _sica_c(m, x, smap, lmap=None):
    return im._sica(m, x.contiguous(), smap, lmap, nhwc=True)


def install(runner, variant):
    dev = next(runner.net.parameters()).device
    fvm_conv.load(dev)
    ST["hacc"] = cudnn_hacc.load(dev)
    ST["sr"] = bool(variant & 4)
    ST["torch3"] = bool(variant & 8)
    if ST["sr"]:
        ST["srlib"] = sr_conv.load(dev)
    for m in runner.net.modules():
        if isinstance(m, PAA_e) and variant & 1:
            m._d = m.branch0.conv.out_channels
            m._w0, m._b0 = _stack([m.branch0, m.branch1.conv0, m.branch2.conv0, m.branch3.conv0])
            m._wr, m._br = _stack([m.conv_res])
            for k in (m.branch1, m.branch2, m.branch3):
                _prep_attn(k)
                for c in (k.conv1, k.conv2, k.conv3):
                    c.conv.to(memory_format=CL)
            m.conv_cat.conv.to(memory_format=CL)
            override(m, _paa_e)
        if isinstance(m, PAA_d) and variant & 2:
            _prep_attn(m)
            for c in (m.conv1, m.conv2, m.conv3, m.conv4, m.conv5):
                c.conv.to(memory_format=CL)
            override(m, _paa_d)
        if isinstance(m, SICA) and variant & 3:
            override(m, _sica_c)
