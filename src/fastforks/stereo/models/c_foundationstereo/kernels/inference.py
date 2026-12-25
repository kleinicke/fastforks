"""C-FoundationStereo kernels forward on TAO's modules (C-FS-S and C-FFS).

The network stays TAO's module tree; only the leaves change:

- every conv runs in fp16, channels-last, through `cnn_kernels`: bias, BatchNorm (an fp32 affine), residual and
  activation in its epilogue, an InstanceNorm (from fp32 statistics) behind it. The composite TAO blocks (`Conv`, the
  ResNet basic blocks, `ResidualBlock`, `conv -> norm -> act` runs in `Sequential`s) hand their norm / activation to
  the conv they wrap.
- conv outputs whose channel count is not a multiple of 8 (the 28-channel volumes) keep the zero channels of the
  padded weights; the next conv reads the padded tensor directly (its weights get zero input channels too).
- C-FS-S: DINOv2 through `fast_vit`; the disparity transformer (28 channels, 4 heads of 7) through the `cfs` kernels
  around `flash_hacc`; the GRU loop through `shared.foundation_update`.
- cost volumes built straight into channels-last 3-D buffers; softmax, regression and upsampling weights in fp32.

TAO runs these blocks under fp16 autocast; here the whole network is fp16 (same rounding points for the convs, fp32
islands where autocast has them).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import override
from fastforks.kernels import cfs as cfs_kernels
from fastforks.kernels import dpt_fused, flash_hacc, stereo_ops
from fastforks.kernels import fs as fs_kernels
from fastforks.kernels.cudnn_hacc import first_channels, pad8
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT
from fastforks.shared.depth_anything_v2.fast_vit import use_fast_vit
from fastforks.shared.foundation_update import GeoLookup, UpdateBlock, UpdateLoop

from ..net.foundation_stereo import utils
from ..net.foundation_stereo.convolution_helper import (
    Conv,
    Conv3dNormActReduced,
    ResnetBasicBlock,
    ResnetBasicBlock3D,
)
from ..net.foundation_stereo.extractor import ResidualBlock
from ..net.foundation_stereo.foundation_stereo import FoundationStereo
from .ffs import FfsForward, cam

Patched = Any  # a module carrying our attributes (`_plan`, `_act`, ...) and a replaced `forward`
CL3 = torch.channels_last_3d
NORMS = (nn.BatchNorm2d, nn.BatchNorm3d, nn.InstanceNorm2d, nn.InstanceNorm3d)
PAD_IN_MIN = 8  # convs with >= 8 input channels, not a multiple of 8, get zero input channels
ATT_CHUNK = 32768  # disparity sequences per transformer chunk: a whole strip (8192: +30 ms at Midd-H; same result)
STRIP_SEQ = ATT_CHUNK  # disparity sequences per strip of the hourglass tail
_DIM3D = 5
PATCH_PLANES = 8  # input disparities per channels-first slab of the patch conv (`_patch_conv`): 43 MB at Midd-H
_TC = 28  # the cfs kernels' d_model


# ------------------------------------------------------------------------------------------------ module plans
def _norm_plan(norm: nn.Module | None, conv: Patched) -> tuple[torch.Tensor, torch.Tensor] | float | None:
    """BatchNorm: its `(s, t)` after `conv` (fp32, call before the fp16 cast), InstanceNorm: its eps."""
    if norm is None or (isinstance(norm, nn.Sequential) and len(norm) == 0):
        return None
    if isinstance(norm, (nn.BatchNorm2d, nn.BatchNorm3d)):
        return cnn_kernels.bn_affine(norm, conv)
    if isinstance(norm, (nn.InstanceNorm2d, nn.InstanceNorm3d)) and not (norm.track_running_stats or norm.affine):
        return norm.eps
    msg = f"no kernels epilogue for {norm}"
    raise NotImplementedError(msg)


def _run(m: Patched, x: torch.Tensor, r: torch.Tensor | None = None, *, after: bool = False) -> torch.Tensor:
    """Conv `m` with its norm and activation, channels-last: `act(norm(conv(x)) + r)`, `after`: `relu(act(...) + r)`."""
    x, plan, act = x.half(), m._plan, m._act
    if getattr(m, "_cin_pad", False):
        x = pad8(x)
    y = _patch_conv(m, x)
    if y is not None:
        if isinstance(plan, tuple) and r is None:
            return cnn_kernels.epilogue(y, *plan, act)
        msg = f"no kernels epilogue for {m}"
        raise NotImplementedError(msg)
    if r is not None:
        r = r.half() if r.shape[1] == m.weight.shape[0] else pad8(r.half())
    if isinstance(plan, float):
        y = cnn_kernels.instance_norm(cnn_kernels.conv_ep(m, x, keep_pad=True), plan, act, r, after=after)
    else:
        y = cnn_kernels.conv_ep(m, x, *(plan or ()), act=act, r=r, after=after, keep_pad=True)
    return first_channels(y, m.out_channels)


def prepare(net: nn.Module, device: torch.device, *, pad_deconv: bool) -> None:
    """The conv / norm leaves of the fp32 `net` as fp16 kernels.

    `pad_deconv`: transposed convs get zero output channels up to a multiple of 8 (C-FS-S's 28-channel volumes).
    """
    cnn_kernels.load(device)
    relu = ACT["relu"]
    consumed: set[int] = set()
    mods: list[Patched] = list(net.modules())
    convs = [m for m in mods if isinstance(m, cnn_kernels.CONVS)]
    for m in convs:
        m._plan, m._act = None, 0
    for m in mods:
        if isinstance(m, Conv):
            m.conv._plan, m.conv._act = _norm_plan(m.norm, m.conv), ACT["leaky"] if m.relu else 0
            consumed.add(id(m.norm))
            override(m, _call_child)
        elif isinstance(m, (ResnetBasicBlock, ResnetBasicBlock3D, ResidualBlock)):
            if isinstance(m, ResidualBlock):
                n1, n2 = m.norm1, m.norm2
                override(m, _residual_forward)
            else:
                n1, n2 = (m.bn1, m.bn2) if m.norm_layer is not None else (None, None)
                override(m, _resnet_forward)
            m.conv1._plan, m.conv1._act = _norm_plan(n1, m.conv1), relu
            m.conv2._plan, m.conv2._act = _norm_plan(n2, m.conv2), relu
            consumed.update((id(n1), id(n2)))
        elif isinstance(m, nn.Sequential):
            _fuse_sequential(m, consumed)
    for m in mods:
        if isinstance(m, NORMS) and id(m) not in consumed:
            m._plan = _norm_plan(m, None)
            override(m, _norm_forward)
    for m in convs:
        w = m.weight.data
        c = w.shape[1]  # the input channels; of a transposed conv the output channels
        transposed = isinstance(m, (nn.ConvTranspose2d, nn.ConvTranspose3d))
        if m.groups == 1 and c >= PAD_IN_MIN and c % 8 and (pad_deconv or not transposed):
            pad = -c % 8
            m.weight.data = torch.cat([w, w.new_zeros(w.shape[0], pad, *w.shape[2:])], 1)
            if not transposed:
                m._cin_pad = True
            elif m.bias is not None:
                m.bias.data = F.pad(m.bias.data, (0, pad))
    cnn_kernels.prepare_convs(net)
    for m in convs:
        override(m, _run)


def _patch_conv(m: Patched, x: torch.Tensor) -> torch.Tensor | None:
    """A depthwise 3-D conv with kernel = stride (TAO's `conv_patch`) of a channels-last fp16 volume, without bias,
    as `conv_raw` gives it; None if the conv or the layout does not qualify.

    cuDNN has no fast channels-last kernel for it (C-FS-S at 994 x 1482: 26.8 ms) and PyTorch's channels-last to
    channels-first copy is as slow (22.6 ms). A matmul by the identity transposes `PATCH_PLANES` disparities at a time
    exactly (2.9 ms for the volume; only an inf in it would differ, as a NaN in the voxel's other channels) and cuDNN's
    channels-first conv of each slab takes 1.4 ms in all.
    """
    if x.dim() != _DIM3D or not isinstance(m, nn.Conv3d):
        return None
    n, c, d, h, w = x.shape
    k = m.kernel_size[0]
    if not (
        tuple(m.kernel_size) == tuple(m.stride) == (k, k, k)
        and tuple(m.dilation) == (1, 1, 1)
        and m.groups == c == m.out_channels
        and tuple(m.weight.shape) == (c, 1, k, k, k)
        and x.dtype == m.weight.dtype == torch.float16
        and x.stride(1) == 1  # channels innermost, every voxel at one stride (C-FS-S: 28 of a 32-channel buffer)
        and x.stride(2) == h * x.stride(3)
        and x.stride(3) == w * x.stride(4)
    ):
        return None
    pd, ph, pw = m.padding
    do = (d + 2 * pd - k) // k + 1
    y = torch.empty(
        (n, c, do, (h + 2 * ph - k) // k + 1, (w + 2 * pw - k) // k + 1),
        device=x.device,
        dtype=x.dtype,
        memory_format=CL3,
    )
    eye = torch.eye(c, device=x.device, dtype=x.dtype)
    rows = x.permute(0, 2, 3, 4, 1).view(n, d, h * w, c)
    step = max(PATCH_PLANES // k, 1)
    for i in range(n):
        for o in range(0, do, step):
            oe = min(o + step, do)
            lo, hi = k * o - pd, k * oe - pd  # the input disparities of output slices [o, oe), padding included
            a, b = max(lo, 0), min(hi, d)
            slab = torch.mm(eye, rows[i, a:b].reshape(-1, c).t()).view(1, c, b - a, h, w)
            if a > lo or b < hi:
                slab = F.pad(slab, (0, 0, 0, 0, a - lo, hi - b))
            y[i : i + 1, :, o:oe] = F.conv3d(slab, m.weight, None, k, (0, ph, pw), 1, c)
    return y


def _fuse_sequential(seq: nn.Sequential, consumed: set[int]) -> None:
    """`conv [-> norm] [-> act]` runs inside `seq`: the conv takes the plan, the other slots become Identity."""
    items: list[tuple[str, Patched]] = list(seq._modules.items())
    i = 0
    while i < len(items):
        _, m = items[i]
        if not isinstance(m, cnn_kernels.CONVS):
            i += 1
            continue
        j = i + 1
        norm = None
        if j < len(items) and isinstance(items[j][1], NORMS):
            norm, j = items[j][1], j + 1
        act = 0
        if j < len(items) and (code := cnn_kernels.act_code(items[j][1])):
            act, j = code, j + 1
        if norm is None and not act:
            i += 1
            continue
        m._plan, m._act = _norm_plan(norm, m), act
        consumed.add(id(norm))
        for k in range(i + 1, j):
            seq._modules[items[k][0]] = nn.Identity()
        i = j


def _call_child(self: Patched, x: torch.Tensor) -> torch.Tensor:
    return self.conv(x)  # TAO `Conv`: the conv carries the norm and the LeakyReLU


def _norm_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x, dtype=torch.float16, memory_format=cnn_kernels.memory_format(x.dim())).copy_(x)
    if isinstance(self._plan, float):
        return cnn_kernels.instance_norm(y, self._plan)
    return cnn_kernels.epilogue(y, *self._plan)


def _resnet_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    identity = x if self.downsample is None else self.downsample(x)
    return _run(self.conv2, _run(self.conv1, x), identity)  # relu(bn2(conv2(out)) + identity)


def _residual_forward(self: Patched, x: torch.Tensor) -> torch.Tensor:
    identity = x if self.downsample is None else self.downsample(x)
    return _run(self.conv2, _run(self.conv1, x), identity, after=True)  # relu(x + relu(norm2(conv2(...))))


# ------------------------------------------------------------------------------------------------ transformer
class _DisparityTransformer:
    """TAO's `CostVolumeDisparityAttention` of C-FS-S ('standard' layout, 28 channels, 4 heads, FFN 28)."""

    def __init__(self, att: Patched, device: torch.device) -> None:
        """Pack the layer parameters (call while fp32)."""
        # Both projection kernels already stride over the token grid. Each block stages
        # ~10 KiB of coefficients for four warps, so reuse them across tokens on large volumes.
        self.projection_blocks = 64 * torch.cuda.get_device_properties(device).multi_processor_count
        self.k = cfs_kernels.load(device)
        self.fs = fs_kernels.load(device)
        self.layers = []
        for layer in att.sa:
            a = layer.self_attn
            ok = (
                a.qkv_layout == "standard"
                and a.embed_dim == _TC
                and a.num_heads == 4
                and layer.linear1.out_features == _TC
                and isinstance(layer.act, nn.GELU)
                and layer.act.approximate == "none"
                and layer.norm1.eps == layer.norm2.eps == 1e-5
            )
            if not ok:
                msg = "the cfs kernels implement the C-FS-S disparity transformer only"
                raise NotImplementedError(msg)
            wqkv = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).float().reshape(-1)
            bqkv = torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]).float()
            post = [
                a.out_proj.weight,
                a.out_proj.bias,
                layer.norm1.weight,
                layer.norm1.bias,
                layer.linear1.weight,
                layer.linear1.bias,
                layer.linear2.weight,
                layer.linear2.bias,
                layer.norm2.weight,
                layer.norm2.bias,
            ]
            post = torch.cat([p.float().reshape(-1) for p in post])
            self.layers.append((wqkv.contiguous(), bqkv.contiguous(), post.contiguous()))
        self.pe = att.pos_embed0.pe.to(device)  # [1, max_len, 28] fp32 (TAO adds it in the activation dtype)

    def _layers(self, x: torch.Tensor) -> None:
        """The 4 layers in place on `x` `[n, d, 28]` fp16 (contiguous sequences of `d` tokens)."""
        n, d, _ = x.shape
        m = min(n, ATT_CHUNK)
        qkv = torch.zeros((3, m, 4, d, 8), device=x.device, dtype=torch.float16)  # padded head dims stay zero
        for i in range(0, n, ATT_CHUNK):
            xs = x[i : i + ATT_CHUNK]
            ns = xs.shape[0]
            tok = ns * d
            grid = ((min((tok + 3) // 4, self.projection_blocks), 1, 1), (128, 1, 1))
            for wqkv, bqkv, post in self.layers:
                self.k.launch("tao_qkv", *grid, xs, tok, d, wqkv, bqkv, qkv[0], qkv[1], qkv[2])
                o = flash_hacc.attention(*qkv[:, :ns], scale=7**-0.5)
                self.k.launch("tao_post", *grid, o, xs, tok, d, post)
                del o  # before the next layer's

    def add_into(self, conv: torch.Tensor, xp: torch.Tensor) -> None:
        """`conv += attention(interpolate(xp, x4, trilinear))` for one sample, in strips of rows.

        TAO's HourGlass tail (`atts_before_upsample=False`): the patch volume `xp` `[28, Ds, Hs, Ws]` upsampled to
        `conv`'s `[28, D, H, W]`, the positional embedding added (fp16), the 4 layers, `conv + x`. Here a strip of rows
        at a time is upsampled (`fs.trilerp4_add`, same fp16 rounding points), transformed and added, so no full-size
        copy of the volume exists besides `conv`.
        """
        c, d, h, w = conv.shape
        ds, hs, ws = xp.shape[1:]
        if c != _TC or (4 * ds, 4 * hs, 4 * ws) != (d, h, w):
            msg = f"patch volume {tuple(xp.shape)} does not upsample to {tuple(conv.shape)}"
            raise RuntimeError(msg)
        if d > self.pe.shape[1]:
            msg = f"x:{(h * w, d, c)}, pe:{tuple(self.pe.shape)}"
            raise RuntimeError(msg)
        src = xp.permute(2, 3, 1, 0).half().contiguous()  # [Hs, Ws, Ds, C]
        pe = self.pe[0, :d].half()
        rows = max(1, min(h, STRIP_SEQ // w))
        y = torch.empty((rows, w, d, c), device=conv.device, dtype=torch.float16)
        dst = conv.permute(2, 3, 1, 0)  # [H, W, D, C] view
        for h0 in range(0, h, rows):
            nh = min(rows, h - h0)
            ys = y[:nh]
            ys.copy_(pe.expand(nh, w, d, c))
            self.fs.launch("trilerp4_add", *linear(nh * w * d * c // 4), src, hs, ws, ds, c, ys, c, h0, nh, w, d)
            self._layers(ys.view(nh * w, d, c))
            dst[h0 : h0 + nh].add_(ys)


# ------------------------------------------------------------------------------------------------ volumes
def _leaves(m: nn.Module) -> list[nn.Module]:
    """The modules a `Sequential` / `Conv3dNormActReduced` chain runs, in order (Identity slots dropped)."""
    if isinstance(m, nn.Identity):
        return []
    if isinstance(m, Conv3dNormActReduced):
        return _leaves(m.conv1) + _leaves(m.conv2)
    if isinstance(m, nn.Sequential):
        return [leaf for child in m for leaf in _leaves(child)]
    return [m]


def _chain(m: nn.Module, box: list[torch.Tensor]) -> torch.Tensor:
    """`m(x)` for the single tensor in `box`, holding no more than one step's input and output at a time."""
    x = box.pop()
    for leaf in _leaves(m):
        x = leaf(x)
    return x


def _gate(fa: Patched, cv: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
    """TAO's `FeatureAtt` (`sigmoid(feat_att(feat)) * cv`) in place on a volume nothing else holds."""
    return cv.mul_(torch.sigmoid(fa.feat_att(feat)).unsqueeze(2))


def _cost_volume(
    fl: torch.Tensor, fr: torch.Tensor, proj: Patched, d: int, groups: int, *, normalize: bool
) -> torch.Tensor:
    """TAO's `cat([build_gwc_volume, build_concat_volume(proj(fl), proj(fr))])`, channels-last 3-D fp16.

    The group-wise correlation of all disparities is one batched matmul per row block (fp32, the diagonal of the
    left-by-right product), not TAO's multiply-and-sum per disparity: C-FS-S at 994 x 1482 1393 -> 1348 ms, the same
    peak; the fp32 sums differ in order, which moves 2e-5 of the fp16 volume by one ulp (disparity: mean 0.0009 px,
    p99 0.003 px against the loop).
    """
    b, c, h, w = fl.shape
    lp, rp = proj(fl), proj(fr)
    cc = lp.shape[1]
    vol = torch.zeros((b, d, h, w, groups + 2 * cc), device=fl.device, dtype=torch.float16)
    a = fl.float().reshape(b, groups, c // groups, h, w)
    z = fr.float().reshape(b, groups, c // groups, h, w)
    if normalize:
        a, z = F.normalize(a, dim=2), F.normalize(z, dim=2)
    lpn, rpn = lp.permute(0, 2, 3, 1), rp.permute(0, 2, 3, 1)
    vol[..., groups : groups + cc] = lpn[:, None]
    n = min(d, w)  # shifts >= W stay zero, as TAO's slices
    _gwc_gemm(vol, a, z, n)
    for i in range(n):
        vol[:, i, :, i:, groups + cc :] = rpn[:, :, : w - i]
    return vol.permute(0, 4, 1, 2, 3)


GWC_ROWS = 16  # image rows per matmul block: bounds the [rows, W, W] product (memory), the result does not depend on it


def _gwc_gemm(vol: torch.Tensor, a: torch.Tensor, z: torch.Tensor, n: int) -> None:
    """Group-wise correlation `sum_c a[x] z[x - d]` for d < n into `vol[..., :G]`; a, z: [B, G, c/G, H, W] fp32."""
    b, g, k, h, w = a.shape
    valid = torch.arange(w, device=a.device).view(1, w) >= torch.arange(n, device=a.device).view(n, 1)
    for r0 in range(0, h, GWC_ROWS):
        r1 = min(h, r0 + GWC_ROWS)
        rows = r1 - r0
        f1 = a[..., r0:r1, :].permute(0, 1, 3, 4, 2).reshape(b * g * rows, w, k)
        f2 = z[..., r0:r1, :].flip(-1).permute(0, 1, 3, 2, 4).reshape(b * g * rows, k, w)
        m = torch.bmm(f1, f2)  # m[x, W-1-x'] = a[x] . z[x']; the disparity-d term is on the strided diagonal
        v = m.as_strided((b * g * rows, n, w), (w * w, 1, w - 1), m.storage_offset() + w - 1)
        vol[:, :n, r0:r1, :, :g] = torch.where(valid, v, 0.0).view(b, g, rows, n, w).permute(0, 3, 2, 4, 1).half()


def _geo_lookup(fl: torch.Tensor, fr: torch.Tensor, vol: torch.Tensor, radius: int) -> GeoLookup:
    """TAO's `CombinedGeoEncodingVolume` (2 levels); the volume is copied once into `[B, H, W, D, C]` memory."""
    f1, f2 = F.normalize(fl.float(), dim=1), F.normalize(fr.float(), dim=1)
    corr = torch.einsum("aijk,aijh->ajkh", f1, f2).half().flatten(0, 1)
    return GeoLookup(vol.half().permute(0, 3, 4, 2, 1).contiguous(), corr.contiguous(), radius)


# ------------------------------------------------------------------------------------------------ forward
class KernelsForward:
    """TAO's test-mode forward (`iters` GRU steps, upsampled disparity) on the kernels leaves."""

    def __init__(self, net: Patched, device: torch.device) -> None:
        """Prepare `net` (fp32, eval, CPU) for `device`."""
        fs = isinstance(net, FoundationStereo)
        net = net.to(device).eval()
        self.args = net.args
        self.ffs = None if fs else FfsForward(net, device)  # C-FFS: planned from the fp32 weights
        if fs:
            stereo_ops.load(device)
            self.att = _DisparityTransformer(net.cost_agg.atts["cost_vol_disp"], device)
            self.update = UpdateBlock(net.update_block, device)
        prepare(net, device, pad_deconv=fs)
        if fs:
            self.update.prepare()
            use_fast_vit(net.feature.dino.depth_anything.pretrained, fused=dpt_fused.load(device))
        self.net = net

    def _volume(self, box: list[torch.Tensor], fl: list[torch.Tensor]) -> torch.Tensor:
        """C-FS-S: `corr_stem`, `corr_feature_att` and TAO's `HourGlass.forward` on the cost volume in `box`.

        The same ops in the same order; each full-size volume is dropped as soon as it is consumed, the feature gates
        multiply in place and the attention tail adds into the `conv1_up` output strip by strip (`add_into`).
        """
        net = self.net
        hg = net.cost_agg
        x = _chain(net.corr_stem, box)
        _gate(net.corr_feature_att, x, fl[0])
        xp = hg.conv_patch(x)
        box.append(x)
        del x
        c1 = _gate(hg.feature_att_8, _chain(hg.conv1, box), fl[1])
        c2 = _gate(hg.feature_att_16, hg.conv2(c1), fl[2])
        c3 = _gate(hg.feature_att_32, hg.conv3(c2), fl[3])
        c2 = _gate(hg.feature_att_up_16, hg.agg_0(torch.cat((hg.conv3_up(c3), c2), dim=1)), fl[2])
        del c3
        c1 = _gate(hg.feature_att_up_8, hg.agg_1(torch.cat((hg.conv2_up(c2), c1), dim=1)), fl[1])
        del c2
        conv = hg.conv1_up(c1)
        del c1
        for i in range(conv.shape[0]):
            self.att.add_into(conv[i], xp[i])
        del xp
        return _chain(hg.conv_out, [conv])

    @torch.inference_mode()
    def __call__(self, left: torch.Tensor, right: torch.Tensor, iters: int) -> torch.Tensor:
        """Disparity `[B, H, W]` fp32 of a scaled, padded pair."""
        if self.ffs is not None:
            return self.ffs(left, right, iters)
        net, a = self.net, self.args
        b = left.shape[0]
        left, right = left.half(), right.half()
        out, vit_feat = net.feature(torch.cat([left, right]))
        fl, fr = [t[:b] for t in out], [t[b:] for t in out]
        stem_2x = net.stem_2(left)
        d4 = a.max_disparity // 4
        vol = _cost_volume(
            fl[0],
            fr[0],
            net.proj_cmb,
            d4,
            net.cv_group,
            normalize=a.get("gwc_feature_normalize", True),
        )
        box = [vol]
        del vol
        vol = self._volume(box, fl)
        prob = F.softmax(net.classifier(vol).squeeze(1).float(), dim=1)
        disp = utils.disparity_regression(prob, d4)
        cnet = net.cnet(left, vit_feat=vit_feat[:b], num_layers=a.n_gru_layers)
        hidden = [torch.tanh(x[0]) for x in cnet]
        inp = [torch.relu(x[1]) for x in cnet]
        inp = [cam(net.cam, x) * x for x in inp]
        att = [net.sam(x) for x in inp]
        geo = _geo_lookup(fl[0], fr[0], vol, a.corr_radius)
        del vol, out, fl, fr, cnet
        mask = None
        if b == 1:
            loop = UpdateLoop(self.update, hidden, inp, att)
            for _ in range(iters):
                disp = disp + loop.step(geo, disp).float()
            mask = 0.25 * net.update_block.mask(loop.state)  # only the last step's is used
            del loop
        else:
            for _ in range(iters):
                hidden, mask, delta = net.update_block(hidden, inp, geo(disp), disp.half(), att)
                disp = disp + delta.float()
        return stereo_ops.convex_upsample(disp, net.spx_gru(net.spx_2_gru(mask, stem_2x)))[:, 0]
