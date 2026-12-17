"""Kernels inference path for GREAT-IGEV (general: any input size, no per-size compilation / tuning).

The IGEV machinery of our IGEV-Stereo kernels path (`shared/cnn_kernels/igev.py`): fp16 weights, BatchNorm as an fp32 affine in the conv epilogue, fp16-accumulate cuDNN / CUTLASS convs with
fused epilogues, fused ConvGRU, one-kernel geometry lookup, context encoder in row strips. GREAT's attention modules
run on these convs, plus our `igevpp` kernels:
  - LayerNorm as one kernel per call (fp32 statistics and affine),
  - outlook attention as two kernels (logits + softmax + window sum, fold): no k^4 logits tensor, no unfold,
  - volume attention + feed-forward as two kernels (softmax statistics over D, then a per-token update in registers),
  - the excitive-attention volume without the concat volume (cc_stem[0] split into a conv of each view, summed per
    disparity plane), the final volume softmax fused with the disparity regression.

prepare_kernels(model, device), then forward_kernels(model, left, right, iters) (images [1, 3, H, W], 0..255, /32).
"""

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type, override
from fastforks.kernels import igevpp as igevpp_kernels
from fastforks.kernels import stereo_ops
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep
from fastforks.shared.cnn_kernels.igev import (
    GeoLookup,
    merge_gru_zr,
    patch_blocks,
    prepare_context,
    update_block_fast,
)
from fastforks.shared.igev_blocks.net import extractor, submodule
from fastforks.shared.igev_blocks.net.submodule import disparity_regression

from ..net import transformers
from ..net.great_igev import CC_CHUNK, ExcitiveAttentionHourglassEncoder, ExcitiveAttentionVolume
from ..net.transformers import d_chunks, planes, tokens, volume_softmax
from ..portable import encode

STRIP_PIXELS = 2 * 2**20  # context-encoder full-res stage processed in row strips of about this many pixels


# ------------------------------------------------------------------------------------------------ GREAT attention
_OUTLOOK = {(7, 8), (5, 16), (3, 32), (3, 48)}  # (kernel size, channels) with an outlook kernel
_VOL = {8, 16, 32, 48}  # volume-attention channels with a kernel


def _layer_norm_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """nn.LayerNorm over the last dim: one kernel (fp32 statistics + affine) for contiguous fp16 rows."""
    c = x.shape[-1]
    if not (x.dtype == torch.float16 and x.is_cuda and c % 8 == 0 and x.is_contiguous()):
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
    y = torch.empty_like(x)
    p = x.numel() // c
    igevpp_kernels.load(x.device).launch(
        "layer_norm_rows", *linear(p), x, c, y, c, self._w32, self._b32, p, c, self.eps
    )  # fmt: skip
    return y


def _outlook_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """OutlookAttentionLayer: LayerNorm kernel, to_v conv, then one kernel for logits (upstream's flat reshape),
    softmax + eps and the window sum, one for the fold (no k^4 logits tensor, no unfold)."""
    b, c, h, w = x.shape
    k = self.kernel_size
    if (k, c) not in _OUTLOOK or x.dtype != torch.float16 or self.padding != k // 2:
        return transformers.OutlookAttentionLayer.forward(self, x)
    kk, n = k * k, h * w
    xn = self.norm(tokens(x))
    v = tokens(self.to_v(planes(xn)))
    lib = igevpp_kernels.load(x.device)
    o = torch.empty((b, n, kk, c), device=x.device, dtype=x.dtype)
    lib.launch(
        f"outlook_k{k}_c{c}", *linear(b * n * kk), xn, c, v, c, self._wa, self._ba, o, b, h, w, self.scale, self.eps
    )  # fmt: skip
    del v
    out = torch.empty((b, h, w, c), device=x.device, dtype=x.dtype)
    lib.launch(f"outlook_fold_k{k}_c{c}", *linear(b * n * c // 8), o, out, c, b, h, w)
    del o
    return self.to_out(planes(out))


def _ffn_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """FeedForwardLayer: LayerNorm kernel, 1x1 expand with bias + SiLU in the epilogue, the three depthwise convs as
    one kernel into the concatenated buffer, 1x1 with bias + SiLU, + y, 1x1 out."""
    y = conv_ep(self.in_conv, planes(self.norm(tokens(x))), act=ACT["silu"])
    b, e, h, w = y.shape
    if e % 8 or y.dtype != torch.float16 or not y.is_contiguous(memory_format=CL):
        z = torch.cat([self.dw_conv_3(y), self.dw_conv_5(y), self.dw_conv_7(y)], dim=1)
    else:
        z = torch.empty((b, 3 * e, h, w), device=y.device, dtype=y.dtype, memory_format=CL)
        igevpp_kernels.load(y.device).launch(
            "dw357", *linear(b * h * w * e // 8), y, e, *self._dw, z, b, h, w, e
        )  # fmt: skip
    o = conv_ep(self.pointwise_conv[0], z, act=ACT["silu"])
    del z
    return conv_ep(self.out_conv, o.add_(y))


def _volume_block_forward(self: nn.Module, volume: torch.Tensor, feats: list[torch.Tensor]) -> torch.Tensor:
    """VolumeTransformerBlock in two kernels: per-pixel softmax statistics over D, then per token the attention
    update + the feed-forward (LayerNorm, Linear, SiLU, Linear, residual) in registers, in place."""
    t = volume.permute(0, 2, 3, 4, 1)
    c = t.shape[-1]
    if c not in _VOL or t.dtype != torch.float16:
        return transformers.VolumeTransformerBlock.forward(self, volume, feats)
    if not t.is_contiguous():
        t = t.contiguous()
    a = self.volume_attn
    kv = a.to_kv(a.norm_context(tokens(feats))).float()
    g = ((kv[..., :c] @ self._wq) * self._gs).contiguous()
    vo = (kv[..., c:] @ self._wo).contiguous()
    del kv
    b, d, h, w, _ = t.shape
    hw = h * w
    st = torch.empty((b * hw, 2), device=t.device, dtype=torch.float32)
    lib = igevpp_kernels.load(t.device)
    lib.launch(f"vol_stats_c{c}", *linear(b * hw), t, g, st, b, d, hw, a.norm.eps)
    n = b * d * hw
    lib.launch(
        f"vol_update_c{c}", *linear(n, 128 if c >= 32 else 256), t, g, st, vo, self._prm, b, d, hw,
        a.norm.eps, self.feedforward[0].eps, a.eps, smem=self._prm.numel() * 4,
    )  # fmt: skip
    return t.permute(0, 4, 1, 2, 3)


def _eav_disparity_kernels(
    self: nn.Module, x: torch.Tensor, feats: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """ExcitiveAttentionHourglassEncoder.disparity with the final volume softmax fused with the disparity regression:
    -> (volume [B, 8, D, H, W], initial disparity [B, 1, H, W] fp32)."""
    conv = self.hourglass(x, feats)
    t = conv.permute(0, 2, 3, 4, 1)
    t = t if t.is_contiguous() else t.contiguous()
    b, d, h, w, c = t.shape
    g = (tokens(feats[0]).float() * 8**-0.5).contiguous()
    if c != 8 or t.dtype != torch.float16:
        return conv, disparity_regression(volume_softmax(t, g, 1e-6), d)
    disp = torch.empty((b, 1, h, w), device=t.device, dtype=torch.float32)
    igevpp_kernels.load(t.device).launch("vol_regress_c8", *linear(b * h * w), t, g, disp, b, d, h * w, 1e-6)
    return conv, disp


def _cost_volume_kernels(
    eav: nn.Module, left: torch.Tensor, right: torch.Tensor, context: torch.Tensor
) -> torch.Tensor:
    """ExcitiveAttentionVolume.cost_volume without the concat volume: cc_stem[0] (1x3x3 conv on [L | R shifted by
    d]) split into a conv of L and a conv of R (+ its right-edge variant), summed per disparity plane by a kernel
    with the BN affine + LeakyReLU; the 3x3x3 convs and fuse_stem as before (disparity chunks, 2-plane halo)."""
    b, c, h, w = left.shape
    if b != 1 or left.dtype != torch.float16 or c % 8:
        return base_type(eav).cost_volume(eav, left, right, context)
    d = eav.max_disp // 4
    cl3 = torch.channels_last_3d
    st0 = eav.cc_stem[0]
    am = tokens(conv_ep(eav._cc_l, left))  # [1, H, W, C]
    rp = torch.empty((1, c, h, w + 1), device=right.device, dtype=right.dtype, memory_format=CL)
    rp[:, :, :, :1] = 0
    rp[:, :, :, 1:] = right
    bm = tokens(conv_ep(eav._cc_r, rp))  # [1, H, W + 1, 2C]: conv_R at columns -1 .. W - 1
    del rp
    feat = eav.feat_stem(context).unsqueeze(2)
    lib = igevpp_kernels.load(left.device)
    out = None
    for d0, d1 in d_chunks(d, c * h * w, CC_CHUNK):
        a, e = max(0, d0 - 2), min(d, d1 + 2)
        y = torch.empty((1, e - a, h, w, c), device=left.device, dtype=left.dtype)
        lib.launch(
            "cc_stem0", *linear((e - a) * h * w * c // 8), am, am.stride(2), bm, bm.stride(2), st0._s, st0._t, y, a,
            e - a, h, w, c,
        )  # fmt: skip
        y = eav.cc_stem[2](eav.cc_stem[1](y.permute(0, 4, 1, 2, 3)))
        y = y[:, :, d0 - a : d1 - a].contiguous(memory_format=cl3)
        y = eav.fuse_stem(y.mul_(feat))
        if out is None:
            out = torch.empty((b, y.shape[1], d, h, w), device=y.device, dtype=y.dtype, memory_format=cl3)
        out[:, :, d0:d1] = y
        del y
    return out


def _prepare_attention(model: nn.Module) -> None:
    """fp32 copies (before the fp16 cast) for the attention kernels; the split cc_stem[0] convs; the overrides."""
    for m in model.modules():
        t = base_type(m)
        if t is nn.LayerNorm and m.weight is not None and m.bias is not None:
            m._w32, m._b32 = m.weight.detach().float().contiguous(), m.bias.detach().float().contiguous()
            override(m, _layer_norm_forward)
        elif t is transformers.OutlookAttentionLayer:
            kk = m.kernel_size**2
            m._wa = m.to_attn.weight.detach()[: kk * kk].reshape(kk * kk, -1).float().contiguous()
            m._ba = m.to_attn.bias.detach()[: kk * kk].float().contiguous()
            override(m, _outlook_forward)
        elif t is transformers.FeedForwardLayer:
            dws = (m.dw_conv_3, m.dw_conv_5, m.dw_conv_7)
            m._dw = [c.weight.detach().float().flatten(1).t().contiguous() for c in dws]  # tap-major [k*k, E]
            m._dw += [c.bias.detach().float().contiguous() for c in dws]
            override(m, _ffn_forward)
        elif t is transformers.VolumeTransformerBlock:
            a, ff = m.volume_attn, m.feedforward
            m._wq = a.to_q.weight.detach().float().contiguous()
            m._gs = (a.scale * a.norm.weight.detach().float()).contiguous()
            m._wo = a.to_out.weight.detach().float().t().contiguous()
            parts = (a.to_out.bias, ff[0].weight, ff[0].bias, ff[1].bias, ff[3].bias, ff[1].weight, ff[3].weight)
            m._prm = torch.cat([p.detach().float().reshape(-1) for p in parts]).contiguous()
            override(m, _volume_block_forward)
        elif t is ExcitiveAttentionVolume:
            wt = m.cc_stem[0].conv.weight.detach()[:, :, 0]  # [C, 2C, 3, 3]
            c = wt.shape[0]
            wr = wt[:, c:]
            # registered submodules (not plain attributes): cnn_kernels.prepare_convs must see them
            m._cc_l = nn.Conv2d(c, c, 3, padding=1, bias=False).to(wt.device)
            m._cc_l.weight.data = wt[:, :c].contiguous()
            m._cc_r = nn.Conv2d(c, 2 * c, 3, padding=1, bias=False).to(wt.device)
            m._cc_r.weight.data = torch.cat([wr, wr * wr.new_tensor([1.0, 1.0, 0.0])], 0).contiguous()
            override(m, _cost_volume_kernels, "cost_volume")
        elif t is ExcitiveAttentionHourglassEncoder:
            override(m, _eav_disparity_kernels, "disparity")


# ------------------------------------------------------------------------------------------------ forward
@torch.no_grad()
def forward_kernels(self: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32) -> torch.Tensor:
    """`portable.forward_fast` with the kernels: fp16 NHWC, disparity state + lookup coordinates + softmax / regression /
    upsampling in fp32, no host syncs in the loop, upsampling features only after the last iteration."""
    im1 = (2 * (image1 / 255.0) - 1.0).half().contiguous(memory_format=CL)
    im2 = (2 * (image2 / 255.0) - 1.0).half().contiguous(memory_format=CL)
    match_left, match_right, volume, init_disp, stem_2x = encode(self, im1, im2)
    del im2
    geo_fn = GeoLookup(match_left, match_right, volume, self.args.corr_radius)
    del volume, match_left, match_right

    cnet_list = self.cnet(im1, num_layers=self.args.n_gru_layers)
    del im1
    net_list = [torch.tanh(x[0]) for x in cnet_list]
    inp_list = [torch.relu(x[1]) for x in cnet_list]
    del cnet_list
    ctx = prepare_context(self, inp_list)

    b, _, h, w = init_disp.shape
    disp = init_disp.float()
    disp_h = torch.empty((b, 1, h, w), device=disp.device, dtype=torch.float16, memory_format=CL)
    mask_feat_4 = None
    for itr in range(iters):
        geo_feat = geo_fn(disp)
        disp_h.copy_(disp)
        net_list, mask_feat_4, delta_disp = update_block_fast(
            self.update_block, net_list, ctx, geo_feat, disp_h, itr == iters - 1
        )
        disp = disp + delta_disp.float()

    xspx = self.spx_2_gru(mask_feat_4, stem_2x)
    return stereo_ops.convex_upsample(disp, self.spx_gru(xspx))


# ------------------------------------------------------------------------------------------------ prepare
def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval) for forward_kernels."""
    cnn_kernels.load(device)  # raises if a library or cuDNN is unusable: no silent fallback to PyTorch convs
    stereo_ops.load(device)
    igevpp_kernels.load(device)
    model.eval()
    ub = model.update_block
    merge_gru_zr(ub.gru04, ub.gru08, ub.gru16)  # merged z|r convs (biases: context, see prepare_context)
    patch_blocks(model, submodule, extractor, STRIP_PIXELS)
    _prepare_attention(model)
    cnn_kernels.patch_norms(model)  # remaining BatchNorms (incl. the backbone's BatchNormAct2d) and bare InstanceNorms
    cnn_kernels.prepare_convs(model)
    cnn_kernels.fuse_narrow(
        model.cnet
    )  # 64 / 96-channel context convs as CUTLASS narrow tiles (+ the ResidualBlock tail)
