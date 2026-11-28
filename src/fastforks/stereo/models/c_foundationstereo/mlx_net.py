"""C-FoundationStereo (TAO, arch "fs") on Apple MLX: `shared.mlx_foundationstereo` with TAO's differences.

TAO's FoundationStereo is the research network with:
- instance norms (no affine) where upstream folds batch norms: `corr_stem`'s 3x3x3 convolution, `classifier`'s first
  convolution, every `FeatureAtt` gate and the context network's `conv2`. The two volume ones need whole-volume
  statistics, so those stages run in two row-strip passes: the convolution (kept, statistics merged per strip), then
  the normalised rest.
- `conv_patch` padded (1, 1, 0) and the disparity transformer after the x4 up-sampling (sequence D = max_disp / 4) in
  TAO's "standard" head layout, fused into the hourglass tail strips.
- ImageNet-normalised input (the card's `io`), not 0..255.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.mlx import mx
from fastforks.shared import mlx_foundationstereo as fs
from fastforks.shared.igev_blocks.mlx_blocks import leaky

if TYPE_CHECKING:
    import torch

LAYOUT = "tao-v2"  # `fs.LAYOUT`'s layout with TAO's keys mapped
F32 = mx.float32
fp32 = fs.fp32
IN_EPS = 1e-5


def prepare(state: dict[str, torch.Tensor], max_disp: int) -> dict[str, mx.array]:
    """TAO checkpoint tensors (EdgeNeXt keys already in timm layout) -> `fs.prepare`'s arrays."""

    def key(k: str) -> str:  # the hourglass's batch norms are `.norm`, its transformer `atts.cost_vol_disp`
        return k.replace("atts.cost_vol_disp.", "atts.4.").replace(".norm.", ".bn.") if k.startswith("cost_agg.") else k

    state = {key(k): v for k, v in state.items()}
    k = "cost_agg.agg_1.0.conv.weight"  # a 1x1x1 transposed convolution: `[in, out, 1, 1, 1]`
    state[k] = state[k].transpose(0, 1)
    k = "spx_2_gru.conv2.conv.weight"  # a 3x3 stride-1 transposed convolution: the flipped, transposed kernel
    state[k] = state[k].transpose(0, 1).flip(2, 3)
    out = fs.prepare(state, max_disp)
    c = out["pe.table"].shape[1]
    out["pe.table"] = mx.array(fs.positions(max_disp // 4, c))
    return out


def _merge(parts: list[tuple[int, mx.array, mx.array]]) -> tuple[mx.array, mx.array]:
    """Per-channel mean and `rsqrt(var + eps)` of the union of strips `(count, mean, M2)` (Chan's merge, float32)."""
    n, mean, m2 = parts[0]
    for nb, mb, m2b in parts[1:]:
        tot = n + nb
        d = mb - mean
        mean = mean + d * (nb / tot)
        m2 = m2 + m2b + d * d * (n * nb / tot)
        n = tot
    return mean, mx.rsqrt(m2 / n + IN_EPS)


def _part(y: mx.array) -> tuple[int, mx.array, mx.array]:
    """`(count, mean, M2)` over every axis but the channels of `y` (float32)."""
    yf = y.astype(F32).reshape(-1, y.shape[-1])
    mean = yf.mean(axis=0)
    return yf.shape[0], mean, mx.square(yf - mean).sum(axis=0)


class Engine(fs.Engine):
    """`fs.Engine` with TAO's instance norms, padded patches and transformer order."""

    tao = True

    def normalize(self, left: mx.array, right: mx.array) -> mx.array:
        """The runner's input is ImageNet-normalised already."""
        return mx.concatenate([left, right])

    def volume(self, fl: mx.array, fr: mx.array) -> mx.array:
        """`corr_feature_att(corr_stem(volume))` in two row-strip passes.

        Pass 1: `corr_stem`'s 3x3x3 convolution (halo 1); pass 2: the instance norm and the residual blocks (halo 4).
        """
        p, depth = self.p, self.depth
        gl, gr = fs.gnorm(fl), fs.gnorm(fr)
        left, right = fs.lin(p, "vol.left", fl), fs.lin(p, "vol.right", fr)
        h, w = fl.shape[1:3]
        rows = self.rows(w, fs.VOLUME_MB)
        pre, parts = [], []
        for h0, h1 in fs.strips(h, rows, even=True):
            a, b = max(0, h0 - 1), min(h, h1 + 1)
            v = fs.gwc_volume(gl[:, a:b], gr[:, a:b], depth, fs.GROUPS).astype(left.dtype) @ p["vol.gwc"]
            rp = mx.pad(right[:, a:b], [(0, 0), (0, 0), (depth - 1, 0), (0, 0)])
            shifted = mx.stack([rp[:, :, depth - 1 - d : depth - 1 - d + w] for d in range(depth)], axis=1)
            y = fs.apply(p, "stem3.0", v + left[:, None, a:b] + shifted)[:, :, h0 - a : h1 - a]
            part = _part(y)
            mx.eval(y, part)
            pre.append(y)
            parts.append(part)
        mean, rs = _merge(parts)
        pre = mx.concatenate(pre, axis=2) if len(pre) > 1 else pre[0]
        g = fs.gate(p, "vol.att", fl, inst=True)
        outs = []
        for h0, h1 in fs.strips(h, rows, even=True):
            a, b = max(0, h0 - 4), min(h, h1 + 4)
            y = leaky(((pre[:, :, a:b].astype(F32) - mean) * rs).astype(pre.dtype))
            y = fs.res3(p, "stem3.2", fs.res3(p, "stem3.1", y))[:, :, h0 - a : h1 - a] * g[:, :, h0:h1]
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def patches(self, x: mx.array, rows: int) -> mx.array:
        """`conv_patch` with padding (1, 1, 0): windows start one disparity and one row before the volume."""
        _, d, h, _, _ = x.shape
        nd, nh = (d - 2) // 4 + 1, (h - 2) // 4 + 1
        xp = []
        for a, b in fs.strips(4 * nh, rows):  # padded rows
            lo, hi = a - 1, b - 1
            y = x[:, :, max(lo, 0) : min(hi, h)]
            y = mx.pad(y, [(0, 0), (1, 0), (max(0, -lo), max(0, hi - h)), (0, 0), (0, 0)])[:, : 4 * nd]
            if y.shape[1] < 4 * nd:
                y = mx.pad(y, [(0, 0), (0, 4 * nd - y.shape[1]), (0, 0), (0, 0), (0, 0)])
            y = fs.patch_conv(self.p, y)
            mx.eval(y)
            xp.append(y)
        return mx.concatenate(xp, axis=2) if len(xp) > 1 else xp[0]

    def init_disp(self, comb: mx.array) -> mx.array:
        """`classifier`: pass 1 its first convolution (halo 1), pass 2 the instance norm and the rest (halo 5)."""
        p = self.p
        _, _, h, w, _ = comb.shape
        rows = self.rows(w, fs.VOLUME_MB)
        pre, parts = [], []
        for h0, h1 in fs.strips(h, rows, even=True):
            a, b = max(0, h0 - 1), min(h, h1 + 1)
            y = fs.apply(p, "cls.0", comb[:, :, a:b])[:, :, h0 - a : h1 - a]
            part = _part(y)
            mx.eval(y, part)
            pre.append(y)
            parts.append(part)
        mean, rs = _merge(parts)
        pre = mx.concatenate(pre, axis=2) if len(pre) > 1 else pre[0]
        outs = []
        for h0, h1 in fs.strips(h, rows, even=True):
            a, b = max(0, h0 - 5), min(h, h1 + 5)
            y = leaky(((pre[:, :, a:b].astype(F32) - mean) * rs).astype(pre.dtype))
            c = fs.logits(p, fs.res3(p, "cls.1", y))  # [1, D, rows, W]
            prob = mx.softmax(c, axis=1)
            dv = mx.arange(c.shape[1], dtype=F32).reshape(1, -1, 1, 1)
            y = (prob * dv).sum(axis=1)[..., None][:, h0 - a : h1 - a]
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]
