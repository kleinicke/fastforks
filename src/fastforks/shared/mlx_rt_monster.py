"""RT-MonSter++ on Apple MLX: a small DINOv2 / DPT monocular branch and a coarse-to-fine local-volume stereo branch.

The maths of `stereo.models.rt_monster_plusplus.net.inference.forward_fast`, channels last:

- the DINOv2 trunk (`fastforks.shared.mlx_vit`) sees both images resized to a square (half the width), then 14 / 16 of
  that; the left image's tokens go through the monocular DPT head (depth), both images' through the feature decoder
  (`DPTHead_decoder`) and `Feat_transfer` (1/4, 1/8 and 1/16 maps), the right image first;
- three stages (1/16, 1/8, 1/4) of a group-wise volume (the first one full, the next two a local window of 15 / 13 bins
  around the up-sampled disparity), its gate and aggregation, a border-padded geometry / correlation lookup and
  updates of one GRU level each (one, one and two updates);
- every update first fits the stage's monocular depth to the stereo disparity (the scale / shift of
  `shared.monster_fit`, in graph: a quantile threshold and masked sums); the last 1/4 update is the dual-branch block
  (its stereo half), seeing the warp flaws and the lookup of both disparities.

Float32: instance-norm statistics, the correlation, the softmax and regression, the volumes' lookups, the disparity
states, the fits, the warps and the up-sampling. Everything else runs in the run dtype. Two conversion caches: the
DINOv2 trunk and the DPT heads (`mlx_monster.prepare_dino`) and the rest (`mlx_port.recorded`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fastforks._core.mlx import mx, runtime_scalar
from fastforks.kernels.graph_mlx.ops import bilinear_nhwc, gwc_volume, gwc_warp, linear_sample
from fastforks.shared import mlx_convcore as cc
from fastforks.shared import mlx_strips as st
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks.mlx_stereo import _queue
from fastforks.shared.mlx_monster import HOST, warp
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_table

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["LAYOUT", "SOURCES", "MlxRtMonster"]

LAYOUT = "rt-monster-v1"  # the stereo branch's arrays (`recorded`)
SOURCES = (Path(__file__), Path(bl.__file__))
GROUPS = 8
MIN_MONO = 1e-2  # the fit ignores monocular values below this
EPS = 1e-6  # the fit's ridge term
MEAN = (0.485, 0.456, 0.406)  # ImageNet
STD = (0.229, 0.224, 0.225)
NDISPS = (15, 13)  # the local volumes' bins (stage 1, 2) ...
INTERVALS = (2, 1)  # ... and their spacing in pixels
FIRST = 16  # the first stage's volume is full: `max_disp // FIRST` bins


def _lazy(*_: object) -> None:
    """Leave the arrays in the graph."""


def _conv(x: mx.array, c: bl.Conv) -> mx.array:
    """`bl.conv` as the graph arm runs it: 1x1 as a GEMM, ragged 2-D channel counts padded to MLX's GEMM tiles."""
    w, b, stride, padding = c
    if w.ndim == 5:  # noqa: PLR2004
        return bl.conv(x, c)
    if w.shape[1] * w.shape[2] == 1 and stride == 1 and padding == 0:
        co, ci = w.shape[0], w.shape[3]
        if cc.conv1x1_ok(ci, co, x.shape[0] * x.shape[1] * x.shape[2], (1, 1), (1, 1), (0, 0), 1):
            return cc.conv1x1(x, w.reshape(co, ci).T, b)
    s = (stride, stride) if isinstance(stride, int) else stride
    p = (padding, padding) if isinstance(padding, int) else padding
    return cc._conv2d(x, w, s, p, (1, 1), 1) + b  # noqa: SLF001


BAND_BYTES = 160 << 20  # a banded 3x3's Winograd transforms (about 4 x (in + out) x positions x itemsize) per band
BAND_POSITIONS = 60_000  # smaller maps are never banded


def _conv_bands(x: mx.array, c: bl.Conv) -> mx.array:
    """`_conv` of a big 3x3 in row bands, each evaluated on its own (MLX keeps a step's Winograd buffers until it ends).

    Not for use inside a compiled function.
    """
    w, b, stride, padding = c
    _, h, wd, cin = x.shape
    bands = -(-4 * h * wd * (cin + w.shape[0]) * x.dtype.size // BAND_BYTES)
    if bands < 2 or h * wd < BAND_POSITIONS or w.ndim != 4 or w.shape[1] != 3 or stride != 1 or padding != 1:  # noqa: PLR2004
        return _conv(x, c)
    xp = mx.pad(x, [(0, 0), (1, 1), (0, 0), (0, 0)])
    outs = []
    for k in range(bands):
        a, e = k * h // bands, (k + 1) * h // bands
        o = cc._conv2d(xp[:, a : e + 2], w, (1, 1), (0, 1), (1, 1), 1) + b  # noqa: SLF001
        mx.eval(o)
        outs.append(o)
    return mx.concatenate(outs, axis=1)


def _total(parts: list[mx.array]) -> mx.array:
    """The sum of the block sums, left to right, each addition outside a compiled caller's fused kernels.

    Their number follows the map size: fused in, every new number built further kernels (about 0.25 s each).
    """
    total = parts[0]
    for part in parts[1:]:
        total = cc.unfused(total + part)
    return total


def _inorm(x: mx.array) -> mx.array:
    """`bl.inorm` of one sample without float32 copies of the map: float32 block sums, one fused normalise-and-cast."""
    c = x.shape[-1]
    flat = x.reshape(-1, c)
    rows = flat.shape[0]
    step = max(1, (st.STATS_CHUNK_MB << 20) // (4 * c))
    # `unfused`: a single block's float32 copy is not merged with the cast of the pass below, whose kernel is then the
    # same one for any number of blocks
    blocks = [cc.unfused(flat[i : i + step]).astype(mx.float32) for i in range(0, rows, step)]
    rows = runtime_scalar(rows, mx.float32)
    mean = _total([mx.sum(f, axis=0) for f in blocks]) / rows
    var = _total([mx.sum(mx.square(f - mean), axis=0) for f in blocks]) / rows
    scale = mx.rsqrt(mx.maximum(var, 0) + bl.IN_EPS)
    return st._affine_cast(flat, scale, -mean * scale).reshape(x.shape)  # noqa: SLF001


def _basic(x: mx.array, m: tuple[bl.Conv, bool, bool]) -> mx.array:
    """`bl.basic` (no transpose) through `_conv`."""
    c, norm, act = m
    y = _conv(x, c)
    if norm:
        y = _inorm(y)
    return bl.leaky(y) if act else y


def _gru(h: mx.array, ctx: list[mx.array], x: mx.array, m: tuple[bl.Conv, bl.Conv]) -> mx.array:
    """`bl.gru` through `_conv`."""
    zr = mx.sigmoid(_conv(mx.concatenate([h, x], axis=-1), m[0]) + ctx[0])
    k = h.shape[-1]
    z, r = zr[..., :k], zr[..., k:]
    q = mx.tanh(_conv(mx.concatenate([r * h, x], axis=-1), m[1]) + ctx[1])
    return h + z * (q - h)


def _fit(mono: mx.array, gt: mx.array) -> mx.array:
    """`monster_fit.fit` of float32 `[1, H, W, 1]` maps: `scale * mono + shift` (masked sums, closed-form 2 x 2)."""
    flat = mono.reshape(-1)
    k = int(0.2 * flat.size)
    thr = mx.partition(flat, k)[k]
    m = ((gt > 0) & (mono > MIN_MONO) & (mono > thr)).astype(mx.float32)
    xm = mono * m
    n, b = m.sum(), xm.sum()
    u, v = (xm * gt).sum(), (m * gt).sum()
    nn = mx.maximum(n, 1.0)
    xc, gc = (mono - b / nn) * m, (gt - v / nn) * m
    det = n * (xc * xc).sum() + EPS * ((xm * mono).sum() + n) + EPS * EPS
    scale = (n * (xc * gc).sum() + EPS * u) / det
    return scale * mono + (v - b * scale) / (n + EPS)


def _samples(disp: mx.array, nd: int, interval: int) -> mx.array:
    """`get_cur_disp_range_samples` of `[1, H, W, 1]`: the `nd` sampling disparities `[1, nd, H, W]` (float32)."""
    w = runtime_scalar(disp.shape[2], mx.float32)
    d = disp[..., 0]
    # the stage's bin counts as arrays: Python numbers are written into the compiled Metal code (one library per stage)
    below, span, steps = (mx.full(d.shape, v, mx.float32) for v in (nd / 2 * interval, (nd - 1) * interval, nd - 1))
    lo = mx.maximum(d - below, 0.0)
    hi = mx.minimum(lo + span, w)
    step = (hi - lo) / steps
    return lo[:, None] + mx.arange(nd, dtype=mx.float32).reshape(1, -1, 1, 1) * step[:, None]


def _geo_look(geo: mx.array, disp: mx.array | None, dx: mx.array, nd: int | None) -> mx.array:
    """The geometry volume `[P, C, D]` at `disp + dx` (the middle bin + `dx` of a local volume), border-padded."""
    p, d = geo.shape[0], geo.shape[-1]
    if nd is None:
        assert disp is not None  # noqa: S101 - the full volume is looked up at a disparity
        x = dx + disp.reshape(-1, 1)
    else:
        x = mx.broadcast_to(dx + mx.full(dx.shape, nd // 2, mx.float32), (p, dx.shape[-1]))
    return linear_sample(geo, mx.clip(x, 0, mx.full(x.shape, d - 1, x.dtype)))


def _corr_look(corr: mx.array, coords: mx.array, disp: mx.array, dx: mx.array) -> mx.array:
    """The row correlation `[P, W]` at `x - disp + dx`, border-padded."""
    x = coords - disp.reshape(-1, 1) + dx
    return linear_sample(corr, mx.clip(x, 0, runtime_scalar(corr.shape[-1] - 1, x.dtype)))


def _times(x: mx.array, factor: float) -> mx.array:
    """`x * factor` with the factor an array: a Python float is written into the compiled Metal code."""
    return x * mx.full(x.shape, factor, x.dtype)


def _context_up(disp: mx.array, prob: mx.array, s: int) -> mx.array:
    """`context_upsample(_2x)`: `disp` `[H, W]` (already scaled), `prob` `[1, sH, sW, 9]` -> `[1, sH, sW, 1]`."""
    h, w = disp.shape
    dp = mx.pad(disp, [(1, 1), (1, 1)])
    near = mx.stack([dp[i : i + h, j : j + w] for i in range(3) for j in range(3)], axis=-1)  # [H, W, 9]
    out = (prob.reshape(h, s, w, s, 9) * near[:, None, :, None]).sum(axis=-1)
    return out.reshape(1, s * h, s * w, 1)


def _resize(x: mx.array, size: tuple[int, int]) -> mx.array:
    """`F.interpolate(size, mode="bilinear", align_corners=False)` of an NHWC map."""
    return bilinear_nhwc(x, size, (x.shape[1] / size[0], x.shape[2] / size[1]), align=False)


class _Stage:
    """One stage's update block: the motion encoder, the GRU, the disparity head and the mask convolution."""

    def __init__(self, ub: Any, w: bl.Weights, enc: str, gru: str, head: str, mask: str | None) -> None:  # noqa: ANN401
        e = getattr(ub, enc)
        names = ("convc1", "convc2", "convd1", "convd2", "convd1_mono", "convd2_mono", "conv")
        self.enc = [w.conv(getattr(e, n)) for n in names]
        self.gru = w.gru(getattr(ub, gru))
        h = getattr(ub, head)
        self.head = (w.conv(h.conv1), w.conv(h.conv2))
        self.mask: bl.Conv | None = None if mask is None else w.conv(getattr(ub, mask)[0])


class _Mix:
    """`BasicMultiUpdateBlock_mix2` (the stereo block): both motion encoders, `gru04`, the head and the mask."""

    def __init__(self, ub: Any, w: bl.Weights) -> None:  # noqa: ANN401
        names = ("convc1", "convc2", "convc1_mono", "convc2_mono", "convd1", "convd2", "convd1_mono", "convd2_mono")
        self.enc = [w.conv(getattr(ub.encoder, n)) for n in (*names, "conv", "conv_mono")]
        self.gru = w.gru(ub.gru04)
        self.head = (w.conv(ub.disp_head.conv1), w.conv(ub.disp_head.conv2))
        self.mask = w.conv(ub.mask_feat_4[0])


SYNC_PIXELS = 600_000  # from this many pixels on, every compiled step is evaluated on its own (peak memory)
SYNC_PIXELS_FP16 = 3_000_000  # float16 holds half the temporaries: unsynchronised steps are faster and still fit


class MlxRtMonster:
    """`forward_fast` of an RT-MonSter++ `Monster` net (float32 weights, `dino`: `prepare_dino`'s) in `dtype`."""

    def __init__(self, net: Any, dtype: str, dino: dict[str, mx.array]) -> None:  # noqa: ANN401 - torch modules
        """Copy the stereo branch of `net` to MLX (cache-ready); `dino`: the cached trunk and head arrays."""
        self.dtype = getattr(mx, dtype)
        args = net.args
        self.encoder, self.max_disp = args.encoder, args.max_disp
        self.dx = [mx.arange(-r, r + 1, dtype=mx.float32)[None] for r in args.corr_radius]  # the lookups' offsets
        w = bl.Weights(self.dtype)
        self.stems = [(w.basic(m[0]), w.conv(m[1])) for m in (net.stem_2, net.stem_4, net.stem_8, net.stem_16)]
        self.conv_list = [w.basic(m) for m in net.conv_list]
        self.desc = w.conv(net.desc)
        self.corr_stem = w.basic(net.corr_stem)
        self.att = [w.att(m) for m in net.corr_feature_att_list]
        self.agg = [w.basic(m.conv1) for m in net.cost_agg]
        self.classifier = w.conv(net.classifier)
        ft = net.feat_transfer
        self.ft = {
            "c16": w.conv(ft.conv16x[0]), "c8": w.conv(ft.conv8x[0]), "c4": w.conv(ft.conv4x[0]),
            "u16": w.deconv(ft.conv_up_16x), "u8": w.deconv(ft.conv_up_8x),
            "r16": w.conv(ft.res_16x), "r8": w.conv(ft.res_8x), "r4": w.conv(ft.res_4x),
        }  # fmt: skip
        fc = net.feat_transfer_cnet
        self.cnet = [w.conv(fc.res_4x), w.conv(fc.res_8x), w.conv(fc.res_16x)]
        self.zqr = [w.conv(c) for c in net.context_zqr_convs]
        ubs = net.update_block_list
        self.s0 = _Stage(ubs[0], w, "encoder16", "gru16_m", "disp_head_16x", "mask_feat_16")
        self.s1 = _Stage(ubs[1], w, "encoder8", "gru08_m", "disp_head_8x", "mask_feat_8")
        self.s2 = _Stage(ubs[2], w, "encoder4", "gru04", "disp_head_4x", None)
        self.mix = _Mix(net.update_block_mix_stereo, w)
        self.up2 = [(w.conv2x(net.spx_gru_2x[i]), w.conv(net.spx_gru_list[i])) for i in range(2)]
        self.spx2, self.spx = w.conv2x(net.spx_2_gru), w.deconv(net.spx_gru[0])
        self.cls, self.pos, self.bias = (np.array(dino.pop(k)) for k in HOST)
        self.p = dino
        mx.eval(bl.arrays(self.__dict__), list(self.p.values()))
        self.tables: dict[tuple[int, int], mx.array] = {}
        # every fused group is a Metal library built from source (about 0.2 s each when the OS has none): the trunk,
        # stage 0 and the motion mix run eagerly (11 of 67 libraries, +1 % warm); the other stages keep their fusion
        self._dino = self._dino_layers
        self._mono_c = mx.compile(self._mono)
        self._right_c = mx.compile(self._right)
        self._left_c = mx.compile(self._left)
        self._ctx_c = mx.compile(self._context)
        self._stage: list[Callable[..., tuple[mx.array, mx.array]]] = [self._stage0, mx.compile(self._stage1)]
        self._s2: list[Callable[..., Any]] = [
            *(mx.compile(f) for f in (self._stage2a, self._motion2)),
            self._motion_mix,
            mx.compile(self._up4),
        ]
        self._g2, self._gm = self._gru_pair(self.s2, mask=False), self._gru_pair(self.mix, mask=True)

    # the monocular branch -------------------------------------------------------------------------------------------

    def table(self, h0: int, w0: int) -> mx.array:
        """The DINOv2 embedding table of an `h0 x w0` patch grid in the run dtype (the last one kept)."""
        if (h0, w0) not in self.tables:
            self.tables = {(h0, w0): mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)}
        return self.tables[h0, w0]

    def _dino_layers(self, x: mx.array, table: mx.array) -> list[mx.array]:
        """Both images' patch tokens `[2, N, K]` (the four tapped layers) of `[2, H, W, 3]` float32 in 0 .. 255."""
        side = x.shape[2] // 2
        x = dav2.resize(x, side, side) / 255.0
        x = (x - mx.array(MEAN)) / mx.array(STD)
        grid = side * 14 // 16
        xin = dav2.resize(x, grid, grid).astype(self.dtype).transpose(0, 3, 1, 2)
        heads, layers = dav2.HEADS[self.encoder], dav2.LAYERS[self.encoder]
        return [t[:, 1:] for t in dinov2_layers(self.p, heads, xin, table, layers)]

    def _decoder(self, feats: list[mx.array], h0: int, w0: int) -> list[mx.array]:
        """`DPTHead_decoder`: the fusion path, `[path_1 .. path_4]` (1/4 .. 1/32 of the patch grid)."""
        maps = dav2.levels(self.p, feats, h0, w0, pre="feat.")
        sizes = [m.shape[1:3] for m in maps]

        def same(x: mx.array, _h: int, _w: int) -> mx.array:  # the fusion blocks keep their own size here
            return x

        out = [dav2._fuse(self.p, "feat.fuse3", maps[3], None, sizes[3], same)]  # noqa: SLF001
        for i in (2, 1, 0):
            up = dav2.resize(out[-1], *sizes[i])
            out.append(dav2._fuse(self.p, f"feat.fuse{i}", up, maps[i], sizes[i], same))  # noqa: SLF001
        return out[::-1]

    def _transfer(self, f: list[mx.array]) -> list[mx.array]:
        """`Feat_transfer`: `[x4 (48), x8 (64), x16 (192)]` of the 1/4, 1/8 and 1/16 decoder maps."""
        ft = self.ft

        def cin(x: mx.array, c: bl.Conv) -> mx.array:
            return bl.relu(_inorm(_conv(x, c)))

        def up(x: mx.array, c: bl.Conv) -> mx.array:
            return mx.conv_transpose2d(x, c[0], stride=2, padding=1, output_padding=1) + c[1]

        x16 = cin(f[2], ft["c16"]) + _conv(f[2], ft["r16"])
        x8 = cin(mx.concatenate([f[1], up(x16, ft["u16"])], axis=-1), ft["c8"]) + _conv(f[1], ft["r8"])
        x4 = cin(mx.concatenate([f[0], up(x8, ft["u8"])], axis=-1), ft["c4"]) + _conv(f[0], ft["r4"])
        return [x4, x8, x16]

    def _features(
        self, feats: list[mx.array], h0: int, w0: int, h: int, w: int
    ) -> tuple[list[mx.array], list[mx.array]]:
        """One image: the decoder's maps resized to 1/4, 1/8, 1/16 of its `h x w` and their transfer."""
        maps = self._decoder(feats, h0, w0)[:3]
        maps = [_resize(m, (h // s, w // s)) for m, s in zip(maps, (4, 8, 16), strict=True)]
        return maps, self._transfer(maps)

    def _mono(self, feats: list[mx.array], h0: int, w0: int, h: int, w: int) -> list[mx.array]:
        """The left image's monocular depth at 1/2 (up to the full size and back, as upstream), then 1/16, 1/8, 1/4."""
        depth = dav2.head(self.p, feats, h0, w0, sigmoid=False)[..., None]
        depth = _resize(depth, (h // 2, w // 2))
        return [_resize(depth, (h // s, w // s)) for s in (16, 8, 4)]

    def _right(
        self, feats: list[mx.array], raw: mx.array, h0: int, w0: int, h: int, w: int
    ) -> tuple[list[mx.array], mx.array]:
        """The right image's matching features (three levels) and its 1/4 concatenated map (float32)."""
        _, tr = self._features(feats, h0, w0, h, w)
        im = (2 * (raw / 255.0) - 1.0).astype(self.dtype)
        s2 = self._stem(im, 0)
        s4 = self._stem(s2, 1)
        s8 = self._stem(s4, 2)
        s16 = self._stem(s8, 3)
        fr = [mx.concatenate([tr[-1 - i], s], axis=-1) for i, s in enumerate((s16, s8, s4))]
        return [self._match(f, i) for i, f in enumerate(fr)], fr[2].astype(mx.float32)

    def _left(
        self, feats: list[mx.array], raw: mx.array, h0: int, w0: int, h: int, w: int
    ) -> tuple[list[mx.array], list[mx.array], list[mx.array], mx.array, mx.array, mx.array, mx.array]:
        """The left image's matching features, concatenated maps and decoder maps, and the 1/2 .. 1/16 stems."""
        fml, tl = self._features(feats, h0, w0, h, w)
        im = (2 * (raw / 255.0) - 1.0).astype(self.dtype)
        stem2 = self._stem(im, 0)
        stem4 = self._stem(stem2, 1)
        stem8 = self._stem(stem4, 2)
        stem16 = self._stem(stem8, 3)
        fl = [mx.concatenate([tl[-1 - i], s], axis=-1) for i, s in enumerate((stem16, stem8, stem4))]
        match_l = [self._match(f, i) for i, f in enumerate(fl)]
        return match_l, fl, fml, stem2, stem4, stem8, stem16

    # the stereo branch ----------------------------------------------------------------------------------------------

    def _stem(self, x: mx.array, i: int) -> mx.array:
        """`BasicConv_IN -> Conv2d -> InstanceNorm2d -> ReLU` (stem `i`: 0 = 1/2 .. 3 = 1/16)."""
        m = self.stems[i]
        return bl.relu(_inorm(_conv(_basic(x, m[0]), m[1])))

    def _match(self, f: mx.array, i: int) -> mx.array:
        """The matching features (96 channels) of stage `i`'s concatenated map."""
        return _conv(_basic(f, self.conv_list[i]), self.desc)

    def _context(
        self,
        fml: list[mx.array],
        stems: list[mx.array],
        conv: Any = _conv,  # noqa: ANN401
    ) -> tuple[list[mx.array], list[mx.array]]:
        """`feat_transfer_cnet` and `context_zqr_convs`: the initial hidden states (1/4 first) and the GRU constants."""
        nets, ctx = [], []
        for i, (c, zqr) in enumerate(zip(self.cnet, self.zqr, strict=True)):
            f = conv(mx.concatenate([fml[i], stems[i]], axis=-1), c)
            nets.append(mx.tanh(f))
            z = conv(bl.relu(bl.relu(f)), zqr)
            k = z.shape[-1] // 3
            ctx += [z[..., : 2 * k], z[..., 2 * k :]]
        return nets, ctx

    def _volume(self, i: int, fl: mx.array, vol: mx.array) -> mx.array:
        """The group-wise volume `[1, D, H, W, 8]` through its stem, gate and aggregation: the geometry volume."""
        g = mx.sigmoid(_conv(_basic(fl, self.att[i][0]), self.att[i][1])).astype(self.dtype)
        vol = _basic(vol, self.corr_stem) * g[:, None]
        return _basic(vol, self.agg[i])

    @staticmethod
    def _lookup_state(match_l: mx.array, match_r: mx.array, geo: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """`Combined_Geo_Encoding_Volume`: (geometry `[P, 8, D]`, row correlation `[P, W]`, coords `[P, 1]`)."""
        _, d, h, w, c = geo.shape
        g = geo[0].transpose(1, 2, 3, 0).reshape(h * w, c, d).astype(mx.float32)
        a, b = match_l[0].astype(mx.float32), match_r[0].astype(mx.float32)
        corr = (a @ b.transpose(0, 2, 1)).reshape(h * w, w)  # [H, W, C] @ [H, C, W2]
        coords = mx.broadcast_to(mx.arange(w, dtype=mx.float32)[None, :], (h, w)).reshape(-1, 1)
        return g, corr, coords

    # the updates ----------------------------------------------------------------------------------------------------

    def _motion(self, st: _Stage, corr: mx.array, disp: mx.array, mono: mx.array) -> mx.array:
        """`BasicMotionEncoder`: `[1, H, W, 128]` of the lookups, the disparity and the monocular one."""
        c1, c2, d1, d2, dm1, dm2, cv = st.enc
        dt = self.dtype
        cor = bl.relu(_conv(bl.relu(_conv(corr.astype(dt), c1)), c2))
        dh = disp.astype(dt)
        dsp = bl.relu(_conv(bl.relu(_conv(dh, d1)), d2))
        mon = bl.relu(_conv(bl.relu(_conv(mono.astype(dt), dm1)), dm2))
        out = bl.relu(_conv(mx.concatenate([cor, dsp, mon], axis=-1), cv))
        return mx.concatenate([out, dh], axis=-1)

    @staticmethod
    def _delta(st: _Stage | _Mix, net: mx.array) -> mx.array:
        y = bl.relu(_conv(net, st.head[0]))
        return _conv(y, bl.column_bias(st.head[1], y.shape[2])).astype(mx.float32)

    def _up2(self, i: int, disp: mx.array, mask_feat: mx.array, stem: mx.array) -> mx.array:
        """`_up2`: the next stage's start, `[1, 2H, 2W, 1]` of the convex up-sampling of `2 * disp`."""
        (c1, c2), head = self.up2[i]
        x = _basic(mx.concatenate([bl.basic(mask_feat, c1, transposed=True), stem], axis=-1), c2)
        prob = mx.softmax(_conv(x, head).astype(mx.float32), axis=-1)
        return _context_up(_times(disp[0, :, :, 0], 2.0), prob, 2)

    def _stage0(
        self, match_l: mx.array, match_r: mx.array, fl: mx.array, n2: mx.array, c4: mx.array, c5: mx.array,
        mono: mx.array, stem8: mx.array,
    ) -> tuple[mx.array, mx.array]:  # fmt: skip
        """The 1/16 stage: the full volume, the initial disparity, one update of the 1/16 GRU, up to 1/8."""
        dt = self.dtype
        vol = gwc_volume(match_l.astype(mx.float32), match_r.astype(mx.float32), self.max_disp // FIRST, GROUPS)
        geo = self._volume(0, fl, vol.astype(dt))
        depth = geo.shape[1]
        logits = _conv(geo, self.classifier)[..., 0].astype(mx.float32)
        prob = mx.softmax(logits, axis=1)
        disp = (prob * mx.arange(depth, dtype=mx.float32)[:, None, None]).sum(axis=1)[..., None]
        g, corr, coords = self._lookup_state(match_l, match_r, geo)
        mono = _fit(mono, disp)
        dx = self.dx[0]
        h, w = disp.shape[1:3]
        look = mx.concatenate([_geo_look(g, disp, dx, None), _corr_look(corr, coords, disp, dx)], axis=1)
        motion = self._motion(self.s0, look.reshape(1, h, w, -1), disp, mono)
        n2 = _gru(n2, [c4, c5], motion, self.s0.gru)
        disp = disp + self._delta(self.s0, n2)
        mask = bl.relu(_conv(n2, cast("bl.Conv", self.s0.mask)))
        return n2, self._up2(0, disp, mask, stem8)

    def _local(self, i: int, match_l: mx.array, match_r: mx.array, fl: mx.array, disp: mx.array) -> mx.array:
        """The local volume of stage `i` (1, 2) around `disp`: the geometry volume `[1, D, H, W, 8]`."""
        nd = NDISPS[i - 1]
        samples = _samples(disp, nd, INTERVALS[i - 1])
        vol = gwc_warp(match_l.astype(mx.float32), match_r.astype(mx.float32), samples, GROUPS)  # [1, G, D, H, W]
        return self._volume(i, fl, vol.transpose(0, 2, 3, 4, 1).astype(self.dtype))

    def _stage1(
        self, match_l: mx.array, match_r: mx.array, fl: mx.array, n1: mx.array, n2: mx.array, c2: mx.array,
        c3: mx.array, mono: mx.array, disp: mx.array, stem4: mx.array,
    ) -> tuple[mx.array, mx.array]:  # fmt: skip
        """The 1/8 stage: a local volume around `disp`, one update of the 1/8 GRU, up to 1/4."""
        geo = self._local(1, match_l, match_r, fl, disp)
        g, corr, coords = self._lookup_state(match_l, match_r, geo)
        mono = _fit(mono, disp)
        dx = self.dx[1]
        h, w = disp.shape[1:3]
        look = mx.concatenate([_geo_look(g, disp, dx, NDISPS[0]), _corr_look(corr, coords, disp, dx)], axis=1)
        motion = self._motion(self.s1, look.reshape(1, h, w, -1), disp, mono)
        n1 = _gru(n1, [c2, c3], mx.concatenate([motion, bl.interp(n2, n1.shape[1:3])], axis=-1), self.s1.gru)
        disp = disp + self._delta(self.s1, n1)
        mask = bl.relu(_conv(n1, cast("bl.Conv", self.s1.mask)))
        return n1, self._up2(1, disp, mask, stem4)

    def _stage2a(self, match_l: mx.array, match_r: mx.array, fl: mx.array, disp: mx.array) -> tuple[mx.array, mx.array]:
        """The 1/4 stage's local volume: the geometry lookup (one middle bin) and the row correlation."""
        geo = self._local(2, match_l, match_r, fl, disp)
        g, corr, _ = self._lookup_state(match_l, match_r, geo)
        return _geo_look(g, disp, self.dx[2], NDISPS[1]), corr

    def _lookup(self, geo_part: mx.array, corr: mx.array, disp: mx.array) -> mx.array:
        """The 1/4 stage's lookup at `disp` `[1, H, W, 1]`: `[1, H, W, C]`."""
        h, w = disp.shape[1:3]
        coords = mx.broadcast_to(mx.arange(w, dtype=mx.float32)[None, :], (h, w)).reshape(-1, 1)
        look = mx.concatenate([geo_part, _corr_look(corr, coords, disp, self.dx[2])], axis=1)
        return look.reshape(1, h, w, -1)

    def _motion2(self, geo_part: mx.array, corr: mx.array, mono: mx.array, disp: mx.array) -> tuple[mx.array, mx.array]:
        """The plain 1/4 update's motion features and the fitted monocular map."""
        mono = _fit(mono, disp)
        return self._motion(self.s2, self._lookup(geo_part, corr, disp), disp, mono), mono

    def _motion_mix(
        self, geo_part: mx.array, corr: mx.array, fl: mx.array, fr: mx.array, mono: mx.array, disp: mx.array
    ) -> tuple[mx.array, mx.array]:
        """The dual-branch update's motion features (stereo half: `[out, disp]`, monocular half: `[out, mono]`)."""
        dt = self.dtype
        mono = _fit(mono, disp)
        fl32 = fl.astype(mx.float32)
        flaw_m = (warp(fr, mono) - fl32).astype(dt)
        flaw_s = (warp(fr, disp) - fl32).astype(dt)
        look = self._lookup(geo_part, corr, disp).astype(dt)
        look_m = self._lookup(geo_part, corr, mono).astype(dt)
        c1_, c2_, c1m, c2m, d1, d2, d1m, d2m, cv, cvm = self.mix.enc
        dh, mh = disp.astype(dt), mono.astype(dt)
        cor = bl.relu(_conv(bl.relu(_conv(mx.concatenate([look, flaw_s], axis=-1), c1_)), c2_))
        cor_m = bl.relu(_conv(bl.relu(_conv(mx.concatenate([look_m, flaw_m], axis=-1), c1m)), c2m))
        dsp = bl.relu(_conv(bl.relu(_conv(dh, d1)), d2))
        dsp_m = bl.relu(_conv(bl.relu(_conv(mh, d1m)), d2m))
        out = bl.relu(_conv(mx.concatenate([cor, dsp], axis=-1), cv))
        out_m = bl.relu(_conv(mx.concatenate([cor_m, dsp_m], axis=-1), cvm))
        return mx.concatenate([out, dh, out_m, mh], axis=-1), mono

    def _gru_pair(self, st: _Stage | _Mix, *, mask: bool) -> tuple[Any, Any, Any, Any]:
        """The gates, then the candidate and the heads, of a 1/4 update block as two steps (the transient).

        Each holds one convolution of the GRU's wide input (MLX keeps its Winograd buffers until the step finishes);
        the compiled pair is for small inputs, the other pair runs those convolutions in row bands.
        """
        m = st.gru

        def make(conv: Any) -> tuple[Any, Any]:  # noqa: ANN401
            def gates(h: mx.array, x: mx.array, c0: mx.array) -> tuple[mx.array, mx.array]:
                zr = mx.sigmoid(conv(mx.concatenate([h, x], axis=-1), m[0]) + c0)
                k = h.shape[-1]
                return zr[..., :k], zr[..., k:] * h

            def cand(
                h: mx.array, z: mx.array, rh: mx.array, x: mx.array, c1: mx.array, disp: mx.array
            ) -> tuple[mx.array, mx.array]:
                q = mx.tanh(conv(mx.concatenate([rh, x], axis=-1), m[1]) + c1)
                h = h + z * (q - h)
                disp = disp + self._delta(st, h)
                return (disp, bl.relu(_conv(h, cast("bl.Conv", st.mask)))) if mask else (h, disp)

            return gates, cand

        return (*(mx.compile(f) for f in make(_conv)), *make(_conv_bands))

    def _run_gru(
        self,
        fns: tuple[Any, Any, Any, Any],
        h: mx.array,
        ctx: list[mx.array],
        x: mx.array,
        disp: mx.array,
        *,
        big: bool,
    ) -> tuple[mx.array, mx.array]:
        gates, cand = fns[2:] if big else fns[:2]
        z, rh = gates(h, x, ctx[0])
        mx.eval(z, rh)
        return cand(h, z, rh, x, ctx[1], disp)

    def _up4(self, disp: mx.array, mask_feat: mx.array, stem2: mx.array) -> mx.array:
        """The convex up-sampling of a 1/4 disparity `[1, H, W, 1]` to full size."""
        x = _basic(mx.concatenate([bl.basic(mask_feat, self.spx2[0], transposed=True), stem2], axis=-1), self.spx2[1])
        prob = mx.softmax(bl.deconv(x, self.spx).astype(mx.float32), axis=-1)
        return _context_up(_times(disp[0, :, :, 0], 4.0), prob, 4)

    # the forward ----------------------------------------------------------------------------------------------------

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Disparity `[1, H, W]` (float32) of a padded float32 pair `[1, 3, H, W]` (0 .. 255, multiples of 32)."""
        raw = mx.concatenate([left, right]).transpose(0, 2, 3, 1)  # [2, H, W, 3] float32, 0 .. 255
        h, w = raw.shape[1:3]
        side = w // 2
        h0 = w0 = (side * 14 // 16) // 14
        big = h * w >= (
            SYNC_PIXELS_FP16 if self.dtype == mx.float16 else SYNC_PIXELS
        )  # a sync per step bounds the peak (MLX holds a command buffer's temporaries)
        # the stages up to the 1/4 loop: waited for when big, queued one behind the other when small; in float16
        # between the two one evaluation holds less than two queued stages
        sync: Callable[..., object] = mx.eval if big else _queue()[0] if h * w < SYNC_PIXELS else _lazy
        feats = self._dino(raw, self.table(h0, w0))
        sync(feats)
        # monocular depth of the left image, at 1/2 (up to the full size and back, as upstream), then 1/16, 1/8, 1/4
        monos = self._mono_c([t[:1] for t in feats], h0, w0, h, w)
        sync(monos)
        # right view first: only its matching features (and the 1/4 ones as float32) are kept
        match_r, fr2 = self._right_c([t[1:] for t in feats], raw[1:], h0, w0, h, w)
        sync(match_r, fr2)
        match_l, fl, fml, stem2, stem4, stem8, stem16 = self._left_c([t[:1] for t in feats], raw[:1], h0, w0, h, w)
        del feats
        sync(match_l, fl, fml, stem2, stem4, stem8, stem16)
        nets, ctx = (
            self._context(fml, [stem4, stem8, stem16], _conv_bands) if big else self._ctx_c(fml, [stem4, stem8, stem16])
        )
        del fml, stem16
        sync(nets, ctx)
        n2, disp = self._stage[0](match_l[0], match_r[0], fl[0], nets[2], ctx[4], ctx[5], monos[0], stem8)
        sync(n2, disp)
        n1, disp = self._stage[1](match_l[1], match_r[1], fl[1], nets[1], n2, ctx[2], ctx[3], monos[1], disp, stem4)
        sync(n1, disp)
        del n2, stem4, stem8
        geo_part, corr = self._s2[0](match_l[2], match_r[2], fl[2], disp)
        mono2, fl2, ctx0, n_0 = monos[2], fl[2], ctx[0:2], nets[0]
        del match_l, match_r, fl, monos, nets, ctx
        mx.eval(geo_part, corr)
        motion, mono = self._s2[1](geo_part, corr, mono2, disp)
        mx.eval(motion, mono)
        x = mx.concatenate([motion, bl.interp(n1, n_0.shape[1:3])], axis=-1)
        n0, disp = self._run_gru(self._g2, n_0, ctx0, x, disp, big=big)
        mx.eval(n0, disp)
        motion, mono = self._s2[2](geo_part, corr, fl2, fr2, mono, disp)
        del geo_part, corr, fl2, fr2, n_0
        mx.eval(motion, mono)
        x = mx.concatenate([motion, bl.interp(n1, n0.shape[1:3])], axis=-1)
        disp, mask = self._run_gru(self._gm, n0, ctx0, x, disp, big=big)
        mx.eval(disp, mask)
        out = self._s2[3](disp, mask, stem2)
        mx.eval(out)
        return out[..., 0]
