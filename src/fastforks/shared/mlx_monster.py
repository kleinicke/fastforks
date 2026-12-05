"""MonSter on Apple MLX: DINOv2 / DPT monocular branch, IGEV-style stereo branch, mixed mono / stereo updates.

The maths of `stereo.models.monster.net.inference.forward_fast`, channels last:

- the DINOv2 trunk (`fastforks.shared.mlx_vit`) runs once on both images (batch 2) at 14 / 16 of their size; the
  left image's tokens go through the monocular DPT head (depth), both images' through the feature decoder
  (`DPTHead_decoder`: the fusion path only) and `Feat_transfer` (1/4 .. 1/32 maps), the right image first;
- the group-wise volume, its gate and hourglass, the geometry / correlation lookups and the convex up-sampling are
  `shared.igev_blocks.mlx_blocks`' (IGEV-Stereo's), the volume's input being the transferred features;
- the first `iters - 7` updates are IGEV's; then a host-side scale / shift fit of the monocular depth to the stereo
  disparity and seven mixed updates of two GRU stacks (stereo and mono) that see each other's warp flaws and lookups;
- REMP refines the full-resolution disparity with a small U-Net on both warps.

Peak memory: one evaluation keeps all its transients, so the stages are evaluated on their own and the updates queued
one behind the other. In float16, and in float32 from `SPLIT_PIXELS_FP32` on, the monocular head is also queued stage
by stage and a mixed update runs as its shared inputs with the stereo stack, then the mono stack.

Float32: instance-norm statistics, the softmax and regression of the initial disparity, the geometry volume and its
lookups, the disparity states, the warps and flaws, the up-sampling and REMP's residual add. Everything else runs in the
run dtype. Two conversion caches: the DINOv2 trunk and the DPT heads (`prepare_dino`, one flat dict) and the rest
(`mlx_port.recorded` over the torch network's modules).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import fixed_mean, mx, runtime_scalar
from fastforks.kernels.graph_mlx.ops import bilinear_nhwc, grid_sample, gwc_volume
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks.mlx_stereo import _queue
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_table

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["DINO_LAYOUT", "LAYOUT", "SOURCES", "MlxMonster", "fit", "fp32", "prepare_dino"]

LAYOUT = "monster-v1"  # the stereo branch's arrays (`recorded`)
DINO_LAYOUT = "monster-dino-v1"  # the DINOv2 trunk and DPT heads (`prepare_dino`)
SOURCES = (Path(__file__), Path(bl.__file__))
GROUPS = 8  # the group-wise correlation's groups
MIN_MONO = 1e-2  # the fit ignores monocular values below this
MIXED = 7  # the last updates of a run are mixed (after the fit)
SPLIT_PIXELS_FP32 = 600_000  # float32 below it: the head and mixed-update waits cost about 2 % warm for 400 MB

HOST = tuple(dav2.HOST)


def fp32(k: str) -> bool:
    """Parameters of `prepare_dino` the conversion cache keeps float32."""
    return dav2.fp32(k)


def prepare_dino(state: dict[str, Any]) -> dict[str, mx.array]:
    """MonSter checkpoint tensors (`mono_encoder`, `mono_decoder`, `feat_decoder`) -> float32 arrays (popped)."""
    from fastforks.shared.mlx_vit import dinov2_params  # noqa: PLC0415 - imports torch tensors only

    vit = {k.removeprefix("mono_encoder."): state.pop(k) for k in list(state) if k.startswith("mono_encoder.")}
    out = dinov2_params(vit, dav2.PATCH)
    out.update(dav2.head_params(state, "mono_decoder.", "head."))
    out.update(dav2.head_params(state, "feat_decoder.", "feat.", outputs=False))
    return out


def fit(mono: np.ndarray, disp: np.ndarray) -> tuple[float, float]:
    """`compute_scale_shift`: the scale and shift of the monocular depth that fit the stereo disparity (float64)."""
    m = np.asarray(mono, np.float32).reshape(-1)
    g = np.asarray(disp, np.float32).reshape(-1)
    k = int(0.2 * m.size)
    thr = np.partition(m, k)[k]
    keep = (g > 0) & (m > MIN_MONO) & (m > thr)
    x, y = m[keep].astype(np.float64), g[keep].astype(np.float64)
    a = np.array([[x @ x + 1e-6, x.sum()], [x.sum(), x.size + 1e-6]])
    scale, shift = np.linalg.solve(a, np.array([x @ y, y.sum()]))
    return float(scale), float(shift)


def _leaky02(x: mx.array) -> mx.array:
    return mx.maximum(x, 0.2 * x)


def _grid(disp: mx.array) -> mx.array:
    """The `disp_warp` sampling grid `[1, H, W, 2]` (`align_corners=False` coordinates) of a `[1, H, W, 1]` map."""
    h, w = disp.shape[1:3]
    xs = mx.arange(w, dtype=mx.float32)[None, None, :]
    gx = 2 * ((xs - disp[..., 0]) / runtime_scalar(w - 1, mx.float32)) - 1
    ys = mx.arange(h, dtype=mx.float32) / runtime_scalar(h - 1, mx.float32)
    gy = mx.broadcast_to((2 * ys - 1)[None, :, None], gx.shape)
    return mx.stack([gx, gy], axis=-1)


def warp(img: mx.array, disp: mx.array) -> mx.array:
    """`img` `[1, H, W, C]` sampled at `x - disp` (border padding), in `img`'s dtype."""
    return grid_sample(img, _grid(disp), align_corners=False, border=True)


class _Block:
    """One update block's weights: three GRUs, the motion encoder, the disparity head and the mask convolution."""

    def __init__(self, ub: Any, w: bl.Weights, names: tuple[str, ...]) -> None:  # noqa: ANN401 - torch modules
        enc = ub.encoder
        self.enc = [w.conv(getattr(enc, n)) for n in names]
        self.grus = [w.gru(ub.gru04), w.gru(ub.gru08), w.gru(ub.gru16)]
        self.head = (w.conv(ub.disp_head.conv1), w.conv(ub.disp_head.conv2))
        self.mask = w.conv(ub.mask_feat_4[0])


def _now(w: bl.Weights, m: Any, *, deconv: bool = False) -> tuple[Any, ...]:  # noqa: ANN401 - `BasicConv_now`
    """`BasicConv_now`: (convolution with its batch norm folded, ReLU, dilation, transposed)."""
    bn = m.bn if m.use_bn else None
    c = w.deconv(m.conv, bn) if deconv else w.conv(m.conv, bn)
    return c, bool(m.relu), int(m.conv.dilation[0]), deconv


def _now_apply(x: mx.array, m: tuple[Any, ...]) -> mx.array:
    (wt, b, stride, pad), relu, dil, deconv = m
    if deconv:
        y = mx.conv_transpose2d(x, wt, stride=stride, padding=pad) + b
    else:
        y = mx.conv2d(x, wt, stride=stride, padding=pad, dilation=dil) + b
    return bl.relu(y) if relu else y


def _x2(x: mx.array, rem: mx.array, m: tuple[Any, Any]) -> mx.array:
    """`Conv2x_now` (concatenating): `conv1` (transposed or strided), the skip, `conv2`."""
    return _now_apply(mx.concatenate([_now_apply(x, m[0]), rem], axis=-1), m[1])


_UNET = (
    ("conv1a", "conv2a", "conv3a", "conv4a"),
    ("deconv4a", "deconv3a", "deconv2a", "deconv1a"),
    ("conv1b", "conv2b", "conv3b", "conv4b"),
    ("deconv4b", "deconv3b", "deconv2b", "deconv1b"),
)


class MlxMonster:
    """`forward_fast` of a `Monster` net (float32 weights, `dino`: `prepare_dino`'s) in `dtype`, `iters` updates."""

    def __init__(self, net: Any, dtype: str, iters: int, dino: dict[str, mx.array]) -> None:  # noqa: ANN401
        """Copy the stereo branch of `net` to MLX (cache-ready); `dino`: the cached trunk and head arrays."""
        self.dtype, self.iters = getattr(mx, dtype), iters
        args = net.args
        self.encoder = args.encoder
        self.depth, self.radius, self.levels = args.max_disp // 4, args.corr_radius, args.corr_levels
        w = bl.Weights(self.dtype)
        # stems and the 1/4 matching features
        self.stems = [(w.basic(m[0]), w.conv(m[1])) for m in (net.stem_2, net.stem_4, net.stem_8, net.stem_16)]
        self.conv, self.desc = w.basic(net.conv), w.conv(net.desc)
        self.corr_stem, self.corr_att = w.basic(net.corr_stem), w.att(net.corr_feature_att)
        self.hg = w.hourglass(net.cost_agg)
        self.classifier = w.conv(net.classifier)
        # Feat_transfer and the context
        ft = net.feat_transfer
        self.ft = {
            "c32": w.conv(ft.conv32x[0]), "c16": w.conv(ft.conv16x[0]), "c8": w.conv(ft.conv8x[0]),
            "c4": w.conv(ft.conv4x[0]), "u32": w.deconv(ft.conv_up_32x), "u16": w.deconv(ft.conv_up_16x),
            "u8": w.deconv(ft.conv_up_8x), "r16": w.conv(ft.res_16x), "r8": w.conv(ft.res_8x), "r4": w.conv(ft.res_4x),
        }  # fmt: skip
        fc = net.feat_transfer_cnet
        self.cnet = [w.conv(fc.res_4x), w.conv(fc.res_8x), w.conv(fc.res_16x)]
        self.zqr = [w.conv(c) for c in net.context_zqr_convs]
        # the update blocks
        self.std = _Block(net.update_block, w, ("convc1", "convc2", "convd1", "convd2", "conv"))
        mix = ("convc1", "convc2", "convc1_mono", "convc2_mono", "convd1", "convd2", "convd1_mono", "convd2_mono")
        self.mix_s = _Block(net.update_block_mix_stereo, w, (*mix, "conv", "conv_mono"))
        self.mix_m = _Block(net.update_block_mix_mono, w, (*mix, "conv", "conv_mono"))
        self.spx2, self.spx = w.conv2x(net.spx_2_gru), w.deconv(net.spx_gru[0])
        # REMP
        r = net.REMP
        self.remp: dict[str, Any] = {
            "c1m": w.conv(r.conv1_mono[0], r.conv1_mono[1]), "c1s": w.conv(r.conv1_stereo[0], r.conv1_stereo[1]),
            "c2m": w.conv(r.conv2_mono[0], r.conv2_mono[1]), "c2s": w.conv(r.conv2_stereo[0], r.conv2_stereo[1]),
            "start": _now(w, r.conv_start),
            "lfe": [w.conv(r.LFE[0]), w.conv(r.LFE[2])],
            "lmc": [w.conv(r.LMC[0]), w.conv(r.LMC[1]), w.conv(r.LMC[3])],
            "final": w.conv(r.final_conv),
        }  # fmt: skip
        self.unet = self._unet(r.RefinementBlock, w)
        # the DINOv2 trunk and the heads
        self.cls, self.pos, self.bias = (np.array(dino.pop(k)) for k in HOST)
        self.p = dino
        mx.eval(bl.arrays(self.__dict__), list(self.p.values()))
        self.tables: dict[tuple[int, int], mx.array] = {}
        self._dino = mx.compile(self._dino_layers)
        self._feat = mx.compile(self._features)
        self._volume = mx.compile(self._cost)
        self._std_step = mx.compile(self._iter_std)
        self._mix_step = mx.compile(self._iter_mix)
        self._mix_parts = tuple(mx.compile(f) for f in (self._mix_inputs, self._mix_stereo, self._mix_mono))

    @staticmethod
    def _unet(u: Any, w: bl.Weights) -> dict[str, Any]:  # noqa: ANN401 - `Simple_UNet`
        out: dict[str, Any] = {}
        for name in _UNET[0]:
            out[name] = _now(w, getattr(u, name))
        for group, deconv in ((_UNET[1], True), (_UNET[2], False), (_UNET[3], True)):
            for name in group:
                m = getattr(u, name)
                out[name] = (_now(w, m.conv1, deconv=deconv), _now(w, m.conv2))
        return out

    # the monocular branch -------------------------------------------------------------------------------------------

    def table(self, h0: int, w0: int) -> mx.array:
        """The DINOv2 embedding table of an `h0 x w0` patch grid in the run dtype (the last one kept)."""
        if (h0, w0) not in self.tables:
            self.tables = {(h0, w0): mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)}
        return self.tables[h0, w0]

    def _dino_layers(self, x: mx.array, table: mx.array) -> list[mx.array]:
        """Both images' patch tokens `[2, N, K]` (the four tapped layers) of `[2, H, W, 3]` float32 in [-1, 1]."""
        h, w = x.shape[1] * 14 // 16, x.shape[2] * 14 // 16
        xin = dav2.resize(x, h, w).astype(self.dtype).transpose(0, 3, 1, 2)
        heads, layers = dav2.HEADS[self.encoder], dav2.LAYERS[self.encoder]
        return [t[:, 1:] for t in dinov2_layers(self.p, heads, xin, table, layers)]

    def _decoder(self, feats: list[mx.array], h0: int, w0: int) -> list[mx.array]:
        """`DPTHead_decoder`: the fusion path, `[path_1 .. path_4]` (1/4 .. 1/32, 256 channels)."""
        maps = dav2.levels(self.p, feats, h0, w0, pre="feat.")
        sizes = [m.shape[1:3] for m in maps]

        def same(x: mx.array, _h: int, _w: int) -> mx.array:  # the fusion blocks keep their own size here
            return x

        p4 = dav2._fuse(self.p, "feat.fuse3", maps[3], None, sizes[3], same)  # noqa: SLF001
        out = [p4]
        for i in (2, 1, 0):
            up = dav2.resize(out[-1], *sizes[i])
            out.append(dav2._fuse(self.p, f"feat.fuse{i}", up, maps[i], sizes[i], same))  # noqa: SLF001
        return out[::-1]

    def _transfer(self, f: list[mx.array]) -> list[mx.array]:
        """`Feat_transfer`: `[x4 (48), x8 (64), x16 (192), x32 (160)]` of the decoder's maps."""
        ft = self.ft

        def cin(x: mx.array, c: bl.Conv) -> mx.array:
            return bl.relu(bl.inorm(bl.conv(x, c)))

        def up(x: mx.array, c: bl.Conv) -> mx.array:
            return mx.conv_transpose2d(x, c[0], stride=2, padding=1, output_padding=1) + c[1]

        x32 = cin(f[3], ft["c32"])
        x16 = cin(mx.concatenate([f[2], up(x32, ft["u32"])], axis=-1), ft["c16"]) + bl.conv(f[2], ft["r16"])
        x8 = cin(mx.concatenate([f[1], up(x16, ft["u16"])], axis=-1), ft["c8"]) + bl.conv(f[1], ft["r8"])
        x4 = cin(mx.concatenate([f[0], up(x8, ft["u8"])], axis=-1), ft["c4"]) + bl.conv(f[0], ft["r4"])
        return [x4, x8, x16, x32]

    def _features(self, feats: list[mx.array], h0: int, w0: int) -> tuple[list[mx.array], list[mx.array]]:
        maps = self._decoder(feats, h0, w0)
        return maps, self._transfer(maps)

    # the stereo branch ----------------------------------------------------------------------------------------------

    def _stem(self, x: mx.array, i: int) -> mx.array:
        """`BasicConv_IN -> Conv2d -> InstanceNorm2d -> ReLU` (stem `i`: 0 = 1/2 .. 3 = 1/16)."""
        m = self.stems[i]
        return bl.relu(bl.inorm(bl.conv(bl.basic(x, m[0]), m[1])))

    def _match(self, f4: mx.array) -> mx.array:
        return bl.conv(bl.basic(f4, self.conv), self.desc)

    def _cost(self, match_l: mx.array, match_r: mx.array, *feats: mx.array) -> tuple[mx.array, mx.array]:
        """The group-wise volume through its stem, gate and hourglass: (geometry volume, initial disparity)."""
        vol = bl.basic(gwc_volume(match_l, match_r, self.depth, GROUPS), self.corr_stem)
        vol = bl.gate(vol, feats[0], self.corr_att)
        geo = bl.hourglass(vol, list(feats), self.hg)
        logits = bl.conv(geo, self.classifier)[..., 0].astype(mx.float32)
        prob = mx.softmax(logits, axis=1)
        disp = (prob * mx.arange(self.depth, dtype=mx.float32)[:, None, None]).sum(axis=1)
        return geo, disp[..., None]

    def _context(self, fml: list[mx.array], stems: list[mx.array]) -> tuple[list[mx.array], list[mx.array]]:
        """`feat_transfer_cnet` and `context_zqr_convs`: the initial hidden states (1/4 first) and the GRU constants."""
        nets, ctx = [], []
        for i, (c, zqr) in enumerate(zip(self.cnet, self.zqr, strict=True)):
            f = bl.wide_conv(mx.concatenate([fml[i], stems[i]], axis=-1), c)
            nets.append(mx.tanh(f))
            z = bl.wide_conv(bl.relu(bl.relu(f)), zqr)
            k = z.shape[-1] // 3
            ctx += [z[..., : 2 * k], z[..., 2 * k :]]
        return nets, ctx

    # one update -----------------------------------------------------------------------------------------------------

    @staticmethod
    def _gru_stack(
        blk: _Block,
        nets: tuple[mx.array, ...],
        ctx: tuple[mx.array, ...],
        motion: Any,  # noqa: ANN401 - callable
    ) -> tuple[mx.array, mx.array, mx.array]:
        n0, n1, n2 = nets
        n2 = bl.gru(n2, list(ctx[4:6]), bl.pool2x(n1), blk.grus[2])
        x = mx.concatenate([bl.pool2x(n0), bl.interp(n2, n1.shape[1:3])], axis=-1)
        n1 = bl.gru(n1, list(ctx[2:4]), x, blk.grus[1])
        x = mx.concatenate([motion(), bl.interp(n1, n0.shape[1:3])], axis=-1)
        return bl.gru(n0, list(ctx[0:2]), x, blk.grus[0]), n1, n2

    def _delta(self, blk: _Block, net0: mx.array) -> mx.array:
        y = bl.relu(bl.conv(net0, blk.head[0]))
        return bl.conv(y, bl.column_bias(blk.head[1], y.shape[2])).astype(mx.float32)

    def _iter_std(self, *state: mx.array) -> tuple[mx.array, ...]:
        """`(*nets, disp, *ctx, *lookups)` -> `(*nets, disp)`: one IGEV update."""
        nets, disp = state[:3], state[3]
        ctx, look = state[4:10], list(state[10:])
        dh = disp.astype(self.dtype)

        def motion() -> mx.array:
            c1, c2, d1, d2, cv = self.std.enc
            corr = bl.GeoLookup.lookup(disp, look).astype(self.dtype)
            cor = bl.relu(bl.conv(bl.relu(bl.conv(corr, c1)), c2))
            flo = bl.relu(bl.conv(bl.relu(bl.conv(dh, d1)), d2))
            return mx.concatenate([bl.relu(bl.conv(mx.concatenate([cor, flo], axis=-1), cv)), dh], axis=-1)

        n0, n1, n2 = self._gru_stack(self.std, nets, ctx, motion)
        return n0, n1, n2, disp + self._delta(self.std, n0)

    def _mix(  # noqa: PLR0913, PLR0917 - the block's inputs
        self,
        blk: _Block,
        nets: tuple[mx.array, ...],
        ctx: tuple[mx.array, ...],
        disp: mx.array,
        corr: mx.array,
        flaw: mx.array,
        other_disp: mx.array,
        other_corr: mx.array,
        other_flaw: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """`BasicMultiUpdateBlock_mix2` (this block's own side first): the nets and its disparity update."""
        c1, c2, c1m, c2m, d1, d2, d1m, d2m, cv, cvm = blk.enc

        def motion() -> mx.array:
            cor = bl.relu(bl.conv(bl.relu(bl.conv(mx.concatenate([corr, flaw], axis=-1), c1)), c2))
            cor_o = bl.relu(bl.conv(bl.relu(bl.conv(mx.concatenate([other_corr, other_flaw], axis=-1), c1m)), c2m))
            dsp = bl.relu(bl.conv(bl.relu(bl.conv(disp, d1)), d2))
            dsp_o = bl.relu(bl.conv(bl.relu(bl.conv(other_disp, d1m)), d2m))
            out = bl.relu(bl.conv(mx.concatenate([cor, dsp], axis=-1), cv))
            out_o = bl.relu(bl.conv(mx.concatenate([cor_o, dsp_o], axis=-1), cvm))
            return mx.concatenate([out, disp, out_o, other_disp], axis=-1)

        n0, n1, n2 = self._gru_stack(blk, nets, ctx, motion)
        return n0, n1, n2, self._delta(blk, n0)

    def _mix_inputs(self, disp: mx.array, mono: mx.array, fl0: mx.array, fr0: mx.array, *look: mx.array) -> tuple:
        """What both stacks of a mixed update read: the warp flaws, the lookups and both maps in the run dtype."""
        dt = self.dtype
        flaw_m = (warp(fr0, mono) - fl0).astype(dt)
        flaw_s = (warp(fr0, disp) - fl0).astype(dt)
        geo = bl.GeoLookup.lookup(disp, list(look)).astype(dt)
        geo_m = bl.GeoLookup.lookup(mono, list(look)).astype(dt)
        return flaw_s, flaw_m, geo, geo_m, disp.astype(dt), mono.astype(dt)

    def _mix_stereo(self, *x: mx.array) -> tuple[mx.array, ...]:
        """`(*nets, disp, *_mix_inputs, *ctx)` -> the stereo stack's `(*nets, disp)`."""
        flaw_s, flaw_m, geo, geo_m, dh, mh = x[4:10]
        n0, n1, n2, delta = self._mix(self.mix_s, x[:3], x[10:], dh, geo, flaw_s, mh, geo_m, flaw_m)
        return n0, n1, n2, x[3] + delta

    def _mix_mono(self, *x: mx.array) -> tuple[mx.array, ...]:
        """`(*nets_mono, mono, *_mix_inputs, *ctx)` -> the mono stack's `(*nets_mono, mono)`."""
        flaw_s, flaw_m, geo, geo_m, dh, mh = x[4:10]
        n0, n1, n2, delta = self._mix(self.mix_m, x[:3], x[10:], mh, geo_m, flaw_m, dh, geo, flaw_s)
        return n0, n1, n2, x[3] + delta

    def _iter_mix(self, *state: mx.array) -> tuple[mx.array, ...]:
        """One mixed update of both stacks: `(*nets, *nets_mono, disp, mono, *ctx, fl0, fr0, *lookups)` -> 8 states."""
        disp, mono, ctx = state[6], state[7], state[8:14]
        shared = self._mix_inputs(disp, mono, *state[14:])
        s = self._mix_stereo(*state[:3], disp, *shared, *ctx)
        m = self._mix_mono(*state[3:6], mono, *shared, *ctx)
        return (*s[:3], *m[:3], s[3], m[3])

    def _mix_queued(self, state: tuple, ctx: list, tail: tuple, push: Callable[..., None]) -> tuple[mx.array, ...]:
        """`_iter_mix` as compiled parts, each stack pushed on its own (`tail`: `fl0, fr0, *lookups`)."""
        inputs, stereo, mono = self._mix_parts
        shared = inputs(state[6], state[7], *tail)
        s = stereo(*state[:3], state[6], *shared, *ctx)
        push(*s)
        m = mono(*state[3:6], state[7], *shared, *ctx)
        push(*m)
        return (*s[:3], *m[:3], s[3], m[3])

    # the end --------------------------------------------------------------------------------------------------------

    def _upsample(self, disp: mx.array, net0: mx.array, mask_conv: bl.Conv, stem2: mx.array) -> mx.array:
        """The convex up-sampling of a 1/4 disparity `[1, H, W, 1]` with the mask of `net0`: `[1, 4H, 4W, 1]`."""
        mask = bl.relu(bl.conv(net0, mask_conv))
        x = bl.basic(mx.concatenate([bl.basic(mask, self.spx2[0], transposed=True), stem2], axis=-1), self.spx2[1])
        prob = mx.softmax(bl.deconv(x, self.spx).astype(mx.float32), axis=-1)
        return bl.context_upsample(disp[0, :, :, 0] * 4.0, prob)[..., None]

    def _refine(self, mono_up: mx.array, disp_up: mx.array, im1: mx.array, im2: mx.array) -> mx.array:
        """`REMP`: the full-resolution stereo disparity refined by a U-Net on both warps (NHWC)."""
        r, dt = self.remp, self.dtype

        def cbl(x: mx.array, c: bl.Conv) -> mx.array:
            return _leaky02(bl.conv(x.astype(dt), c))

        fm = mx.concatenate([warp(im2, mono_up) - im1, im1], axis=-1)
        fs = mx.concatenate([warp(im2, disp_up) - im1, im1], axis=-1)
        x = mx.concatenate([cbl(fm, r["c1m"]), cbl(mono_up, r["c2m"]), cbl(fs, r["c1s"]), cbl(disp_up, r["c2s"])], -1)
        del fm, fs
        x = _now_apply(x, r["start"])
        x = self._unet_apply(x)
        low = fixed_mean(x.astype(mx.float32), (1, 2)).astype(dt)
        low = mx.sigmoid(bl.conv(bl.relu(bl.conv(low, r["lfe"][0])), r["lfe"][1]))
        motif = bl.conv(bl.conv(x, r["lmc"][0]), r["lmc"][1])
        motif = mx.sigmoid(bl.conv(bl.relu(motif), r["lmc"][2]))
        x = bl.conv((1 - motif) * low + motif * x, r["final"]).astype(mx.float32)
        y = disp_up + x
        return disp_up + mx.maximum(y, 0.01 * y)  # upstream adds the stereo disparity once more

    def _unet_apply(self, x: mx.array) -> mx.array:
        """`Simple_UNet`."""
        u = self.unet
        rem0 = x
        x = _now_apply(x, u["conv1a"])
        rem1 = x
        x = _now_apply(x, u["conv2a"])
        rem2 = x
        x = _now_apply(x, u["conv3a"])
        rem3 = x
        x = _now_apply(x, u["conv4a"])
        rem4 = x
        x = _x2(x, rem3, u["deconv4a"])
        rem3 = x
        x = _x2(x, rem2, u["deconv3a"])
        rem2 = x
        x = _x2(x, rem1, u["deconv2a"])
        rem1 = x
        x = _x2(x, rem0, u["deconv1a"])
        rem0 = x
        x = _x2(x, rem1, u["conv1b"])
        rem1 = x
        x = _x2(x, rem2, u["conv2b"])
        rem2 = x
        x = _x2(x, rem3, u["conv3b"])
        rem3 = x
        x = _x2(x, rem4, u["conv4b"])
        x = _x2(x, rem3, u["deconv4b"])
        x = _x2(x, rem2, u["deconv3b"])
        x = _x2(x, rem1, u["deconv2b"])
        return _x2(x, rem0, u["deconv1b"])

    # the forward ----------------------------------------------------------------------------------------------------

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:  # noqa: PLR0915
        """Disparity `[1, H, W]` (float32) of a padded float32 pair `[1, 3, H, W]` (0..255, multiples of 32)."""
        dt = self.dtype
        im1f, im2f = ((2 * (x / 255.0) - 1.0).transpose(0, 2, 3, 1) for x in (left, right))  # float32 NHWC
        h, w = im1f.shape[1:3]
        h0, w0 = (h * 14 // 16) // 14, (w * 14 // 16) // 14
        split = dt == mx.float16 or h * w >= SPLIT_PIXELS_FP32
        feats = self._dino(mx.concatenate([im1f, im2f]), self.table(h0, w0))
        mx.eval(feats)
        # monocular depth of the left image, at 1/4 (up to the full size and back, as upstream)
        staged: dict[str, Any] = {"sync": _queue()[0], "band": False} if split else {}  # unbanded: the same values
        depth = dav2.head(self.p, [t[:1] for t in feats], h0, w0, sigmoid=False, **staged)[..., None]
        del staged  # the queue holds the head's last stage
        depth = bilinear_nhwc(depth, (h, w), (depth.shape[1] / h, depth.shape[2] / w), align=False)
        mono = bilinear_nhwc(depth, (h // 4, w // 4), (4.0, 4.0), align=False)
        del depth
        # right view first: only its 1/4 matching features are kept
        _, tr = self._feat([t[1:] for t in feats], h0, w0)
        im2 = im2f.astype(dt)
        fr0 = mx.concatenate([tr[0], self._stem(self._stem(im2, 0), 1)], axis=-1)
        match_r = self._match(fr0)
        mx.eval(match_r, fr0, mono)
        del tr, im2
        fml, tl = self._feat([t[:1] for t in feats], h0, w0)
        del feats
        im1 = im1f.astype(dt)
        stem2 = self._stem(im1, 0)
        stem4 = self._stem(stem2, 1)
        stem8 = self._stem(stem4, 2)
        stem16 = self._stem(stem8, 3)
        fl0 = mx.concatenate([tl[0], stem4], axis=-1)
        match_l = self._match(fl0)
        mx.eval(match_l, fl0, stem2, stem8, stem16, tl, fml[:3])
        geo, disp = self._volume(match_l, match_r, fl0, *tl[1:])
        mx.eval(geo, disp)
        del tl
        look = bl.GeoLookup(match_l, match_r, geo, self.levels, self.radius, dt).state()
        mx.eval(look)
        del geo, match_l, match_r
        nets, ctx = self._context(fml, [stem4, stem8, stem16])
        del fml, stem8, stem16, stem4
        fl0f, fr0f = fl0.astype(mx.float32), fr0.astype(mx.float32)
        del fl0, fr0
        mx.eval(nets, ctx, fl0f, fr0f)
        state = (*nets, disp)
        nets_m = tuple(nets)
        push, _ = _queue()
        for itr in range(self.iters):
            if itr <= self.iters - MIXED - 1:
                state = self._std_step(*state[:3], state[-1], *ctx, *look)
            else:
                if itr == max(self.iters - MIXED, 0):
                    mx.eval(state)
                    if self.iters >= MIXED:
                        scale, shift = fit(np.array(mono), np.array(state[-1]))
                        mono = scale * mono + shift
                    state = (*state[:3], *nets_m, state[-1], mono)
                    mx.eval(state)
                if split:
                    state = self._mix_queued(state, ctx, (fl0f, fr0f, *look), push)
                    continue
                state = self._mix_step(*state[:8], *ctx, fl0f, fr0f, *look)
            push(*state)
        mx.eval(state)  # else the last queued part is still in flight under the upsampling
        s0, m0, disp, mono = state[0], state[3], state[6], state[7]
        disp_up = self._upsample(disp, s0, self.mix_s.mask, stem2)
        mono_up = self._upsample(mono, m0, self.mix_m.mask, stem2)
        del stem2
        out = self._refine(mono_up, disp_up, im1f, im2f)
        mx.eval(out)
        return out[..., 0]
