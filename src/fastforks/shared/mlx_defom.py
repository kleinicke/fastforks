"""DEFOM-Stereo on Apple MLX: a Depth Anything V2 branch (ViT-L, depth and feature heads) and a RAFT-style update loop.

The maths of `stereo.models.defom_stereo.net.defom_stereo.DEFOMStereo.forward` (`test_mode=True`), channels last:

- the DINOv2 trunk (`fastforks.shared.mlx_vit`) sees the normalised pair resized to `3.5 x` the 1/4 grid; the left
  image's tokens go through the depth head (the initial disparity, `idepth / max * 0.5 * W + 0.01`), both images'
  through the feature head (`DPTFeat`: three maps of the left view for the context encoder, the 1/4 fusion path of
  each view for the feature encoder);
- the feature encoder (instance norms) and the context encoder (batch norms, folded) add those maps to their own
  1/4, 1/8 and 1/16 maps;
- the all-pairs row correlation (float32) with a 2-level pyramid, then `iters` ConvGRU updates of three hidden levels:
  the first `scale_iters` look the correlation up at 8 scaled disparities and multiply the disparity by a predicted
  scale, the others look up a 2-level window and add a clipped delta; the last one's mask convex-upsamples to full size.

Float32: the feature head (a float16 run: its activations exceed the range), the correlation and its lookups, the
disparity state, the convex up-sampling. Two conversion caches: the trunk and both heads (`prepare_dino`) and the rest
(`mlx_port.recorded`).
"""

from __future__ import annotations

import math
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from fastforks._core.mlx import mx, runtime_scalar
from fastforks.kernels.graph_mlx.ops import linear_sample
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.mlx_rt_monster import SYNC_PIXELS, SYNC_PIXELS_FP16, _conv, _conv_bands, _inorm
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_params, dinov2_table

__all__ = ["DINO_LAYOUT", "LAYOUT", "SOURCES", "MlxDefom", "fp32", "prepare_dino"]

LAYOUT = "defom-v1"  # the update loop's and encoders' arrays (`recorded`)
DINO_LAYOUT = "defom-dino-v1"  # the trunk and heads (`prepare_dino`)
SOURCES = (Path(__file__), Path(bl.__file__))
PREFIX = "defomencoder.depth_anything."
HOST = dav2.HOST
IDEPTH_SCALE = 0.5
MEAN = tuple(m * 255.0 for m in (0.485, 0.456, 0.406))
STD = tuple(s * 255.0 for s in (0.229, 0.224, 0.225))
SCALES = (0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)  # the scale updates' lookups (of the unpooled correlation)
RADIUS = 4  # the standard lookup's (2 levels) ...
SCALE_RADIUS = 2  # ... and a scale lookup's window
LIMIT = 8.0  # `2 ** (levels - 1) * radius`: the disparity update's clip
FACTOR = 4  # the update loop's down-sampling


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype (the feature head, trunk host tables)."""
    return dav2.fp32(k) or k.startswith("feat.")


def prepare_dino(state: dict[str, Any]) -> dict[str, mx.array]:
    """DEFOM checkpoint tensors (`defomencoder.depth_anything.*`) -> float32 arrays (popped)."""
    vit = {
        k.removeprefix(PREFIX + "pretrained."): state.pop(k)
        for k in list(state)
        if k.startswith(PREFIX + "pretrained.")
    }
    out = dinov2_params(vit, dav2.PATCH)
    out.update(dav2.head_params(state, PREFIX + "depth_head.", "head."))
    out.update(dav2.head_params(state, PREFIX + "depth_feat.", "feat.", outputs=False))
    return out


def io_size(h: int, w: int) -> tuple[int, int, int, int]:
    """`get_danv2_io_size`: the trunk's input size and the 1/4 grid, `(ih, iw, oh, ow)`."""
    oh, ow = h // FACTOR, w // FACTOR
    ih, iw = (math.ceil(3.5 * n / dav2.PATCH) * dav2.PATCH for n in (oh, ow))
    top = 2688 // dav2.PATCH * dav2.PATCH
    if ih > top or iw > top:
        fh, fw = top / ih, top / iw
        if fw > fh:
            ih, iw = top, math.ceil(fh * iw / dav2.PATCH) * dav2.PATCH
        else:
            ih, iw = math.ceil(fw * ih / dav2.PATCH) * dav2.PATCH, top
    return ih, iw, oh, ow


def _convs(p: dict[str, mx.array], pre: str) -> dict[str, bl.Conv]:
    """The 3 x 3 convolutions of a head (`pre`): weight, bias, stride, padding (`down` has stride 2)."""
    out: dict[str, bl.Conv] = {}
    for k, w in p.items():
        if k.startswith(pre) and k.endswith(".weight") and w.ndim == 4:
            n = k.removesuffix(".weight")
            out[n] = (w, p.get(n + ".bias", mx.zeros((w.shape[0],), w.dtype)), 2 if n.endswith(".down") else 1, 1)
    return out


class _Upd:
    """An update block: the motion encoder, the three GRUs (1/4, 1/8, 1/16), the disparity head and the mask."""

    def __init__(self, ub: Any, w: bl.Weights) -> None:
        e = ub.encoder
        self.enc = [w.conv(getattr(e, n)) for n in ("convc1", "convc2", "convd1", "convd2", "conv")]
        self.gru = [w.gru(ub.gru08), w.gru(ub.gru16), w.gru(ub.gru32)]
        self.head = (w.conv(ub.disp_head.conv1), w.conv(ub.disp_head.conv2))
        self.mask = (w.conv(ub.mask[0]), w.conv(ub.mask[2]))


def _gru(h: mx.array, ctx: list[mx.array], x: mx.array, m: tuple[bl.Conv, bl.Conv], conv: Any) -> mx.array:
    zr = mx.sigmoid(conv(mx.concatenate([h, x], axis=-1), m[0]) + ctx[0])
    k = h.shape[-1]
    z, r = zr[..., :k], zr[..., k:]
    q = mx.tanh(conv(mx.concatenate([r * h, x], axis=-1), m[1]) + ctx[1])
    return h + z * (q - h)


def _res(x: mx.array, m: tuple[bl.Conv, bl.Conv, bl.Conv | None], conv: Any) -> mx.array:
    """A batch-norm `ResidualBlock` (folded)."""
    y = bl.relu(conv(bl.relu(conv(x, m[0])), m[1]))
    return bl.relu((x if m[2] is None else conv(x, m[2])) + y)


def _res_in(x: mx.array, m: tuple[bl.Conv, bl.Conv, bl.Conv | None], conv: Any) -> mx.array:
    """An instance-norm `ResidualBlock`."""
    y = bl.relu(_inorm(conv(bl.relu(_inorm(conv(x, m[0]))), m[1])))
    return bl.relu((x if m[2] is None else _inorm(conv(x, m[2]))) + y)


class MlxDefom:
    """`DEFOMStereo` (float32 weights, `dino`: `prepare_dino`'s) in `dtype`."""

    def __init__(self, net: Any, dtype: str, dino: dict[str, mx.array]) -> None:
        """Copy the encoders and update blocks of `net` to MLX (cache-ready); `dino`: the cached trunk and heads."""
        self.dtype = getattr(mx, dtype)
        w = bl.Weights(self.dtype)
        w32 = bl.Weights(mx.float32)
        f = net.fnet
        self.fnet: dict[str, Any] = {
            "conv1": w.conv(f.conv1),
            "layers": [
                [
                    (w.conv(b.conv1), w.conv(b.conv2), None if b.downsample is None else w.conv(b.downsample[0]))
                    for b in layer
                ]
                for layer in (f.layer1, f.layer2, f.layer3)
            ],
            "convd": w32.conv(f.convd.conv),
            "conv2": w.conv(f.conv2),
        }
        c = net.cnet
        self.cnet: dict[str, Any] = {
            "conv1": w.conv(c.conv1, c.norm1),
            "layers": [[w.res(b) for b in getattr(c, f"layer{i}")] for i in range(1, 6)],
            "d": [w.conv(m.conv, m.norm1) for m in (c.conv08, c.conv16, c.conv32)],
            "out08": [(w.res(h[0]), w.conv(h[1])) for h in c.outputs08],
            "out16": [(w.res(h[0]), w.conv(h[1])) for h in c.outputs16],
            "out32": [w.conv(h) for h in c.outputs32],
        }
        self.zqr = [w.conv(m) for m in net.context_zqr_convs]
        self.upd = _Upd(net.update_block, w)
        self.supd = _Upd(net.scale_update_block, w)
        self.cls, self.pos, self.bias = (np.array(dino.pop(k)) for k in HOST)
        self.p = dino
        self.cv = _convs(dino, "head.") | _convs(dino, "feat.")
        mx.eval(bl.arrays(self.__dict__), list(self.p.values()))
        self.tables: dict[tuple[int, int], mx.array] = {}
        self._cache: dict[str, Any] = {}

    # staging --------------------------------------------------------------------------------------------------------

    def _run(self, name: str, big: bool, *args: Any) -> Any:
        """Stage `name`: compiled with the plain convolutions, or - a big input - uncompiled with banded ones."""
        fn = getattr(self, name)
        if big:
            return fn(*args, conv=_conv_bands)
        if name not in self._cache:
            self._cache[name] = mx.compile(partial(fn, conv=_conv))
        return self._cache[name](*args)

    def table(self, h0: int, w0: int) -> mx.array:
        """The DINOv2 embedding table of an `h0 x w0` patch grid in the run dtype (the last one kept)."""
        if (h0, w0) not in self.tables:
            self.tables = {(h0, w0): mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)}
        return self.tables[h0, w0]

    # the depth branch -----------------------------------------------------------------------------------------------

    def _vit(self, raw: mx.array, table: mx.array, ih: int, iw: int, *, conv: Any = None) -> list[mx.array]:
        """The four tapped layers' patch tokens `[2, N, K]` of `[2, H, W, 3]` float32 in 0 .. 255."""
        x = (raw - mx.array(MEAN)) / mx.array(STD)
        xin = dav2.resize(x, ih, iw).astype(self.dtype).transpose(0, 3, 1, 2)
        heads, layers = dav2.HEADS["vitl"], dav2.LAYERS["vitl"]
        return [t[:, 1:] for t in dinov2_layers(self.p, heads, xin, table, layers)]

    def _levels(self, pre: str, feats: list[mx.array], h0: int, w0: int, conv: Any) -> list[mx.array]:
        """The projections, resizes and `layerN_rn` convolutions of a head (`pre`) on tokens `[B, N, K]`."""
        p, b = self.p, feats[0].shape[0]
        maps = []
        for i, t in enumerate(feats):
            y = mx.addmm(p[f"{pre}proj{i}.bias"], t, p[f"{pre}proj{i}.weight"])
            if i < len(dav2.SHUFFLE):
                k = dav2.SHUFFLE[i]
                y = y.reshape(b, h0, w0, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, h0 * k, w0 * k, -1)
            else:
                y = y.reshape(b, h0, w0, -1)
            if i == len(feats) - 1:
                y = conv(y, self.cv[pre + "down"])
            maps.append(conv(y, self.cv[f"{pre}rn{i}"]))
        return maps

    def _unit(self, k: str, x: mx.array, conv: Any) -> mx.array:
        y = conv(mx.maximum(x, 0), self.cv[k + ".conv1"])
        return x + conv(mx.maximum(y, 0), self.cv[k + ".conv2"])

    def _fuse(
        self,
        pre: str,
        i: int,
        x: mx.array,
        skip: mx.array | None,
        size: tuple[int, int],
        conv: Any,
    ) -> mx.array:
        """`FeatureFusionBlock` (the 1 x 1 convolution before the resize, as `dav2._fuse`)."""
        k = f"{pre}fuse{i}"
        if skip is not None:
            x = x + self._unit(k + ".unit1", skip, conv)
        x = self._unit(k + ".unit2", x, conv)
        return dav2.resize(mx.addmm(self.p[k + ".out.bias"], x, self.p[k + ".out.weight"]), *size)

    def _depth(self, feats: list[mx.array], h0: int, w0: int, oh: int, ow: int, *, conv: Any) -> mx.array:
        """The left image's depth head -> the initial disparity `[1, oh, ow, 1]` (float32)."""
        p = self.p
        maps = self._levels("head.", feats, h0, w0, conv)
        s = [m.shape[1:3] for m in maps]
        x = self._fuse("head.", 3, maps[3], None, s[2], conv)
        x = self._fuse("head.", 2, x, maps[2], s[1], conv)
        x = self._fuse("head.", 1, x, maps[1], s[0], conv)
        x = self._fuse("head.", 0, x, maps[0], s[0], conv)  # no up-sampling in DEFOM's copy of the block
        x = dav2.resize(conv(x, self.cv["head.out1"]), oh, ow)
        x = mx.maximum(conv(x, self.cv["head.out2"]), 0).astype(mx.float32)
        idepth = mx.maximum((x @ p["head.out3.weight"] + p["head.out3.bias"]), 0)  # [1, oh, ow, 1]
        return idepth / (idepth.max() + 1e-8) * IDEPTH_SCALE * runtime_scalar(ow, mx.float32) + 0.01

    def _feat_left(
        self,
        feats: list[mx.array],
        h0: int,
        w0: int,
        oh: int,
        ow: int,
        *,
        conv: Any,
    ) -> tuple[mx.array, ...]:
        """The left image's feature head: `(convd, three maps)`."""
        return self._feat(feats, (h0, w0, oh, ow), conv, left=True)

    def _feat_right(
        self,
        feats: list[mx.array],
        h0: int,
        w0: int,
        oh: int,
        ow: int,
        *,
        conv: Any,
    ) -> tuple[mx.array, ...]:
        """The right image's feature head: `(convd,)`."""
        return self._feat(feats, (h0, w0, oh, ow), conv, left=False)

    def _feat(
        self,
        feats: list[mx.array],
        grid: tuple[int, int, int, int],
        conv: Any,
        *,
        left: bool,
    ) -> tuple[mx.array, ...]:
        """One image's feature head (float32) and `fnet.convd`: `(convd [1, oh, ow, 128], three maps if left)`."""
        h0, w0, oh, ow = grid
        feats = [t.astype(mx.float32) for t in feats]
        maps = self._levels("feat.", feats, h0, w0, conv)
        sizes = [(oh >> i, ow >> i) for i in range(4)]
        maps = [dav2.resize(m, *s) for m, s in zip(maps, sizes, strict=True)]
        x = self._fuse("feat.", 3, maps[3], None, sizes[2], conv)
        x = self._fuse("feat.", 2, x, maps[2], sizes[1], conv)
        x = self._fuse("feat.", 1, x, maps[1], sizes[0], conv)
        x = self._fuse("feat.", 0, x, maps[0], sizes[0], conv)
        convd = bl.relu(_inorm(conv(x, self.fnet["convd"]))).astype(self.dtype)
        return (convd, *(m.astype(self.dtype) for m in maps[:3])) if left else (convd,)

    # the encoders ---------------------------------------------------------------------------------------------------

    def _fnet(self, raw: mx.array, convd: mx.array, *, conv: Any) -> mx.array:
        """The feature encoder of one image `[1, H, W, 3]` (0 .. 255): float32 `[1, oh, ow, 256]`."""
        f = self.fnet
        x = ((raw - mx.array(MEAN)) / mx.array(STD)).astype(self.dtype)
        y = bl.relu(_inorm(conv(x, f["conv1"])))
        for layer in f["layers"]:
            for b in layer:
                y = _res_in(y, b, conv)
        return conv(y + convd, f["conv2"]).astype(mx.float32)

    def _cnet(
        self,
        raw: mx.array,
        d: list[mx.array],
        *,
        conv: Any,
    ) -> tuple[list[mx.array], list[list[mx.array]]]:
        """The context encoder of the left image and `context_zqr_convs`: the hidden states and GRU constants."""
        c = self.cnet
        wide = partial(bl.wide_conv, run=conv)  # on the unnormalised depth maps (values in the thousands)
        x = ((raw - mx.array(MEAN)) / mx.array(STD)).astype(self.dtype)
        x = bl.relu(conv(x, c["conv1"]))
        for layer in c["layers"][:3]:
            for b in layer:
                x = _res(x, b, conv)
        outs = [[conv(_res(x + bl.relu(wide(d[0], c["d"][0])), r, conv), cv) for r, cv in c["out08"]]]
        for b in c["layers"][3]:
            x = _res(x, b, conv)
        outs.append([conv(_res(x + bl.relu(wide(d[1], c["d"][1])), r, conv), cv) for r, cv in c["out16"]])
        for b in c["layers"][4]:
            x = _res(x, b, conv)
        outs.append([conv(x + bl.relu(wide(d[2], c["d"][2])), cv) for cv in c["out32"]])
        nets, ctx = [], []
        for (net, inp), zqr in zip(outs, self.zqr, strict=True):
            z = conv(bl.relu(inp), zqr)
            k = z.shape[-1] // 3
            nets.append(mx.tanh(net))
            ctx.append([z[..., : 2 * k], z[..., 2 * k :]])
        return nets, ctx

    # the correlation and the loop -----------------------------------------------------------------------------------

    @staticmethod
    def _corr(f1: mx.array, f2: mx.array, *, conv: Any = None) -> tuple[mx.array, mx.array]:
        """The all-pairs row correlation `[P, W]` (float32, scaled) and its 2-wide average pooling."""
        _, h, w, c = f1.shape
        corr = (f1[0] @ f2[0].transpose(0, 2, 1)) / math.sqrt(c)  # [H, W, C] @ [H, C, W2]
        corr = corr.reshape(h * w, w)
        n = w // 2
        return corr, 0.5 * (corr[:, : 2 * n : 2] + corr[:, 1 : 2 * n : 2])

    @staticmethod
    def _look(corr: tuple[mx.array, mx.array], disp: mx.array, *, scaling: bool) -> mx.array:
        """`CorrBlock1D.__call__`: the lookups at `disp` `[1, h, w, 1]` -> `[1, h, w, K]` (float32)."""
        h, w = disp.shape[1:3]
        coords = mx.broadcast_to(mx.arange(w, dtype=mx.float32)[None, :], (h, w)).reshape(-1, 1)
        d = disp.reshape(-1, 1)
        if scaling:
            dx = mx.arange(-SCALE_RADIUS, SCALE_RADIUS + 1, dtype=mx.float32)[None]
            # a Python factor is written into the compiled Metal code: one library per scale instead of one for all
            x = mx.concatenate([dx + coords - runtime_scalar(s, mx.float32) * d for s in SCALES], axis=1)
            out = linear_sample(corr[0], x)
        else:
            dx = mx.arange(-RADIUS, RADIUS + 1, dtype=mx.float32)[None]
            # the level's divisor as an array: a Python number is written into the compiled Metal code
            at = coords - d
            out = mx.concatenate(
                [linear_sample(c, dx + at / mx.full(at.shape, 2**i, mx.float32)) for i, c in enumerate(corr)], axis=1
            )
        return out.reshape(1, h, w, -1)

    def _iter(
        self,
        corr: tuple[mx.array, mx.array],
        nets: list[mx.array],
        ctx: list[list[mx.array]],
        disp: mx.array,
        scaling: bool,
        last: bool,
        *,
        conv: Any,
    ) -> tuple[Any, ...]:
        """One update: the lookup, the three GRUs, the head -> `(nets, disp[, mask])`."""
        dt = self.dtype
        ub = self.supd if scaling else self.upd
        n0, n1, n2 = nets
        look = self._look(corr, disp, scaling=scaling).astype(dt)
        n2 = _gru(n2, ctx[2], bl.pool2x(n1), ub.gru[2], conv)
        n1 = _gru(n1, ctx[1], mx.concatenate([bl.pool2x(n0), bl.interp(n2, n1.shape[1:3])], axis=-1), ub.gru[1], conv)
        c1, c2, d1, d2, cv = ub.enc
        cor = bl.relu(conv(bl.relu(conv(look, c1)), c2))
        dh = disp.astype(dt)
        dsp = bl.relu(conv(bl.relu(conv(dh, d1)), d2))
        motion = mx.concatenate([bl.relu(conv(mx.concatenate([cor, dsp], axis=-1), cv)), dh], axis=-1)
        n0 = _gru(n0, ctx[0], mx.concatenate([motion, bl.interp(n1, n0.shape[1:3])], axis=-1), ub.gru[0], conv)
        out = conv(bl.relu(conv(n0, ub.head[0])), ub.head[1]).astype(mx.float32)
        disp = mx.clip(mx.exp(0.25 * out), 0, 6) * disp if scaling else disp + mx.clip(out, -LIMIT, LIMIT)
        if not last:
            return [n0, n1, n2], disp
        mask = 0.25 * conv(bl.relu(conv(n0, ub.mask[0])), ub.mask[1])
        return [n0, n1, n2], disp, mask

    @staticmethod
    def _up(disp: mx.array, mask: mx.array, *, conv: Any = None) -> mx.array:
        """`upsample_flow`: the convex combination of the 3 x 3 neighbours of `4 * disp`, `[1, 4h, 4w]` float32."""
        h, w = disp.shape[1:3]
        prob = mx.softmax(mask.astype(mx.float32).reshape(h, w, 9, FACTOR, FACTOR), axis=2)
        dp = mx.pad(disp[0, :, :, 0] * FACTOR, [(1, 1), (1, 1)])
        near = mx.stack([dp[i : i + h, j : j + w] for i in range(3) for j in range(3)], axis=-1)  # [H, W, 9]
        out = (prob * near[:, :, :, None, None]).sum(axis=2)  # [H, W, fi, fj]
        return out.transpose(0, 2, 1, 3).reshape(1, FACTOR * h, FACTOR * w)

    # the forward ----------------------------------------------------------------------------------------------------

    def __call__(self, left: mx.array, right: mx.array, iters: int, scale_iters: int) -> mx.array:
        """Disparity `[1, H, W]` (float32) of a padded float32 pair `[1, 3, H, W]` (0 .. 255, multiples of 32)."""
        raw = mx.concatenate([left, right]).transpose(0, 2, 3, 1)  # [2, H, W, 3]
        h, w = raw.shape[1:3]
        ih, iw, oh, ow = io_size(h, w)
        h0, w0 = ih // dav2.PATCH, iw // dav2.PATCH
        # a sync per step bounds the peak (MLX holds a command buffer's temporaries); float16 holds half of them
        big = h * w >= (SYNC_PIXELS_FP16 if self.dtype == mx.float16 else SYNC_PIXELS)
        if "vit" not in self._cache:
            self._cache["vit"] = mx.compile(self._vit)
        feats = self._cache["vit"](raw, self.table(h0, w0), ih, iw)
        mx.eval(feats)
        disp = self._run("_depth", big, [t[:1] for t in feats], h0, w0, oh, ow)
        mx.eval(disp)
        fl = self._run("_feat_left", big, [t[:1] for t in feats], h0, w0, oh, ow)
        mx.eval(fl)
        fr = self._run("_feat_right", big, [t[1:] for t in feats], h0, w0, oh, ow)
        del feats
        mx.eval(fr)
        f1 = self._run("_fnet", big, raw[:1], fl[0])
        mx.eval(f1)
        f2 = self._run("_fnet", big, raw[1:], fr[0])
        mx.eval(f2)
        nets, ctx = self._run("_cnet", big, raw[:1], list(fl[1:]))
        del fl, fr, raw
        mx.eval(nets, ctx)
        corr = self._run("_corr", big, f1, f2)
        del f1, f2
        mx.eval(corr)
        mask = None
        for it in range(iters):
            last = it == iters - 1
            res = self._run("_iter", big, corr, nets, ctx, disp, it < scale_iters, last)
            nets, disp = res[0], res[1]
            mask = res[2] if last else None
            mx.eval(nets, disp, mask)
        if mask is None:  # no iteration: nearest-neighbour is not upstream's; callers pass `iters >= 1`
            return mx.broadcast_to(disp[..., 0] * FACTOR, disp.shape[:3]).astype(mx.float32)
        out = self._up(disp, mask)
        mx.eval(out)
        return out
