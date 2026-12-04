"""WAFT-Stereo on Apple MLX, written in `mlx.core` operations.

`MlxWaft(net, dtype, max_disp, dino)`: the vendored network's final-disparity forward (`net/waft.py`), channels last:

- the Depth Anything V2 ViT (LoRA merged at conversion) on both images and the four taps, each through the final norm;
- the two DPT-style neck / fusion chains (`ProjFeats` + `UpsampleFeats`) that make the matching features of the two
  images and the context ("hidden") features at 1/2 size, at 48 (ViT-S) or 96 (ViT-B) channels;
- the disparity proposal: `prop_proj`, a decoder (`VitIter`: a 12-block ViT at 1/16 size beside a residual-conv path
  at 1/2 size) and the bin head, a softmax over 41 bins -> the initial half-resolution disparity;
- three iterations: warp the second features by the disparity, `delta_proj`, the (shared) delta decoder, add the
  head's update;
- the 3 x 3 convex up-sampling of the half-resolution disparity by the mask head's weights.

Prepared once, at conversion (exact in real arithmetic, float64): LoRA merged into the DINOv2 weights; the neck's 1x1
projection and the transposed convolution after it (stride = kernel) as one matmul and a pixel shuffle; the first
convolution's bias of every residual unit dropped (the next instance norm cancels it) and the second's added to the
skip's; the mask head's 0.25 folded into its last layer.

The disparity state, the instance norms' statistics, the softmaxes, the warp grid and the convex up-sampling are
float32 whatever the run dtype; the rest runs in the run dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, runtime_sizes
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, bilinear_nhwc
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks.mlx_blocks import Weights
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_vit import Stepped, dinov2_params, dinov2_table, gelu

if TYPE_CHECKING:
    import torch

__all__ = ["DINO_LAYOUT", "LAYOUT", "SOURCES", "MlxWaft", "fp32", "prepare_dino"]

LAYOUT = "waft-stereo-v1"  # the decoders' and heads' arrays (`recorded`)
DINO_LAYOUT = "waft-stereo-dino-v1"  # the DINOv2 trunk with its LoRA merged (`prepare_dino`)
SOURCES = (Path(__file__), Path(bl.__file__))
LORA_SCALE = 16 / 8  # `LORA_ALPHA / LORA_RANK` of `model._cfg`'s feature encoder
ENCODER = "encoder.encoder.base_model.model."  # the checkpoint's prefix of the DINOv2 trunk
FACTOR = 16  # the padder's multiple (= the ViT's grid at 1/16 size)
PATCH = dav2.PATCH
TAPS = (3, 6, 9, 12)  # 1-based blocks the encoder and the decoders take their features from
VIT_EPS = 1e-6
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

Res = tuple[mx.array, mx.array, mx.array, mx.array | None, int]  # conv1, conv2, bias, skip matrix, stride
Mlp = tuple[list[mx.array], mx.array, mx.array, mx.array]  # fc1 per input group, its bias, fc2, its bias


def fp32(k: str) -> bool:
    """Parameters of `prepare_dino` the conversion cache keeps float32."""
    return dav2.fp32(k)


def prepare_dino(state: dict[str, Any]) -> dict[str, mx.array]:
    """WAFT-Stereo checkpoint tensors (the encoder's DINOv2 with its LoRA adapters) -> float32 arrays (popped)."""
    import torch  # noqa: PLC0415 - only on a conversion miss

    sub = {k.removeprefix(ENCODER): state.pop(k) for k in list(state) if k.startswith(ENCODER)}
    vit: dict[str, torch.Tensor] = {}
    for k in list(sub):
        if k == "mask_token" or ".lora_" in k:
            continue
        if k.endswith(".base_layer.weight"):
            name = k.removesuffix(".base_layer.weight")
            w = sub[k].double().numpy()
            a = sub[f"{name}.lora_A.default.weight"].double().numpy()
            b = sub[f"{name}.lora_B.default.weight"].double().numpy()
            # the 14 x 14 patch convolution (4-D; its B is 1 x 1) or a linear layer
            delta = np.einsum("or,rikl->oikl", b[:, :, 0, 0], a) if w.ndim == 4 else b @ a  # noqa: PLR2004
            w = w + delta * LORA_SCALE
            vit[name + ".weight"] = torch.from_numpy(np.ascontiguousarray(w))
        elif k.endswith(".base_layer.bias"):
            vit[k.replace(".base_layer.", ".")] = sub[k]
        else:
            vit[k] = sub[k]
    return dinov2_params(vit, PATCH)


# kernels ------------------------------------------------------------------------------------------------------------

_IN_SILU = metal_kernel(
    name="waft_in_silu",
    input_names=["x", "a", "b", "sz"],
    output_names=["out"],
    source="""
        // silu(x * a[n, c] + b[n, c]) of a channels-last batch (PIX elements per image), float32, rounded once
        uint i = thread_position_in_grid.x, n = thread_position_in_grid.y;
        uint nc = n * C + i % C;
        size_t at = size_t(n) * uint(sz[0]) + i;
        float v = float(x[at]) * a[nc] + b[nc];
        out[at] = T(v / (1.0f + exp(-v)));
    """,
)


def _in_silu(x: mx.array) -> mx.array:
    """`InstanceNorm2d` (no affine) and SiLU of a channels-last batch: float32 statistics and arithmetic."""
    n, h, w, c = x.shape
    x = mx.contiguous(x)
    scale, shift = [], []
    for i in range(n):
        mean, var = ops.channel_stats(x[i].reshape(-1, c))
        a = mx.rsqrt(var + bl.IN_EPS)
        scale.append(a)
        shift.append(-mean * a)
    a, b = (v[0] if n == 1 else mx.concatenate(v) for v in (scale, shift))
    return _IN_SILU(
        inputs=[x, a, b, runtime_sizes(h * w * c, 0)], template=[("T", x.dtype), ("C", c)], grid=(h * w * c, n, 1),
        threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype],
    )[0]  # fmt: skip


def _res(x: mx.array, u: Res) -> mx.array:
    """`resconv`: norm, SiLU, 3 x 3 conv (stride `s`), norm, SiLU, 3 x 3 conv, plus the skip."""
    w1, w2, bias, skip, s = u
    y = mx.conv2d(_in_silu(x), w1, stride=s, padding=1)
    y = mx.conv2d(_in_silu(y), w2, padding=1)
    if skip is None:
        return _add3(y, bias, x)
    xs = x[:, ::s, ::s] if s > 1 else x
    return y + mx.addmm(bias, xs.reshape(-1, xs.shape[-1]), skip).reshape(y.shape)


_add3 = mx.compile(lambda y, b, x: y + b + x, shapeless=True)


def _mlp(xs: list[mx.array], m: Mlp) -> mx.array:
    """`Mlp(use_conv=True)` of channels-last maps whose channels the `fc1` splits (`xs`: the groups in order)."""
    w1, b1, w2, b2 = m
    y = mx.addmm(b1, xs[0].reshape(-1, xs[0].shape[-1]), w1[0])
    for x, w in zip(xs[1:], w1[1:], strict=True):
        y = mx.addmm(y, x.reshape(-1, x.shape[-1]), w)
    n, h, w_, _ = xs[0].shape
    return mx.addmm(b2, gelu(y), w2).reshape(n, h, w_, -1)


def _up2(x: mx.array) -> mx.array:
    """Bilinear x2 (`align_corners=True`) of a channels-last map."""
    h, w = x.shape[1:3]
    return bilinear_nhwc(x, (2 * h, 2 * w), ((h - 1) / (2 * h - 1), (w - 1) / (2 * w - 1)), align=True)


def _fuse(skip: mx.array, up: mx.array | None, f: dict[str, Any]) -> mx.array:
    """`FeatureFusionBlock` (the interpolation to the map's own size is the identity)."""
    x = skip if up is None else skip + _res(up, f["u1"])
    x = _res(x, f["u2"])
    w, b = f["out"]
    return mx.addmm(b, x.reshape(-1, x.shape[-1]), w).reshape(*x.shape[:3], -1)


def _upsample(maps: list[mx.array], u: dict[str, Any]) -> mx.array:
    """`UpsampleFeats`: the finest level's output (the only one the network uses)."""
    rn = [mx.conv2d(m, w, padding=1) for m, w in zip(maps, u["scratch"], strict=True)]
    x = _fuse(rn[-1], None, u["refine"][-1])
    for i in range(len(rn) - 2, -1, -1):
        x = _fuse(rn[i], _up2(x), u["refine"][i])
    return x


def _project(feats: list[mx.array], p: list[tuple[mx.array, mx.array, int]], h: int, w: int) -> list[mx.array]:
    """`ProjFeats` of the tokens `[B, h w, C]` of four layers -> maps `[B, h k, w k, O]`."""
    out = []
    for t, (wt, b, k) in zip(feats, p, strict=True):
        y = mx.addmm(b, t, wt)
        n = y.shape[0]
        if k > 1:
            y = y.reshape(n, h, w, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(n, h * k, w * k, -1)
        else:
            y = y.reshape(n, h, w, -1)
        out.append(y)
    return out


def _np(t: Any) -> np.ndarray:  # noqa: ANN401 - a torch tensor
    return t.detach().float().numpy()


def _np64(t: Any) -> np.ndarray:  # noqa: ANN401
    return t.detach().double().numpy()


def _fused(lin: Any, rs: Any) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401 - 1x1 conv, then its resize layer
    """A 1x1 projection fused with its resize layer (transposed conv with stride = kernel, or 1x1)."""
    w, b = _np64(lin.weight)[:, :, 0, 0], _np64(lin.bias)
    if rs.transposed:
        wd = _np64(rs.weight)  # [in, out, k, k]
        return np.einsum("ci,coab->iabo", w, wd), np.einsum("c,coab->abo", b, wd) + _np64(rs.bias)
    wr = _np64(rs.weight)[:, :, 0, 0]
    return (wr @ w).T[:, None, None, :], (wr @ b + _np64(rs.bias))[None, None, :]


# weights ------------------------------------------------------------------------------------------------------------


class _Reader:
    """Copies the vendored modules' weights (`Weights`)."""

    def __init__(self, dtype: mx.Dtype) -> None:
        self.w = Weights(dtype)

    def vec(self, t: Any, dtype: mx.Dtype | None = None) -> mx.array:  # noqa: ANN401 - a bias / norm parameter
        return self.w.t((int(t.shape[0]),), lambda: _np(t), dtype)

    def wconv(self, m: Any) -> mx.array:  # noqa: ANN401 - nn.Conv2d -> `[O, kh, kw, I]`
        o, i, kh, kw = (int(n) for n in m.weight.shape)
        return self.w.t((o, kh, kw, i), lambda: _np(m.weight).transpose(0, 2, 3, 1))

    def conv1x1(self, m: Any) -> tuple[mx.array, mx.array]:  # noqa: ANN401 - 1x1 nn.Conv2d -> `[I, O]` and the bias
        o, i = (int(n) for n in m.weight.shape[:2])
        return self.w.t((i, o), lambda: _np(m.weight)[:, :, 0, 0].T), self.vec(m.bias)

    def res(self, m: Any) -> Res:  # noqa: ANN401 - `resconv`
        c1, c2 = m.conv[2], m.conv[5]
        o = int(c2.weight.shape[0])
        w1, w2 = self.wconv(c1), self.wconv(c2)  # conv1's bias: cancelled by the norm after it
        sk = m.skip_conv
        if not hasattr(sk, "weight"):
            return w1, w2, self.vec(c2.bias), None, 1
        i = int(sk.weight.shape[1])
        skip = self.w.t((i, o), lambda: _np(sk.weight)[:, :, 0, 0].T)
        return w1, w2, self.w.t((o,), lambda: _np(c2.bias) + _np(sk.bias)), skip, int(c1.stride[0])

    def mlp(self, m: Any, sizes: tuple[int, ...] | None = None, scale: float = 1.0) -> Mlp:  # noqa: ANN401
        """`Mlp(use_conv=True)`; `sizes`: split `fc1`'s input channels in groups; `scale`: folded into `fc2`."""
        o1, i1 = (int(n) for n in m.fc1.weight.shape[:2])
        o2, i2 = (int(n) for n in m.fc2.weight.shape[:2])
        sizes = sizes or (i1,)
        ends = np.cumsum(sizes)
        w1 = [
            self.w.t((s, o1), lambda a=int(e - s), b=int(e): _np(m.fc1.weight)[:, a:b, 0, 0].T)
            for s, e in zip(sizes, ends, strict=True)
        ]
        w2 = self.w.t((i2, o2), lambda: _np(m.fc2.weight)[:, :, 0, 0].T * scale)
        return w1, self.vec(m.fc1.bias), w2, self.w.t((o2,), lambda: _np(m.fc2.bias) * scale)

    def delta_proj(self, m: Any, e: int) -> dict[str, mx.array]:  # noqa: ANN401 - Mlp(3 e + 1 -> e -> e)
        """`fc1` over `[fmap1, warped, net, disp]` as three matrices and the (float32) disparity column."""
        o = int(m.fc1.weight.shape[0])
        cols = [(0, e), (e, 2 * e), (2 * e, 3 * e)]
        w = [self.w.t((e, o), lambda a=a, b=b: _np(m.fc1.weight)[:, a:b, 0, 0].T) for a, b in cols]
        wd = self.w.t((o,), lambda: _np(m.fc1.weight)[:, 3 * e, 0, 0], mx.float32)
        w2, b2 = self.conv1x1(m.fc2)
        return {"f": w[0], "w": w[1], "n": w[2], "d": wd, "b1": self.vec(m.fc1.bias), "w2": w2, "b2": b2}

    def project(self, m: Any) -> list[tuple[mx.array, mx.array, int]]:  # noqa: ANN401 - `ProjFeats`
        """Per level the projection and the resize layer as one matmul (and its pixel shuffle's factor)."""
        out = []
        for lin, rs in zip(m.projects, m.resize_layers, strict=True):
            i = int(lin.weight.shape[1])
            if rs.transposed:
                k, o = int(rs.kernel_size[0]), int(rs.weight.shape[1])
            else:
                k, o = 1, int(rs.weight.shape[0])
                if tuple(rs.kernel_size) != (1, 1):
                    msg = f"waft mlx: a {rs.kernel_size} strided resize layer is not supported"
                    raise NotImplementedError(msg)
            wt = self.w.t((i, k * k * o), lambda lin=lin, rs=rs, i=i: _fused(lin, rs)[0].reshape(i, -1))
            out.append((wt, self.w.t((k * k * o,), lambda lin=lin, rs=rs: _fused(lin, rs)[1].reshape(-1)), k))
        return out

    def upsample(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - `UpsampleFeats`
        last = len(m.refine) - 1
        return {
            "scratch": [self.wconv(c) for c in m.scratch],
            "refine": [
                {
                    "u1": self.res(r.resConfUnit1) if i < last else None,  # the coarsest block has no input to add
                    "u2": self.res(r.resConfUnit2),
                    "out": self.conv1x1(r.out_conv),
                }
                for i, r in enumerate(m.refine)
            ],
        }

    def vit(self, blks: Any) -> dict[str, mx.array]:  # noqa: ANN401 - timm blocks -> `mlx_vit`'s flat layout
        p: dict[str, mx.array] = {}
        for i, b in enumerate(blks):
            k = f"blocks.{i}."
            for n in ("norm1", "norm2"):
                p[k + n + ".weight"] = self.vec(getattr(b, n).weight)
                p[k + n + ".bias"] = self.vec(getattr(b, n).bias)
            for name, m in (("qkv", b.attn.qkv), ("proj", b.attn.proj), ("fc1", b.mlp.fc1), ("fc2", b.mlp.fc2)):
                o, i_ = (int(n) for n in m.weight.shape[:2])
                p[k + name + ".weight"] = self.w.t((i_, o), lambda m=m: _np(m.weight).reshape(m.weight.shape[:2]).T)
                p[k + name + ".bias"] = self.vec(m.bias)
        return p

    def decoder(self, d: Any) -> dict[str, Any]:  # noqa: ANN401 - `VitIter`
        e = int(d.init.fc1.weight.shape[1])
        f = int(d.final_mlp.fc2.weight.shape[0])
        c0 = int(d.init.fc2.weight.shape[0])
        blks = self.vit(d.blks)
        return {
            "init": self.mlp(d.init),
            "embed": [self.res(m) for m in d.patch_embed],
            "blocks": blks,
            "vit": (len(d.blks), int(d.blks[0].attn.num_heads), float(d.blks[0].norm1.eps)),
            "proj": self.project(d.proj),
            "up": self.upsample(d.upsample),
            "res": [self.res(m) for m in d.res_convs],
            "final": self.mlp(d.final_mlp, (c0, c0, e)),
            "out": f,
        }


# the network --------------------------------------------------------------------------------------------------------


class MlxWaft:
    """The WAFT-Stereo network `net` (eval, float32 weights) in `dtype` (the name); `dino`: `prepare_dino`'s arrays."""

    def __init__(self, net: Any, dtype: str, max_disp: int, dino: dict[str, mx.array]) -> None:  # noqa: ANN401
        """Copy the weights of `net` to MLX; `dino` (the cached trunk arrays) is taken over."""
        self.dtype = getattr(mx, dtype)
        rd = _Reader(self.dtype)
        enc = net.encoder
        e = int(net.enc_dim)
        self.e = e
        self.iters = int(net.iters)
        self.bins = np.linspace(0, max_disp / 2, int(net.n_bins), dtype=np.float32)
        self.heads = dav2.HEADS[enc.model_name]
        self.fmap = (rd.project(enc.fmap_proj), rd.upsample(enc.fmap_upsample))
        self.hidden = (rd.project(enc.hidden_proj), rd.upsample(enc.hidden_upsample))
        self.prop_proj = rd.mlp(net.prop_proj, (e, e))
        self.prop = rd.decoder(net.prop_decoder)
        self.prop_bins = rd.mlp(net.prop_bins_head)
        self.delta_proj = rd.delta_proj(net.delta_proj, e)
        self.delta = rd.decoder(net.delta_decoder)
        self.delta_disp = rd.mlp(net.delta_disp_head)
        self.delta_mask = rd.mlp(net.delta_mask_head, scale=0.25)  # `.25 * delta_mask_head(net)`
        self.mean = mx.array(np.array(MEAN, np.float32).reshape(1, 1, 1, 3))
        self.std = mx.array(np.array(STD, np.float32).reshape(1, 1, 1, 3))
        self.cls, self.pos, self.bias = (np.array(dino.pop(k)) for k in dav2.HOST)
        self.p = dino
        mx.eval(bl.arrays(self.__dict__, self.p))
        self.tables: dict[tuple[int, int], mx.array] = {}
        self.trunk = Stepped(self.p, len(net.encoder.encoder.base_model.model.blocks), self.heads, VIT_EPS)
        for d in (self.prop, self.delta):
            n, heads, eps = d["vit"]
            d["stepped"] = Stepped(d["blocks"], n, heads, eps)
        self._gate_c = mx.compile(self._gate)
        self._convex_c = mx.compile(self._convex)

    # trunk ----------------------------------------------------------------------------------------------------------

    def table(self, h0: int, w0: int) -> mx.array:
        """The DINOv2 embedding table of an `h0 x w0` patch grid in the run dtype (the last one kept)."""
        if (h0, w0) not in self.tables:
            self.tables = {(h0, w0): mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)}
        return self.tables[h0, w0]

    def _trunk(self, im: mx.array, h: int, w: int) -> list[mx.array]:
        """The padded, normalised pair `[2, 16 h, 16 w, 3]` -> the four taps `[2, h w, C]` (final norm, no cls)."""
        hp, wp = im.shape[1:3]
        x = bilinear_nhwc(
            im, (h * PATCH, w * PATCH), ((hp - 1) / (h * PATCH - 1), (wp - 1) / (w * PATCH - 1)), align=True
        )
        x = x.astype(self.dtype)
        table = self.table(h, w)
        n = x.shape[0]
        pt = x.reshape(n, h, PATCH, w, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, h * w, -1)
        t = pt @ self.p["patch.weight"] + table[1:]
        t = mx.concatenate([mx.broadcast_to(table[:1], (n, 1, t.shape[-1])), t], axis=1)
        _, hs = self.trunk(t, layers=TAPS)
        return [auto_layer_norm(h_, self.p["norm.weight"], self.p["norm.bias"], VIT_EPS)[:, 1:] for h_ in hs]

    def _encode(self, feats: list[mx.array], h: int, w: int) -> tuple[mx.array, mx.array]:
        """The taps `[2, h w, C]` -> the two images' features `[2, 8 h, 8 w, E]` and the hidden map `[1, ., ., E]`."""
        proj, up = self.fmap
        fmaps = _upsample(_project(feats, proj, h, w), up)
        mx.eval(fmaps)
        both = [mx.concatenate([t[0:1], t[1:2]], axis=-1) for t in feats]
        proj, up = self.hidden
        hidden = _upsample(_project(both, proj, h, w), up)
        mx.eval(hidden)
        return fmaps, hidden

    # decoders -------------------------------------------------------------------------------------------------------

    def _decode(self, d: dict[str, Any], inp: mx.array) -> mx.array:
        """`VitIter` on a channels-last map `[1, h2, w2, E]` at 1/2 size."""
        x = _mlp([inp], d["init"])
        v = x
        for u in d["embed"]:
            v = _res(v, u)
        n, h, w, c = v.shape
        _, hs = d["stepped"](v.reshape(n, h * w, c), layers=TAPS)
        up = _upsample(_project(hs, d["proj"], h, w), d["up"])
        r = x
        for u in d["res"]:
            r = _res(r, u)
        return _mlp([up, r, inp], d["final"])

    # iterations -----------------------------------------------------------------------------------------------------

    def _gate(self, pre: mx.array, disp: mx.array) -> mx.array:
        """`delta_proj`'s activation: the disparity column added in float32."""
        return gelu(pre.astype(mx.float32) + disp.reshape(-1, 1) * self.delta_proj["d"]).astype(self.dtype)

    @staticmethod
    def _grid(disp: mx.array) -> mx.array:
        """`disp_warp`'s sampling grid (`[x - disp, y]` normalised by `2 / (size - 1)`), float32."""
        _, h, w, _ = disp.shape
        gx = 2 * ((mx.arange(w, dtype=mx.float32).reshape(1, 1, w) - disp[..., 0]) / (w - 1)) - 1
        gy = mx.broadcast_to((2 * (mx.arange(h, dtype=mx.float32) / (h - 1)) - 1).reshape(1, h, 1), gx.shape)
        return mx.stack([gx, gy], axis=-1)

    @staticmethod
    def _convex(disp: mx.array, logits: mx.array) -> mx.array:
        """`convex_upsample(2 disp, mask)`: `[1, h, w, 1]` and the logits `[1, h, w, 36]` -> `[1, 2 h, 2 w]`."""
        n, h, w, _ = logits.shape
        m = mx.softmax(logits.astype(mx.float32).reshape(n, h, w, 9, 4), axis=3)
        info = mx.pad(disp * 2, [(0, 0), (1, 1), (1, 1), (0, 0)])
        taps = mx.stack([info[:, i : i + h, j : j + w, 0] for i in range(3) for j in range(3)], axis=-1)
        out = (m * taps[..., None]).sum(axis=3)  # [n, h, w, 4]: (row, column) of the 2 x 2 block
        return out.reshape(n, h, w, 2, 2).transpose(0, 1, 3, 2, 4).reshape(n, 2 * h, 2 * w)

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """0-255 images `[1, 3, H, W]` (float32) -> the disparity `[1, H, W]` (float32, lazy)."""
        ht, wd = left.shape[2:]
        ph, pw = -ht % FACTOR, -wd % FACTOR
        top, left_pad = ph // 2, pw // 2
        im = mx.concatenate([left, right], axis=0).transpose(0, 2, 3, 1)
        im = (im / 255.0 - self.mean) / self.std
        im = mx.pad(im, [(0, 0), (top, ph - top), (left_pad, pw - left_pad), (0, 0)])
        hp, wp = im.shape[1:3]
        h, w = hp // FACTOR, wp // FACTOR
        feats = self._trunk(im, h, w)
        fmaps, hidden = self._encode(feats, h, w)
        del feats, im
        fmap1, fmap2 = fmaps[0:1], fmaps[1:2]
        h2, w2 = hp // 2, wp // 2

        ph_ = tap("prop_proj", _mlp([fmap1, fmap2], self.prop_proj))
        ph_ = tap("prop_decoder", self._decode(self.prop, ph_))
        logits = _mlp([ph_], self.prop_bins).astype(mx.float32)
        disp = (mx.softmax(logits, axis=-1) * mx.array(self.bins)).sum(axis=-1, keepdims=True)
        mx.eval(disp)
        del ph_, logits

        dp = self.delta_proj
        base = mx.addmm(dp["b1"], fmap1.reshape(-1, self.e), dp["f"])
        net = hidden
        for _ in range(self.iters):
            warped = ops.grid_sample(fmap2, self._grid(disp), align_corners=False, border=False)
            pre = mx.addmm(mx.addmm(base, warped.reshape(-1, self.e), dp["w"]), net.reshape(-1, self.e), dp["n"])
            y = self._gate_c(pre, disp)
            net = mx.addmm(dp["b2"], y, dp["w2"]).reshape(1, h2, w2, -1)
            net = tap("delta_proj", net)
            net = tap("delta_decoder", self._decode(self.delta, net))
            disp = disp + _mlp([net], self.delta_disp).astype(mx.float32)
            mx.eval(disp)
        logits = tap("delta_mask_head", _mlp([net], self.delta_mask))
        out = self._convex_c(disp, logits)
        return out[:, top : hp - (ph - top), left_pad : wp - (pw - left_pad)]
