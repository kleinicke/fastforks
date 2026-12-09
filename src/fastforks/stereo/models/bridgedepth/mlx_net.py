"""BridgeDepth on Apple MLX, written in `mlx.core` operations.

`MlxBridgeDepth(net, dtype, max_disp, dino)`: the vendored network's test-mode forward, channels last:

- the monocular branch: the left image at 7/8 size through the Depth Anything V2 ViT and DPT head (`shared.mlx_vit`,
  `shared.depth_anything_v2.mlx_net`; the head stops after `output_conv1` at 1/2 size) and the 4 x 4 strided
  convolution that makes the depth prior at 1/8;
- the stereo features at 1/4 and 1/8 (instance-norm ResNet, or ConvNeXt-T with a DPT neck) of both images;
- NMRF's proposals: the group-wise cost volume at 1/8, the 1-D filter along the disparities, the two label seeds per
  pixel and their propagation (five cross-shaped attention layers with the visual context and the depth prior);
- the bidirectional alignment of the stereo and monocular embeddings: per layer a cross-attention readout of the
  monocular embedding, the stereo window attention and a cross-attention update of the monocular embedding, at 1/8 over
  the two proposals of every pixel and at 1/4 over the refined single labels.

Instance-norm statistics, softmax scores, the disparity arithmetic and the sampling weights are float32; the rest runs
in the run dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fastforks._core.mlx import attention, fixed_mean, mx, runtime_scalar
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, bilinear_nhwc, depthwise, gwc_volume
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks.mlx_blocks import Conv, Weights
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_params, dinov2_table

__all__ = ["DINO_LAYOUT", "LAYOUT", "SOURCES", "MlxBridgeDepth", "fp32", "prepare_dino"]

LAYOUT = "bridgedepth-v1"  # the stereo branch's arrays (`recorded`)
DINO_LAYOUT = "bridgedepth-dino-v1"  # the DINOv2 trunk and DPT head (`prepare_dino`)
SOURCES = (Path(__file__), Path(bl.__file__))
BAND_BYTES = 16 << 20  # one band of the up-sampled head map
WINDOW_BLOCK_BYTES = 4 << 20  # float32 scores of the windows attended to at once
EPS = 1e-3  # the proposals' non-maximum value
FREQS = 15
GROUPS_GW = 32  # groups of the hypotheses' correlation
NEG = float("-inf")
MEAN = (123.675, 116.28, 103.53)  # the ImageNet statistics of the DINOv2 input and the ConvNeXt input
STD = (58.395, 57.12, 57.375)

Lin = tuple[mx.array, mx.array | None]
Norm = tuple[mx.array, mx.array, float]


def fp32(k: str) -> bool:
    """Parameters of `prepare_dino` the conversion cache keeps float32."""
    return dav2.fp32(k)


def prepare_dino(state: dict[str, Any]) -> dict[str, mx.array]:
    """BridgeDepth checkpoint tensors (`mono.pretrained`, `mono.depth_head`) -> float32 arrays (popped)."""
    vit = {k.removeprefix("mono.pretrained."): state.pop(k) for k in list(state) if k.startswith("mono.pretrained.")}
    out = dinov2_params(vit, dav2.PATCH)
    out.update(dav2.head_params(state, "mono.depth_head.", "head."))
    for k in [k for k in out if k.startswith(("head.out2", "head.out3"))]:  # the head stops after `output_conv1`
        del out[k]
    return out


# weights ------------------------------------------------------------------------------------------------------------


def _cross_index(ws: tuple[int, int], stride: float) -> np.ndarray:
    """`CrossAttention.relative_position_index`: `[P_query, P_key]` rows of the relative-position table."""
    if stride > 1:
        invs = 1
        ww = (2 * ws[1] - 1) * stride
    else:
        invs = int(1 / stride)
        ww = 2 * ws[1] - invs
    q = [(np.arange(n, dtype=np.float64) + 0.5) * stride for n in ws]
    k = [np.arange(int(n * stride), dtype=np.float64) + 0.5 for n in ws]
    qy, qx = (a.reshape(-1) for a in np.meshgrid(q[0], q[1], indexing="ij"))
    ky, kx = (a.reshape(-1) for a in np.meshgrid(k[0], k[1], indexing="ij"))
    ry = (qy[:, None] - ky[None, :] + stride * (ws[0] - 0.5) - 0.5) * invs * ww
    rx = (qx[:, None] - kx[None, :] + stride * (ws[1] - 0.5) - 0.5) * invs
    return (ry + rx).astype(np.int64)


class _Reader:
    """Copies the vendored modules' weights (`Weights`)."""

    def __init__(self, dtype: mx.Dtype) -> None:
        self.w = Weights(dtype)

    def lin(self, m: Any, cols: np.ndarray | None = None) -> Lin:  # noqa: ANN401 - nn.Linear
        """`nn.Linear` as `[out, in]` and its bias (`cols`: the input columns in a new order)."""
        o, i = (int(n) for n in m.weight.shape)

        def make() -> np.ndarray:
            a = m.weight.detach().float().numpy()
            return a if cols is None else a[:, cols]

        w = self.w.t((o, i), make)
        b = None if m.bias is None else self.w.t((o,), lambda: m.bias.detach().float().numpy())
        return w, b

    def lin_cat(self, ms: list[Any]) -> Lin:
        """Linear layers with one input, their outputs concatenated."""
        o = sum(int(m.weight.shape[0]) for m in ms)
        i = int(ms[0].weight.shape[1])
        w = self.w.t((o, i), lambda: np.concatenate([m.weight.detach().float().numpy() for m in ms]))
        b = self.w.t((o,), lambda: np.concatenate([m.bias.detach().float().numpy() for m in ms]))
        return w, b

    def ln(self, m: Any) -> Norm:  # noqa: ANN401 - nn.LayerNorm
        n = int(m.weight.shape[0])
        return (
            self.w.t((n,), lambda: m.weight.detach().float().numpy()),
            self.w.t((n,), lambda: m.bias.detach().float().numpy()),
            float(m.eps),
        )

    def mlp(self, m: Any) -> list[Lin]:  # noqa: ANN401 - `Head`
        return [self.lin(layer) for layer in m.layers]

    def conv1d(self, m: Any) -> tuple[mx.array, mx.array]:  # noqa: ANN401 - nn.Conv1d -> `[O, K, I]`
        o, i, k = (int(n) for n in m.weight.shape)
        return (
            self.w.t((o, k, i), lambda: m.weight.detach().float().numpy().transpose(0, 2, 1)),
            self.w.t((o,), lambda: m.bias.detach().float().numpy()),
        )

    def head(self, seq: Any) -> tuple[Conv, Conv]:  # noqa: ANN401 - conv, instance norm, relu, conv
        return self.w.conv(seq[0]), self.w.conv(seq[3])

    def stripe_taps(self, m: Any) -> tuple[mx.array, mx.array]:  # noqa: ANN401 - CSWinAttention
        """The depthwise 3 x 3 `get_v` (`[3, 3, C]`, applied to the whole map) and a zero bias."""
        c = int(m.get_v.weight.shape[0])
        w = self.w.t((3, 3, c), lambda: m.get_v.weight.detach().float().numpy()[:, 0].transpose(1, 2, 0))
        return w, mx.zeros((c,), dtype=w.dtype)

    def csw(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - CSWinNMP
        if m.attns[0].split_size != 1:
            msg = "bridgedepth mlx: the stripe attention supports a stripe width of 1 only"
            raise ValueError(msg)
        return {
            "qk": self.lin_cat([m.q, m.k]),
            "v": self.lin(m.v),
            "norm1": self.ln(m.norm1),
            "proj": self.lin(m.proj),
            "taps": [self.stripe_taps(m.attns[0]), self.stripe_taps(m.attns[1])],
            "fc1": self.lin(m.mlp.fc1),
            "fc2": self.lin(m.mlp.fc2),
            "norm2": self.ln(m.norm2),
        }

    def basic(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - Attention
        return {
            "qk": self.lin_cat([m.q, m.k]),
            "v": self.lin(m.v),
            "proj": self.lin(m.proj),
            "norm1": self.ln(m.norm1),
            "heads": m.num_heads,
        }

    def table(self, rel: Any, index: np.ndarray, heads: int, dim: int, scale: float) -> list[mx.array]:  # noqa: ANN401
        """The relative-position table `rel` (`[rows, 3 dim]`) expanded by `index` to `[Pq, Pk, heads, head_dim]`.

        The (key, query, value) embeddings; only the query's carries the scale (the query is scaled itself).
        """
        pq, pk = index.shape
        d = dim // heads

        def one(which: int) -> np.ndarray:
            t = rel.detach().float().numpy()
            e = t[index.reshape(-1)].reshape(pq, pk, heads, 3, d)[:, :, :, which]
            return e * scale if which == 0 else e

        return [self.w.t((pq, pk, heads, d), lambda w=w: one(w)) for w in (1, 0, 2)]

    def swin(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - SwinNMP
        """The window attention with its relative-position tables expanded to `[P, P, heads, head_dim]`."""
        a = m.attn
        ws = tuple(int(n) for n in a.window_size)
        ys, xs = np.meshgrid(np.arange(ws[0]), np.arange(ws[1]), indexing="ij")
        ys, xs = ys.reshape(-1), xs.reshape(-1)
        index = (ys[:, None] - ys[None, :] + ws[0] - 1) * (2 * ws[1] - 1) + (xs[:, None] - xs[None, :] + ws[1] - 1)
        scale = float(a.scale)
        return {
            "qkv": self.lin(m.attn.qkv),
            "norm1": self.ln(m.norm1),
            "proj": self.lin(a.proj),
            "norm2": self.ln(m.norm2),
            "fc1": self.lin(m.mlp.fc1),
            "fc2": self.lin(m.mlp.fc2),
            "embed": self.table(a.relative_position_enc_table, index, m.num_heads, m.dim, scale),
            "ws": ws,
            "shift": m.shift_size,
            "heads": m.num_heads,
            "scale": scale,
        }

    def cross(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - CrossBlock
        """A cross-attention block: the window attention with its tables, the norms and the MLP."""
        a = m.attn
        ws = (int(a.window_size[0]), int(a.window_size[1]))
        stride = a.stride
        scale = float(a.scale)
        return {
            "q": self.lin(a.projq),
            "kv": self.lin(a.projkv),
            "proj": self.lin(a.proj),
            "norm1": self.ln(m.norm1),
            "norm2": self.ln(m.norm2),
            "norm_y": self.ln(m.norm_y),
            "fc1": self.lin(m.mlp.fc1),
            "fc2": self.lin(m.mlp.fc2),
            "embed": self.table(a.relative_position_enc_table, _cross_index(ws, stride), a.num_heads, a.dim, scale),
            "ws": ws,
            "kws": (int(ws[0] * stride), int(ws[1] * stride)),
            "heads": a.num_heads,
            "scale": scale,
            "dim": a.dim,
        }

    def alignment(self, a: Any, *, refine: bool) -> dict[str, Any]:  # noqa: ANN401 - Alignment
        layers = []
        for layer in a.layers:
            at = layer.attn
            attn = {"swin": self.swin(at.nmp)}
            if not refine:
                attn["basic"] = self.basic(at.self_nmp)
            layers.append({"readout": self.cross(layer.readout), "attn": attn, "update": self.cross(layer.update)})
        return {"layers": layers, "norm": self.ln(a.norm)}

    def resblock(self, b: Any) -> tuple[Conv, Conv, Conv | None]:  # noqa: ANN401 - backbone ResidualBlock
        down = None if b.downsample is None else self.w.conv(b.downsample[0])
        return self.w.conv(b.conv1), self.w.conv(b.conv2), down

    def unit(self, u: Any) -> tuple[Conv, Conv]:  # noqa: ANN401 - ResidualConvUnit
        return self.w.conv(u.conv1), self.w.conv(u.conv2)

    def convnext(self, bb: Any) -> dict[str, Any]:  # noqa: ANN401 - ConvNextDPT
        f = bb.features
        stages, downs = [], []
        for i in (1, 3, 5):
            blocks = []
            for b in f[i]:
                dim = int(b.layer_scale.shape[0])
                blocks.append(
                    {
                        "dw": self.w.dw(b.block[0]),
                        "norm": self.ln(b.block[2]),
                        "fc1": self.lin(b.block[3]),
                        "fc2": self.lin(b.block[5]),
                        "gamma": self.w.t((dim,), lambda b=b: b.layer_scale.detach().float().numpy().reshape(-1)),
                    }
                )
            stages.append(blocks)
        downs.extend((self.ln(f[i][0]), self.w.conv(f[i][1])) for i in (2, 4))
        s = bb.scratch
        return {
            "stem": (self.w.conv(f[0][0]), self.ln(f[0][1])),
            "stages": stages,
            "downs": downs,
            "norms": [self.ln(n) for n in bb.norms],
            "rn": [self.w.conv(c) for c in (s.layer1_rn, s.layer2_rn, s.layer3_rn)],
            "fuse": [
                (self.unit(r.resConfUnit1), self.unit(r.resConfUnit2), self.w.conv(r.out_conv))
                for r in (s.refinenet1, s.refinenet2, s.refinenet3)
            ],
        }


# blocks -------------------------------------------------------------------------------------------------------------


def _lin(x: mx.array, m: Lin) -> mx.array:
    w, b = m
    return x @ w.T if b is None else mx.addmm(b, x, w.T)


def _ln(x: mx.array, n: Norm) -> mx.array:
    return auto_layer_norm(x, n[0], n[1], n[2])


def _inorm(x: mx.array) -> mx.array:
    """`InstanceNorm2d(affine=False)` of a channels-last map as a layer norm over the pixels of every channel."""
    if x.dtype == mx.float32:  # the transposed copies would lift the float32 peak
        return bl.inorm(x)
    n, h, w, c = x.shape
    y = auto_layer_norm(x.reshape(n, h * w, c).transpose(0, 2, 1), None, None, bl.IN_EPS)
    return y.transpose(0, 2, 1).reshape(n, h, w, c)


def _gelu(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x * 0.7071067811865476))


def _mlp(x: mx.array, m: dict[str, Any]) -> mx.array:
    return _lin(_gelu(_lin(x, m["fc1"])), m["fc2"])


def _plain_mlp(x: mx.array, layers: list[Lin]) -> mx.array:
    for i, layer in enumerate(layers):
        x = _lin(x, layer)
        if i < len(layers) - 1:
            x = mx.maximum(x, 0)
    return x


def _conv(x: mx.array, c: Conv) -> mx.array:
    """A convolution; the 1 x 1 ones as matrix products."""
    w = c[0]
    if w.shape[1] == 1 and w.shape[2] == 1 and c[2] == 1 and c[3] == 0:
        return mx.addmm(c[1], x, w.reshape(w.shape[0], w.shape[-1]).T)
    return bl.conv(x, c)


def _unit(x: mx.array, u: tuple[Conv, Conv]) -> mx.array:
    """`ResidualConvUnit`: `conv2(relu(conv1(relu(x)))) + x`."""
    y = bl.conv(mx.maximum(x, 0), u[0])
    return bl.conv(mx.maximum(y, 0), u[1]) + x


def _fuse(x: mx.array, skip: mx.array | None, size: tuple[int, int] | None, blk: tuple[Any, Any, Conv]) -> mx.array:
    """`FeatureFusionBlock` (`align_corners=False`): (x + unit1(skip)) -> unit2 -> resize -> 1 x 1 convolution.

    The 1 x 1 convolution runs before the resize, on the smaller map (the two commute: the weights of the bilinear
    taps sum to 1).
    """
    if skip is not None:
        x = x + _unit(skip, blk[0])
    x = _conv(_unit(x, blk[1]), blk[2])
    if size is not None and tuple(x.shape[1:3]) != size:
        x = bilinear_nhwc(x, size, (x.shape[1] / size[0], x.shape[2] / size[1]), align=False)
    return x


def _cnblock(x: mx.array, b: dict[str, Any]) -> mx.array:
    """ConvNeXt block: depthwise 7 x 7, layer norm, MLP, layer scale, residual."""
    w, bias, _ = b["dw"]
    y = depthwise(x, w, bias, (1, 1), (3, 3), (1, 1))
    y = _lin(_gelu(_lin(_ln(y, b["norm"]), b["fc1"])), b["fc2"])
    return x + y * b["gamma"]


def _times(x: mx.array, factor: float) -> mx.array:
    """`x * factor` with the factor an array.

    A Python number is written into the compiled Metal code: one library per factor instead of one for all.
    """
    return x * mx.full(x.shape, factor, x.dtype)


def _fourier(coord: mx.array, norm: float) -> mx.array:
    """`fourier_coord_embed(coord[..., None], 15, norm)`: `[..., 31]` (sin, cos, the scaled coordinate), float32."""
    c = _times(coord.astype(mx.float32)[..., None], norm)
    freq = 2.0 ** mx.arange(FREQS, dtype=mx.float32)
    f = c * freq
    return mx.concatenate([mx.sin(f), mx.cos(f), c], axis=-1)


def _self_mask(positions: int, n: int) -> np.ndarray:
    """`gen_window_attn_mask`: a token sees every other position's and its own token, not its pixel's other labels."""
    pos = np.repeat(np.arange(positions), n)
    m = np.where(pos[:, None] == pos[None, :], NEG, 0.0).astype(np.float32)
    np.fill_diagonal(m, 0.0)
    return m


def _shift_mask(h: int, w: int, ws: tuple[int, int], shift: int, n: int) -> np.ndarray:
    """The shifted-window mask `[windows, P * n, P * n]` (the self-edge mask added when `n > 1`)."""
    img = np.zeros((h, w), np.float32)
    cnt = 0
    for hs in (slice(0, -ws[0]), slice(-ws[0], -shift), slice(-shift, None)):
        for wsl in (slice(0, -ws[1]), slice(-ws[1], -shift), slice(-shift, None)):
            img[hs, wsl] = cnt
            cnt += 1
    win = img.reshape(h // ws[0], ws[0], w // ws[1], ws[1]).transpose(0, 2, 1, 3).reshape(-1, ws[0] * ws[1])
    m = np.where(win[:, :, None] == win[:, None, :], 0.0, NEG).astype(np.float32)
    if n > 1:
        m = np.repeat(np.repeat(m, n, axis=1), n, axis=2) + _self_mask(ws[0] * ws[1], n)[None]
    return m


def _pad_to(h: int, w: int, ws: tuple[int, int]) -> tuple[int, int]:
    """The bottom and right padding that makes `h x w` whole windows."""
    return (ws[0] - h % ws[0]) % ws[0], (ws[1] - w % ws[1]) % ws[1]


def _windows(t: mx.array, hs: int, ws: int, heads: int) -> mx.array:
    """`[B, H, W, N, C]` -> `[B nw, heads, hs * ws, N, d]` (windows row-major)."""
    b, h, w, n, c = t.shape
    t = t.reshape(b, h // hs, hs, w // ws, ws, n, heads, c // heads).transpose(0, 1, 3, 6, 2, 4, 5, 7)
    return t.reshape(b * (h // hs) * (w // ws), heads, hs * ws, n, c // heads)


def _unwindows(o: mx.array, grid: tuple[int, int, int], hs: int, ws: int) -> mx.array:
    """The inverse of `_windows` for `[B nw, heads, hs * ws, N, d]`: `[B, H, W, N, heads * d]`."""
    b, ni, nj = grid
    _, heads, _, n, d = o.shape
    o = o.reshape(b, ni, nj, heads, hs, ws, n, d).transpose(0, 1, 4, 2, 5, 6, 3, 7)
    return o.reshape(b, ni * hs, nj * ws, n, heads * d)


class MlxBridgeDepth:
    """The BridgeDepth network `net` (eval, float32 weights) in `dtype` (the name); `dino`: `prepare_dino`'s arrays."""

    def __init__(self, net: Any, dtype: str, max_disp: int, dino: dict[str, mx.array]) -> None:  # noqa: ANN401
        """Copy the weights of `net` to MLX; `dino` (the cached trunk and head arrays) is taken over."""
        self.dtype = getattr(mx, dtype)
        self.depth = max_disp // 8
        rd = _Reader(self.dtype)
        w = rd.w
        enc = net.stereo_encoder
        bb = enc.backbone
        self.convnext = hasattr(bb, "features")
        if self.convnext:
            self.cn = rd.convnext(bb)
        else:
            self.conv1 = w.conv(bb.conv1)
            self.layers = [[rd.resblock(b) for b in getattr(bb, f"layer{i}")] for i in (1, 2, 3)]
            self.conv2 = w.conv(bb.conv2)
        self.concat = rd.head(enc.concatconv)
        self.gw = rd.head(enc.gw)
        # the two heads read the same map: one 3 x 3 convolution for both
        cw, gw_ = self.concat[0], self.gw[0]
        self.head_in = (mx.concatenate([cw[0], gw_[0]], axis=0), mx.concatenate([cw[1], gw_[1]], axis=0), cw[2], cw[3])
        self.head_split = int(cw[0].shape[0])
        self.ffn = [rd.lin(enc.ffn.fc1), rd.lin(enc.ffn.fc2)]
        dpn = enc.dpn
        self.cost_mlp = [rd.conv1d(dpn.mlp[i]) for i in (0, 2, 4)]
        self.ctx = (w.conv(dpn.proj[0]), w.conv(dpn.proj[2]))  # 3 x 3, relu, 1 x 1: no normalization
        self.prior_proj = rd.lin(dpn.prior_proj)
        self.cost_group = int(dpn.cost_group)
        self.num_props = int(dpn.num_proposals)
        prop = dpn.propagation
        # the sampled costs come in (offset, group) order here (upstream: group, offset)
        g = self.cost_group
        cols = np.arange(g * 9).reshape(g, 9).T.reshape(-1)
        self.cost_enc = [rd.lin(prop.corr_encoder[0], cols), rd.lin(prop.corr_encoder[2])]
        self.prop_proj = rd.lin(prop.proj)
        self.prop_layers = [rd.csw(layer.nmp) for layer in prop.layers]
        self.prop_norm = rd.ln(prop.norm)
        self.prop_head = rd.mlp(dpn.prop_head)
        # the monocular branch and the alignment
        self.down = w.conv(net.depth_feature_down)
        self.align0 = rd.alignment(net.align_0, refine=False)
        self.align1 = rd.alignment(net.align_1, refine=True)
        self.infer_head = rd.mlp(net.infer_head)
        self.score_head = rd.lin(net.infer_score_head)
        self.refine_head = rd.mlp(net.refine_head)
        self.mean = mx.array(np.array(MEAN, np.float32).reshape(1, 1, 1, 3))
        self.std = mx.array(np.array(STD, np.float32).reshape(1, 1, 1, 3))
        # the DINOv2 trunk and the DPT head
        self.heads = dav2.HEADS[net.encoder]
        self.layers_vit = dav2.LAYERS[net.encoder]
        self.cls, self.pos, self.bias = (np.array(dino.pop(k)) for k in dav2.HOST)
        self.p = dino
        mx.eval(bl.arrays(self.__dict__, self.p))
        self.tables: dict[tuple[int, int], mx.array] = {}
        self._vit_c, self._mono_c, self._stereo_c = (mx.compile(f) for f in (self._vit, self._mono, self._stereo))

    # monocular branch -----------------------------------------------------------------------------------------------

    def table(self, h0: int, w0: int) -> mx.array:
        """The DINOv2 embedding table of an `h0 x w0` patch grid in the run dtype (the last one kept)."""
        if (h0, w0) not in self.tables:
            self.tables = {(h0, w0): mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)}
        return self.tables[h0, w0]

    def _vit(self, left: mx.array, table: mx.array) -> list[mx.array]:
        """The DINOv2 taps `[1, h0 w0, 1024]` of the 0-255 float32 image `[1, 3, H, W]` at 7/8 size."""
        im = mx.contiguous(left.transpose(0, 2, 3, 1))
        h, w = im.shape[1:3]
        oh, ow = h // 8 * 7, w // 8 * 7
        x = bilinear_nhwc(im, (oh, ow), (h / oh, w / ow), align=False)
        x = ((x - self.mean) / self.std).astype(self.dtype).transpose(0, 3, 1, 2)
        return [t[:, 1:] for t in dinov2_layers(self.p, self.heads, x, table, self.layers_vit)]

    def _mono(self, feats: list[mx.array], h0: int, w0: int) -> tuple[mx.array, mx.array]:
        """The head up to its finest level: the fused 1/8 map up-sampled to 1/4 and the finest level's projection.

        Both are `[1, 4 h0, 4 w0, F]`; `_prior` runs the rest in bands of rows.
        """
        p, up = self.p, dav2.resize
        finest = feats[0]  # replaced by the finest level's projection in the loop
        maps: list[mx.array | None] = [None]
        for i, t in enumerate(feats):  # `dav2.levels` without the finest level's convolution
            y = mx.addmm(p[f"head.proj{i}.bias"], t, p[f"head.proj{i}.weight"])
            if i < len(dav2.SHUFFLE):
                k = dav2.SHUFFLE[i]
                y = y.reshape(1, h0, w0, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(1, h0 * k, w0 * k, -1)
            else:
                y = y.reshape(1, h0, w0, -1)
            if i == len(feats) - 1:
                y = dav2._conv(p, "head.down", y, stride=2)  # noqa: SLF001
            if i == 0:
                finest = y
            else:
                maps.append(dav2._conv(p, f"head.rn{i}", y))  # noqa: SLF001

        def size(m: mx.array) -> tuple[int, int]:
            return m.shape[1], m.shape[2]

        x = dav2._fuse(p, "head.fuse3", maps[3], None, size(maps[2]), up)  # noqa: SLF001
        x = dav2._fuse(p, "head.fuse2", x, maps[2], size(maps[1]), up)  # noqa: SLF001
        return dav2._fuse(p, "head.fuse1", x, maps[1], size(finest), up), finest  # noqa: SLF001

    def _rows(self, k: str, x: mx.array, rng: tuple[int, int], h: int) -> tuple[mx.array, tuple[int, int]]:
        """A 3x3 convolution of rows `rng` of an `h`-row map: the map's edges are zero padded, band edges shrink."""
        a, b = rng
        if a == 0 or b == h:
            x = mx.pad(x, [(0, 0), (int(a == 0), int(b == h)), (0, 0), (0, 0)])
        y = mx.conv2d(x, self.p[k + ".weight"], padding=(0, 1))
        if k + ".bias" in self.p:
            y = y + self.p[k + ".bias"]
        return y, (a if a == 0 else a + 1, b if b == h else b - 1)

    def _unit_rows(self, k: str, x: mx.array, rng: tuple[int, int], h: int) -> tuple[mx.array, tuple[int, int]]:
        """`ResidualConvUnit` on rows `rng`: the rows the two convolutions leave."""
        y, r1 = self._rows(k + ".conv1", mx.maximum(x, 0), rng, h)
        y, r2 = self._rows(k + ".conv2", mx.maximum(y, 0), r1, h)
        return x[:, r2[0] - rng[0] : r2[1] - rng[0]] + y, r2

    def _prior(self, x: mx.array, finest: mx.array) -> mx.array:
        """The depth prior `[1, H / 8, W / 8, 128]`: the head's finest level, `output_conv1` and `depth_feature_down`.

        The finest level (four times the ViT's grid, 256 channels), its up-sampling to twice that and the transients of
        the 3x3 convolutions on them set the peak of the whole forward when they are whole. Per band of rows (with the
        halo of the six convolutions and the interpolation) it is a fraction. `depth_feature_down` (4x4, stride 4) takes
        disjoint groups of four rows.
        """
        p, k = self.p, "head.fuse0"
        h, wd, c = finest.shape[1:]
        oh, ow = 2 * h, 2 * wd
        i0, i1, t = dav2._lerp_axis(h, oh)  # noqa: SLF001
        j0, j1, u = (mx.array(v) for v in dav2._lerp_axis(wd, ow))  # noqa: SLF001
        u = u.reshape(1, 1, ow, 1).astype(x.dtype)
        step = max(2, int(BAND_BYTES // (2 * ow * c * x.dtype.size)) // 2 * 2)
        bands = []
        for r0 in range(0, h, step):
            r1 = min(h, r0 + step)
            rng = (max(0, r0 - 6), min(h, r1 + 6))
            m, r = self._rows("head.rn0", finest[:, rng[0] : rng[1]], rng, h)
            m, r = self._unit_rows(k + ".unit1", m, r, h)
            m = x[:, r[0] : r[1]] + m
            m, r = self._unit_rows(k + ".unit2", m, r, h)
            m = mx.addmm(p[k + ".out.bias"], m, p[k + ".out.weight"])
            lo, hi = max(0, 2 * r0 - 1), min(oh, 2 * r1 + 1)  # the rows `output_conv1` reads
            y = mx.take(m, mx.array(i0[lo:hi] - r[0]), axis=1)
            y = y + (mx.take(m, mx.array(i1[lo:hi] - r[0]), axis=1) - y) * mx.array(
                t[lo:hi].reshape(1, -1, 1, 1)
            ).astype(x.dtype)
            y = mx.take(y, j0, axis=2) + (mx.take(y, j1, axis=2) - mx.take(y, j0, axis=2)) * u
            y, _ = self._rows("head.out1", y, (lo, hi), oh)
            band = bl.conv(y, self.down)
            mx.eval(band)
            bands.append(band)
        return mx.concatenate(bands, axis=1)

    # backbone -------------------------------------------------------------------------------------------------------

    def _res(self, x: mx.array, b: tuple[Conv, Conv, Conv | None]) -> mx.array:
        c1, c2, down = b
        y = mx.maximum(_inorm(bl.conv(x, c1)), 0)
        y = mx.maximum(_inorm(bl.conv(y, c2)), 0)
        if down is not None:
            x = _inorm(_conv(x, down))
        return mx.maximum(y + x, 0)

    def _resnet(self, im: mx.array) -> mx.array:
        x = mx.maximum(_inorm(bl.conv(im, self.conv1)), 0)
        for layer in self.layers:
            for b in layer:
                x = self._res(x, b)
        x = tap("backbone.layer3", x)
        return _conv(x, self.conv2)

    def _convnext(self, im: mx.array) -> mx.array:
        """ConvNeXt-T (three stages, taps normed) and the DPT neck: the 1/4 map."""
        c = self.cn
        x = _ln(bl.conv(im, c["stem"][0]), c["stem"][1])
        outs = []
        for i, stage in enumerate(c["stages"]):
            for blk in stage:
                x = _cnblock(x, blk)
            outs.append(_ln(x, c["norms"][i]))
            if i < len(c["downs"]):
                x = bl.conv(_ln(x, c["downs"][i][0]), c["downs"][i][1])
        r1, r2, r3 = (bl.conv(o, rn) for o, rn in zip(outs, c["rn"], strict=True))
        f1, f2, f3 = c["fuse"]
        p3 = _fuse(r3, None, (r2.shape[1], r2.shape[2]), f3)
        p2 = _fuse(p3, r2, (r1.shape[1], r1.shape[2]), f2)
        return _fuse(p2, r1, None, f1)

    def _backbone(self, im: mx.array) -> tuple[mx.array, mx.array]:
        x = self._convnext(im) if self.convnext else self._resnet(im)
        n, h, w, c = x.shape
        quads = x.reshape(n, h // 2, 2, w // 2, 2, c).astype(mx.float32)
        pooled = fixed_mean(quads, (2, 4)).reshape(n, h // 2, w // 2, c).astype(x.dtype)
        return pooled, x

    def _features(self, im: mx.array) -> tuple[mx.array, mx.array]:
        """The 1/8 and 1/4 maps of a normalized batch of two images.

        One batch in float16, one image after the other in float32 (the activations of a pair would lift its peak).
        """
        if self.dtype != mx.float32:
            return self._backbone(im)
        p0, x0 = self._backbone(im[:1])
        p1, x1 = self._backbone(mx.depends(im[1:], [p0, x0]))
        return mx.concatenate([p0, p1], axis=0), mx.concatenate([x0, x1], axis=0)

    def _heads(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """The `concatconv` and `gw` heads of a map: `[N, H, W, 64]` and `[N, H, W, 256]`."""
        y = mx.maximum(_inorm(bl.conv(x, self.head_in)), 0)
        k = self.head_split
        return _conv(y[..., :k], self.concat[1]), _conv(y[..., k:], self.gw[1])

    # cost volume, proposals -----------------------------------------------------------------------------------------

    def _seeds(self, vol: mx.array) -> tuple[mx.array, mx.array]:
        """The filtered volume rows `[N, D, G]` (run dtype) and the seeds per row `[N, P]` (int32)."""
        b, d, h, w, g = vol.shape
        v = vol.astype(self.dtype).transpose(0, 2, 3, 1, 4).reshape(b * h * w, d, g)
        x = v
        for i, (cw, cb) in enumerate(self.cost_mlp):
            x = mx.conv1d(x, cw, padding=2) + cb
            if i < len(self.cost_mlp) - 1:
                x = mx.maximum(x, 0)
        prob = mx.softmax(x[..., 0].astype(mx.float32), axis=-1)
        pad = mx.pad(prob, [(0, 0), (1, 1)], constant_values=NEG)
        pooled = mx.maximum(mx.maximum(pad[:, :-2], pad[:, 1:-1]), pad[:, 2:])
        prob_ = mx.where((prob != pooled) & (prob > EPS), EPS, prob)
        ids = mx.arange(d)[None]
        picks = []
        for _ in range(self.num_props):  # top-k, ties to the lower index (`argmax` returns the first)
            i = mx.argmax(prob_, axis=-1, keepdims=True)
            picks.append(i)
            prob_ = mx.where(ids == i, NEG, prob_)
        return v, mx.concatenate(picks, axis=-1).astype(mx.int32)

    def _sample_cost(self, v: mx.array, seeds: mx.array) -> mx.array:
        """The costs of the labels' nine neighbouring disparities `[N, P, 9 * G]`."""
        n, d, g = v.shape
        off = mx.arange(-4, 5, dtype=mx.int32)
        idx = mx.clip(seeds[..., None] + off, 0, d - 1).reshape(n, -1, 1)
        c = mx.take_along_axis(v, idx, axis=1)  # [N, 9 P, G]
        return c.reshape(n, seeds.shape[1], 9 * g)

    # attention ------------------------------------------------------------------------------------------------------

    def _stripe(
        self, q: mx.array, k: mx.array, v: mx.array, taps: tuple[mx.array, mx.array], *, vertical: bool
    ) -> mx.array:
        """One `CSWinAttention` (stripe width 1) of `[B, H, W, N, C]` maps with two heads; the stripes run along `H`."""
        b, h, w, n, c = q.shape
        heads = 2
        d = c // heads
        if vertical:
            tok = (0, 2, 4, 1, 3, 5)  # [B, W, heads, H, N, d]
            length, stripes = h, w
        else:
            tok = (0, 1, 4, 2, 3, 5)  # [B, H, heads, W, N, d]
            length, stripes = w, h

        def to_tokens(t: mx.array) -> mx.array:
            return t.reshape(b, h, w, n, heads, d).transpose(*tok).reshape(b * stripes, heads, length * n, d)

        mask = mx.array(_self_mask(length, n)).astype(q.dtype)
        o = attention(to_tokens(q), to_tokens(k), to_tokens(v), scale=d**-0.5, mask=mask)
        o = o.reshape(b, stripes, heads, length, n, d)
        inv = (0, 3, 1, 4, 2, 5) if vertical else (0, 1, 3, 4, 2, 5)
        o = o.transpose(*inv).reshape(b, h, w, n, c)
        # `get_rpe`: the depthwise 3 x 3 convolution of the map summed over the labels, the self edge taken out again
        w3, zero = taps
        vs = v.sum(axis=3)  # [B, H, W, C]
        conv = depthwise(vs, w3, zero, (1, 1), (1, 1), (1, 1))
        rpe = conv[:, :, :, None, :] + w3[1, 1] * (v - vs[:, :, :, None, :])
        return o + rpe

    def _csw_layer(self, x: mx.array, ctx: mx.array, m: dict[str, Any]) -> mx.array:
        """`CSWinNMP` (norm first) of `[B, H, W, P, 128]` tokens with the `[B, H, W, P, 64]` context."""
        y = _ln(x, m["norm1"])
        qk = _lin(mx.concatenate([y, ctx], axis=-1), m["qk"])
        dim = x.shape[-1]
        q, k = qk[..., :dim], qk[..., dim:]
        v = _lin(y, m["v"])
        half = dim // 2
        t0, t1 = m["taps"]
        o0 = self._stripe(q[..., :half], k[..., :half], v[..., :half], t0, vertical=True)
        o1 = self._stripe(q[..., half:], k[..., half:], v[..., half:], t1, vertical=False)
        x = x + _lin(mx.concatenate([o0, o1], axis=-1), m["proj"])
        return x + _mlp(_ln(x, m["norm2"]), m)

    def _basic(self, x: mx.array, abs_enc: mx.array, m: dict[str, Any]) -> mx.array:
        """`Attention` (norm first): the labels of one pixel attend to each other."""
        b, h, w, n, c = x.shape
        y = _ln(x, m["norm1"])
        qk = _lin(mx.concatenate([y, abs_enc], axis=-1), m["qk"])
        v = _lin(y, m["v"])
        heads = m["heads"]
        d = c // heads
        # a handful of labels per pixel: elementwise products beat tiny batched matrix products
        q = _times(qk[..., :c].reshape(b, h, w, n, heads, d), d**-0.5)
        k = qk[..., c:].reshape(b, h, w, n, heads, d)
        vh = v.reshape(b, h, w, n, heads, d)
        s = mx.stack([(q * k[..., j : j + 1, :, :]).sum(axis=-1) for j in range(n)], axis=-1)  # [b, h, w, n, heads, n']
        a = mx.softmax(s, axis=-1, precise=True)
        o = a[..., 0:1] * vh[..., 0:1, :, :]
        for j in range(1, n):
            o = o + a[..., j : j + 1] * vh[..., j : j + 1, :, :]
        o = o.reshape(b, h, w, n, c)
        return x + _lin(o, m["proj"])

    @staticmethod
    def _blocks(nw: int, per_window: int, run: Any) -> mx.array:  # noqa: ANN401 - `run(s0, s1)`
        """`run(s0, s1)` over blocks of windows (the float32-sized scores of all of them would dominate the peak)."""
        step = max(1, min(nw, WINDOW_BLOCK_BYTES // per_window))
        outs: list[mx.array] = []
        for s0 in range(0, nw, step):
            outs.append(run(s0, min(nw, s0 + step), outs[-1] if outs else None))
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)

    def _swin(self, x: mx.array, pos: mx.array, m: dict[str, Any], mask: mx.array | None) -> mx.array:
        """`SwinNMP` (norm first): window attention with relative-position embeddings of `[B, H, W, N, C]` tokens.

        The map is padded to whole windows below the position-augmented projection (zeros in, so the padded tokens hold
        the projection's bias), and cropped again before the output projection.
        """
        b, h, w, n, c = x.shape
        ws = m["ws"]
        heads = m["heads"]
        d = c // heads
        p = ws[0] * ws[1]
        pb, pr = _pad_to(h, w, ws)
        hp, wp = h + pb, w + pr
        y = _ln(x, m["norm1"])
        wq, bq = m["qkv"]
        qkv = mx.concatenate([y, pos], axis=-1) @ wq.T
        if pb or pr:
            qkv = mx.pad(qkv, [(0, 0), (0, pb), (0, pr), (0, 0), (0, 0)])
        qkv = qkv + bq
        shift = m["shift"]
        if shift:
            qkv = mx.roll(qkv, (-shift, -shift), axis=(1, 2))
        ni, nj = hp // ws[0], wp // ws[1]
        nw = ni * nj
        t = qkv.reshape(b, ni, ws[0], nj, ws[1], n, 3, heads, d).transpose(6, 0, 1, 3, 7, 2, 4, 5, 8)
        t = t.reshape(3, b * nw, heads, p, n, d)

        def run(s0: int, s1: int, prev: mx.array | None) -> mx.array:
            tb = t[:, s0:s1]
            if prev is not None:
                tb = mx.depends(tb, [prev])
            mb = None if mask is None else (mask[s0:s1] if mask.shape[0] == nw else mask)
            return self._window_scores(tb, mb, m["embed"], m["scale"], (p, n))

        o = self._blocks(b * nw, heads * (p * n) ** 2 * 4, run)
        o = o.reshape(b, ni, nj, heads, ws[0], ws[1], n, d).transpose(0, 1, 4, 2, 5, 6, 3, 7).reshape(b, hp, wp, n, c)
        if shift:
            o = mx.roll(o, (shift, shift), axis=(1, 2))
        o = o[:, :h, :w]
        x = x + _lin(o, m["proj"])
        return x + _mlp(_ln(x, m["norm2"]), m)

    @staticmethod
    def _window_scores(
        t: mx.array,
        mask: mx.array | None,
        embed: tuple[mx.array, mx.array, mx.array],
        scale: float,
        pn: tuple[int, int],
    ) -> mx.array:
        """The attention of `[3, windows, heads, P, N, d]` queries / keys / values: `[windows, heads, P, N, d]`."""
        ke, qe, ve = embed
        p, n = pn
        nw, heads, d = t.shape[1], t.shape[2], t.shape[-1]
        length = p * n
        qs = _times(t[0], scale)
        k, v = t[1], t[2]
        s = qs.reshape(nw, heads, length, d) @ k.reshape(nw, heads, length, d).swapaxes(-1, -2)
        s = s.reshape(nw, heads, p, n, p, n)
        t1 = mx.einsum("bhpnc,pqhc->bhpnq", qs, ke)
        t2 = mx.einsum("bhqmc,pqhc->bhpqm", k, qe)
        s = s + t1[..., None] + t2[:, :, :, None, :, :]
        s = s.reshape(nw, heads, length, length)
        if mask is not None:
            s = s + mask[:, None]
        a = mx.softmax(s, axis=-1, precise=True).reshape(nw, heads, p, n, p, n)
        o = a.reshape(nw, heads, length, length) @ v.reshape(nw, heads, length, d)
        return o.reshape(nw, heads, p, n, d) + mx.einsum("bhpnq,pqhc->bhpnc", a.sum(axis=-1), ve)

    def _cross(
        self, m: dict[str, Any], x: mx.array, context: mx.array, x_pos: mx.array | None, ctx_pos: mx.array | None
    ) -> mx.array:
        """`CrossBlock`: the labels of `x` read the window of `context` (another resolution, other label count)."""
        y = _ln(x, m["norm1"])
        if x_pos is not None:
            y = mx.concatenate([y, x_pos], axis=-1)
        z = _ln(context, m["norm_y"])
        if ctx_pos is not None:
            z = mx.concatenate([z, ctx_pos], axis=-1)
        x = x + self._cross_attn(m, y, z)
        return x + _mlp(_ln(x, m["norm2"]), m)

    def _cross_attn(self, m: dict[str, Any], xq: mx.array, xc: mx.array) -> mx.array:
        """`CrossAttention`: window attention of `[B, H, W, M, .]` queries over `[B, H s, W s, N, .]` keys."""
        b, h, w, mq, _ = xq.shape
        n = xc.shape[-2]
        heads, dim = m["heads"], m["dim"]
        d = dim // heads
        ws, kws = m["ws"], m["kws"]
        q = _lin(xq, m["q"])
        kv = _lin(xc, m["kv"])
        k, v = kv[..., :dim], kv[..., dim:]
        pb, pr = _pad_to(h, w, ws)
        if pb or pr:  # upstream pads all three by the query's amounts: whole windows only without a stride
            if kws != ws:
                msg = "bridgedepth mlx: a strided cross-attention needs whole windows"
                raise ValueError(msg)
            p5 = [(0, 0), (0, pb), (0, pr), (0, 0), (0, 0)]
            q, k, v = mx.pad(q, p5), mx.pad(k, p5), mx.pad(v, p5)
        hp, wp = h + pb, w + pr
        ni, nj = hp // ws[0], wp // ws[1]
        nw = b * ni * nj
        pq, pk = ws[0] * ws[1], kws[0] * kws[1]
        qw = _windows(q, ws[0], ws[1], heads) * m["scale"]
        kw = _windows(k, kws[0], kws[1], heads)
        vw = _windows(v, kws[0], kws[1], heads)
        ke, qe, ve = m["embed"]

        def run(s0: int, s1: int, prev: mx.array | None) -> mx.array:
            qb, kb, vb = qw[s0:s1], kw[s0:s1], vw[s0:s1]
            if prev is not None:
                qb = mx.depends(qb, [prev])
            c = s1 - s0
            s = qb.reshape(c, heads, pq * mq, d) @ kb.reshape(c, heads, pk * n, d).swapaxes(-1, -2)
            s = s.reshape(c, heads, pq, mq, pk, n)
            t1 = mx.einsum("bhpmc,pqhc->bhpmq", qb, ke)
            t2 = mx.einsum("bhqnc,pqhc->bhpqn", kb, qe)
            s = s + t1[..., None] + t2[:, :, :, None, :, :]
            a = mx.softmax(s.reshape(c, heads, pq * mq, pk * n), axis=-1, precise=True)
            o = (a @ vb.reshape(c, heads, pk * n, d)).reshape(c, heads, pq, mq, d)
            return o + mx.einsum("bhpmq,pqhc->bhpmc", a.reshape(c, heads, pq, mq, pk, n).sum(axis=-1), ve)

        o = self._blocks(nw, heads * (pq * mq) * (pk * n) * 4, run)
        o = _unwindows(o, (b, ni, nj), ws[0], ws[1])[:, :h, :w]
        return _lin(o, m["proj"])

    def _align(
        self, a: dict[str, Any], stereo: mx.array, mono: mx.array, pos: mx.array, masks: list[mx.array | None]
    ) -> tuple[mx.array, mx.array]:
        """`Alignment`: the layers' readout, stereo attention and update; the stereo embedding comes back normed."""
        for i, layer in enumerate(a["layers"]):
            stereo = self._cross(layer["readout"], stereo, mono, pos, None)
            at = layer["attn"]
            if "basic" in at:
                stereo = self._basic(stereo, pos, at["basic"])
            stereo = self._swin(stereo, pos, at["swin"], masks[i % 2])
            mono = self._cross(layer["update"], mono, stereo, None, pos)
        return _ln(stereo, a["norm"]), mono

    # sampling -------------------------------------------------------------------------------------------------------

    @staticmethod
    def _warp(f2: mx.array, disp: mx.array) -> mx.array:
        """`f2` `[B, H, W, C]` sampled at `x - disp` (`[B, H, W, N]`), linear, zeros outside: `[B, H, W, N, C]`."""
        b, h, w, c = f2.shape
        n = disp.shape[-1]
        xs = mx.arange(w, dtype=mx.float32).reshape(1, 1, w, 1)
        src = xs - disp
        x0 = mx.floor(src)
        w1 = src - x0
        i0 = x0.astype(mx.int32)
        out = mx.zeros((b, h, w, n, c), dtype=mx.float32)
        last = runtime_scalar(w - 1, mx.int32)
        for i, wt in ((i0, 1.0 - w1), (i0 + 1, w1)):
            ok = (i >= 0) & (i <= last)
            g = mx.take_along_axis(f2, mx.clip(i, 0, last).reshape(b, h, w * n, 1), axis=2)
            t = g.reshape(b, h, w, n, c).astype(mx.float32) * mx.where(ok, wt, 0.0)[..., None]
            out = out + t
        return out.astype(f2.dtype)

    def _embed(self, f1: mx.array, f1gw: mx.array, f2: mx.array, f2gw: mx.array, labels: mx.array) -> mx.array:
        """The label embeddings `[B, H, W, N, 128]`: the features, the warped ones and their group correlations."""
        n = labels.shape[-1]
        b, h, w, _ = f1.shape
        warped = self._warp(mx.concatenate([f2, f2gw], axis=-1), labels)
        wf, wg = warped[..., : f2.shape[-1]], warped[..., f2.shape[-1] :]
        g = GROUPS_GW
        prod = (f1gw.reshape(b, h, w, 1, g, -1) * wg.reshape(b, h, w, n, g, -1)).astype(mx.float32)
        corr = fixed_mean(prod, (-1,))[..., 0]
        x = mx.concatenate(
            [mx.broadcast_to(f1[:, :, :, None], (b, h, w, n, f1.shape[-1])), wf, corr.astype(f1.dtype)], axis=-1
        )
        return _lin(_gelu(_lin(x, self.ffn[0])), self.ffn[1])

    # forward --------------------------------------------------------------------------------------------------------

    def _stereo(self, left: mx.array, right: mx.array, prior: mx.array) -> mx.array:  # noqa: PLR0915 - stages in order
        dt = self.dtype
        im = mx.concatenate([left, right], axis=0).transpose(0, 2, 3, 1)
        im = ((im - self.mean) / self.std if self.convnext else 2.0 * (im / 255.0) - 1.0).astype(dt)
        f8, f4 = self._features(im)
        b, n = 1, self.num_props
        h8, w8 = f8.shape[1:3]
        # proposals
        vol = gwc_volume(f8[:1].astype(mx.float32), f8[1:].astype(mx.float32), self.depth, self.cost_group)
        v, seeds = self._seeds(vol)
        ctx = tap("dpn.proj", _conv(mx.maximum(bl.conv(f8[:1], self.ctx[0]), 0), self.ctx[1]))  # [1, H, W, 64]
        ctx = mx.broadcast_to(ctx[:, :, :, None], (b, h8, w8, n, ctx.shape[-1]))
        geo = tap("dpn.prior_proj", _lin(prior, self.prior_proj))
        geo = geo.reshape(b * h8 * w8, 1, -1)
        geo = mx.broadcast_to(geo, (b * h8 * w8, n, geo.shape[-1]))
        cost = self._sample_cost(v, seeds)
        cf = tap("propagation.corr_encoder", _lin(_gelu(_lin(cost, self.cost_enc[0])), self.cost_enc[1]))
        fseed = seeds.astype(mx.float32)
        enc = _fourier(fseed, 3.14 / 64).astype(cf.dtype)
        x = _lin(mx.concatenate([cf, enc, geo], axis=-1), self.prop_proj)
        x = tap("propagation.proj", x.reshape(b, h8, w8, n, -1))
        for i, layer in enumerate(self.prop_layers):
            x = tap(f"propagation.layers.{i}", self._csw_layer(x, ctx, layer))
        x = _ln(x, self.prop_norm)
        x = tap("dpn.propagation", x)
        labels = mx.maximum(_plain_mlp(x, self.prop_head)[..., 0].astype(mx.float32) + fseed.reshape(b, h8, w8, n), 0)
        tap("dpn[1]", labels.reshape(b * h8 * w8, n))
        # alignment at 1/8
        cat8, gw8 = self._heads(f8)
        pos = _fourier(labels, 3.14 / 64).astype(dt)
        x = self._embed(cat8[:1], gw8[:1], cat8[1:], gw8[1:], labels)
        ws = self.align0["layers"][0]["attn"]["swin"]["ws"]
        sh0 = self.align0["layers"][1]["attn"]["swin"]["shift"]
        pb, pr = _pad_to(h8, w8, ws)
        masks: list[mx.array | None] = [
            mx.array(_self_mask(ws[0] * ws[1], n))[None].astype(dt),
            mx.array(_shift_mask(h8 + pb, w8 + pr, ws, sh0, n)).astype(dt),
        ]
        mono = prior.reshape(b, h8, w8, 1, -1)
        x, mono = self._align(self.align0, x, mono, pos, masks)
        tap("align_0[0]", x[None])
        delta = _plain_mlp(x, self.infer_head).astype(mx.float32)  # [1, h, w, N, 64]
        coarse = mx.maximum(labels[..., None] + delta, 0)
        score = _times(_lin(x, self.score_head), 0.25)
        pick = mx.argmax(score, axis=3, keepdims=True)
        disp = _times(mx.take_along_axis(coarse, pick, axis=3)[:, :, :, 0], 2)  # [1, h, w, 64]: an 8 x 8 cell each
        d = disp.reshape(b, h8, w8, 2, 4, 2, 4).transpose(0, 1, 3, 2, 5, 4, 6).reshape(b, h8 * 2, w8 * 2, 16)
        disp_curr = mx.sort(d, axis=-1)[..., 7]  # the lower median of 16
        # refinement at 1/4
        h4, w4 = h8 * 2, w8 * 2
        cat4, gw4 = self._heads(f4)
        lab = disp_curr.reshape(b, h4, w4, 1)
        x = self._embed(cat4[:1], gw4[:1], cat4[1:], gw4[1:], lab)
        pos = _fourier(lab, 3.14 / 128).astype(dt)
        ws = self.align1["layers"][0]["attn"]["swin"]["ws"]
        sh1 = self.align1["layers"][1]["attn"]["swin"]["shift"]
        pb, pr = _pad_to(h4, w4, ws)
        masks = [None, mx.array(_shift_mask(h4 + pb, w4 + pr, ws, sh1, 1)).astype(dt)]
        x, _ = self._align(self.align1, x, mono, pos, masks)
        tap("align_1[0]", x[None])
        delta = _plain_mlp(x[:, :, :, 0], self.refine_head).astype(mx.float32)  # [1, h4, w4, 16]
        pred = mx.maximum(disp_curr[..., None] + delta, 0)
        pred = pred.reshape(b, h4, w4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(b, h4 * 4, w4 * 4)
        return _times(pred, 4)

    def _mono_prior(self, left: mx.array) -> mx.array:
        """The depth prior `[1, H / 8, W / 8, 128]` of the padded 0-255 image; its transients are freed on return."""
        h, w = left.shape[2:]
        h0, w0 = (h // 8 * 7) // dav2.PATCH, (w // 8 * 7) // dav2.PATCH
        feats = self._vit_c(left, self.table(h0, w0))
        mx.eval(feats)  # the trunk's activations are gone before the head starts
        x, finest = self._mono_c(feats, h0, w0)
        del feats
        mx.eval(x, finest)
        return self._prior(x, finest)

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Disparity `[1, H, W]` (float32) of a padded 0-255 float32 pair `[1, 3, H, W]` (multiples of 16)."""
        return self._stereo_c(left, right, self._mono_prior(left))
