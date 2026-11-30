"""C-Fast-FoundationStereo (TAO / research "ffs" nets) on Apple MLX, hand-written.

The distilled FoundationStereo: no ViT, an EdgeNeXt-small U-Net whose 1/4 map is widened by a 1x1 convolution, a 32
channel gwc + concat volume with full 3x3x3 convolutions, a distilled hourglass (stride-2 stages, then three
up-sampling stages whose last one is a stride-4 patch convolution, a one-layer disparity transformer and a trilinear
x4 up-sampling), a single-output 3x3x3 classifier, one selective GRU at 1/4 resolution and the learned context
up-sampling. Pieces shared with `shared.mlx_foundationstereo` (EdgeNeXt, decoder blocks, gates, reduced
convolutions, GRU, up-sampling); the full-resolution volume stages run in row strips with halos, each evaluated.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx, tuning
from fastforks.kernels.graph_mlx.ops import gwc_volume
from fastforks.shared import mlx_foundationstereo as fs
from fastforks.shared.igev_blocks.mlx_blocks import GeoLookup, deconv, leaky, relu

if TYPE_CHECKING:
    import torch

LAYOUT = "ffs-v3"
F32 = mx.float32
fp32 = fs.fp32
P = fs.P
GROUPS = fs.GROUPS
RADIUS, LEVELS = fs.RADIUS, fs.LEVELS
VOLUME_MB = 60  # MB of a 28-channel volume strip (whole at 512 x 736; row bands above)
STRIP_MB = 64  # the hourglass head and patch strips; 256 held a 2.1 GB peak at 994x1482 (64: 1.5 GB, 3 % faster)
FEAT_RENAMED = ("corr_feature_att.", "cost_agg.", "cnet.")  # modules whose batch norms are `.norm.` (not `.bn.`)


PAD_IN = (  # ragged-input 3x3 convolutions of the update block (a multiple of 16 channels is ~1.5x faster)
    "gru04.conv0",
    "gru04.small.zr",
    "gru04.small.q",
    "gru04.large.zr",
    "gru04.large.q",
    "enc.conv",
    "enc.convc2",
    "head.0",
    "mask.0",
    "spx2.conv",
)


class _Prep:
    """Checkpoint tensors -> the float32 arrays the forward uses (batch norms folded in float64)."""

    def __init__(self, state: dict[str, torch.Tensor]) -> None:
        def key(k: str) -> str:
            return k.replace(".norm.", ".bn.") if k.startswith(FEAT_RENAMED) else k

        self.sd = {key(k): v.double().numpy() for k, v in state.items() if not k.endswith("num_batches_tracked")}
        self.out: dict[str, mx.array] = {}

    def put(self, k: str, v: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def bn(self, k: str) -> tuple[np.ndarray, np.ndarray]:
        sd = self.sd
        s = sd[k + ".weight"] / np.sqrt(sd[k + ".running_var"] + 1e-5)
        return s, sd[k + ".bias"] - sd[k + ".running_mean"] * s

    def conv(self, dst: str, src: str, norm: str | None = None, *, layout: tuple[int, ...] | None = None) -> None:
        sd = self.sd
        w = sd[src + ".weight"]
        b = sd.get(src + ".bias", np.zeros(w.shape[1 if layout == fs.DECONV else 0]))
        if norm is not None and norm + ".running_mean" in sd:  # absent: an instance norm, kept in the forward
            s, t = self.bn(norm)
            w, b = w * s.reshape(-1, *([1] * (w.ndim - 1))), b * s + t
        self.put(dst + ".w", w.transpose(layout or (0, *range(2, w.ndim), 1)))
        self.put(dst + ".b", b)

    def cbn(self, dst: str, src: str) -> None:
        """A `Conv` wrapper: `src.conv` and `src.bn`."""
        self.conv(dst, src + ".conv", src + ".bn")

    def reduced(self, dst: str, src: str) -> None:
        """Conv3dNormActReduced: (1,3,3) and (kd,1,1) as 2-D convolutions."""
        self.conv(dst + ".a", src + ".conv1.0", src + ".conv1.1")
        self.conv(dst + ".b", src + ".conv2.0", src + ".conv2.1")
        self.out[dst + ".a.w"] = self.out[dst + ".a.w"][:, 0]
        self.out[dst + ".b.w"] = self.out[dst + ".b.w"][:, :, 0]

    def deconv3(self, dst: str, src: str) -> None:
        """`Conv` transposed 3-D: `[Cin, Cout, k, k, k]`, the batch norm on Cout."""
        s, t = self.bn(src + ".bn")
        self.put(dst + ".w", self.sd[src + ".conv.weight"] * s.reshape(1, -1, 1, 1, 1))
        self.put(dst + ".b", t)

    def dw(self, dst: str, src: str) -> None:
        self.put(dst + ".w", self.sd[src + ".weight"][:, 0].transpose(1, 2, 0))
        self.put(dst + ".b", self.sd[src + ".bias"])

    def linear(self, dst: str, src: str) -> None:
        self.put(dst + ".w", self.sd[src + ".weight"].T)
        self.put(dst + ".b", self.sd[src + ".bias"])

    def ln(self, dst: str, src: str) -> None:
        self.put(dst + ".w", self.sd[src + ".weight"])
        self.put(dst + ".b", self.sd[src + ".bias"])

    def res3(self, dst: str, src: str) -> None:
        self.conv(dst + ".c1", src + ".conv1", src + ".bn1")
        self.conv(dst + ".c2", src + ".conv2", src + ".bn2")

    def att(self, dst: str, src: str) -> None:
        self.cbn(dst + ".a", src + ".feat_att.0")
        self.conv(dst + ".b", src + ".feat_att.1")


def prepare(state: dict[str, torch.Tensor], max_disp: int) -> dict[str, mx.array]:  # noqa: C901, PLR0912, PLR0915
    """C-FFS checkpoint tensors (EdgeNeXt keys in timm layout) -> the arrays `Engine` uses."""
    q = _Prep(state)
    sd, out = q.sd, q.out
    f = "feature."
    q.conv("edge.stem", f + "stem.0")
    q.ln("edge.stem_ln", f + "stem.1")
    for s in range(4):
        st = f"{f}stages.{s}."
        if s:
            q.ln(f"edge.{s}.down_ln", st + "downsample.0")
            q.conv(f"edge.{s}.down", st + "downsample.1")
        for i in range(fs.EDGE_DEPTHS[s]):
            b, k = f"{st}blocks.{i}.", f"edge.{s}.{i}."
            for n in ("norm", "mlp.fc1", "mlp.fc2"):
                (q.ln if n == "norm" else q.linear)(k + n, b + n)
            q.put(k + "gamma", sd[b + "gamma"])
            if b + "conv_dw.weight" in sd:
                q.dw(k + "dw", b + "conv_dw")
                continue
            for j in range(fs.EDGE_SCALES[s] - 1):
                q.dw(f"{k}convs{j}", f"{b}convs.{j}")
            q.ln(k + "norm_xca", b + "norm_xca")
            q.put(k + "gamma_xca", sd[b + "gamma_xca"])
            q.put(k + "temp", sd[b + "xca.temperature"].reshape(1, -1, 1, 1))
            q.linear(k + "qkv", b + "xca.qkv")
            q.linear(k + "proj", b + "xca.proj")
            if b + "pos_embd.token_projection.weight" in sd:
                q.put(k + "pos.w", sd[b + "pos_embd.token_projection.weight"][:, :, 0, 0].T)
                q.put(k + "pos.b", sd[b + "pos_embd.token_projection.bias"])
    for name in ("deconv32_16", "deconv16_8", "deconv8_4"):
        q.conv(f"dec.{name}.up", f"{f}{name}.conv1.conv", layout=fs.DECONV)
        for i in (1, 2):
            q.conv(f"dec.{name}.c{i}", f"{f}{name}.conv2.conv{i}")
    q.conv("conv4", f + "conv4")
    q.conv("proj", "proj_cmb")
    q.conv("stem2.0", "stem_2.0.conv")
    q.conv("stem2.1", "stem_2.1")

    # volume and hourglass
    q.cbn("vol.0", "corr_feature_att.0")
    q.cbn("vol.1", "corr_feature_att.1")
    q.att("vol.att", "corr_feature_att.2")
    h = "cost_agg."
    q.cbn("hg.c8", h + "feature_att_8.layers.0")
    q.reduced("hg.r8", h + "feature_att_8.layers.1")
    q.att("hg.a8", h + "feature_att_8.layers.2")
    q.cbn("hg.c16", h + "feature_att_16.layers.0")
    q.reduced("hg.r16a", h + "feature_att_16.layers.1")
    q.reduced("hg.r16b", h + "feature_att_16.layers.2")
    q.cbn("hg.c32", h + "conv3.0")
    q.reduced("hg.r32", h + "conv3.1")
    q.att("hg.a32", h + "feature_att_32")
    q.deconv3("hg.u16", h + "post32_to_16.upsample.0")
    q.att("hg.a16", h + "post32_to_16.out.0")
    q.cbn("hg.p16a", h + "post32_to_16.out.1")
    q.reduced("hg.p16r", h + "post32_to_16.out.2")
    q.cbn("hg.p16b", h + "post32_to_16.out.3")
    q.deconv3("hg.u8", h + "post16_to_8.upsample.0")
    q.cbn("hg.p8a", h + "post16_to_8.out.0")
    q.att("hg.a8o", h + "post16_to_8.out.1")
    q.reduced("hg.p8r", h + "post16_to_8.out.2")
    q.deconv3("hg.u4", h + "conv1_up")
    s, t = q.bn(h + "post8_to_4.upsample.0.bn")
    wpatch = sd[h + "post8_to_4.upsample.0.conv.weight"] * s[:, None, None, None, None]  # [O, I, 4, 4, 4]
    q.put("hg.patch.w", wpatch.transpose(0, 2, 3, 4, 1).reshape(wpatch.shape[0], -1).T)  # [(kd, kh, kw, I), O]
    q.put("hg.patch.b", t)
    a, k = h + "post8_to_4.upsample.1.sa.0.", "hg.sa0."
    qq, kk, v = (sd[f"{a}self_attn.{n}_proj.weight"] for n in "qkv")
    q.put(k + "qkv.w", np.concatenate([qq, kk, v]).T)
    q.put(k + "qkv.b", np.concatenate([sd[f"{a}self_attn.{n}_proj.bias"] for n in "qkv"]))
    q.linear(k + "out", a + "self_attn.out_proj")
    q.linear(k + "l1", a + "linear1")
    q.linear(k + "l2", a + "linear2")
    q.ln(k + "n1", a + "norm1")
    q.ln(k + "n2", a + "norm2")
    q.put("pe.table", fs.positions(max_disp // 16, wpatch.shape[0]))
    q.cbn("hg.o0", h + "post8_to_4.out.0")
    q.res3("hg.res", h + "post8_to_4.out.1")
    q.conv("cls", "classifier.0")

    # context, update block, up-sampling
    q.cbn("cnet.0", "cnet.conv04.0")
    q.cbn("cnet.1", "cnet.conv04.1")
    q.put("cam.fc0", sd["cam.fc.0.weight"][:, :, 0, 0].T)
    q.put("cam.fc2", sd["cam.fc.2.weight"][:, :, 0, 0].T)
    sd["sam.samconv.bias"] = np.zeros(1)
    q.conv("sam", "sam.samconv")
    u = "update_block."
    g = "gru04"
    q.conv(f"{g}.conv0", f"{u}{g}.conv0.0")
    q.conv(f"{g}.conv1", f"{u}{g}.conv1.0")
    for size in ("small", "large"):
        src = f"{u}{g}.{size}_gru."
        sd[src + "zr.weight"] = np.concatenate([sd[src + "convz.weight"], sd[src + "convr.weight"]])
        sd[src + "zr.bias"] = np.concatenate([sd[src + "convz.bias"], sd[src + "convr.bias"]])
        q.conv(f"{g}.{size}.zr", src + "zr")
        q.conv(f"{g}.{size}.q", src + "convq")
    for n in ("convc1", "convc2", "convd1", "convd2", "conv"):
        q.conv(f"enc.{n}", f"{u}encoder.{n}")
    q.conv("head.0", u + "disp_head.conv.0")
    for i in (2, 3):
        b = f"{u}disp_head.conv.{i}."
        q.dw(f"head.{i}.dw", b + "dwconv")
        q.linear(f"head.{i}.pw1", b + "pwconv1")
        q.linear(f"head.{i}.pw2", b + "pwconv2")
        q.put(f"head.{i}.gamma", sd[b + "gamma"])
    q.conv("head.4", u + "disp_head.conv.4")
    q.conv("mask.0", u + "mask.0")
    q.conv("mask.2", u + "mask.2")
    q.conv("spx2.up", "spx_2_gru.conv1.conv", layout=fs.DECONV)
    q.conv("spx2.conv", "spx_2_gru.conv2.conv")
    q.conv("spx", "spx_gru.0", layout=fs.DECONV)
    for k in PAD_IN:  # input channels to a multiple of 16: `fs.apply` pads the activation to match
        w = np.array(out[k + ".w"])
        out[k + ".w"] = mx.array(np.pad(w, [(0, 0), (0, 0), (0, 0), (0, -w.shape[-1] % 16)]))
    return out


# ------------------------------------------------------------------------------------------------ blocks
def patch_conv(p: P, x: mx.array) -> mx.array:
    """`post8_to_4.upsample.0`: a full 4x4x4 stride-4 convolution (batch norm folded) as a matmul over patches."""
    b, d, h, w, c = x.shape
    t = x.reshape(b, d // 4, 4, h // 4, 4, w // 4, 4, c).transpose(0, 1, 3, 5, 2, 4, 6, 7)
    return t.reshape(b, d // 4, h // 4, w // 4, 64 * c) @ p["hg.patch.w"] + p["hg.patch.b"]


def _gate(p: P, k: str, cv: mx.array, feat: mx.array) -> mx.array:
    return cv * fs.gate(p, k, feat)


def hourglass_mid(p: P, c1: mx.array, f8: mx.array, f16: mx.array, f32: mx.array) -> mx.array:
    """The hourglass from `feature_att_8`'s first convolution's output to `post16_to_8` (1/8 volume, 56 channels)."""
    conv1 = _gate(p, "hg.a8", fs._reduced(p, "hg.r8", c1), f8)  # noqa: SLF001
    conv2 = fs._reduced(p, "hg.r16b", fs._reduced(p, "hg.r16a", leaky(fs.apply(p, "hg.c16", conv1, stride=2))))  # noqa: SLF001
    c3 = _gate(p, "hg.a32", fs._reduced(p, "hg.r32", leaky(fs.apply(p, "hg.c32", conv2, stride=2))), f32)  # noqa: SLF001
    x = leaky(deconv(c3, (p["hg.u16.w"], p["hg.u16.b"], 2, 1))) + conv2
    x = leaky(fs.apply(p, "hg.p16a", _gate(p, "hg.a16", x, f16)))
    x = leaky(fs.apply(p, "hg.p16b", fs._reduced(p, "hg.p16r", x)))  # noqa: SLF001
    x = leaky(deconv(x, (p["hg.u8.w"], p["hg.u8.b"], 2, 1))) + conv1
    x = _gate(p, "hg.a8o", leaky(fs.apply(p, "hg.p8a", x)), f8)
    return fs._reduced(p, "hg.p8r", x)  # noqa: SLF001


def up_rows(p: P, conv1: mx.array, r0: int, r1: int) -> mx.array:
    """`conv1_up(conv1)` for the full-resolution rows `[r0, r1)` (the 1/8 rows they read only)."""
    h8 = conv1.shape[2]
    a, b = max(0, r0 // 2 - 1), min(h8, (r1 + 1) // 2 + 1)
    return leaky(deconv(conv1[:, :, a:b], (p["hg.u4.w"], p["hg.u4.b"], 2, 1)))[:, :, r0 - 2 * a : r1 - 2 * a]


def tail_rows(p: P, x: mx.array, xp: mx.array, r0: int, r1: int) -> mx.array:
    """`post8_to_4.out(x + up4(xp))` for the rows `[r0, r1)` (halo 3 already included in the range)."""
    h16 = xp.shape[2]
    a, b = max(0, r0 // 4 - 1), min(h16, (r1 - 1) // 4 + 2)
    up = fs._up4(fs._up4(fs._up4(xp[:, :, a:b], 1), 2), 3)[:, :, r0 - 4 * a : r1 - 4 * a]  # noqa: SLF001
    y = leaky(fs.apply(p, "hg.o0", x[:, :, r0:r1] + up))
    return fs.res3(p, "hg.res", y)


def context(p: P, x4: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """`cnet` heads, tanh / relu, `cam` and `sam`: `(net, inp, att)` at 1/4."""
    net = mx.tanh(leaky(fs.apply(p, "cnet.0", x4)))
    inp = relu(leaky(fs.apply(p, "cnet.1", x4)))

    def fc(v: mx.array) -> mx.array:
        return relu(v @ p["cam.fc0"]) @ p["cam.fc2"]

    pooled = inp.astype(F32).mean(axis=(1, 2), keepdims=True).astype(inp.dtype)
    inp = mx.sigmoid(fc(pooled) + fc(inp.max(axis=(1, 2), keepdims=True))) * inp
    att = mx.sigmoid(fs.apply(p, "sam", mx.concatenate([inp.mean(-1, keepdims=True), inp.max(-1, keepdims=True)], -1)))
    return net, inp, att


class Engine:
    """The MLX network of one loaded C-FFS model."""

    def __init__(self, p: P, iters: int, max_disp: int, dtype: str) -> None:
        """`p`: `prepare`'s arrays in the run dtype (`fp32` ones float32)."""
        self.dtype = getattr(mx, dtype)
        self.p = p
        self.iters, self.depth = iters, max_disp // 4
        mx.eval(p)
        wrap = mx.compile if tuning().compile_steps else (lambda f: f)
        self._cnn, self._step = wrap(self.cnn), wrap(self.step)

    def rows(self, w: int, mb: int | None = None) -> int:
        """Rows of a full-resolution volume strip of about `mb` (default `STRIP_MB`) MB."""
        return max(8, (mb or STRIP_MB) * 2**20 // (28 * self.depth * w * self.dtype.size))

    def cnn(self, x: mx.array) -> list[mx.array]:
        """`[x4, x8, x16, x32]` of both images (`[2, 3, H, W]` float32) and the left `stem_2`."""
        p = self.p
        xh = x.transpose(0, 2, 3, 1).astype(self.dtype)
        x4, x8, x16, x32 = fs.edgenext(p, xh)
        x16 = fs._up_in(p, "dec.deconv32_16", x32, x16)  # noqa: SLF001
        x8 = fs._up_in(p, "dec.deconv16_8", x16, x8)  # noqa: SLF001
        x4 = fs._up_in(p, "dec.deconv8_4", x8, x4)  # noqa: SLF001
        return [fs.apply(p, "conv4", x4), x8, x16, x32, fs.stem2(p, xh[:1])]

    def volume(self, fl: mx.array, fr: mx.array) -> mx.array:
        """`corr_feature_att(volume)`: `[1, D, H, W, 28]`, row strip by row strip (halo 2)."""
        p, depth = self.p, self.depth
        gl, gr = fs.gnorm(fl), fs.gnorm(fr)
        cpg = fl.shape[-1] // GROUPS  # `gwc_volume` averages over a group's channels, upstream sums
        left, right = fs.apply(p, "proj", fl), fs.apply(p, "proj", fr)
        h, w = fl.shape[1:3]
        g = fs.gate(p, "vol.att", fl)
        outs = []
        for h0, h1 in fs.strips(h, self.rows(w, VOLUME_MB), even=True):
            a, b = max(0, h0 - 2), min(h, h1 + 2)
            gwc = (gwc_volume(gl[:, a:b], gr[:, a:b], depth, GROUPS) * cpg).astype(left.dtype)
            rp = mx.pad(right[:, a:b], [(0, 0), (0, 0), (depth - 1, 0), (0, 0)])
            shifted = mx.stack([rp[:, :, depth - 1 - d : depth - 1 - d + w] for d in range(depth)], axis=1)
            lf = mx.broadcast_to(left[:, None, a:b], shifted.shape)
            v = mx.concatenate([gwc, lf, shifted], axis=-1)
            v = leaky(fs.apply(p, "vol.1", leaky(fs.apply(p, "vol.0", v))))[:, :, h0 - a : h1 - a]
            v = v * g[:, :, h0:h1]
            mx.eval(v)
            outs.append(v)
        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def hourglass(self, x: mx.array, fl: list[mx.array]) -> mx.array:
        """The distilled hourglass: full-resolution head and tail in row strips."""
        p = self.p
        _, _, h, w, _ = x.shape
        rows = self.rows(w)
        c1 = []
        for o0, o1 in fs.strips(h // 2, max(4, rows // 2)):
            a, b = max(0, 2 * o0 - 2), min(h, 2 * o1 + 2)
            y = leaky(fs.apply(p, "hg.c8", x[:, :, a:b], stride=2))[:, :, o0 - a // 2 : o1 - a // 2]
            mx.eval(y)
            c1.append(y)
        c1 = mx.concatenate(c1, axis=2) if len(c1) > 1 else c1[0]
        conv1 = hourglass_mid(p, c1, fl[1], fl[2], fl[3])
        del c1
        mx.eval(conv1)
        xp = []
        for r0, r1 in fs.strips(h, max(4, rows // 4 * 4)):  # `conv1_up` rows -> patches (multiples of 4 rows)
            y = patch_conv(p, up_rows(p, conv1, r0, r1))
            mx.eval(y)
            xp.append(y)
        xp = mx.concatenate(xp, axis=2) if len(xp) > 1 else xp[0]
        xp = fs.transformer(p, xp, layers=1)
        mx.eval(xp)
        outs = []
        for h0, h1 in fs.strips(h, self.rows(w, VOLUME_MB), even=True):
            r0, r1 = max(0, h0 - 3), min(h, h1 + 3)
            y = tail_rows(p, x, xp, r0, r1)[:, :, h0 - r0 : h1 - r0]
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]

    def init_disp(self, comb: mx.array) -> mx.array:
        """`classifier` + softmax + regression in row strips (halo 1): float32 `[1, H, W, 1]`."""
        _, _, h, w, _ = comb.shape
        outs = []
        for h0, h1 in fs.strips(h, self.rows(w, VOLUME_MB), even=True):
            a, b = max(0, h0 - 1), min(h, h1 + 1)
            c = fs.logits(self.p, comb[:, :, a:b], "cls")
            prob = mx.softmax(c, axis=1)
            dv = mx.arange(c.shape[1], dtype=F32).reshape(1, -1, 1, 1)
            y = (prob * dv).sum(axis=1)[..., None][:, h0 - a : h1 - a]
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=1) if len(outs) > 1 else outs[0]

    def step(
        self, net: mx.array, inp: mx.array, att: mx.array, disp: mx.array, state: list[mx.array]
    ) -> list[mx.array]:
        """One GRU iteration: `[net, disp]`."""
        p = self.p
        d = disp.astype(net.dtype)
        corr = GeoLookup.lookup(disp, state).astype(net.dtype)
        cor = relu(fs.apply(p, "enc.convc2", relu(fs.apply(p, "enc.convc1", corr))))
        dsp = relu(fs.apply(p, "enc.convd2", relu(fs.apply(p, "enc.convd1", d))))
        out = relu(fs.apply(p, "enc.conv", mx.concatenate([cor, dsp], axis=-1)))
        n0 = fs._sel_gru(p, "gru04", att, net, mx.concatenate([inp, out, d], axis=-1))  # noqa: SLF001
        y = relu(fs.apply(p, "head.0", n0))
        y = fs._edge_conv(p, "head.3", fs._edge_conv(p, "head.2", y))  # noqa: SLF001
        return [n0, disp + fs.apply(p, "head.4", y).astype(F32)]

    def pair(self, left: mx.array, right: mx.array) -> mx.array:
        """`[1, 3, H, W]` float32 (ImageNet-normalised) images -> float32 `[1, H, W]` disparity."""
        p, dt = self.p, self.dtype
        x = mx.concatenate([left, right])
        *fs_, s2 = self._cnn(x)
        mx.eval(fs_, s2)
        fl, fr = [f[:1] for f in fs_], [f[1:] for f in fs_]
        comb = self.hourglass(self.volume(fl[0], fr[0]), fl)
        disp = self.init_disp(comb)
        net, inp, att = context(p, fl[0])
        mx.eval(net, inp, att, disp)
        f1 = fs._normalize(fl[0], -1).astype(dt)  # noqa: SLF001
        f2 = fs._normalize(fr[0], -1).astype(dt)  # noqa: SLF001
        state = GeoLookup(f1, f2, comb, LEVELS, RADIUS, dt, geo_dtype=dt).state()
        del comb, fs_, fl, fr, f1, f2
        mx.eval(state)
        for i, a in enumerate(state):  # `linear_sample` would copy the strided pyramids every step
            state[i] = mx.contiguous(a)
            del a
            mx.eval(state[i])
        for _ in range(self.iters):
            net, disp = self._step(net, inp, att, disp, state)
            mx.eval(net, disp)
        return fs.upsample(p, disp, net, s2)

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Batches of `[B, 3, H, W]` float32 images -> float32 `[B, H, W]` disparities, pair by pair."""
        outs = []
        for i in range(left.shape[0]):
            d = self.pair(left[i : i + 1], right[i : i + 1])
            mx.eval(d)
            outs.append(d)
        return mx.concatenate(outs) if len(outs) > 1 else outs[0]
