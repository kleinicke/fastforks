"""ViTMatte runners: weights -> network and the portable / kernels forward passes.

Inference as the transformers `VitMatteImageProcessor` + `VitMatteForImageMatting`: the image normalised to [-1, 1],
the trimap in [0, 1] as a 4th channel, both zero-padded bottom-right to a multiple of 32; the network's alpha is
cropped back to the image (no resize).

`portable`: the backbone runs channels-last (`[B, H, W, C]` throughout, as upstream's blocks do inside) with the
attention's decomposed relative-position bias folded into an augmented dot product (`q' = [q * scale, rel_h, rel_w]`,
`k' = [k, onehot(kh), onehot(kw)]`, padded to a multiple of 8; `v` zero-padded to the same head dim) so SDPA (flash)
never materialises the N x N matrix (8160 tokens at 1080p); without flash (Windows) the blocks run SDPA with a
chunked dense bias mask instead (`shared.sam_attention`: faster than cuDNN or the efficient backend there); the residual
blocks' channel LayerNorms through `F.layer_norm` (float32 statistics in float16). Interpolated position embeddings
and relative tables are cached per token grid. The decoder is upstream's modules. fp32 or fp16 weights and activations.

`kernels`: fp16; the backbone's GEMMs on `dpt_fused` (fused bias / GELU / residual epilogues, fp16 accumulation; the
patch embedding with fp32 accumulation) and its 3 x 3 convs as NHWC implicit GEMMs; the decoder's conv + BatchNorm +
ReLU as one cuDNN fp16-accumulate conv with an fp32 affine epilogue each (`shared.cnn_kernels`).
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, ClassVar, cast

import torch
import torch.nn.functional as F

from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.mps import fence
from fastforks.kernels import cudnn_hacc, flash_hacc, torch_ln
from fastforks.kernels.dpt_fused import ACT_GELU
from fastforks.kernels.dpt_fused import load as load_dpt_fused
from fastforks.matting._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap, sam_attention
from fastforks.shared.cnn_kernels import ACT, CL, bn_affine, conv_ep, prepare_convs
from fastforks.shared.cnn_kernels import load as load_cnn
from fastforks.shared.cuda_graphs import SmallShapeGraphs

from .net.vitmatte import Config, VitMatteForImageMatting, get_rel_pos, matte_in_strips
from .params import Params

if TYPE_CHECKING:
    from fastforks._core.cards import Io
    from fastforks.kernels.dpt_fused import DptFused
    from fastforks.matting._runner import Context

_PAD = 32  # fixed: the processor's `size_divisibility`
_DIRECT_PACK_ROWS = 4096  # fixed: use one packed allocation in large global attention blocks
Rel = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _skeleton(p: Params) -> VitMatteForImageMatting:
    """The network of `p` without weights."""
    return VitMatteForImageMatting(Config(hidden_size=p.hidden_size, num_attention_heads=p.num_heads))


def _cpu_net(ctx: Context) -> VitMatteForImageMatting:
    net = _skeleton(ctx.params)
    sd = {k: v for k, v in ctx.state_dict().items() if not k.endswith("num_batches_tracked")}
    net.load_state_dict(sd)
    return net.eval()


def pixel_values(image: torch.Tensor, trimap: torch.Tensor, io: Io) -> torch.Tensor:
    """`[B, 3, H, W]` RGB and `[B, 1, H, W]` trimap in `[0, 1]` -> the padded `[B, 4, H', W']` network input."""
    x = torch.cat([scale(image, io), trimap], 1)
    h, w = x.shape[-2:]
    return F.pad(x, (0, -w % _PAD, 0, -h % _PAD))


# ------------------------------------------------------------------------------------------- augmented attention
def _onehot_keys(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """`[h * w, h + w]`: row `(kh, kw)` has a 1 in column `kh` and in column `h + kw`."""
    eye_h = torch.eye(h, device=device, dtype=dtype)
    eye_w = torch.eye(w, device=device, dtype=dtype)
    return torch.cat([eye_h.repeat_interleave(w, 0), eye_w.repeat(h, 1)], 1)


def _augmented(
    qkv: torch.Tensor, nh: int, rel: Rel, hw: tuple[int, int], *, direct_pack: bool = False
) -> tuple[torch.Tensor, ...]:
    """Packed qkv `[B, N, 3C]` -> SDPA operands `q', k', v'` `[B, heads, N, Dp]` (to run with `scale=1`)."""
    rh, rw, onehot = rel
    b, n, c3 = qkv.shape
    d = c3 // 3 // nh
    h, w = hw
    q, k, v = qkv.view(b, n, 3, nh, d).unbind(2)
    r_q = q.reshape(b, h, w, nh, d)
    rel_h = torch.einsum("bhwnc,hkc->bnhwk", r_q, rh).reshape(b, nh, n, h)
    rel_w = torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, nh, n, w)
    pad = -(d + h + w) % 8
    qt = q.transpose(1, 2)
    key_pos = onehot.expand(b, nh, n, h + w)
    if direct_pack:
        # A stride-zero suffix gives cat its final width without another full q/k copy.
        zeros = qkv.new_zeros((pad,)).expand(b, nh, n, pad)
        qa = torch.cat((qt * d**-0.5, rel_h, rel_w, zeros), -1)
        del rel_h, rel_w
        ka = torch.cat((k.transpose(1, 2), key_pos, zeros), -1)
    else:
        # Zero columns by padding: the MLX twin folds and keeps its constants resident.
        qa = F.pad(torch.cat([qt * d**-0.5, rel_h, rel_w], -1), (0, pad))
        ka = F.pad(torch.cat([k.transpose(1, 2), key_pos], -1), (0, pad))
    va = F.pad(v.transpose(1, 2), (0, h + w + pad))
    return qa, ka, va


# Dispatch thresholds: below them (the admitted 320x480 graph, bit-exact receipt) the SDPA route stays. Global blocks
# count their tokens, windowed blocks all rows (1080p: 45 windows of 196 tokens, vitmatte-b 82.8 -> 75.7 ms).
_RP_MIN_TOKENS = 1024  # fixed: dispatch threshold, not architecture
_RP_WINDOW_ROWS = 2048  # fixed: dispatch threshold, not architecture


def _attend_rp(qkv: torch.Tensor, heads: int, rel: Rel, hw: tuple[int, int]) -> torch.Tensor | None:
    """Global attention on `flash_hacc.attention_rp` (the relative-position terms added in the kernel, head dim 64)."""
    b, n, c3 = qkv.shape
    d, (h, w) = c3 // 3 // heads, hw
    if not qkv.is_cuda or d != flash_hacc.HEAD_DIM or w % 2 or torch.is_grad_enabled():
        return None
    rh, rw, _ = rel
    q, k, v = (t.transpose(1, 2) for t in qkv.view(b, n, 3, heads, d).unbind(2))
    r_q = q.transpose(1, 2).reshape(b, h, w, heads, d)
    rel_h = torch.einsum("bhwnc,hkc->bnhwk", r_q, rh).reshape(b, heads, n, h)
    rel_w = torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, heads, n, w)
    try:
        # fp16 scores: the LayerNorm'd ViT keeps |q.k| <= 165 at 1080p (vs SD2.1's 3e5); fp32 scores cost +3 %
        o = flash_hacc.attention_rp(q, k, v, rel_h, rel_w, w, fp16_scores=True)
    except ValueError:  # an operand the kernel does not take (dtype, alignment): the SDPA route
        return None
    return o.transpose(1, 2).reshape(b, n, c3 // 3)


def _attend(  # noqa: PLR0913
    qkv: torch.Tensor, heads: int, rel: Rel, hw: tuple[int, int], *, direct_pack: bool = False, rp: bool = False
) -> torch.Tensor:
    """Attention of packed qkv `[B, N, 3C]` -> `[B, N, C]` (before the output projection)."""
    b, n, c3 = qkv.shape
    if rp and (o := _attend_rp(qkv, heads, rel, hw)) is not None:
        return o
    if sam_attention.use_biased(qkv, c3 // 3 // heads, hw):  # no flash: SDPA with a dense bias mask
        o = sam_attention.biased(qkv, heads, rel, hw)
    else:
        qa, ka, va = _augmented(qkv, heads, rel, hw, direct_pack=direct_pack)
        o = F.scaled_dot_product_attention(qa, ka, va, scale=1.0)[..., : c3 // 3 // heads]
    return o.transpose(1, 2).reshape(b, n, c3 // 3)


def _partition(x: torch.Tensor, ws: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """`[B, H, W, C]` -> zero-padded `[B * windows, ws, ws, C]` and the padded size (upstream `window_partition`)."""
    b, h, w, c = x.shape
    ph, pw = -h % ws, -w % ws
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, c)
    return x, (hp, wp)


def _unpartition(x: torch.Tensor, ws: int, pad_hw: tuple[int, int], hw: tuple[int, int]) -> torch.Tensor:
    """Inverse of `_partition` (upstream `window_unpartition`)."""
    (hp, wp), (h, w) = pad_hw, hw
    b = x.shape[0] // (hp * wp // ws // ws)
    x = x.view(b, hp // ws, wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, :h, :w] if (hp > h or wp > w) else x


class _Geometry:
    """Per token grid: the interpolated position embedding and every layer's relative tables (cached)."""

    def __init__(self, net: VitMatteForImageMatting, dtype: torch.dtype, device: torch.device) -> None:
        self.net, self.dtype, self.device = net, dtype, device
        self.cache: dict[tuple[int, int], tuple[torch.Tensor, list[Rel]]] = {}

    def __call__(self, h: int, w: int) -> tuple[torch.Tensor, list[Rel]]:
        found = self.cache.get((h, w))
        if found is None:
            found = self._build(h, w)
            if type(found[0]) is torch.Tensor:  # not a traced one (an MLX export's fake tensor)
                self.cache[h, w] = found
        return found

    @torch.compiler.disable  # torch.compile cannot trace inference_mode(False)
    def _build(self, h: int, w: int) -> tuple[torch.Tensor, list[Rel]]:
        # Cache regular tensors even when the first call runs in inference mode;
        # later traced or autograd-enabled calls may need to save them.
        with torch.inference_mode(False), torch.no_grad():
            emb = self.net.backbone.embeddings
            pos = emb.get_absolute_positions(emb.position_embeddings.float(), True, h, w)  # noqa: FBT003
            onehot: dict[tuple[int, int], torch.Tensor] = {}
            rel = [self._rel(layer, h, w, onehot) for layer in self.net.backbone.encoder.layer]
            return to_run_dtype(pos.to(self.device), self.dtype).contiguous(), rel  # float32 in the MLX twin

    def _rel(self, layer: Any, h: int, w: int, onehot: dict[tuple[int, int], torch.Tensor]) -> Rel:  # noqa: ANN401 - upstream VitDetLayer
        a, ws = layer.attention, int(layer.window_size)
        sh, sw = (ws, ws) if ws else (h, w)
        rh = to_run_dtype(get_rel_pos(sh, sh, a.rel_pos_h.float()).to(self.device), self.dtype)
        rw = to_run_dtype(get_rel_pos(sw, sw, a.rel_pos_w.float()).to(self.device), self.dtype)
        if (sh, sw) not in onehot:
            onehot[sh, sw] = to_run_dtype(_onehot_keys(sh, sw, self.device, self.dtype), self.dtype)
        return rh, rw, onehot[sh, sw]


# ------------------------------------------------------------------------------------------------ runners
class _Matting(Runner):
    """Pad, network (image + trimap), crop."""

    Params = Params
    trimap: ClassVar = "required"
    net: VitMatteForImageMatting
    dtype: torch.dtype

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB and its `[B, 1, H, W]` trimap in `[0, 1]`."""
        if trimap is None:  # trimap = "required": the task checks it before
            msg = "ViTMatte needs a trimap"
            raise RuntimeError(msg)
        h, w = image.shape[-2:]
        return {"alpha": self._net(pixel_values(image, trimap, self.ctx.io))[:, 0, :h, :w].float()}

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: image `[B, 3, H, W]`, trimap `[B, 1, H, W]` -> `[B, H, W]`."""
        return Forward(self.net, lambda _net, image, trimap: self(image, trimap)["alpha"])


class Portable(_Matting):
    """Channels-last backbone with augmented-SDPA attention, upstream decoder; float32 or float16."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _cpu_net(ctx).to(ctx.device, self.dtype)
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (1080p b 152.5 -> 145.2 ms, peak 1103 -> 742 MB RTX 5060 Ti, Windows); float32 stays NCHW
            self.net.to(memory_format=torch.channels_last)
        self.geometry = _Geometry(self.net, self.dtype, ctx.device)

    def _block(self, layer: Any, x: torch.Tensor, rel: Rel) -> torch.Tensor:  # noqa: ANN401 - upstream VitDetLayer
        a, ws = layer.attention, int(layer.window_size)
        y = layer.norm1(x)
        if ws:
            hw = (y.shape[1], y.shape[2])
            y, pad_hw = _partition(y, ws)
            n = y.shape[0]
            y = a.proj(_attend(a.qkv(y.view(n, ws * ws, -1)), a.num_heads, rel, (ws, ws)))
            y = _unpartition(y.view(n, ws, ws, -1), ws, pad_hw, hw)
        else:
            b, h, w, c = y.shape
            y = a.proj(_attend(a.qkv(y.view(b, h * w, c)), a.num_heads, rel, (h, w))).view(b, h, w, c)
        x = x + y
        x = x + layer.mlp(layer.norm2(x))
        if layer.use_residual_block:  # conv1x1, LN, GELU, conv3x3, LN, GELU, conv1x1, LN; channels-last
            r = layer.residual
            y = F.linear(x, r.conv1.weight.flatten(1))
            y = F.gelu(F.layer_norm(y, (y.shape[-1],), r.norm1.weight, r.norm1.bias, r.norm1.eps))
            y = r.conv2(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            y = F.gelu(F.layer_norm(y, (y.shape[-1],), r.norm2.weight, r.norm2.bias, r.norm2.eps))
            y = F.linear(y, r.conv3.weight.flatten(1))
            x = x + F.layer_norm(y, (y.shape[-1],), r.norm3.weight, r.norm3.bias, r.norm3.eps)
        return x

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.dtype)
        emb = self.net.backbone.embeddings
        h = emb.projection(x).permute(0, 2, 3, 1)
        pos, rel = self.geometry(h.shape[1], h.shape[2])
        h = h + pos
        for layer, r in zip(self.net.backbone.encoder.layer, rel, strict=True):
            h = self._block(layer, h, r)
        return self.net.decoder(fence(h).permute(0, 3, 1, 2), x)


def _half(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.detach().half().contiguous().to(device)


class _FusedLayer:
    """One backbone layer's fp16 weights in the `dpt_fused` layouts."""

    def __init__(self, layer: Any, device: torch.device) -> None:  # noqa: ANN401 - upstream VitDetLayer
        a = layer.attention
        self.ws, self.heads = int(layer.window_size), int(a.num_heads)
        self.n1 = (_half(layer.norm1.weight, device), _half(layer.norm1.bias, device), float(layer.norm1.eps))
        self.n2 = (_half(layer.norm2.weight, device), _half(layer.norm2.bias, device), float(layer.norm2.eps))
        self.qkv = (_half(a.qkv.weight, device), _half(a.qkv.bias, device))
        self.proj = (_half(a.proj.weight, device), _half(a.proj.bias, device))
        self.fc1 = (_half(layer.mlp.fc1.weight, device), _half(layer.mlp.fc1.bias, device))
        self.fc2 = (_half(layer.mlp.fc2.weight, device), _half(layer.mlp.fc2.bias, device))
        self.res = None
        if layer.use_residual_block:
            r = layer.residual
            norms = [
                (_half(n.weight, device), _half(n.bias, device), float(n.eps)) for n in (r.norm1, r.norm2, r.norm3)
            ]
            self.res = (
                _half(r.conv1.weight.flatten(1), device),
                _half(r.conv2.weight.permute(0, 2, 3, 1), device),  # [K, R, S, C]
                _half(r.conv3.weight.flatten(1), device),
                norms,
            )


class Kernels(_Matting):
    """fp16: backbone on `dpt_fused` GEMMs / convs with SDPA (flash) attention, decoder on fused cuDNN convs."""

    _SMALL_WIDTH = 384  # fixed: ViTMatte-S backbone width
    _GRAPH_PIXELS_SMALL = 512 * 768  # fixed: padded work limit where the smaller backbone benefits
    _GRAPH_PIXELS_BASE = 320 * 480  # fixed: the larger backbone saturates the GPU sooner

    def __init__(self, ctx: Context) -> None:
        """Convert the backbone (on the CPU) and the decoder (on the device)."""
        super().__init__(ctx)
        dev = ctx.device
        net = _cpu_net(ctx)
        self.k: DptFused = load_dpt_fused(dev)
        self.ln = torch_ln.norm if "torch_ln" in ctx.card.kernel_libs_on(dev) else torch_ln.reference
        load_cnn(dev)
        emb = net.backbone.embeddings
        conv = emb.projection
        self.ps = int(conv.kernel_size[0])
        self.patch = (_half(conv.weight.flatten(1), dev), _half(cast("torch.Tensor", conv.bias), dev))
        self.layers = [_FusedLayer(layer, dev) for layer in net.backbone.encoder.layer]
        self.dtype = torch.float16
        self.geometry = _Geometry(net, self.dtype, dev)  # position embedding, relative tables: from the CPU weights
        self.net = net  # the backbone's weights stay on the CPU (fp16 copies above); the decoder runs on the device
        dec = net.decoder.to(dev)
        self.convs: list[Any] = [*dec.convstream.convs, *(f.conv for f in dec.fusion_blocks)]
        self.affine = [bn_affine(c.batch_norm) for c in self.convs]
        head = dec.matting_head.matting_convs
        self.head_affine = bn_affine(head[1], head[0])
        prepare_convs(dec)  # fp16, channels-last; the >= 128-channel convs on the CUTLASS fused kernel
        small = ctx.params.hidden_size == self._SMALL_WIDTH
        # ViTMatte-S has a lower reserved peak with its patch input held by the native allocator.
        self._release_patch_inputs = not small or torch.cuda.get_allocator_backend() != "native"
        cap = self._GRAPH_PIXELS_SMALL if small else self._GRAPH_PIXELS_BASE
        self._graphs = SmallShapeGraphs(
            self._matte,
            pixels=cap,
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
            size=self._graph_pixels,
            one_shape=True,
            # Linux native uses the geometry and convolution plans prepared by the preceding eager requests.
            capture_warmup=sys.platform != "linux" or cudnn_hacc.BUILD_AFTER > 0,
        )

    def _graph_pixels(self, image: torch.Tensor, _trimap: torch.Tensor) -> int:
        b, _, h, w = image.shape
        return b * (h + (-h % _PAD)) * (w + (-w % _PAD))

    def _matte(self, image: torch.Tensor, trimap: torch.Tensor) -> torch.Tensor:
        return super().__call__(image, trimap)["alpha"]

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Alpha of the image and its trimap."""
        if trimap is None or torch.compiler.is_compiling() or torch.jit.is_tracing():
            return super().__call__(image, trimap)
        return {"alpha": self._graphs(image, trimap)}

    def _attention(self, b: _FusedLayer, x: torch.Tensor, rel: Rel) -> torch.Tensor:
        """`[B, h, w, C]` (normed, partitioned) -> attention output before proj, rows `[B * h * w, C]`."""
        bw, h, w, c = x.shape
        qkv = self.k.gemm(x.reshape(-1, c), *b.qkv).view(bw, h * w, 3 * c)
        direct_pack = not b.ws and bw * h * w >= _DIRECT_PACK_ROWS
        rp = bw * h * w >= _RP_WINDOW_ROWS if b.ws else h * w >= _RP_MIN_TOKENS
        return _attend(qkv, b.heads, rel, (h, w), direct_pack=direct_pack, rp=rp).reshape(-1, c)

    def _layer(self, b: _FusedLayer, x: torch.Tensor, rel: Rel) -> torch.Tensor:
        k = self.k
        bs, th, tw, c = x.shape
        y = self.ln(x, *b.n1)
        if b.ws:
            y, pad_hw = _partition(y, b.ws)
            o = k.gemm(self._attention(b, y, rel), *b.proj).view(-1, b.ws, b.ws, c)
            x = x + _unpartition(o, b.ws, pad_hw, (th, tw))
            del o
            rows = x.view(-1, c)
        else:
            rows = k.gemm(self._attention(b, y, rel), *b.proj, res=x.view(-1, c))
        del y
        hid = k.gemm(self.ln(rows, *b.n2), *b.fc1, act=ACT_GELU)
        rows = k.gemm(hid, *b.fc2, res=rows, out=rows)
        del hid
        if b.res is not None:
            w1, w2, w3, (n1, n2, n3) = b.res
            y = F.gelu(self.ln(k.gemm(rows, w1), *n1))
            y = k.conv(y.view(bs, th, tw, -1).contiguous(), w2, padding=1)
            y = F.gelu(self.ln(y, *n2)).view(-1, w2.shape[0])
            y = self.ln(k.gemm(y, w3), *n3)
            rows = rows.add_(y)
        return rows.view(bs, th, tw, c)

    def _decoder(self, feats: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        relu = ACT["relu"]
        n = len(self.net.decoder.convstream.convs)
        details = [x]
        for conv, (s, t) in zip(self.convs[:n], self.affine[:n], strict=True):
            details.append(conv_ep(conv.conv, details[-1], s, t, relu))

        def fuse(
            y: torch.Tensor, detail: torch.Tensor, conv: torch.nn.Conv2d, scale: torch.Tensor, shift: torch.Tensor
        ) -> torch.Tensor:
            up = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False)
            merged = torch.cat([detail, up], 1).contiguous(memory_format=CL)
            del up
            return conv_ep(conv, merged, scale, shift, relu)

        y = feats
        stages = list(zip(self.convs[n:], self.affine[n:], strict=True))
        for conv, (s, t) in stages[:-1]:
            y = fuse(y, details.pop(), conv.conv, s, t)
        conv, (s, t) = stages[-1]
        head = self.net.decoder.matting_head.matting_convs

        def matte(y: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
            y = fuse(y, pixels, conv.conv, s, t)
            y = conv_ep(head[0], y, *self.head_affine, relu)
            return conv_ep(head[3], y).float().sigmoid()

        return matte_in_strips(y, details.pop(), matte)

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        k, ps = self.k, self.ps
        b, cin, hh, ww = x.shape
        th, tw = hh // ps, ww // ps
        x = x.half()
        p = x.view(b, cin, th, ps, tw, ps).permute(0, 2, 4, 1, 3, 5).reshape(b * th * tw, cin * ps * ps)
        pos, rel = self.geometry(th, tw)
        h = k.gemm(p, *self.patch, acc32=True).view(b, th, tw, -1).add_(pos)
        if self._release_patch_inputs:
            del p
        for layer, r in zip(self.layers, rel, strict=True):
            h = self._layer(layer, h, r)
        return self._decoder(h.permute(0, 3, 1, 2), x.contiguous(memory_format=CL))

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        self._graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_net",))}
