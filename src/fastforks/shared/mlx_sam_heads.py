"""Segment Anything's prompt encoder, two-way mask decoder and mask postprocessing in MLX (no PyTorch in a call).

For the families that put an image encoder under SAM's prompt side (`mobile_sam`, `sam`, `sam_hq`): the builders read
the upstream modules' weights through `arr` / `derived` (`fastforks.shared.mlx_port`: a load replays them from the
conversion cache, no checkpoint and no PyTorch network on a hit), the calls take and return MLX arrays. Everything here
is float32 (a few tokens, and the upscaling of one 256 x 256 map per mask). The decoder's float32 island, ablated with
the whole decoder in float16 (weights and activations) behind a float32 encoder, MobileSAM at 251 x 333, 15 prompt
kinds: pred_masks mean |diff| 1.7e-4 to 2.8e-3 of the largest magnitude (max up to 2.0e-2), iou up to 3.6e-3, against
0.00074 for the whole float16 pipeline's golden (bound 0.0081); the iou scores rank the multimask outputs. Kept float32
it costs about 12 MB of resident weights (4 M parameters).

- `MlxPrompts` is `PromptEncoder`: the point and box encodings are computed on the host in numpy (a few tokens), a mask
  prompt by its two strided convolutions on MLX.
- `MlxDecoder` is `MaskDecoder` (the two-way transformer, the upscaling, the hypernetworks, the IoU head), and with
  `sam_hq`'s `MaskDecoderHQ` its high-quality token and mask features. Only the hypernetwork rows of the masks asked
  for (the three multimask outputs, or the single one) meet the upscaled map: one product per output, not four.
- `postprocess` is `Sam.postprocess_masks`: two bilinear resizes with a crop between them, folded into one matrix
  product per axis (the matrices are computed in float64 once per size).
- `Twins` keeps the MLX arrays behind the float32 arrays a runner hands the core, so a prompt call finds the image
  embedding again without copying it back to MLX.
"""

# ruff: noqa: ANN401 - the upstream torch modules

from __future__ import annotations

import math
from collections import deque
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.arrays import to_numpy
from fastforks._core.mlx import attention, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_port
from fastforks.shared.mlx_skeleton import class_name
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

__all__ = [
    "MlxDecoder",
    "MlxPrompts",
    "Twins",
    "arr",
    "derived",
    "layer_norm",
    "linear",
    "postprocess",
    "preprocess_shape",
    "resize_matrix",
]

F32 = mx.float32


class _Shaped:
    """Stands in for a tensor of `shape` whose values nobody reads (`derived`)."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


def _numpy(t: torch.Tensor) -> np.ndarray:
    """`t` as a host array: float32 for a floating tensor of at most 32 bits (exact, no float64 pass), else float64."""
    t = t.detach()
    narrow = t.is_floating_point() and t.element_size() <= 4  # noqa: PLR2004 - bytes
    return (t.float() if narrow else t.double()).cpu().numpy()


def arr(t: torch.Tensor | np.ndarray, dtype: mx.Dtype = F32) -> mx.array:
    """A weight as an evaluated MLX array of `dtype` (`mlx_port.tensor`: the cached one when a load replays)."""

    def convert() -> mx.array:
        v = t if isinstance(t, np.ndarray) else _numpy(t)
        a = mx.array(np.ascontiguousarray(v, dtype=np.float32)).astype(dtype)
        mx.eval(a)
        return a

    return mlx_port.tensor(t, dtype, convert)


def derived(shape: tuple[int, ...], make: Callable[[], np.ndarray], dtype: mx.Dtype = F32) -> mx.array:
    """An array computed from weights' values (`make()`, numpy), cached like a weight.

    A replay reads the cached array and never calls `make` (the skeleton's weights have no values): everything that
    depends on a weight's values (a fold, a gather, a table) goes through here, in the order the builder takes it.
    """

    def convert() -> mx.array:
        a = mx.array(np.ascontiguousarray(make(), dtype=np.float32)).astype(dtype)
        mx.eval(a)
        return a

    return mlx_port.tensor(_Shaped(shape), dtype, convert)


def linear(layer: Any, dtype: mx.Dtype = F32) -> Callable[[mx.array], mx.array]:
    """`torch.nn.Linear` as one `addmm`."""
    w, b = arr(layer.weight.T, dtype), arr(layer.bias, dtype)
    return lambda x: mx.addmm(b, x, w)


def layer_norm(norm: Any, dtype: mx.Dtype = F32) -> Callable[[mx.array], mx.array]:
    """A `LayerNorm` (or SAM's `LayerNorm2d`, channels last here) over the last axis."""
    g, b, eps = arr(norm.weight, dtype), arr(norm.bias, dtype), float(norm.eps)
    return lambda x: auto_layer_norm(x, g, b, eps)


def _is(module: Any, name: str) -> bool:
    """`module` is a `torch.nn` class called `name` (by name: this file does not import PyTorch)."""
    return class_name(module) == name


def _mlp(mlp: Any) -> Callable[[mx.array], mx.array]:
    """SAM's `MLP` (ReLU between the layers)."""
    if mlp.sigmoid_output:
        msg = "SAM on MLX: an MLP with a sigmoid output is not written"
        raise NotImplementedError(msg)
    layers = [linear(layer) for layer in mlp.layers]

    def run(x: mx.array) -> mx.array:
        for layer in layers[:-1]:
            x = mx.maximum(layer(x), 0)
        return layers[-1](x)

    return run


def _attention(attn: Any) -> Callable[[mx.array, mx.array, mx.array], mx.array]:
    """SAM's `Attention.forward(q, k, v)` on `[B, N, C]` tokens (`attn.internal_dim` is the downsampled width)."""
    q, k, v, out = (linear(layer) for layer in (attn.q_proj, attn.k_proj, attn.v_proj, attn.out_proj))
    heads = attn.num_heads
    scale = (attn.internal_dim // heads) ** -0.5

    def split(x: mx.array) -> mx.array:
        return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(0, 2, 1, 3)

    def run(qx: mx.array, kx: mx.array, vx: mx.array) -> mx.array:
        y = attention(split(q(qx)), split(k(kx)), split(v(vx)), scale=scale)
        return out(y.transpose(0, 2, 1, 3).reshape(qx.shape[0], qx.shape[1], -1))

    return run


def _up(conv: Any) -> Callable[[mx.array], mx.array]:
    """`ConvTranspose2d(kernel 2, stride 2)` on `[B, H, W, C]` as one GEMM (each input pixel writes its 2 x 2)."""
    cin, cout = conv.weight.shape[:2]
    w = arr(conv.weight.permute(0, 2, 3, 1).reshape(cin, 4 * cout))
    b = arr(conv.bias)

    def run(x: mx.array) -> mx.array:
        n, h, wd, _ = x.shape
        y = (x @ w).reshape(n, h, wd, 2, 2, cout).transpose(0, 1, 3, 2, 4, 5)
        return y.reshape(n, 2 * h, 2 * wd, cout) + b

    return run


def _conv3(conv: Any) -> Callable[[mx.array], mx.array]:
    """A `Conv2d` (stride 1, `padding`) on `[B, H, W, C]` in float32."""
    w, b = arr(conv.weight.permute(0, 2, 3, 1)), arr(conv.bias)
    pad = (int(conv.padding[0]), int(conv.padding[1]))
    return lambda x: mx.conv2d(x, w, padding=pad) + b


def _upscaler(seq: Any, what: str) -> Callable[[mx.array], mx.array]:
    """`ConvTranspose2d, LayerNorm2d, GELU, ConvTranspose2d` (and a closing GELU if `seq` has one), channels last."""
    kinds = [class_name(m) for m in seq]
    ok = kinds[:3] == ["ConvTranspose2d", "LayerNorm2d", "GELU"] and kinds[3:] in (
        ["ConvTranspose2d"],
        ["ConvTranspose2d", "GELU"],
    )
    if not ok:
        msg = f"SAM on MLX: this {what} ({kinds}) is not written"
        raise NotImplementedError(msg)
    first, norm, second = _up(seq[0]), layer_norm(seq[1]), _up(seq[3])
    final = len(seq) == 5  # noqa: PLR2004 - the closing GELU

    def run(x: mx.array) -> mx.array:
        x = second(gelu(norm(first(x))))
        return gelu(x) if final else x

    return run


class MlxPrompts:
    """SAM's `PromptEncoder`: sparse prompts on the host, the mask prompt on MLX (float32)."""

    def __init__(self, pe: Any) -> None:
        """Copy the tables (the point encodings to numpy) and the mask downscaling's weights."""
        down = pe.mask_downscaling
        kinds = [class_name(m) for m in down]
        if kinds != ["Conv2d", "LayerNorm2d", "GELU", "Conv2d", "LayerNorm2d", "GELU", "Conv2d"]:
            msg = f"SAM on MLX: this mask downscaling is not written ({kinds})"
            raise NotImplementedError(msg)
        self.size = np.array([pe.input_image_size[1], pe.input_image_size[0]], dtype=np.float32)  # (w, h)
        th, tw = pe.image_embedding_size
        self.gauss = np.array(arr(pe.pe_layer.positional_encoding_gaussian_matrix))  # [2, 128]
        self.points = np.concatenate([np.array(arr(e.weight)) for e in pe.point_embeddings])  # [4, 256]
        self.not_a_point = np.array(arr(pe.not_a_point_embed.weight))  # [1, 256]
        self.no_mask = arr(pe.no_mask_embed.weight).reshape(1, 1, -1)
        self.down = [
            (arr(conv.weight.permute(0, 2, 3, 1)), arr(conv.bias), conv.stride[0], layer_norm(norm))
            for conv, norm in ((down[0], down[1]), (down[3], down[4]))
        ]
        w, b = arr(down[6].weight[:, :, 0, 0].T), arr(down[6].bias)
        self.down_out = lambda x: mx.addmm(b, x, w)
        # upstream `get_dense_pe`: the encoding of the token centres, `(i + 0.5) / n`, x last
        x = np.broadcast_to(((np.arange(tw, dtype=np.float32) + 0.5) / tw)[None, :], (th, tw))
        y = np.broadcast_to(((np.arange(th, dtype=np.float32) + 0.5) / th)[:, None], (th, tw))
        self.dense_pe = mx.array(self._fourier(np.stack([x, y], axis=-1)).reshape(1, th * tw, -1))
        mx.eval(self.dense_pe)

    def _fourier(self, coords: np.ndarray) -> np.ndarray:
        """`PositionEmbeddingRandom._pe_encoding`: `[..., 2]` in `[0, 1]` -> `[..., 256]` float32."""
        x = (2 * coords.astype(np.float32) - 1) @ self.gauss
        x = np.float32(2 * math.pi) * x
        return np.concatenate([np.sin(x), np.cos(x)], axis=-1).astype(np.float32)

    def sparse(
        self, points: np.ndarray | None, labels: np.ndarray | None, boxes: np.ndarray | None
    ) -> np.ndarray | None:
        """Upstream `PromptEncoder.forward`'s sparse embeddings `[P, N, 256]` of 1024-frame prompts, or None.

        `points` `[P, N, 2]` with `labels` `[P, N]` (-1 not a point, 0 / 1 a negative / positive click; others add
        nothing), then `boxes` `[P, 4]`: the two corners, which add the third and fourth point embeddings. Points
        alone get one not-a-point padding token (upstream pads only when there is no box).
        """
        parts = []
        if points is not None and labels is not None:
            pts = points.astype(np.float32) + np.float32(0.5)  # the pixel centre
            labs = labels.astype(np.int64)
            if boxes is None:
                pts = np.pad(pts, ((0, 0), (0, 1), (0, 0)))
                labs = np.pad(labs, ((0, 0), (0, 1)), constant_values=-1)
            labs = labs[..., None]
            emb = self._fourier(pts / self.size)
            emb = np.where(labs == -1, self.not_a_point, emb)
            emb = emb + self.points[0] * (labs == 0) + self.points[1] * (labs == 1)
            parts.append(emb)
        if boxes is not None:
            corners = (boxes.astype(np.float32).reshape(-1, 2, 2) + np.float32(0.5)) / self.size
            emb = self._fourier(corners)
            emb[:, 0] += self.points[2]
            emb[:, 1] += self.points[3]
            parts.append(emb)
        return np.concatenate(parts, axis=1).astype(np.float32) if parts else None

    def dense(self, masks: mx.array) -> mx.array:
        """Upstream `_embed_masks`: mask logits `[P, 4h, 4w, 1]` -> the dense prompt `[P, h * w, 256]`."""
        x = masks.astype(F32)
        for w, b, stride, norm in self.down:
            x = gelu(norm(mx.conv2d(x, w, stride=stride) + b))
        x = self.down_out(x)
        return x.reshape(x.shape[0], -1, x.shape[-1])


def _maskfeature(seq: Any) -> Callable[[mx.array], mx.array]:
    """`MaskDecoderHQ.embedding_maskfeature`: `Conv2d 3x3, LayerNorm2d, GELU, Conv2d 3x3`, channels last."""
    kinds = [class_name(m) for m in seq]
    if kinds != ["Conv2d", "LayerNorm2d", "GELU", "Conv2d"]:
        msg = f"SAM on MLX: this HQ mask feature head ({kinds}) is not written"
        raise NotImplementedError(msg)
    first, norm, second = _conv3(seq[0]), layer_norm(seq[1]), _conv3(seq[3])
    return lambda x: second(gelu(norm(first(x))))


class MlxDecoder:
    """SAM's `MaskDecoder` (or `sam_hq`'s `MaskDecoderHQ`) on MLX, float32."""

    GROUP_BYTES = 192 << 20  # bound of the live float32 maps of one prompt group (the result does not depend on it)

    def __init__(self, dec: Any, pe: mx.array) -> None:
        """Copy the decoder's weights; `pe` is the token grid's encoding `[1, h * w, 256]` (`MlxPrompts.dense_pe`)."""
        tr: Any = dec.transformer
        for blk in tr.layers:
            if not _is(blk.mlp.act, "ReLU"):
                msg = f"SAM on MLX: a two-way block MLP with {class_name(blk.mlp.act)} is not written"
                raise NotImplementedError(msg)
        self.pe = pe
        self.hq = hasattr(dec, "hf_token")  # sam_hq: one more output token, its own hypernetwork and mask features
        tokens = [dec.iou_token.weight, dec.mask_tokens.weight, *([dec.hf_token.weight] if self.hq else [])]
        self.tokens = mx.concatenate([arr(t) for t in tokens])  # [1 + 4 (+ 1), 256]
        self.n_masks = int(dec.mask_tokens.weight.shape[0])  # SAM's: the single-mask output and the multimask three
        self.layers = [self._layer(layer) for layer in tr.layers]
        self.final = _attention(tr.final_attn_token_to_image)
        self.final_norm = layer_norm(tr.norm_final_attn)
        self.upscale = _upscaler(dec.output_upscaling, "output upscaling")
        self.hyper = [_mlp(m) for m in dec.output_hypernetworks_mlps]
        self.iou = _mlp(dec.iou_prediction_head)
        if self.hq:
            self.hq_mlp = _mlp(dec.hf_mlp)
            self.maskfeature = _maskfeature(dec.embedding_maskfeature)

    @staticmethod
    def _layer(blk: Any) -> Callable[[mx.array, mx.array, mx.array, mx.array], tuple[mx.array, mx.array]]:
        """`TwoWayAttentionBlock.forward`."""
        self_attn, to_image, to_token = (
            _attention(a) for a in (blk.self_attn, blk.cross_attn_token_to_image, blk.cross_attn_image_to_token)
        )
        n1, n2, n3, n4 = (layer_norm(n) for n in (blk.norm1, blk.norm2, blk.norm3, blk.norm4))
        lin1, lin2 = linear(blk.mlp.lin1), linear(blk.mlp.lin2)
        skip_pe = bool(blk.skip_first_layer_pe)

        def run(q: mx.array, k: mx.array, q_pe: mx.array, k_pe: mx.array) -> tuple[mx.array, mx.array]:
            if skip_pe:
                q = self_attn(q, q, q)
            else:
                qq = q + q_pe
                q = q + self_attn(qq, qq, q)
            q = n1(q)
            q = n2(q + to_image(q + q_pe, k + k_pe, k))
            q = n3(q + lin2(mx.maximum(lin1(q), 0)))
            return q, n4(k + to_token(k + k_pe, q + q_pe, q))

        return run

    def run(
        self, image: mx.array, dense: mx.array, sparse: mx.array | None, p: int
    ) -> tuple[mx.array, mx.array, mx.array]:
        """`predict_masks` up to the hypernetwork product, for `p` prompts.

        `image` is the embedding `[1, h, w, 256]`, `dense` `[1, 1, 256]` or `[P, h * w, 256]`, `sparse` `[P, T, 256]`
        or None (no point tokens).

        Returns:
            The upscaled map `[P, 16 h w, 32]`, the output tokens `[P, 1 + 4 + T, 256]` after the transformer and the
            image tokens `[P, h * w, 256]`.
        """
        _, h, w, c = image.shape
        k = mx.broadcast_to(image.reshape(1, h * w, c) + dense, (p, h * w, c))
        tokens = mx.broadcast_to(self.tokens, (p, *self.tokens.shape))
        if sparse is not None:
            tokens = mx.concatenate([tokens, sparse], axis=1)
        q = tokens
        for layer in self.layers:
            q, k = layer(q, k, tokens, self.pe)
        q = self.final_norm(q + self.final(q + tokens, k + self.pe, k))
        up = self.upscale(k.reshape(p, h, w, c))
        return up.reshape(p, -1, up.shape[-1]), q, k

    @staticmethod
    def masks(up: mx.array, rows: mx.array) -> mx.array:
        """The masks `[P, R, 4h, 4w]` of the hypernetwork rows `rows` `[P, R, 32]` (a square map)."""
        p, r = rows.shape[:2]
        side = math.isqrt(up.shape[1])
        return (up @ rows.transpose(0, 2, 1)).transpose(0, 2, 1).reshape(p, r, side, side)

    def predict(  # noqa: PLR0913 - the prompt encoder's outputs and the options
        self,
        image: mx.array,
        dense: mx.array,
        sparse: mx.array | None,
        p: int,
        *,
        multimask: bool,
        hq: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Upstream `MaskDecoder.forward`: logits `[P, M, 4h, 4w]` and predicted IoUs `[P, M]`, M 3 or 1.

        With `sam_hq`'s decoder (`hq`: the image's HQ feature `[1, 4h, 4w, 32]`, `MlxSamEncoder`'s second output) the
        output is `MaskDecoderHQ.forward`'s with `hq_token_only=False`: M is 1, SAM's chosen mask (the single-mask
        output, or with `multimask` the best-scored of the three) plus the HQ mask, the score SAM's for it. Prompts
        run in groups bounded by `GROUP_BYTES` (the HQ mask features of a group are the live maps).
        """
        if self.hq != (hq is not None):
            msg = "SAM on MLX: the HQ feature goes with an HQ decoder, and only with one"
            raise ValueError(msg)
        side = 4 * image.shape[1]
        group = max(1, self.GROUP_BYTES // (4 * side * side * (160 if self.hq else 32)))
        out: list[tuple[mx.array, mx.array]] = []
        for start in range(0, p, group):
            stop = min(p, start + group)
            d = dense if dense.shape[0] == 1 else dense[start:stop]
            sp = None if sparse is None else sparse[start:stop]
            one = self._predict(image, d, sp, stop - start, multimask=multimask, hq=hq)
            if group < p:
                mx.eval(*one)  # one group's maps at a time
            out.append(one)
        if len(out) == 1:
            return out[0]
        return mx.concatenate([m for m, _ in out]), mx.concatenate([i for _, i in out])

    def _predict(  # noqa: PLR0913 - as `predict`
        self,
        image: mx.array,
        dense: mx.array,
        sparse: mx.array | None,
        p: int,
        *,
        multimask: bool,
        hq: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        up, q, _ = self.run(image, dense, sparse, p)
        tokens = q[:, 1 : 1 + self.n_masks + self.hq]
        if hq is None:
            keep = range(1, self.n_masks) if multimask else range(1)
            rows = mx.stack([self.hyper[i](tokens[:, i]) for i in keep], axis=1)  # [P, M, 32]
            iou = self.iou(q[:, 0])[:, keep.start : keep.stop]
            return self.masks(up, rows), iou
        scores = self.iou(q[:, 0])[:, : self.n_masks]  # SAM's four
        if multimask:  # the best of the three candidates: its hypernetwork row only
            rows = mx.stack([self.hyper[i](tokens[:, i]) for i in range(1, self.n_masks)], axis=1)  # [P, 3, 32]
            best = mx.argmax(scores[:, 1:], axis=1)
            row = mx.take_along_axis(rows, best[:, None, None], axis=1)
            iou = mx.take_along_axis(scores[:, 1:], best[:, None], axis=1)
        else:
            row, iou = self.hyper[0](tokens[:, 0])[:, None], scores[:, :1]
        side = math.isqrt(up.shape[1])
        feature = self.maskfeature(up.reshape(p, side, side, -1)) + hq  # [P, 4h, 4w, 32]
        row_hq = self.hq_mlp(tokens[:, -1])[:, None]
        return self.masks(up, row) + self.masks(feature.reshape(p, side * side, -1), row_hq), iou


def preprocess_shape(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Upstream `ResizeLongestSide.get_preprocess_shape`: `(h, w)` scaled so the longer side is `long_side`."""
    s = long_side / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


def resize_matrix(n_in: int, n_out: int) -> np.ndarray:
    """`F.interpolate(mode="bilinear", align_corners=False)` along one axis as a matrix `[n_out, n_in]` (float64)."""
    dst = np.arange(n_out)
    src = np.maximum((dst + 0.5) * (n_in / n_out) - 0.5, 0.0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    lam = src - i0
    m = np.zeros((n_out, n_in))
    np.add.at(m, (dst, i0), 1 - lam)
    np.add.at(m, (dst, i1), lam)
    return m


@lru_cache(maxsize=16)
def _resize_matrices(low: int, side: int, size: tuple[int, int]) -> tuple[mx.array, mx.array]:
    """`Sam.postprocess_masks` along y and x: `[H, low]` and `[W, low]` (resize to `side`, crop, resize)."""
    nh, nw = preprocess_shape(*size, side)
    up = resize_matrix(low, side)
    a = resize_matrix(nh, size[0]) @ up[:nh]
    b = resize_matrix(nw, size[1]) @ up[:nw]
    out = mx.array(a.astype(np.float32)), mx.array(b.astype(np.float32))
    mx.eval(*out)
    return out


def postprocess(masks: mx.array, size: tuple[int, int], side: int) -> mx.array:
    """Upstream `Sam.postprocess_masks`: logits `[P, M, h, w]` (square) -> `[P, M, H, W]` at the input size `size`.

    Bilinear to the `side` square, crop to the resized image, bilinear to `size`: one matrix per axis.
    """
    a, b = _resize_matrices(masks.shape[-1], side, size)
    return mx.matmul(mx.matmul(a, masks.astype(F32)), b.T)


class Twins:
    """MLX arrays `[B, H, W, C]` and the float32 NCHW arrays made of them, found again by the array's memory.

    A torch tensor made of such an array (the task's embeddings as torch results) shares its memory, so it is found
    too.
    """

    def __init__(self, keep: int = 8) -> None:
        """Remember the last `keep` maps."""
        self.items: deque[tuple[np.ndarray, mx.array]] = deque(maxlen=keep)

    def host(self, a: mx.array) -> np.ndarray:
        """`a` as a float32 NCHW array (a view of the channels-last copy), remembered."""
        x = np.array(a.astype(F32)).transpose(0, 3, 1, 2)
        self.items.append((x, a))
        return x

    def array(self, x: np.ndarray | torch.Tensor) -> mx.array:
        """The float32 channels-last MLX array of NCHW `x`: the remembered one if `x` is such an array."""
        v = to_numpy(x)
        for c, a in self.items:
            if _address(v) == _address(c) and v.shape == c.shape and v.strides == c.strides and v.dtype == c.dtype:
                return a
        return mx.array(np.ascontiguousarray(v.transpose(0, 2, 3, 1), np.float32))


def _address(x: np.ndarray) -> int:
    """The memory address of `x`'s first element."""
    return x.__array_interface__["data"][0]
