"""MatAnyone on Apple MLX, hand-written: NHWC, the run dtype, the memory bank and the frame loop included.

The network (`net/model/`) and `InferenceCore` / `MemoryManager` (`net/inference/`) for one object, written in
`mlx.core` operations from the checkpoint's tensors (`MlxMatAnyone(state_dict, dtype)`); nothing exported or translated:

- the frame encoder (ResNet-50 to 1/16, batch norms folded), the key projection (key, shrinkage, selection) and the
  1/16 pixel features; the multi-scale features stay on MLX between the encoder and the decoder;
- the mask encoder (ResNet-18 on the image and the mask), its fusion with the pixel features, the object summariser and
  the sensory GRU update;
- the pixel fuser (readout + sensory + last mask), the uncertainty predictor, the query transformer (16 queries, three
  blocks, attention masked by the previous block's foreground), the mask decoder (four 2x blocks, the sensory update);
- the memory bank (permanent first frame + the last four memory frames, running sum of the object summaries) and its
  readout: the affinity of every query pixel to every memory token, the 30 nearest, a softmax over them, the weighted
  values; and `InferenceCore.step`'s loop with its warm-up on the first frame (`MlxMatAnyone.alphas`).

Prepared once, at conversion (exact in real arithmetic, float64): batch norms folded into the convolutions before them,
the channel attention's 1-D convolution as a banded matrix, the multi-head attention's input projection as three
matrices.

float32 whatever the run dtype: the sensory state and its GRU convolutions, the summariser, the key / shrinkage /
selection and the affinity arithmetic, the channel-attention mean and band, the matte logits.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from fastforks._core.mlx import attention, mx
from fastforks.kernels.conv_mlx import ops as conv_ops
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

__all__ = ["LAYOUT", "SOURCES", "MlxMatAnyone"]

LAYOUT = "matanyone-v2"
SOURCES = (Path(__file__), Path(mf.__file__))
FACTOR = 16  # the padder's multiple (the encoder's stride)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
READ_TOKENS = 1 << 9  # query pixels per memory-readout chunk (the similarities of one chunk are the peak)
TOP_K = 30
MAX_MEM_FRAMES = 4  # memory frames kept besides the permanent one (`max_mem_frames` 5 - 1)
SELECT_EVERY = 5  # a frame is memorised this many frames after the last one
QUERIES = 16
HEADS = 8

f32 = mx.float32


def relu(x: mx.array) -> mx.array:
    """ReLU."""
    return mx.maximum(x, 0)


def _pool(x: mx.array, k: int) -> mx.array:
    """The mean of each `k x k` block of `[N, H, W, C]` (`H`, `W` multiples of `k`), float32 accumulation."""
    n, h, w, c = x.shape
    return x.reshape(n, h // k, k, w // k, k, c).mean(axis=(2, 4))


def _up2(x: mx.array) -> mx.array:
    """Bilinear 2x upsampling of `[N, H, W, C]` (`align_corners=False`)."""
    n, h, w, c = x.shape
    xp = mx.concatenate([x[:, :1], x, x[:, -1:]], axis=1)
    mid = xp[:, 1:-1] * 0.75
    x = mx.stack([mid + xp[:, :-2] * 0.25, mid + xp[:, 2:] * 0.25], axis=2).reshape(n, 2 * h, w, c)
    xp = mx.concatenate([x[:, :, :1], x, x[:, :, -1:]], axis=2)
    mid = xp[:, :, 1:-1] * 0.75
    return mx.stack([mid + xp[:, :, :-2] * 0.25, mid + xp[:, :, 2:] * 0.25], axis=3).reshape(n, 2 * h, 2 * w, c)


def _maxpool(x: mx.array) -> mx.array:
    """`MaxPool2d(3, 2, 1)` of a non-negative `[N, H, W, C]` map (`H`, `W` even; zero padding is neutral after ReLU)."""
    _, h, w, _ = x.shape
    ho, wo = h // 2, w // 2
    xp = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)])
    out = None
    for i in range(3):
        for j in range(3):
            t = xp[:, i : i + 2 * ho - 1 : 2, j : j + 2 * wo - 1 : 2]
            out = t if out is None else mx.maximum(out, t)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# frame encoder and mask encoder


class _Bottleneck:
    """A ResNet bottleneck (stride on the 3 x 3), batch norms folded."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, stride: int, *, down: bool) -> None:
        self.c1 = mf.conv(sd, f"{p}.conv1", dt, bn=f"{p}.bn1")
        self.c2 = mf.conv(sd, f"{p}.conv2", dt, stride=stride, bn=f"{p}.bn2")
        self.c3 = mf.conv(sd, f"{p}.conv3", dt, bn=f"{p}.bn3")
        self.down = mf.conv(sd, f"{p}.downsample.0", dt, stride=stride, bn=f"{p}.downsample.1") if down else None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.c3(relu(self.c2(relu(self.c1(x)))))
        return relu(y + (x if self.down is None else self.down(x)))


class _Basic:
    """A ResNet basic block, batch norms folded."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype, stride: int, *, down: bool) -> None:
        self.c1 = mf.conv(sd, f"{p}.conv1", dt, stride=stride, bn=f"{p}.bn1")
        self.c2 = mf.conv(sd, f"{p}.conv2", dt, bn=f"{p}.bn2")
        self.down = mf.conv(sd, f"{p}.downsample.0", dt, stride=stride, bn=f"{p}.downsample.1") if down else None

    def __call__(self, x: mx.array) -> mx.array:
        y = self.c2(relu(self.c1(x)))
        return relu(y + (x if self.down is None else self.down(x)))


def _stage(sd: Mapping[str, Any], p: str, dt: mx.Dtype, n: int, stride: int, *, first_down: bool, basic: bool) -> list:  # noqa: PLR0913 - a stage's shape
    cls = _Basic if basic else _Bottleneck
    return [cls(sd, f"{p}.{i}", dt, stride if i == 0 else 1, down=first_down and i == 0) for i in range(n)]


def _run(blocks: list, x: mx.array) -> mx.array:
    for b in blocks:
        x = b(x)
    return x


class _Encoder:
    """The frame encoder: the normalised padded image -> the 1/2, 1/4, 1/8 and 1/16 maps."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        p = "pixel_encoder"
        self.conv1 = mf.conv(sd, f"{p}.conv1", dt, stride=2, padding=3, bn=f"{p}.bn1")
        self.res2 = _stage(sd, f"{p}.res2", dt, 3, 1, first_down=True, basic=False)
        self.layer2 = _stage(sd, f"{p}.layer2", dt, 4, 2, first_down=True, basic=False)
        self.layer3 = _stage(sd, f"{p}.layer3", dt, 6, 2, first_down=True, basic=False)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        f2 = relu(self.conv1(x))
        f4 = _run(self.res2, _maxpool(f2))
        f8 = _run(self.layer2, f4)
        f16 = _run(self.layer3, f8)
        return f2, f4, f8, f16


class _CARes:
    """`CAResBlock`: two 3 x 3 convs, a channel gate from the 1-D conv of the spatial mean, the identity skip."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        self.c1 = mf.conv(sd, f"{p}.conv1", dt)
        self.c2 = mf.conv(sd, f"{p}.conv2", dt)
        n = int(sd[f"{p}.conv1.weight"].shape[0])
        key = f"{p}.conv.weight"
        self.band = mf.put((n, n), f32, lambda: _band(mf.np64(sd[key]), n))

    def __call__(self, x: mx.array) -> mx.array:
        y = self.c2(relu(self.c1(relu(x))))
        m = y.astype(f32).mean(axis=(1, 2))
        gate = mx.sigmoid(m @ self.band.T)
        return y * gate[:, None, None, :].astype(y.dtype) + x


def _band(w: np.ndarray, n: int) -> np.ndarray:
    """`Conv1d(1, 1, k, padding=k // 2, bias=False)` over `n` channels as an `[n, n]` matrix: `out = band @ in`."""
    k = w.shape[-1]
    m = np.zeros((n, n))
    for c in range(n):
        for j in range(k):
            src = c + j - k // 2
            if 0 <= src < n:
                m[c, src] = w.reshape(-1)[j]
    return m


class _Fusion:
    """`GroupFeatureFusionBlock`: `x_transform(x) + g_transform(g)`, then two `CAResBlock`s."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        self.xt = mf.conv(sd, f"{p}.distributor.x_transform", dt)
        self.gt = mf.conv(sd, f"{p}.distributor.g_transform", dt)
        self.b1 = _CARes(sd, f"{p}.block1", dt)
        self.b2 = _CARes(sd, f"{p}.block2", dt)

    def __call__(self, x: mx.array, g: mx.array) -> mx.array:
        return self.b2(self.b1(self.xt(x) + self.gt(g)))


@mx.compile
def _gru(values: mx.array, h: mx.array) -> mx.array:
    """`_recurrent_update`: `values` `[.., 3C]` (forget, update, new), `h` `[.., C]`."""
    c = h.shape[-1]
    f = mx.sigmoid(values[..., :c])
    u = mx.sigmoid(values[..., c : 2 * c])
    return f * h * (1 - u) + u * mx.tanh(values[..., 2 * c :])


class _Sensory:
    """`SensoryDeepUpdater`'s GRU: a float32 3 x 3 conv of `[g, h]`.

    The conv (512 -> 768, the widest float32 one) runs as `conv_mlx`'s F(4, 3) Winograd kernel: 5 ms against 14-22 ms
    for `mx.conv2d` on a 68 x 120 map (M1 Pro), and its mean distance from torch CPU is half as large.
    """

    def __init__(self, sd: Mapping[str, Any], p: str) -> None:
        self.transform = mf.conv(sd, f"{p}.transform", f32)
        self._wino: mx.array | None = None  # the Winograd-domain weights, made at the first call

    def __call__(self, g: mx.array, h: mx.array) -> mx.array:
        x = mx.concatenate([g.astype(f32), h], axis=-1)
        if not conv_ops.supported(x.shape, self.transform.out):  # small maps
            return _gru(self.transform(x), h)
        if self._wino is None:
            self._wino = conv_ops.weights(self.transform.w, 4, f32)
        return _gru(conv_ops.conv3x3(x, self._wino, self.transform.b, m=4), h)


class _MaskEncoder:
    """`MaskEncoder` + `ObjectSummarizer`: the value of a mask (and, deep, the new sensory memory and its summaries)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        p = "mask_encoder"
        self.conv1 = mf.conv(sd, f"{p}.conv1", dt, stride=2, padding=3, bn=f"{p}.bn1")
        self.layer1 = _stage(sd, f"{p}.layer1", dt, 2, 1, first_down=False, basic=True)
        self.layer2 = _stage(sd, f"{p}.layer2", dt, 2, 2, first_down=True, basic=True)
        self.layer3 = _stage(sd, f"{p}.layer3", dt, 2, 2, first_down=True, basic=True)
        self.fuser = _Fusion(sd, f"{p}.fuser", dt)
        self.sensory = _Sensory(sd, f"{p}.sensory_update")
        # the object summariser: float32 (upstream disables autocast for its heads)
        s = "object_summarizer"
        self.input_proj = mf.linear(sd, f"{s}.input_proj", dt)
        self.f1, self.f2 = (mf.linear(sd, f"{s}.feature_pred.{i}", f32) for i in (0, 2))
        self.w1, self.w2 = (mf.linear(sd, f"{s}.weights_pred.{i}", f32) for i in (0, 2))

    def value(self, image: mx.array, pix: mx.array, mask: mx.array) -> mx.array:
        """The value `[1, h, w, C]` of `mask` `[1, H, W, 1]`: `image`: the padded, normalised frame."""
        x = relu(self.conv1(mx.concatenate([image, mask.astype(image.dtype)], axis=-1)))
        g = _run(self.layer3, _run(self.layer2, _run(self.layer1, _maxpool(x))))
        return self.fuser(pix, g)

    def summaries(self, value: mx.array, mask: mx.array, pe: mx.array) -> mx.array:
        """The `[16, 257]` object summaries (sums of the weighted features, areas)."""
        _, h, w, c = value.shape
        m = _pool(mask.astype(f32), mask.shape[1] // h).reshape(h * w, 1)
        v = mx.addmm(self.input_proj[1], value.reshape(h * w, c), self.input_proj[0].T).astype(f32) + pe
        feature = mx.addmm(self.f2[1], relu(mx.addmm(self.f1[1], v, self.f1[0].T)), self.f2[0].T)
        logits = mx.addmm(self.w2[1], relu(mx.addmm(self.w1[1], v, self.w1[0].T)), self.w2[0].T)
        weights = mx.sigmoid(logits) * mx.concatenate(
            [mx.broadcast_to(m, (h * w, 8)), mx.broadcast_to(1 - m, (h * w, 8))], axis=1
        )
        return mx.concatenate([weights.T @ feature, weights.sum(axis=0)[:, None]], axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# readout: pixel fuser, uncertainty, query transformer


class _PixelFuser:
    """`PixelFeatureFuser`: the readout plus the compressed sensory memory and last mask, fused with the pixels."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        self.fuser = _Fusion(sd, "pixel_fuser.fuser", dt)
        self.compress = mf.conv(sd, "pixel_fuser.sensory_compress", dt)

    def __call__(self, pix: mx.array, readout: mx.array, sensory: mx.array, last_mask: mx.array) -> mx.array:
        lm = _pool(last_mask, last_mask.shape[1] // sensory.shape[1])
        p16 = readout + self.compress(mx.concatenate([sensory, lm], axis=-1).astype(readout.dtype))
        return self.fuser(pix, p16)


class _Uncert:
    """`UncertPred`: how far to trust the memory readout over the last frame's value."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        p = "temp_sparity"
        self.c1 = mf.conv(sd, f"{p}.conv1x1_v2", dt, bn=f"{p}.bn1")
        self.c2 = mf.conv(sd, f"{p}.conv3x3", dt, bn=f"{p}.bn2")
        self.out = mf.conv(sd, f"{p}.conv3x3_out", dt)

    def __call__(self, last_pix: mx.array, pix: mx.array, last_mask: mx.array, diff: mx.array) -> mx.array:
        lm = _pool(last_mask, last_mask.shape[1] // pix.shape[1]).astype(pix.dtype)
        x = mx.concatenate([last_pix, pix, lm, diff], axis=-1)
        return mx.sigmoid(self.out(relu(self.c2(relu(self.c1(x))))))


class _Attn:
    """`nn.MultiheadAttention` (batch first, 8 heads) with separate query / key / value inputs."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        d = int(sd[f"{p}.out_proj.weight"].shape[0])
        self.wq, self.wk, self.wv = (
            mf.put((d, d), dt, lambda i=i: mf.np64(sd[f"{p}.in_proj_weight"])[i * d : (i + 1) * d]) for i in range(3)
        )
        self.bq, self.bk, self.bv = (
            mf.put((d,), dt, lambda i=i: mf.np64(sd[f"{p}.in_proj_bias"])[i * d : (i + 1) * d]) for i in range(3)
        )
        self.wo = mf.put((d, d), dt, lambda: mf.np64(sd[f"{p}.out_proj.weight"]))
        self.bo = mf.put((d,), dt, lambda: mf.np64(sd[f"{p}.out_proj.bias"]))

    def __call__(self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None = None) -> mx.array:
        lq, d = q.shape
        q = mx.addmm(self.bq, q, self.wq.T)
        k = mx.addmm(self.bk, k, self.wk.T)
        v = mx.addmm(self.bv, v, self.wv.T)

        def heads(t: mx.array) -> mx.array:
            return t.reshape(1, t.shape[0], HEADS, d // HEADS).transpose(0, 2, 1, 3)

        o = attention(heads(q), heads(k), heads(v), scale=(d // HEADS) ** -0.5, mask=mask)
        return mx.addmm(self.bo, o.transpose(0, 2, 1, 3).reshape(lq, d), self.wo.T)


class _LayerNorm:
    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        n = int(sd[f"{p}.weight"].shape[0])
        self.w = mf.put((n,), dt, lambda: mf.np64(sd[f"{p}.weight"]))
        self.b = mf.put((n,), dt, lambda: mf.np64(sd[f"{p}.bias"]))

    def __call__(self, x: mx.array) -> mx.array:
        return auto_layer_norm(x, self.w, self.b, 1e-5)


class _Block:
    """`QueryTransformerBlock`."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        self.rp_attn = _Attn(sd, f"{p}.read_from_pixel.cross_attn", dt)
        self.rp_norm = _LayerNorm(sd, f"{p}.read_from_pixel.norm", dt)
        self.sa_attn = _Attn(sd, f"{p}.self_attn.self_attn", dt)
        self.sa_norm = _LayerNorm(sd, f"{p}.self_attn.norm", dt)
        self.ffn1 = mf.linear(sd, f"{p}.ffn.linear1", dt)
        self.ffn2 = mf.linear(sd, f"{p}.ffn.linear2", dt)
        self.ffn_norm = _LayerNorm(sd, f"{p}.ffn.norm", dt)
        self.rq_attn = _Attn(sd, f"{p}.read_from_query.cross_attn", dt)
        self.pixel_ffn = _CARes(sd, f"{p}.pixel_ffn.conv", dt)

    def __call__(  # noqa: PLR0913, PLR0917 - the block's streams
        self, x: mx.array, pixel: mx.array, query_pe: mx.array, pixel_pe: mx.array, mask: mx.array, hw: tuple[int, int]
    ) -> tuple[mx.array, mx.array]:
        """`x` `[16, C]`, `pixel` `[1, h, w, C]` -> the same."""
        c = pixel.shape[-1]
        flat = pixel.reshape(-1, c)
        xn = self.rp_norm(x)
        x = xn + self.rp_attn(xn + query_pe, flat + pixel_pe, flat, mask)
        xn = self.sa_norm(x)
        x = xn + self.sa_attn(xn + query_pe, xn + query_pe, xn)
        x = x + mx.addmm(self.ffn2[1], relu(mx.addmm(self.ffn1[1], self.ffn_norm(x), self.ffn1[0].T)), self.ffn2[0].T)
        flat = flat + self.rq_attn(flat + pixel_pe, x + query_pe, x)
        return x, self.pixel_ffn(flat.reshape(1, *hw, c))


class _Query:
    """`QueryTransformer`: the pixel readout refined by 16 object queries."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        p = "object_transformer"
        self.query_init = mf.put((QUERIES, 256), dt, lambda: mf.np64(sd[f"{p}.query_init.weight"]))
        self.query_emb = mf.put((QUERIES, 256), dt, lambda: mf.np64(sd[f"{p}.query_emb.weight"]))
        self.to_init = mf.linear(sd, f"{p}.summary_to_query_init", dt)
        self.to_emb = mf.linear(sd, f"{p}.summary_to_query_emb", dt)
        self.init_proj = mf.conv(sd, f"{p}.pixel_init_proj", dt)
        self.emb_proj = mf.conv(sd, f"{p}.pixel_emb_proj", dt)
        self.blocks = [_Block(sd, f"{p}.blocks.{i}", dt) for i in range(3)]
        self.mask_pred = [mf.conv(sd, f"{p}.mask_pred.{i}.1", dt) for i in range(3)]  # the fourth's output is unused

    def __call__(self, pixel: mx.array, obj: mx.array, pe: mx.array) -> mx.array:
        """`pixel` `[1, h, w, C]`, `obj` `[16, 257]` the summed summaries, `pe` `[h * w, C]` -> `[1, h, w, C]`."""
        dt = pixel.dtype
        h, w = pixel.shape[1:3]
        values = (obj[:, :-1] / (obj[:, -1:] + 1e-4)).astype(dt)
        x = self.query_init + mx.addmm(self.to_init[1], values, self.to_init[0].T)
        query_emb = self.query_emb + mx.addmm(self.to_emb[1], values, self.to_emb[0].T)
        pixel_pe = pe.astype(dt) + self.emb_proj(pixel).reshape(h * w, -1)
        pixel = self.init_proj(pixel)
        mask = self._aux_mask(self.mask_pred[0](relu(pixel)))
        for i, block in enumerate(self.blocks):
            x, pixel = block(x, pixel, query_emb, pixel_pe, mask, (h, w))
            if i < len(self.mask_pred) - 1:
                mask = self._aux_mask(self.mask_pred[i + 1](relu(pixel)))
        return pixel

    @staticmethod
    def _aux_mask(logits: mx.array) -> mx.array:
        """`[1, 1, 16, h * w]` bool, True = attend: the first eight queries the foreground, the others the rest."""
        fg = (logits.reshape(1, -1) >= 0)[:, None, None, :]  # [1, 1, 1, hw]
        top = fg | ~fg.any()  # a row blocked everywhere is unblocked
        bottom = ~fg | fg.all()
        return mx.concatenate(
            [mx.broadcast_to(top, (1, 1, 8, fg.shape[-1])), mx.broadcast_to(bottom, (1, 1, 8, fg.shape[-1]))], axis=2
        )


# ---------------------------------------------------------------------------------------------------------------------
# decoder


class _Up:
    """`MaskUpsampleBlock`: `g = skip + up2(x)`, then a residual block (1 x 1 skip if widths differ)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        q = f"{p}.out_conv"
        self.c1 = mf.conv(sd, f"{q}.conv1", dt)
        self.c2 = mf.conv(sd, f"{q}.conv2", dt)
        self.down = mf.conv(sd, f"{q}.downsample", dt) if f"{q}.downsample.weight" in sd else None

    def __call__(self, x: mx.array, skip: mx.array) -> mx.array:
        g = ops.up2_skip(x, skip, relu=False)
        return self.c2(relu(self.c1(relu(g)))) + (g if self.down is None else self.down(g))

    def image(self, x: mx.array, image: mx.array, proj: tuple[mx.array, ...]) -> mx.array:
        """The full-size block whose skip is a 1 x 1 projection of `image` (NCHW), without the full-size sums.

        `down` is linear and the bilinear weights sum to one: `down(g) = up(down(x)) + (down . proj)(image)`, so `down`
        runs at half size and the residual is one fused pass; the ReLU input is another (no 64-channel `g`).
        """
        assert self.down is not None  # noqa: S101 - this block has a `downsample`
        w, b, cw, cb = proj
        residual = ops.up2_skip(self.down(x), image, cw, cb, relu=False)
        return self.c2(relu(self.c1(ops.up2_skip(x, image, w, b, relu=True)))) + residual


class _Decoder:
    """`MaskDecoder` for one object: the matte logits and the sensory memory's update."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        p = "mask_decoder"
        self.skips = [mf.conv(sd, f"{p}.decoder_feat_proc.transforms.{i}", dt) for i in range(3)]
        self.ups = [_Up(sd, f"{p}.{n}", dt) for n in ("up_16_8", "up_8_4", "up_4_2", "up_2_1")]
        # the image's 1 x 1 projection (float32) and its composition with the last block's `downsample`
        t, d = f"{p}.decoder_feat_proc.transforms.3", f"{p}.up_2_1.out_conv.downsample"
        o, i = (int(n) for n in sd[f"{t}.weight"].shape[:2])
        od = int(sd[f"{d}.weight"].shape[0])

        def projection() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            w, b = mf.np64(sd[f"{t}.weight"]).reshape(o, i), mf.np64(sd[f"{t}.bias"])
            dw = mf.np64(sd[f"{d}.weight"]).reshape(od, o)
            return w, b, dw @ w, dw @ b

        cache: list = []

        def part(k: int) -> np.ndarray:
            if not cache:
                cache.append(projection())
            return cache[0][k]

        self.proj = (
            mf.put((o, i), f32, lambda: part(0)),
            mf.put((o,), f32, lambda: part(1)),
            mf.put((od, i), f32, lambda: part(2)),
            mf.put((od,), f32, lambda: part(3)),
        )
        self.pred = mf.conv(sd, f"{p}.pred_mat", f32)
        u = f"{p}.sensory_update"
        self.g = [mf.conv(sd, f"{u}.g{s}_conv", dt) for s in (16, 8, 4, 2, 1)]
        self.sensory = _Sensory(sd, u)

    def __call__(
        self, feats: tuple[mx.array, mx.array, mx.array, mx.array], p16: mx.array, sensory: mx.array
    ) -> tuple[mx.array, mx.array]:
        """`feats` (1/8, 1/4, 1/2 maps, the normalised image), `p16` the readout -> (logits `[1, H, W, 1]`, sensory)."""
        f8, f4, f2, f1 = feats
        p8 = self.ups[0](p16, self.skips[0](f8))
        p4 = self.ups[1](p8, self.skips[1](f4))
        mx.eval(p4)
        p2 = self.ups[2](p4, self.skips[2](f2))
        mx.eval(p2)  # the lower blocks' intermediates are freed before the full-size block
        p1 = self.ups[3].image(p2, mx.contiguous(f1.transpose(0, 3, 1, 2)), self.proj)
        logits = self.pred(relu(p1.astype(f32)))
        g = (
            self.g[0](p16)
            + self.g[1](ops.area_pool(p8, 2))
            + self.g[2](ops.area_pool(p4, 4))
            + self.g[3](ops.area_pool(p2, 8))
            + self.g[4](mx.concatenate([ops.area_pool(p1, 16), ops.area_pool(logits, 16).astype(p1.dtype)], axis=-1))
        )
        return logits, self.sensory(g, sensory)


# ---------------------------------------------------------------------------------------------------------------------
# memory


class _Bank:
    """The working memory: the permanent first frame, then the last `MAX_MEM_FRAMES` frames; the summed summaries."""

    def __init__(self) -> None:
        self.k2: mx.array | None = None  # [N, 128] the keys and their squares (float32)
        self.s: mx.array | None = None  # [N] shrinkage (float32)
        self.v: mx.array | None = None  # [N, C] values (run dtype)
        self.perm = 0  # tokens that are never evicted
        self.obj: mx.array | None = None  # [16, 257] float32

    def clear(self) -> None:
        self.k2 = self.s = self.v = self.obj = None
        self.perm = 0

    def add(self, key: mx.array, shrinkage: mx.array, value: mx.array, summaries: mx.array) -> None:
        hw = key.shape[0]
        k2 = mx.concatenate([key, key * key], axis=1)
        if self.k2 is None:
            self.k2, self.s, self.v, self.perm, self.obj = k2, shrinkage, value, hw, summaries
            return
        self.k2 = mx.concatenate([self.k2, k2], axis=0)
        self.s = mx.concatenate([self.s, shrinkage], axis=0)
        self.v = mx.concatenate([self.v, value], axis=0)
        self.obj = self.obj + summaries
        limit = MAX_MEM_FRAMES * hw
        if self.k2.shape[0] - self.perm > limit:
            keep = [slice(None, self.perm), slice(-limit, None)]
            self.k2, self.s, self.v = (mx.concatenate([a[k] for k in keep], axis=0) for a in (self.k2, self.s, self.v))

    def arrays(self) -> list[mx.array]:
        return [a for a in (self.k2, self.s, self.v, self.obj) if a is not None]


@mx.compile
def _similarity(qa: mx.array, k2: mx.array, c: mx.array, s: mx.array) -> mx.array:
    """`(2 qk.qe . mk - qe . mk^2 - sum(qe qk^2)) * shrinkage / sqrt(64)` for query rows `qa = [2 qk qe, -qe]`."""
    return (qa @ k2.T - c) * s


# One thread per row of `x`: it keeps the `K` largest values in descending order, reading four at a time (most beat
# none of them). `out`: the row's `K`-th largest value and its maximum.
_TOP = """
    const uint L = x_shape[1];
    const uint row = thread_position_in_grid.x;
    const device float* v = x + size_t(row) * L;
    float best[K];
    for (uint j = 0; j < K; ++j) best[j] = -INFINITY;
    auto keep = [&](float a) {
        if (!(a > best[K - 1])) return;
        uint j = K - 1;
        for (; j > 0 && best[j - 1] < a; --j) best[j] = best[j - 1];
        best[j] = a;
    };
    uint i = 0;
    for (; i + 4 <= L; i += 4) {
        const float4 a = float4(*reinterpret_cast<const device packed_float4*>(v + i));
        if (any(a > float4(best[K - 1]))) { keep(a.x); keep(a.y); keep(a.z); keep(a.w); }
    }
    for (; i < L; ++i) keep(v[i]);
    out[2 * row] = best[K - 1];
    out[2 * row + 1] = best[0];
"""


@cache
def _top_kernel() -> Any:  # noqa: ANN401 - an `mx.fast` kernel
    return mx.fast.metal_kernel(name="matanyone_top", input_names=["x"], output_names=["out"], source=_TOP)


def _kth_and_max(sim: mx.array) -> mx.array:
    """`[N, 2]`: the `TOP_K`-th largest value and the maximum of each row of float32 `sim` `[N, L]`.

    `mx.topk` sorts every row whole: three quarters of the readout at 1080 x 1920 (40800 memory tokens).
    """
    return _top_kernel()(
        inputs=[mx.contiguous(sim)],
        template=[("K", TOP_K)],
        grid=(sim.shape[0], 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(sim.shape[0], 2)],
        output_dtypes=[f32],
    )[0]


@mx.compile
def _softmax_top(sim: mx.array, top: mx.array) -> mx.array:
    """The softmax over the `TOP_K` largest entries of each row of `sim` (zero elsewhere); `top`: `_kth_and_max`."""
    thr, mx_ = top[:, :1], top[:, 1:]
    e = mx.where(sim >= thr, mx.exp(sim - mx_), 0)
    return e / e.sum(axis=-1, keepdims=True)


def affinity_readout(key: mx.array, selection: mx.array, bank: _Bank) -> mx.array:
    """The memory readout `[HW, C]` of query keys / selections `[HW, 64]` (float32)."""
    assert bank.s is not None  # noqa: S101 - a filled bank
    assert bank.v is not None  # noqa: S101
    qa = mx.concatenate([2 * key * selection, -selection], axis=1)
    c = (selection * key * key).sum(axis=1, keepdims=True)
    s = (bank.s / 8.0)[None, :]
    outs = []
    for i in range(0, key.shape[0], READ_TOKENS):
        sim = _similarity(qa[i : i + READ_TOKENS], bank.k2, c[i : i + READ_TOKENS], s)
        w = _softmax_top(sim, _kth_and_max(sim)).astype(bank.v.dtype)
        out = w @ bank.v
        if key.shape[0] > READ_TOKENS:
            mx.eval(out)  # frees this chunk's similarities before the next one's
        outs.append(out)
    return mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]


# ---------------------------------------------------------------------------------------------------------------------
# positional encoding, closed mask


def _positional(h: int, w: int) -> np.ndarray:
    """`PositionalEncoding(256, scale=32, temperature=128)` of an `h x w` map as `[h * w, 256]` float32."""
    dim = 128
    inv = (1.0 / (128.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))).astype(np.float32)

    def emb(n: int) -> np.ndarray:
        pos = np.arange(n, dtype=np.float32)
        pos = pos / (pos[-1] + np.float32(1e-6)) * np.float32(32)
        s = pos[:, None] * inv[None, :]
        return np.stack([np.sin(s), np.cos(s)], axis=-1).reshape(n, dim)

    out = np.zeros((h, w, 2 * dim), np.float32)
    out[:, :, :dim] = emb(w)[None]
    out[:, :, dim:] = emb(h)[:, None]
    return out.reshape(h * w, 2 * dim)


def _ellipse(k: int) -> np.ndarray:
    """`cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))`."""
    kernel = np.zeros((k, k), np.float32)
    r = c = k // 2
    for i in range(k):
        dy = i - r
        if abs(dy) <= r:
            dx = round(c * math.sqrt((r * r - dy * dy) / (r * r)))
            kernel[i, max(c - dx, 0) : min(c + dx + 1, k)] = 1
    return kernel


def close_mask(mask: mx.array, dilate: int, erode: int) -> mx.array:
    """`gen_erosion(gen_dilate(mask, dilate), erode)` of `[H, W]` (nonzero = object) -> `[H, W]` float 0 / 1."""
    x = (mask != 0).astype(f32)[None, :, :, None]
    if dilate > 0:
        k, a = _ellipse(dilate), dilate // 2
        x = mx.pad(x, [(0, 0), (a, dilate - 1 - a), (a, dilate - 1 - a), (0, 0)])
        x = (mx.conv2d(x, mx.array(k)[None, :, :, None]) > 0).astype(f32)
    if erode > 0:
        k, a = _ellipse(erode), erode // 2
        x = mx.pad(x, [(0, 0), (a, erode - 1 - a), (a, erode - 1 - a), (0, 0)], constant_values=1.0)
        x = (mx.conv2d(x, mx.array(k)[None, :, :, None]) == float(k.sum())).astype(f32)
    return x[0, :, :, 0]


# ---------------------------------------------------------------------------------------------------------------------
# the network and the frame loop


class Features(NamedTuple):
    """One frame's encoder outputs."""

    ms: tuple[mx.array, mx.array, mx.array, mx.array]  # 1/8, 1/4, 1/2 maps and the normalised image
    pix: mx.array  # [1, h, w, 256]
    key: mx.array  # [hw, 64] float32
    shrinkage: mx.array  # [hw] float32
    selection: mx.array  # [hw, 64] float32


class _State:
    """`InferenceCore`'s per-video state."""

    def __init__(self) -> None:
        self.bank = _Bank()
        self.sensory: mx.array | None = None
        self.last_mask: mx.array | None = None
        self.last_pix: mx.array | None = None
        self.last_msk: mx.array | None = None
        self.last_mem_ti = 0

    def arrays(self) -> list[mx.array]:
        return [
            a
            for a in (self.sensory, self.last_mask, self.last_pix, self.last_msk, *self.bank.arrays())
            if a is not None
        ]


class MlxMatAnyone:
    """The network and `InferenceCore` of one object from a (real or skeleton) state dict."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Build every stage in the run `dtype` (the arrays through `mlx_flow.put`: the conversion cache)."""
        self.dtype = dt = mf.DTYPES[dtype]
        self.enc = _Encoder(sd, dt)
        self.pix_proj = mf.conv(sd, "pix_feat_proj", dt)
        self.kp_pix = mf.conv(sd, "key_proj.pix_feat_proj", dt)
        self.kp_key = mf.conv(sd, "key_proj.key_proj", dt)
        self.kp_d = mf.conv(sd, "key_proj.d_proj", dt)
        self.kp_e = mf.conv(sd, "key_proj.e_proj", dt)
        self.mask_enc = _MaskEncoder(sd, dt)
        self.pixel_fuser = _PixelFuser(sd, dt)
        self.uncert = _Uncert(sd, dt)
        self.query = _Query(sd, dt)
        self.decoder = _Decoder(sd, dt)
        self._pe: dict[tuple[int, int], mx.array] = {}
        mean = np.array(MEAN, np.float32).reshape(1, 1, 1, 3)
        std = np.array(STD, np.float32).reshape(1, 1, 1, 3)
        self._mean, self._std = mx.array(mean), mx.array(std)

    def pe(self, h: int, w: int) -> mx.array:
        """The positional encoding `[h * w, 256]` float32 (the last size is kept)."""
        if (h, w) not in self._pe:
            self._pe = {(h, w): mx.array(_positional(h, w))}
        return self._pe[h, w]

    def prepare(self, image: mx.array) -> tuple[mx.array, tuple[int, int, int, int]]:
        """`[1, H, W, 3]` RGB in 0..1 -> the zero-padded (to a multiple of 16), normalised image, and its crop box."""
        h, w = image.shape[1:3]
        ph, pw = -h % FACTOR, -w % FACTOR
        top, left = ph // 2, pw // 2
        x = mx.pad(image.astype(f32), [(0, 0), (top, ph - top), (left, pw - left), (0, 0)])
        x = ((x - self._mean) / self._std).astype(self.dtype)
        return x, (top, left, h, w)

    def features(self, x: mx.array) -> Features:
        """The encoder's outputs of a prepared image."""
        f2, f4, f8, f16 = self.enc(x)
        kx = self.kp_pix(f16)
        key = self.kp_key(kx)
        shrinkage = self.kp_d(kx).astype(f32)
        selection = mx.sigmoid(self.kp_e(kx).astype(f32))
        hw = key.shape[1] * key.shape[2]
        return Features(
            (f8, f4, f2, x),
            self.pix_proj(f16),
            key.astype(f32).reshape(hw, -1),
            (shrinkage**2 + 1).reshape(hw),
            selection.reshape(hw, -1),
        )

    # -- InferenceCore -----------------------------------------------------------------------------------------------

    def _memorize(self, st: _State, f: Features, mask: mx.array, *, deep: bool, store: bool) -> None:
        """`_add_memory` (`store`) or a non-memory frame's `encode_mask`: the value of `mask` (and the new sensory)."""
        image = f.ms[3]
        h, w = f.pix.shape[1:3]
        value = self.mask_enc.value(image, f.pix, mask)
        st.last_msk = value
        if not store:
            return
        summaries = self.mask_enc.summaries(value, mask, self.pe(h, w))
        st.bank.add(f.key, f.shrinkage, value.reshape(h * w, -1), summaries)
        if deep:
            st.sensory = self.mask_enc.sensory(value, st.sensory)

    def _readout(self, st: _State, f: Features, *, first: bool) -> mx.array:
        h, w = f.pix.shape[1:3]
        if first:
            visual = st.last_msk
        else:
            read = affinity_readout(f.key, f.selection, st.bank).reshape(1, h, w, -1)
            diff = read - st.last_msk
            visual = st.last_msk + diff * self.uncert(st.last_pix, f.pix, st.last_mask, diff)
        pixel = self.pixel_fuser(f.pix, visual, st.sensory, st.last_mask)
        return self.query(pixel, st.bank.obj, self.pe(h, w))

    def _step(self, st: _State, f: Features, ti: int, *, first_frame_pred: bool) -> mx.array:
        """`InferenceCore.step` without a mask: the matte `[1, H, W, 1]` (padded) of the frame."""
        readout = self._readout(st, f, first=first_frame_pred or ti == 0)
        logits, st.sensory = self.decoder(f.ms, readout, st.sensory)
        alpha = mx.clip(logits, 0, 1)
        st.last_mask, st.last_pix = alpha, f.pix
        if first_frame_pred or ti - st.last_mem_ti >= SELECT_EVERY:
            if first_frame_pred:
                st.bank.clear()
            self._memorize(st, f, alpha, deep=True, store=True)
            st.last_mem_ti = ti
        else:
            self._memorize(st, f, alpha, deep=False, store=False)
        return alpha

    def alphas(  # noqa: PLR0913 - the loop's options
        self,
        frame: Callable[[int], mx.array],
        n: int,
        mask: mx.array,
        *,
        warmup: int,
        dilate: int,
        erode: int,
    ) -> Iterator[mx.array]:
        """`process_video`'s loop: the matte `[H, W]` float32 (evaluated) of each of `n` frames, in order.

        `frame(t)`: frame `t` as `[1, H, W, 3]` RGB in 0..1; `mask`: `[H, W]`, nonzero = object in frame 0.
        """
        mf.options(half_wino_f32=False)
        x, (top, left, h, w) = self.prepare(frame(0))
        first = self.features(x)
        closed = close_mask(mask, dilate, erode)
        pm = mx.pad(closed, [(top, x.shape[1] - h - top), (left, x.shape[2] - w - left)])[None, :, :, None]
        st = _State()
        st.sensory = mx.zeros((1, *first.pix.shape[1:3], 256), f32)
        st.last_mask, st.last_pix = pm, first.pix
        self._memorize(st, first, pm, deep=True, store=True)
        mx.eval(first, st.arrays())
        for ti in range(warmup + n):
            if ti <= warmup:
                f, first_pred, curr = first, True, 0
            else:
                f, first_pred, curr = self.features(self.prepare(frame(ti - warmup))[0]), False, ti - warmup
            alpha = self._step(st, f, curr, first_frame_pred=first_pred)
            out = alpha[0, top : top + h, left : left + w, 0]
            mx.eval(out, st.arrays())
            if ti >= warmup:
                yield out
