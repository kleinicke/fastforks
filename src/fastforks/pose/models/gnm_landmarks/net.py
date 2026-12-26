"""The GNM Prediction networks (GLR landmarks, GMR head mesh) as Google's exported graphs compute them.

Google publishes the trained networks as TFLite files only. This is their graph as modules: a ViT-L/14 (the vendored
DINOv2 one, LayerScale folded into the weights) or a small convolutional encoder, then decoders whose learned queries
read the image tokens by cross-attention. The first cross-attention of a decoder has constant queries, so the files
hold its query projection (`query`) and its residual (`residual`, with the output bias) as constants.
"""

from __future__ import annotations

from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.depth_anything_v2 import vit_large
from fastforks.shared.depth_anything_v2.net.dinov2 import DinoVisionTransformer

from .params import EPS, EXPRESSION, IDENTITY, JOINTS, LANDMARKS, Params

PATCH = 14  # fixed: architecture (ViT-L/14)
_FREQUENCIES = tuple(10 ** (i / 6) for i in range(8))  # fixed: architecture (camera embedding, 1 to 14.68)
_STAGES = (  # fixed: architecture; (hidden channels, stride, output channels, repeats) of the inverted bottlenecks
    (192, 2, 48, 1),
    (144, 1, 48, 2),
    (288, 2, 96, 1),
    (288, 1, 96, 2),
    (768, 2, 160, 1),
    (480, 1, 160, 7),
    (800, 1, 256, 1),
    (768, 1, 256, 1),
)


def linear(layer: nn.Linear, x: torch.Tensor, *, gelu: bool = False, res: torch.Tensor | None = None) -> torch.Tensor:
    """`layer(x)`, then GELU, then `+ res`; one launch where kernels mode gave the layer a `gemm`."""
    gemm = vars(layer).get("gemm")
    if gemm is not None:
        return gemm(x, layer.weight, layer.bias, act="gelu" if gelu else "none", res=res)
    y = layer(x)
    if gelu:
        y = F.gelu(y, approximate="tanh")
    return y if res is None else res + y


def _norm(dim: int) -> nn.LayerNorm:
    return nn.LayerNorm(dim, eps=EPS)


class Attention(nn.Module):
    """Multi-head attention of `x` on `context`; `qk` / `value`: the widths of queries and keys, and of values."""

    def __init__(self, dim: int, heads: int, qk: int | None = None, value: int | None = None) -> None:
        """The four projections."""
        super().__init__()
        self.heads = heads
        self.k = nn.Linear(dim, qk or dim)
        self.v = nn.Linear(dim, value or dim)
        self.q = nn.Linear(dim, qk or dim)
        self.out = nn.Linear(value or dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`[B, N, D]`, `[B, M, D]` -> `res +` the attention `[B, N, D]`."""
        q = linear(self.q, x).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        return linear(self.out, attend(q, self, context), res=res)


def attend(q: torch.Tensor, attention: Attention | First, context: torch.Tensor) -> torch.Tensor:
    """The attention output `[B, N, V]` of the queries `[B, H, N, d]` on `context`, before the output projection."""
    k, v = (linear(f, context).unflatten(-1, (attention.heads, -1)).transpose(1, 2) for f in (attention.k, attention.v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


class First(nn.Module):
    """A decoder's first cross-attention: `count` constant queries read `context` `[B, M, D]`."""

    def __init__(self, dim: int, heads: int, count: int) -> None:
        """The projections and the constant queries."""
        super().__init__()
        self.heads = heads
        self.norm = _norm(dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim, bias=False)
        self.query = nn.Parameter(torch.empty(1, heads, count, dim // heads))
        self.residual = nn.Parameter(torch.empty(1, count, dim))

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """`[B, count, D]`."""
        q = self.query.expand(context.shape[0], -1, -1, -1)
        return linear(self.out, attend(q, self, self.norm(context))) + self.residual


class Mlp(nn.Module):
    """LayerNorm and a GELU MLP."""

    def __init__(self, dim: int, hidden: int) -> None:
        """The norm and both layers."""
        super().__init__()
        self.norm = _norm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-norm block: `x + mlp(norm(x))`."""
        return linear(self.fc2, linear(self.fc1, self.norm(x), gelu=True), res=x)

    def from_normed(self, x: torch.Tensor) -> torch.Tensor:
        """The landmark networks after a cross-attention: the residual is the normalised input."""
        x = self.norm(x)
        return linear(self.fc2, linear(self.fc1, x, gelu=True), res=x)


class SelfAttention(nn.Module):
    """A pre-norm self-attention block."""

    def __init__(self, dim: int, heads: int, qk: int | None = None, value: int | None = None) -> None:
        """The norm and the attention."""
        super().__init__()
        self.norm = _norm(dim)
        self.attn = Attention(dim, heads, qk, value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x + attention(norm(x))`."""
        y = self.norm(x)
        return self.attn(y, y, x)


class CrossAttention(nn.Module):
    """A pre-norm cross-attention block."""

    def __init__(self, dim: int, heads: int) -> None:
        """Both norms and the attention."""
        super().__init__()
        self.norm = _norm(dim)
        self.norm_context = _norm(dim)
        self.attn = Attention(dim, heads)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """`x + attention(norm(x), norm(context))`."""
        return self.attn(self.norm(x), self.norm_context(context), x)


class Bottleneck(nn.Module):
    """Expand, depthwise 3x3, project (ReLU6 / ReLU fused; BatchNorm is folded into the convolutions)."""

    def __init__(self, channels: int, hidden: int, stride: int, out: int) -> None:
        """The three convolutions."""
        super().__init__()
        self.stride = stride
        self.skip = stride == 1 and channels == out
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, 3, stride, padding=0 if stride > 1 else 1, groups=hidden)
        self.project = nn.Conv2d(hidden, out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, H, W]` -> `[B, out, H / stride, W / stride]`."""
        y = self.widen(x)
        y = F.relu(self.depthwise(F.pad(y, (0, 1, 0, 1)) if self.stride > 1 else y))  # TensorFlow's SAME padding
        y = self.project(y)
        return x + y if self.skip else y

    def widen(self, x: torch.Tensor) -> torch.Tensor:
        """The first convolution and its ReLU."""
        return F.relu(self.expand(x))

    def widen_cuda(self, x: torch.Tensor) -> torch.Tensor:
        """`widen` with bias and ReLU inside the convolution (4 faces: 5.1 -> 3.6 ms; the 3x3 ones get slower)."""
        if torch.compiler.is_compiling() or torch.jit.is_tracing():
            return Bottleneck.widen(self, x)
        c = self.expand
        return torch.cudnn_convolution_relu(x, c.weight, c.bias, (1, 1), (0, 0), (1, 1), 1)


class Convs(nn.Module):
    """The convolutions of the small network's encoder: `[B, 3, 448, 448]` -> `[B, D, 28, 28]`."""

    def __init__(self) -> None:
        """The stem and the bottlenecks."""
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, 2)
        stages, channels = [], 32
        for hidden, stride, out, repeats in _STAGES:
            for _ in range(repeats):
                stages.append(Bottleneck(channels, hidden, stride, out))
                channels = out
        self.stages = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The features of normalised crops."""
        return self.stages(F.relu(self.stem(F.pad(x, (0, 1, 0, 1)))))


class ConvEncoder(nn.Module):
    """The small network's encoder: 28 x 28 features -> 10 x 10 tokens -> two transformer blocks."""

    def __init__(self, dim: int) -> None:
        """The convolutions and the transformer blocks."""
        super().__init__()
        self.convs = Convs()
        self.resample = nn.Parameter(torch.empty(28, 10))
        self.blocks = nn.ModuleList(
            nn.ModuleList((SelfAttention(dim, 8, 8 * 24, 8 * 96), Mlp(dim, 4 * dim))) for _ in range(2)
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, 448, 448]` -> `[B, 100, D]`."""
        x = self.convs(image)
        x = (self.resample.mT @ (x @ self.resample)).flatten(2).mT.contiguous()
        for attention, mlp in self.blocks:  # ty: ignore[not-iterable] - pairs
            x = mlp(attention(x))
        return x


def vit(size: int) -> DinoVisionTransformer:
    """The ViT-L/14 with one register token and no LayerScale (folded), without initialisation."""
    with mock.patch.object(DinoVisionTransformer, "init_weights", return_value=None):
        return vit_large(
            img_size=size,
            patch_size=PATCH,
            init_values=None,
            ffn_layer="mlp",
            block_chunks=0,
            num_register_tokens=1,
            interpolate_offset=0.0,
        )


class LandmarkDecoder(nn.Module):
    """Image tokens -> crop positions (-1..1) and log variances of the 729 landmarks (GLR)."""

    def __init__(self, p: Params) -> None:
        """The decoder of `p`."""
        super().__init__()
        self.neck = nn.Linear(p.dim, p.dim)
        self.tokens = First(p.dim, p.heads, p.queries)
        self.tokens_mlp = Mlp(p.dim, p.hidden)
        self.blocks = nn.ModuleList(
            nn.ModuleList((SelfAttention(p.dim, p.heads), Mlp(p.dim, p.hidden))) for _ in range(2)
        )
        self.landmarks = First(p.dim, p.heads, LANDMARKS)
        self.landmarks_mlp = Mlp(p.dim, p.hidden)
        self.norms = nn.ModuleList(_norm(p.dim) for _ in range(p.layers + 1))
        self.steps = nn.ModuleList(nn.Linear(p.dim, 2) for _ in range(p.layers + 1))
        self.layers = nn.ModuleList(
            nn.ModuleList((CrossAttention(p.dim, p.heads), Mlp(p.dim, p.hidden))) for _ in range(p.layers)
        )
        self.log_variance = nn.Linear(p.dim, 1)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`[B, M, D]` -> positions `[B, 729, 2]` and log variances `[B, 729]`, float32."""
        tokens = F.gelu(self.neck(tokens), approximate="tanh")
        extra = self.tokens_mlp.from_normed(self.tokens(tokens))
        for attention, mlp in self.blocks:  # ty: ignore[not-iterable] - pairs
            extra = mlp(attention(extra))
        context = torch.cat((extra, tokens), 1)
        x = self.landmarks_mlp.from_normed(self.landmarks(context))
        y = self.norms[0](x)
        position = self.steps[0](y).float()
        for (attention, mlp), norm, step in zip(self.layers, self.norms[1:], self.steps[1:], strict=True):  # ty: ignore[not-iterable] - pairs
            x = mlp.from_normed(attention(x, context))
            y = norm(x)
            position = position + step(y).float()
        return position, self.log_variance(y).float()[..., 0]


class MeshDecoder(nn.Module):
    """Image tokens and the camera -> the GNM head's parameters (GMR)."""

    def __init__(self, p: Params) -> None:
        """The decoder of `p`."""
        super().__init__()
        self.camera = nn.Sequential(nn.Linear(48, 256), _norm(256), nn.GELU("tanh"), nn.Linear(256, p.dim))
        self.tokens = First(p.dim, p.heads, p.queries)
        self.tokens_mlp = Mlp(p.dim, p.hidden)
        self.layers = nn.ModuleList(
            nn.ModuleList((SelfAttention(p.dim, p.heads), CrossAttention(p.dim, p.heads), Mlp(p.dim, p.hidden)))
            for _ in range(p.layers)
        )
        self.norm = _norm(p.dim)
        self.rotations = nn.Linear(p.dim, 6 * JOINTS)
        self.translation = nn.Linear(p.dim, 3)
        self.identity = nn.Linear(p.dim, IDENTITY)
        self.expression = nn.Linear(p.dim, EXPRESSION)

    def forward(self, tokens: torch.Tensor, camera: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`[B, M, D]`, camera features `[B, 48]` -> 6D rotations, raw translation, identity, expression (float32)."""
        context = torch.cat((self.camera(camera.to(tokens.dtype))[:, None], tokens), 1)
        x = self.tokens_mlp(self.tokens(context))
        for attention, cross, mlp in self.layers:  # ty: ignore[not-iterable] - triples
            x = mlp(cross(attention(x), context))
        x = self.norm(x)
        heads = (self.rotations, self.translation, self.identity, self.expression)
        return tuple(head(x[:, i]).float() for i, head in enumerate(heads, 4))


def camera_features(cameras: torch.Tensor, size: int) -> torch.Tensor:
    """The 48 Fourier features of the crops' cameras `[B, 3, 3]` (float32 pixels of the crop)."""
    f = torch.stack((cameras[:, 0, 0], cameras[:, 1, 1], cameras[:, 0, 0]), -1)
    centre = torch.stack((size / 2 - cameras[:, 0, 2], size / 2 - cameras[:, 1, 2], torch.full_like(f[:, 0], size)), -1)
    x = (centre / f)[:, None] * f.new_tensor(_FREQUENCIES)[:, None]
    return torch.stack((x.sin(), x.cos()), -1).flatten(1)
