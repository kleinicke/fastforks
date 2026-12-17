"""Table Transformer (ResNet-18 + pre-norm encoder-decoder transformer) for inference, BatchNorm folded into the convs.

State-dict names follow the official checkpoint, with `backbone.0.body.` shortened to `backbone.` and every
`bnN` / `downsample.1` merged into the preceding convolution's bias by `fold_frozen_bn`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.detection._attention import Attention
from fastforks.detection._fold import fold_bn_into

from .params import LN_EPS, POS_TEMPERATURE, Arch

FROZEN_BN_EPS = 1e-5  # fixed: the `FrozenBatchNorm2d` of the vendored DETR backbone
BLOCKS = (2, 2, 2, 2)  # fixed: ResNet-18 BasicBlocks per stage
BACKBONE_CHANNELS = 512  # fixed: ResNet-18 `layer4`


class BasicBlock(nn.Module):
    """torchvision `BasicBlock` (stride on the first 3x3), BatchNorm folded into the conv biases."""

    def __init__(self, cin: int, cout: int, stride: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride)) if cin != cout or stride != 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`relu(conv2(relu(conv1(x))) + shortcut(x))`."""
        out = self.conv2(F.relu(self.conv1(x)))
        return F.relu(out + (x if self.downsample is None else self.downsample(x)))


class ResNet18(nn.Module):
    """ResNet-18 up to `layer4` (stride 32)."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3)
        layers, cin = [], 64
        for i, n in enumerate(BLOCKS):
            cout = 64 << i
            layers.append(
                nn.Sequential(*[BasicBlock(cin if j == 0 else cout, cout, 2 if i and j == 0 else 1) for j in range(n)])
            )
            cin = cout
        self.layer1, self.layer2, self.layer3, self.layer4 = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised image -> stride-32 features."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 3, 2, 1)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


def ffn(x: torch.Tensor, lin1: nn.Linear, lin2: nn.Linear) -> torch.Tensor:
    """`linear2(relu(linear1(x)))`."""
    return lin2(F.relu(lin1(x)))


class EncoderLayer(nn.Module):
    """Pre-norm encoder layer (`normalize_before`); the positional embedding is added to the queries and keys only."""

    def __init__(self, d: int, heads: int, hidden: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.self_attn = Attention(d, heads)
        self.linear1, self.linear2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.norm1, self.norm2 = nn.LayerNorm(d, LN_EPS), nn.LayerNorm(d, LN_EPS)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """`[B, S, d]` -> `[B, S, d]`."""
        h = self.norm1(x)
        qk = h + pos
        x = x + self.self_attn(qk, qk, h)
        return x + ffn(self.norm2(x), self.linear1, self.linear2)


class DecoderLayer(nn.Module):
    """Pre-norm decoder layer: self-attention over the queries, cross-attention over the memory, FFN."""

    def __init__(self, d: int, heads: int, hidden: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.self_attn, self.multihead_attn = Attention(d, heads), Attention(d, heads)
        self.linear1, self.linear2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d, LN_EPS) for _ in range(3))

    def forward(self, x: torch.Tensor, mem: torch.Tensor, pos: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        """`[B, Q, d]` queries over `[B, S, d]` memory -> `[B, Q, d]`."""
        h = self.norm1(x)
        qk = h + qpos
        x = x + self.self_attn(qk, qk, h)
        x = x + self.multihead_attn(self.norm2(x) + qpos, mem + pos, mem)
        return x + ffn(self.norm3(x), self.linear1, self.linear2)


class Transformer(nn.Module):
    """Encoder and decoder stacks with their final norms (checkpoint names `encoder.layers.N`, `encoder.norm`, ...)."""

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(EncoderLayer(a.d_model, a.heads, a.ffn) for _ in range(a.enc_layers))
        self.encoder.norm = nn.LayerNorm(a.d_model, LN_EPS)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(DecoderLayer(a.d_model, a.heads, a.ffn) for _ in range(a.dec_layers))
        self.decoder.norm = nn.LayerNorm(a.d_model, LN_EPS)


class Mlp(nn.Module):
    """The box head: `layers.N` linears with ReLU between."""

    def __init__(self, d: int, out: int, n: int = 3) -> None:
        """Create the parameters."""
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(d, d if i < n - 1 else out) for i in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[..., d]` -> `[..., out]`."""
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def sine_position(h: int, w: int, d: int, device: torch.device) -> torch.Tensor:
    """DETR `PositionEmbeddingSine` (normalised, no padding mask): `[1, h * w, d]` float32, rows first."""
    half = d // 2
    scale = 2 * math.pi
    y = torch.arange(1, h + 1, dtype=torch.float32, device=device) / (h + 1e-6) * scale
    x = torch.arange(1, w + 1, dtype=torch.float32, device=device) / (w + 1e-6) * scale
    dim_t = torch.arange(half, dtype=torch.float32, device=device)
    dim_t = POS_TEMPERATURE ** (2 * (dim_t // 2) / half)
    py, px = y[:, None] / dim_t, x[:, None] / dim_t  # [h, half], [w, half]
    py = torch.stack((py[:, 0::2].sin(), py[:, 1::2].cos()), dim=2).flatten(1)
    px = torch.stack((px[:, 0::2].sin(), px[:, 1::2].cos()), dim=2).flatten(1)
    pos = torch.cat((py[:, None, :].expand(h, w, half), px[None, :, :].expand(h, w, half)), dim=2)
    return pos.reshape(1, h * w, d)


class TableTransformer(nn.Module):
    """TATR: image -> class logits `[B, Q, classes + 1]` and boxes `[B, Q, 4]` (sigmoid, centre x/y, w/h)."""

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        self.backbone = ResNet18()
        self.input_proj = nn.Conv2d(BACKBONE_CHANNELS, a.d_model, 1)
        self.transformer = Transformer(a)
        self.query_embed = nn.Embedding(a.num_queries, a.d_model)
        self.class_embed = nn.Linear(a.d_model, a.num_classes + 1)
        self.bbox_embed = Mlp(a.d_model, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised `[B, 3, h, w]` -> (logits, boxes)."""
        src = self.input_proj(self.backbone(x))
        b, d, h, w = src.shape
        pos = sine_position(h, w, d, src.device).to(src.dtype)
        mem = src.flatten(2).transpose(1, 2)
        for layer in self.transformer.encoder.layers:  # ty: ignore[not-iterable]
            mem = layer(mem, pos)  # ty: ignore[call-non-callable]
        mem = self.transformer.encoder.norm(mem)  # ty: ignore[call-non-callable]
        qpos = self.query_embed.weight.to(mem.dtype).unsqueeze(0).expand(b, -1, -1)
        out = torch.zeros_like(qpos)
        for layer in self.transformer.decoder.layers:  # ty: ignore[not-iterable]
            out = layer(out, mem, pos, qpos)  # ty: ignore[call-non-callable]
        out = self.transformer.decoder.norm(out).to(self.class_embed.weight.dtype)  # ty: ignore[call-non-callable]
        return self.class_embed(out), self.bbox_embed(out).sigmoid()


def fold_frozen_bn(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint state dict -> the same for `TableTransformer`: `backbone.0.body.` -> `backbone.`, BatchNorm folded.

    `y = (conv(x) - mean) * w / sqrt(var + eps) + b` (computed in float64). A missing or reshaped convolution is left
    as is (the bias still folded), so the strict load names it in the network's keys.
    """
    sd = {k.replace("backbone.0.body.", "backbone."): v for k, v in sd.items()}
    bns = [k.removesuffix(".running_var") for k in sd if k.endswith(".running_var")]
    out = {k: v for k, v in sd.items() if k.rsplit(".", 1)[0] not in bns}
    for bn in bns:
        head, _, last = bn.rpartition(".")
        conv = f"{head}.conv{last.removeprefix('bn')}" if last.startswith("bn") else f"{head}.0"  # `downsample.1`
        out.update(fold_bn_into(sd, bn, conv, FROZEN_BN_EPS))
    return out
