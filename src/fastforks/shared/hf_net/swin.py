"""Swin (v1) as a backbone, under transformers' names (its v5 names; the checkpoints have older ones, `RENAMES`)."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from . import activation

if TYPE_CHECKING:
    from . import Config

DEFAULTS = MappingProxyType({
    "num_channels": 3, "patch_size": 4, "embed_dim": 96, "depths": (2, 2, 6, 2), "num_heads": (3, 6, 12, 24),
    "window_size": 7, "mlp_ratio": 4.0, "qkv_bias": True, "hidden_act": "gelu", "layer_norm_eps": 1e-5,
    "out_features": ("stage1", "stage2", "stage3", "stage4"), "use_absolute_embeddings": False,
})  # fmt: skip


def renames(prefix: str) -> tuple[tuple[str, str], ...]:
    """The regular expressions from the checkpoints' names to these, for a backbone at `prefix` (`hf_net.Network`)."""
    at = "^" + prefix.replace(".", r"\.") + r"\."
    block = at + r"(swin\.encoder\.layers\.\d+\.blocks\.\d+\.)"
    to = prefix + r".\1"
    return (
        (at + r"(embeddings|encoder)\.", prefix + r".swin.\1."),
        (block + r"attention\.self\.(q|k|v)(?:uery|ey|alue)\.", to + r"attention.\2_proj."),
        (
            block + r"attention\.self\.relative_position_bias_table",
            to + "attention.relative_position_bias.relative_position_bias_table",
        ),
        (block + r"attention\.self\.relative_position_index$", ""),
        (at + r"swin\.layernorm\..*", ""),  # the classifier's
        (block + r"attention\.output\.dense\.", to + "attention.o_proj."),
        (block + r"intermediate\.dense\.", to + "mlp.fc1."),
        (block + r"output\.dense\.", to + "mlp.fc2."),
    )


class _RelativePositionBias(nn.Module):
    def __init__(self, heads: int, window: int) -> None:
        super().__init__()
        self.window = window
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))

    def forward(self) -> torch.Tensor:
        """`[1, heads, T, T]` for the `T` cells of a window."""
        n = self.window
        at = torch.arange(n, device=self.relative_position_bias_table.device)
        y, x = at.repeat_interleave(n), at.repeat(n)
        index = (y[:, None] - y + n - 1) * (2 * n - 1) + x[:, None] - x + n - 1
        return self.relative_position_bias_table[index].permute(2, 0, 1).contiguous()[None]


class _Attention(nn.Module):
    def __init__(self, c: Config, width: int, heads: int) -> None:
        super().__init__()
        self.num_attention_heads, self.head_dim = heads, width // heads
        self.scaling = self.head_dim**-0.5
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(width, width, bias=c.qkv_bias) for _ in range(3))
        self.o_proj = nn.Linear(width, width)
        self.relative_position_bias = _RelativePositionBias(heads, c.window_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Windows `[B * windows, T, C]`; `mask` `[windows, T, T]` is added to the logits."""
        q, k, v = (
            p(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj)
        )
        bias = self.relative_position_bias()
        if mask is not None:
            bias = bias + mask[:, None].repeat(len(x) // len(mask), 1, 1, 1)
        y = F.scaled_dot_product_attention(q, k, v, bias.expand(len(x), -1, -1, -1))
        return self.o_proj(y.transpose(1, 2).flatten(2))


class _Mlp(nn.Module):
    def __init__(self, c: Config, width: int) -> None:
        super().__init__()
        self.activation_fn = activation(c.hidden_act)
        self.fc1 = nn.Linear(width, int(c.mlp_ratio * width))
        self.fc2 = nn.Linear(int(c.mlp_ratio * width), width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation_fn(self.fc1(x)))


class SwinLayer(nn.Module):
    """Attention in windows, moved by `shift_size` cells, and the MLP."""

    def __init__(self, c: Config, width: int, heads: int, shift: int) -> None:
        """Create the layer."""
        super().__init__()
        self.window_size, self.shift_size = c.window_size, shift
        self.attention = _Attention(c, width, heads)
        self.layernorm_before = nn.LayerNorm(width, eps=c.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(width, eps=c.layer_norm_eps)
        self.mlp = _Mlp(c, width)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """The tokens `[B, H * W, C]` of a map of `size`."""
        (h, w), n, s = size, self.window_size, self.shift_size
        y = self.layernorm_before(x).unflatten(1, size)
        y = F.pad(y, (0, 0, 0, -w % n, 0, -h % n))
        if s:
            y = y.roll((-s, -s), (1, 2))
        rows, columns = y.shape[1] // n, y.shape[2] // n
        y = y.unflatten(2, (columns, n)).unflatten(1, (rows, n)).transpose(2, 3).flatten(3, 4).flatten(0, 2)
        y = self.attention(y, self._mask(rows, columns, x) if s else None)
        y = y.view(len(x), rows, columns, n, n, -1).transpose(2, 3).flatten(3, 4).flatten(1, 2)
        if s:
            y = y.roll((s, s), (1, 2))
        x = x + y[:, :h, :w].flatten(1, 2)
        return x + self.mlp(self.layernorm_after(x))

    def _mask(self, rows: int, columns: int, like: torch.Tensor) -> torch.Tensor:
        """`[windows, T, T]`: -100 between cells that the shift brought together from different sides of the map."""
        n, s = self.window_size, self.shift_size

        def side(count: int) -> torch.Tensor:
            at = torch.arange(count * n, device=like.device)
            return ((at >= count * n - n).long() + (at >= count * n - s).long()).view(count, n)

        y, x = side(rows), side(columns)
        cells = (y[:, None, :, None] * 3 + x[None, :, None, :]).flatten(2).flatten(0, 1)
        return torch.where(cells[:, None] != cells[:, :, None], -100.0, 0.0).to(like.dtype)


class _Merging(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.reduction = nn.Linear(4 * width, 2 * width, bias=False)
        self.norm = nn.LayerNorm(4 * width)

    def forward(self, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Half the resolution (rounded up), twice the channels."""
        x = x.unflatten(1, size)
        x = F.pad(x, (0, 0, 0, size[1] % 2, 0, size[0] % 2))
        x = torch.cat([x[:, row::2, column::2] for column in range(2) for row in range(2)], -1)
        return self.reduction(self.norm(x.flatten(1, 2)))


class _Stage(nn.Module):
    def __init__(self, c: Config, i: int) -> None:
        super().__init__()
        width, shift = c.embed_dim * 2**i, c.window_size // 2
        self.blocks = nn.ModuleList(SwinLayer(c, width, c.num_heads[i], shift * (j % 2)) for j in range(c.depths[i]))
        self.downsample = _Merging(width) if i < len(c.depths) - 1 else None


class _Patches(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.projection = nn.Conv2d(c.num_channels, c.embed_dim, c.patch_size, c.patch_size)


class _Embeddings(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.patch_embeddings = _Patches(c)
        self.norm = nn.LayerNorm(c.embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        conv = self.patch_embeddings.projection
        x = conv(F.pad(x, (0, -x.shape[3] % conv.stride[0], 0, -x.shape[2] % conv.stride[0])))
        return self.norm(x.flatten(2).transpose(1, 2)), (x.shape[2], x.shape[3])


class _Encoder(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_Stage(c, i) for i in range(len(c.depths)))


class _Swin(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.embeddings = _Embeddings(c)
        self.encoder = _Encoder(c)


class SwinBackbone(nn.Module):
    """The normed maps of the stages `out_features`."""

    def __init__(self, c: Config) -> None:
        """Create the network."""
        super().__init__()
        if c.use_absolute_embeddings:
            msg = "Swin with absolute position embeddings is not supported"
            raise ValueError(msg)
        self.swin = _Swin(c)
        self.widths = {
            f"stage{i + 1}": c.embed_dim * 2**i for i in range(len(c.depths)) if f"stage{i + 1}" in c.out_features
        }
        self.hidden_states_norms = nn.ModuleDict({k: nn.LayerNorm(n) for k, n in self.widths.items()})

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """`[B, 3, H, W]` -> channels-last views `[B, C, h, w]` of the tokens."""
        maps: list[torch.Tensor] = []
        x, size = self.swin.embeddings(x)
        for i, stage in enumerate(self.swin.encoder.layers):
            part: Any = stage
            for block in part.blocks:
                x = block(x, size)
            if (name := f"stage{i + 1}") in self.widths:
                maps.append(self.hidden_states_norms[name](x).unflatten(1, size).permute(0, 3, 1, 2))
            if part.downsample is not None:
                x = part.downsample(x, size)
                size = ((size[0] + 1) // 2, (size[1] + 1) // 2)
        return maps
