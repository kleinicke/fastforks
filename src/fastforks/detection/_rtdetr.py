"""Network pieces shared by the RT-DETR-style detection families (RT-DETRv2, D-FINE).

Convolution blocks with folded BatchNorm, the AIFI encoder layer, MLP, anchors and the position embedding.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.upload import capture_uploads_active, retain_for_cuda_graph
from fastforks.detection._attention import Attention
from fastforks.detection._convs import Convs
from fastforks.detection._rtdetr_consts import (
    ANCHOR_SIZE,
    HEADS,
    LN_EPS,
    POS_TEMPERATURE,
    VALID_EPS,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_T = TypeVar("_T", bound=tuple[torch.Tensor, ...])


class ConvBn(nn.Module):
    """Conv (+ folded BatchNorm bias) + activation (`ConvNormLayer`); `cv` runs it (the kernels runner swaps it)."""

    cv: Convs = Convs()

    def __init__(  # noqa: PLR0913, PLR0917 - a plain convolution's arguments
        self, cin: int, cout: int, k: int, stride: int = 1, act: str | None = None, groups: int = 1
    ) -> None:
        """Create the convolution; `act` is `"relu"`, `"silu"` or `None`."""
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, (k - 1) // 2, groups=groups)
        self.act = act

    def forward(self, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
        """`act(conv(x))`, or `relu(conv(x) + res)` with a residual (no activation of its own)."""
        if res is not None:
            return self.cv.conv_add_relu(self.conv, x, res)
        if self.act == "relu":
            return self.cv.conv_relu(self.conv, x)
        return self.cv.conv_silu(self.conv, x) if self.act == "silu" else self.cv.conv(self.conv, x)


class RepVgg(nn.Module):
    """RepVGG block in its deployed form: one 3x3 convolution (the 1x1 branch merged at load) and SiLU."""

    cv: Convs = Convs()

    def __init__(self, c: int) -> None:
        """Create the merged convolution."""
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`silu(conv(x))`."""
        return self.cv.conv_silu(self.conv, x)


class CspRep(nn.Module):
    """`CSPRepLayer`: two 1x1 branches, RepVGG blocks on the first, summed (and projected if narrower)."""

    def __init__(self, cin: int, cout: int, expansion: float, blocks: int = 3) -> None:
        """Create the branches (`blocks` RepVGG blocks)."""
        super().__init__()
        hidden = int(cout * expansion)
        self.conv1 = ConvBn(cin, hidden, 1, 1, "silu")
        self.conv2 = ConvBn(cin, hidden, 1, 1, "silu")
        self.bottlenecks = nn.Sequential(*[RepVgg(hidden) for _ in range(blocks)])
        self.conv3 = ConvBn(hidden, cout, 1, 1, "silu") if hidden != cout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`conv3(bottlenecks(conv1(x)) + conv2(x))` (kernels: `conv1` and `conv2` as one GEMM)."""
        c1, c2, cv = self.conv1.conv, self.conv2.conv, self.conv1.cv
        if cv.slices:
            y12 = cv.pair(c1, c2, x, "silu")
            h = c1.out_channels
            y = self.bottlenecks(y12[:, :h]) + y12[:, h:]
        else:
            y = self.bottlenecks(self.conv1(x)) + self.conv2(x)
        return y if self.conv3 is None else self.conv3(y)


class AifiLayer(nn.Module):
    """Post-norm transformer encoder layer with GELU, position added to queries / keys."""

    def __init__(self, d: int, ffn: int) -> None:
        """Create the layer."""
        super().__init__()
        self.self_attn = Attention(d, HEADS)
        self.linear1, self.linear2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.norm1, self.norm2 = nn.LayerNorm(d, LN_EPS), nn.LayerNorm(d, LN_EPS)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """`[B, S, d]` -> `[B, S, d]`."""
        qk = x + pos
        x = self.norm1(x + self.self_attn(qk, qk, x))
        return self.norm2(x + self.linear2(F.gelu(self.linear1(x))))


def sincos_position(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    """HybridEncoder `build_2d_sincos_position_embedding` (rows first): `[1, h * w, dim]` float32."""
    gy, gx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    omega = 1.0 / (POS_TEMPERATURE ** (torch.arange(dim // 4, dtype=torch.float32, device=device) / (dim // 4)))
    oy, ox = gy.flatten()[:, None] @ omega[None], gx.flatten()[:, None] @ omega[None]
    return torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], dim=1)[None]


class Mlp(nn.Module):
    """`layers.N` linears with ReLU (or `act = "silu"`: SiLU) between."""

    def __init__(self, cin: int, hidden: int, cout: int, n: int, act: str = "relu") -> None:
        """Create `n` linears."""
        super().__init__()
        dims = [cin] + [hidden] * (n - 1) + [cout]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in itertools.pairwise(dims))
        self.act = F.silu if act == "silu" else F.relu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the layers."""
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """RT-DETR `inverse_sigmoid` (clipped)."""
    x = x.clamp(0.0, 1.0)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


def anchors(shapes: list[tuple[int, int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Decoder `_generate_anchors`: log-odds anchors `[1, S, 4]` (inf where invalid) and the validity mask."""
    out = []
    for lvl, (h, w) in enumerate(shapes):
        gy, gx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        xy = torch.stack([(gx + 0.5) / w, (gy + 0.5) / h], dim=-1).unsqueeze(0)  # no host tensor: graph-capturable
        wh = torch.ones_like(xy) * ANCHOR_SIZE * 2.0**lvl
        out.append(torch.cat([xy, wh], dim=-1).reshape(-1, h * w, 4))
    a = torch.cat(out, dim=1)
    valid = ((a > VALID_EPS) & (a < 1 - VALID_EPS)).all(-1, keepdim=True)
    return torch.where(valid, torch.log(a / (1 - a)), torch.inf), valid


# Only keep the last grid per model. The standard 640px input needs about 350 KiB
# in half precision. A large one-off module() call must not pin its whole grid.
_TABLE_BYTES = 1 << 20


class SizeTable:
    """The last tensors made from sizes alone, for eager CUDA inference calls and the CUDA graphs captured later."""

    _last: tuple[tuple, int, Any] | None = None

    def get(self, key: tuple, like: torch.Tensor, make: Callable[[], _T]) -> _T:
        """`make()`, or its tensors of the last call with this `key`, device, dtype and matmul precision."""
        if (
            not like.is_cuda
            or torch.compiler.is_compiling()
            or not torch.is_inference_mode_enabled()
            or torch.jit.is_tracing()
            or torch.is_autocast_enabled()
        ):
            return make()
        with torch.cuda.device(like.device):
            capturing = torch.cuda.is_current_stream_capturing()
        stream = torch.cuda.current_stream(like.device).cuda_stream
        # asked here: a precision is a string, which `torch.compile` cannot trace
        key, last = (*key, like.device, like.dtype, torch.get_float32_matmul_precision()), self._last
        # Only the stream that made them may read them at once. A capture starts after a wait for the GPU, and its
        # graph keeps the tensors that it reads.
        if last is not None and last[0] == key and (capture_uploads_active() if capturing else last[1] == stream):
            retain_for_cuda_graph(*last[2])
            return last[2]
        made = make()
        if not capturing and sum(t.nbytes for t in made) <= _TABLE_BYTES:
            self._last = key, stream, made
        return made


class PositionTable(SizeTable):
    """One encoder's position embedding, calculated at the active matmul precision."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Return the AIFI embedding in the feature dtype, independent of batch size."""
        _, d, h, w = x.shape
        return self.get((h, w, d), x, lambda: (sincos_position(h, w, d, x.device).to(x.dtype),))[0]


class AnchorTable(SizeTable):
    """One decoder's anchors and validity mask for an ordered sequence of pyramid levels."""

    def __call__(self, shapes: list[tuple[int, int]], like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the grid and mask. Integer grid coordinates promote to the default floating dtype."""
        key = (tuple(shapes), torch.get_default_dtype())
        return self.get(key, like, lambda: anchors(shapes, like.device))
