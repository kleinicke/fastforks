"""RAFT-style pieces several flow families share (portable PyTorch).

`convex_upsample`: RAFT's learned 3x3 convex upsampling (RAFT, SEA-RAFT, FlowSeek, ReCoVER). `corr_pyramid` /
`corr_lookup`: SEA-RAFT's correlation pyramid (fmap2 halved bilinearly per level, not the pooled volume of RAFT) and
its window lookup (SEA-RAFT, FlowSeek); `pooled_pyramid` the average-pooled volume of RAFT and MemFlow;
`window_corr` the same windows without the volume (RAFT, MemFlow, SEA-RAFT,
FlowSeek when the volume does not fit). The kernels modes replace them with `flow_upsample.convex` and the fused
correlation lookups. `coords_grid`: the pixel grid (RAFT, SEA-RAFT, FlowSeek, MemFlow, MegaFlow). SEA-RAFT's network
modules with upstream's parameter names: `ResNetFPN` and `BasicUpdateBlock` (SEA-RAFT, FlowSeek), `ConvNextBlock`
(also ReCoVER, MEMFOF) with its kernels version `fuse_convnext`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.export_sampling import export_bilinear
from fastforks._core.memory import fits_free_memory
from fastforks._core.patch import override
from fastforks._core.sampling import correlation_grid, grid_sample, separable_windows
from fastforks._core.tracing import in_onnx_export
from fastforks.shared.bn_fold import fold_bn

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.kernels.dpt_fused import DptFused


def convex_upsample(flow: torch.Tensor, mask: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """Flow `[B, C, h, w]` at 1/`factor` -> `factor` times it at full size: convex 3x3 combination by `mask` logits.

    `mask`: `[B, 9 * factor^2, h, w]`, a softmax over the 9 neighbours per output sub-pixel.
    """
    b, c, h, w = flow.shape
    m = torch.softmax(mask.view(b, 1, 9, factor, factor, h, w), dim=2)
    up = F.unfold(factor * flow, kernel_size=3, padding=1).view(b, c, 9, 1, 1, h, w)
    up = torch.sum(m * up, dim=2)
    return up.permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * factor, w * factor)


def pooled_pyramid(fmap1: torch.Tensor, fmap2: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Average-pool the RAFT and MemFlow correlation maps, returning [B * h * w, 1, h_l, w_l] per level."""
    b, c, h, w = fmap1.shape
    corr = (fmap1.flatten(2).transpose(1, 2) @ fmap2.flatten(2)).div_(math.sqrt(c))
    # Pooling acts on the last two axes only. Group the independent query columns as channels
    # for ONNX. Pooling [32400, 1, 135, 240] needs a 20.97 GB scratch buffer during TensorRT
    # 11.4 autotuning at 1080p. [135, 240, 135, 240] is a view and avoids that allocation.
    rows = b * h * w
    corr = corr.reshape(b * h, w, h, w) if in_onnx_export() else corr.reshape(rows, 1, h, w)
    out = [corr.reshape(rows, 1, h, w)]
    for _ in range(levels - 1):
        corr = F.avg_pool2d(corr, kernel_size=2, stride=2)
        out.append(corr.reshape(rows, 1, *corr.shape[-2:]))
    return out


def corr_pyramid(fmap1: torch.Tensor, fmap2: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Correlation of fmap1 with fmap2 halved `l` times (bilinear), `[B * h * w, 1, h2, w2]` per level."""
    b, c, h, w = fmap1.shape
    f1 = fmap1.reshape(b, c, h * w).transpose(1, 2)
    out = []
    for level in range(levels):
        h2, w2 = fmap2.shape[-2:]
        corr = torch.matmul(f1, fmap2.reshape(b, c, h2 * w2)).div_(math.sqrt(c))  # in place: the peak memory
        out.append(corr.reshape(b * h * w, 1, h2, w2))
        if level + 1 < levels:  # no halving after the last level
            fmap2 = F.interpolate(fmap2, scale_factor=0.5, mode="bilinear", align_corners=False)
    return out


def corr_lookup(pyramid: list[torch.Tensor], coords: torch.Tensor, radius: int) -> torch.Tensor:
    """Correlation windows around `coords` `[B, 2, h, w]` on every level -> `[B, levels * (2r + 1)^2, h, w]`."""
    side = 2 * radius + 1
    d = torch.linspace(-radius, radius, side, device=coords.device)
    separate = separable_windows(coords, radius)
    delta = None
    if not separate:
        dy, dx = torch.meshgrid(d, d, indexing="ij")
        delta = torch.stack([dy, dx], dim=-1).view(1, side, side, 2)  # as upstream: (dy, dx) offsets (x, y)
    b, _, h, w = coords.shape
    centroids = coords.permute(0, 2, 3, 1).reshape(b * h * w, 1, 1, 2)
    out = []
    for i, corr in enumerate(pyramid):
        ch, cw = corr.shape[-2:]
        if delta is None:
            grid = correlation_grid(centroids / 2**i, d, (ch, cw))
        else:
            gx, gy = (centroids / 2**i + delta).split([1, 1], dim=-1)
            grid = torch.cat([2 * gx / (cw - 1) - 1, 2 * gy / (ch - 1) - 1], dim=-1)
        # A compact pyramid stores half values. Gather only the four neighbours before
        # interpolating in the grid's float32 precision. Casting the whole volume defeats the saving.
        sample = export_bilinear if corr.dtype != grid.dtype else grid_sample
        out.append(sample(corr, grid, align_corners=True).view(b, h, w, -1))
    return torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous()


WINDOW_CHUNK_BYTES = 256 << 20  # fixed: the gathered fmap2 rows of one chunk of pixels in `_patch_windows`


def window_corr(
    fmap1: torch.Tensor,
    fmap2s: list[torch.Tensor],
    coords: torch.Tensor,
    radius: int,
    volumes: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """`corr_lookup` over the correlation of fmap1 with each map of `fmap2s`, without the all-pairs volume.

    Sampling is linear, so a window of the volume (bilinear, zeros outside) is fmap1 dotted with fmap2 sampled at the
    window's points, and a level pooled or halved over fmap2's pixels is the correlation with fmap2 pooled or halved
    the same way: the same values in O(h w) memory (RAFT-large at 1080p: no 5.6 GB fp32 pyramid), slower than the
    lookup in the volume (`_patch_windows`). `fmap2s`: the per-level fmap2 `[B, C, h_l, w_l]` (RAFT: average-pooled,
    SEA-RAFT: halved bilinearly); `coords` `[B, 2, h, w]` (x, y) at level 0, halved per level.
    `volumes`: levels whose volume `[B h w, 1, h_l, w_l]` is at hand (`level_volume`), looked up there.
    Returns `[B, levels * (2r + 1)^2, h, w]`, `corr_lookup`'s layout.
    """
    b, c, h, w = fmap1.shape
    n = h * w
    side = 2 * radius + 1
    k = side * side
    out = fmap1.new_empty((b, len(fmap2s), k, n))
    f1 = (fmap1 / math.sqrt(c)).reshape(b, c, n).transpose(1, 2)  # [B, n, C]
    xy = coords.permute(0, 2, 3, 1).reshape(b, n, 2)
    for level, f2 in enumerate(fmap2s):
        if volumes is not None and level in volumes:
            out[:, level] = _volume_windows(volumes[level], xy / 2**level, radius).view(b, n, k).transpose(1, 2)
        else:
            out[:, level] = _patch_windows(f1, f2, xy / 2**level, radius)
    return out.view(b, len(fmap2s) * k, h, w)


def _window_grid(xy: torch.Tensor, radius: int, size: tuple[int, int]) -> torch.Tensor:
    """`corr_lookup`'s sampling grid around `xy` `[..., 2]` on a `size` (h, w) map -> `[..., k, 2]`, align_corners."""
    side = 2 * radius + 1
    d = torch.linspace(-radius, radius, side, device=xy.device, dtype=xy.dtype)
    if xy.dtype == torch.float32 and separable_windows(xy, radius):
        return correlation_grid(xy, d, size, multiply=True).view(*xy.shape[:-1], side * side, 2)
    da, db = torch.meshgrid(d, d, indexing="ij")
    delta = torch.stack([da, db], dim=-1).view(side * side, 2)  # corr_lookup's window order
    # a 1-pixel axis: any finite coordinate samples its one row / column (RAFT leaves it unnormalised)
    h, w = size
    norm = torch.tensor([2 / max(w - 1, 1), 2 / max(h - 1, 1)], device=xy.device, dtype=xy.dtype)
    return (xy[..., None, :] + delta) * norm - 1


def _volume_windows(volume: torch.Tensor, xy: torch.Tensor, radius: int) -> torch.Tensor:
    """The windows around `xy` `[B, n, 2]` in one level's volume `[B n, 1, h_l, w_l]` -> `[B n, 1, 1, k]`."""
    grid = _window_grid(xy, radius, (volume.shape[-2], volume.shape[-1])).flatten(0, 1)[:, None]
    return grid_sample(volume, grid, align_corners=True)


def _patch_windows(f1: torch.Tensor, f2: torch.Tensor, xy: torch.Tensor, radius: int) -> torch.Tensor:
    """The windows of one level from fmap1 `[B, n, C]` (over sqrt(C)) and its fmap2 `[B, C, h_l, w_l]` -> `[B, k, n]`.

    The (2r+1)^2 points of a window share one sub-pixel offset, so its bilinear samples blend the dot products at the
    (2r+2)^2 whole pixels under it with that offset's four weights: row gathers of fmap2 (zeros outside, as
    grid_sample's padding) instead of 4 taps per point. Pixels go in chunks of about `WINDOW_CHUNK_BYTES` of rows.
    """
    b, n, c = f1.shape
    hh, ww = f2.shape[-2:]
    side = 2 * radius + 1
    p = side + 1
    rows = torch.cat([f2.reshape(b, c, hh * ww).transpose(1, 2), f2.new_zeros(b, 1, c)], dim=1)  # last: outside
    corner = (xy - radius).floor()
    frac = xy - radius - corner
    corner = corner.long()
    # a 1-pixel axis: grid_sample (align_corners) samples its one row / column at any coordinate
    if ww == 1:
        corner[..., 0], frac[..., 0] = 0, 0
    if hh == 1:
        corner[..., 1], frac[..., 1] = 0, 0
    offs = torch.arange(p, device=f1.device)
    out = f1.new_empty((b, side * side, n))
    step = max(1, WINDOW_CHUNK_BYTES // (b * p * p * c * f1.element_size()))
    for s in range(0, n, step):
        m = min(n, s + step) - s
        ix = (corner[:, s : s + m, 0, None] + (offs if ww > 1 else 0 * offs))[:, :, :, None].expand(b, m, p, p)
        iy = (corner[:, s : s + m, 1, None] + (offs if hh > 1 else 0 * offs))[:, :, None, :].expand(b, m, p, p)
        inside = (ix >= 0) & (ix < ww) & (iy >= 0) & (iy < hh)
        index = torch.where(inside, iy * ww + ix, hh * ww).reshape(b, m * p * p, 1).expand(-1, -1, c)
        dots = torch.matmul(torch.gather(rows, 1, index).view(b, m, p * p, c), f1[:, s : s + m, :, None])
        dots = dots.view(b, m, p, p)  # [B, m, x, y]
        fx, fy = frac[:, s : s + m, 0, None, None], frac[:, s : s + m, 1, None, None]
        top = dots[:, :, :-1, :-1] * (1 - fx) + dots[:, :, 1:, :-1] * fx
        bottom = dots[:, :, :-1, 1:] * (1 - fx) + dots[:, :, 1:, 1:] * fx
        out[:, :, s : s + m] = (top * (1 - fy) + bottom * fy).reshape(b, m, side * side).transpose(1, 2)
    return out


def volume_wont_fit(fmap1: torch.Tensor, fmap2: torch.Tensor, levels: int) -> bool:
    """`corr="auto"`: whether the pyramid of fmap1 with fmap2 halved per level would not fit in free device memory.

    Never while exporting or compiling (the volume path is the traced one).
    """
    if in_onnx_export() or torch.compiler.is_compiling() or torch.jit.is_tracing():
        return False
    b, _, h, w = fmap1.shape
    cells = sum((fmap2.shape[-2] >> i) * (fmap2.shape[-1] >> i) for i in range(levels))
    return not fits_free_memory(b * h * w * cells * fmap1.element_size(), fmap1.device)


def window_lookup(  # noqa: PLR0913 - the maps, the pyramid and its two options
    fmap1: torch.Tensor,
    fmap2: torch.Tensor,
    levels: int,
    radius: int,
    *,
    pool: str = "bilinear",
    keep_fitting: bool = False,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The windows of the correlation pyramid by `window_corr`, as a function of the coordinates.

    `pool`: how the volume's levels shrink over fmap2's pixels, so how fmap2 shrinks here: "bilinear" (halved,
    `corr_pyramid`: SEA-RAFT, FlowSeek) or "avg" (2 x 2 average pooling: RAFT, MemFlow). `keep_fitting`: build the
    volumes of the coarse levels that fit (`corr="auto"`: each windowed level costs as much as the finest).
    """
    maps = [fmap2]
    for _ in range(levels - 1):
        prev = maps[-1]
        maps.append(
            F.avg_pool2d(prev, kernel_size=2, stride=2)
            if pool == "avg"
            else F.interpolate(prev, scale_factor=0.5, mode="bilinear", align_corners=False)
        )
    volumes: dict[int, torch.Tensor] = {}
    if keep_fitting:  # coarsest first: the small levels' volumes, only the big ones windowed
        b, _, h, w = fmap1.shape
        for level in reversed(range(levels)):
            if not fits_free_memory(b * h * w * maps[level][0, 0].numel() * fmap1.element_size(), fmap1.device):
                break
            volumes[level] = level_volume(fmap1, maps[level])
    return lambda coords: window_corr(fmap1, maps, coords, radius, volumes)


def level_volume(fmap1: torch.Tensor, fmap2: torch.Tensor) -> torch.Tensor:
    """The correlation volume of fmap1 with one level's fmap2 over sqrt(C), `[B h w, 1, h_l, w_l]` (`window_corr`)."""
    b, c, h, w = fmap1.shape
    vol = torch.bmm((fmap1 / math.sqrt(c)).reshape(b, c, h * w).transpose(1, 2), fmap2.reshape(b, c, -1))
    return vol.view(b * h * w, 1, *fmap2.shape[-2:])


def pyramid_lookup(
    fmap1: torch.Tensor, fmap2: torch.Tensor, levels: int, radius: int, corr: str = "volume"
) -> Callable[[torch.Tensor], torch.Tensor]:
    """`corr_lookup` over `corr_pyramid(fmap1, fmap2, levels)` as a function of the coordinates.

    `corr`: "volume" builds the pyramid; "window" keeps fmap1 and the halved fmap2 (`window_lookup`); "auto" picks
    "window" when the pyramid would not fit (`volume_wont_fit`). Dropping the lookup frees the pyramid or the maps.
    """
    if corr == "window" or (corr == "auto" and volume_wont_fit(fmap1, fmap2, levels)):
        return window_lookup(fmap1, fmap2, levels, radius, keep_fitting=corr == "auto")
    pyramid = corr_pyramid(fmap1, fmap2, levels)
    return lambda coords: corr_lookup(pyramid, coords, radius)


def kernel_lookup(
    fmap1: torch.Tensor, fmap2: torch.Tensor, levels: int, scale: float | None = None
) -> Callable[[torch.Tensor], torch.Tensor]:
    """`corr_lookup`'s windows of radius 4 by the `raft_flow` kernels, without a volume, as a function of `coords`.

    Both ways to shrink the volume over fmap2 (`window_lookup`'s `pool`) average 2 x 2 pixels, which commutes with the
    dot product, so only the pooled fmap2 is kept. fp16 features, fp32 sums and weights. The windows `[B, 81 * levels,
    h, w]` are fp16 and channels-last; zero channels follow in memory for a conv (`pad8`). `scale`: default `C ** -0.5`.
    """
    from fastforks.kernels import raft_flow  # noqa: PLC0415 - kernels only
    from fastforks.kernels.cudnn_hacc import first_channels  # noqa: PLC0415

    b, c, h, w = fmap1.shape
    if fmap1.shape != fmap2.shape:
        msg = f"The lookup needs two feature maps of one shape, got {tuple(fmap1.shape)} and {tuple(fmap2.shape)}"
        raise ValueError(msg)
    k, name = raft_flow.load(fmap1.device), f"corr_tile_c{c}_r4" + ("_l1" if levels == 1 else "")
    left = fmap1.to(torch.float16).permute(0, 2, 3, 1).contiguous()
    maps = [x.permute(0, 2, 3, 1) for x in raft_flow.feature_pyramid(fmap2, levels)]
    side, factor = 81 * levels, c**-0.5 if scale is None else scale
    wide = side + -side % 8

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        xy = coords.float().permute(0, 2, 3, 1).contiguous()
        out = left.new_empty((b, h, w, wide))
        for i in range(b):
            raft_flow.corr_lookup(k, name, left[i], [x[i] for x in maps], h, w, xy[i], out[i], wide, factor)
        return first_channels(out.permute(0, 3, 1, 2), side)

    return lookup


def kernel_flow_lookup(fmap1: torch.Tensor, fmap2: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """`kernel_lookup` of one level around each pixel's match, as a function of the flow."""
    lookup = kernel_lookup(fmap1, fmap2, 1)
    grid = coords_grid(fmap1.shape[0], *fmap1.shape[-2:], fmap1.device)
    return lambda flow: lookup(grid + flow)


class EncoderConfig(Protocol):
    """The config fields `ResNetFPN` reads."""

    @property
    def blocks(self) -> tuple[int, int, int]: ...  # BasicBlocks per stage: resnet18 (2, 2, 2), resnet34 (3, 4, 6)
    @property
    def block_dims(self) -> tuple[int, int, int]: ...
    @property
    def initial_dim(self) -> int: ...


def conv1x1(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=1, stride=stride, padding=0)


def conv3x3(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1)


class BasicBlock(nn.Module):
    """Two 3 x 3 conv-bn-relu with a residual (1 x 1 conv-bn projection when the shape changes) and a final relu."""

    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        """Build the block."""
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.conv2 = conv3x3(cout, cout)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)
        self.downsample: nn.Module | None = None
        if stride != 1 or cin != cout:
            # upstream: downsample = Sequential(conv1x1, bn3) with bn3 shared; SEA-RAFT's safetensors keep its tensors
            # once (as `bn3.*`), FlowSeek's checkpoints also as `downsample.1.*`; so the projection conv sits alone at
            # `downsample.0` and bn3 follows it
            self.bn3 = nn.BatchNorm2d(cout)
            self.downsample = nn.Sequential(conv1x1(cin, cout, stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Residual block."""
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.relu(self.bn2(self.conv2(y)))
        if self.downsample is not None:
            x = self.bn3(self.downsample(x))
        return self.relu(x + y)


class ResNetFPN(nn.Module):
    """7 x 7 stride-2 stem (conv-bn-relu), three ResNet stages (strides 1, 2, 2), 1 x 1 output conv: stride 8."""

    def __init__(self, cfg: EncoderConfig, cin: int, cout: int) -> None:
        """Build the encoder."""
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cfg.initial_dim, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(cfg.initial_dim)
        self.relu = nn.ReLU(inplace=True)
        dims = (cfg.initial_dim, *cfg.block_dims)
        self.layer1, self.layer2, self.layer3 = (
            nn.Sequential(*(BasicBlock(dims[i] if j == 0 else dims[i + 1], dims[i + 1], s if j == 0 else 1)
                            for j in range(n)))
            for i, (n, s) in enumerate(zip(cfg.blocks, (1, 2, 2), strict=True))
        )  # fmt: skip
        self.final_conv = conv1x1(cfg.block_dims[2], cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, cin, H, W]` -> `[B, cout, H / 8, W / 8]`."""
        x = self.relu(self.bn1(self.conv1(x)))
        return self.final_conv(self.layer3(self.layer2(self.layer1(x))))


def fold_resnet_batchnorms(net: nn.Module, **arith: Any) -> None:  # noqa: ANN401 - fold_bn arithmetic options
    """Fold the ResNetFPN stems and residual blocks before rounding their convolution weights to FP16."""
    for block in net.modules():
        if isinstance(block, (ResNetFPN, BasicBlock)):
            fold_bn(block.conv1, block.bn1, **arith)
            block.set_submodule("bn1", nn.Identity())
        if isinstance(block, BasicBlock):
            fold_bn(block.conv2, block.bn2, **arith)
            block.set_submodule("bn2", nn.Identity())
            if block.downsample is not None:
                fold_bn(cast("nn.Conv2d", block.downsample.get_submodule("0")), block.bn3, **arith)
                block.set_submodule("bn3", nn.Identity())


class LayerNorm(nn.Module):
    """LayerNorm over the last (channel) dimension, with upstream's parameter names."""

    def __init__(self, dim: int, eps: float) -> None:
        """Build the norm."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised `[..., C]`."""
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


class ConvNextBlock(nn.Module):
    """7 x 7 depthwise conv, LayerNorm, Linear-GELU-Linear MLP, layer scale, residual, then a 1 x 1 conv to `cout`."""

    def __init__(self, dim: int, cout: int) -> None:
        """Build the block."""
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * cout)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * cout, dim)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.final = nn.Conv2d(dim, cout, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, dim, h, w]` -> `[B, cout, h, w]`."""
        y = self.dwconv(x).permute(0, 2, 3, 1)
        y = self.gamma * self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return self.final(x + y.permute(0, 3, 1, 2))


def convnext_mlp(  # noqa: PLR0913, PLR0917 - the block's tensors and layers
    gemms: DptFused, x: torch.Tensor, y: torch.Tensor, fc1: nn.Linear, fc2: nn.Linear, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """`x + scale * fc2(gelu(fc1(y)))` in two GEMMs; fp16 `x` `[B, C, h, w]` channels-last, `y` `[B, h, w, C]`."""
    b, h, w, c = y.shape
    hidden = gemms.gemm(y.reshape(-1, c), fc1.weight, fc1.bias, act="gelu")
    res = x.permute(0, 2, 3, 1).reshape(-1, c)
    return gemms.gemm(hidden, fc2.weight, fc2.bias, scale=scale, res=res).view(b, h, w, c).permute(0, 3, 1, 2)


def _convnext_fused(block: ConvNextBlock, image: torch.Tensor) -> torch.Tensor:
    gemms, weight, bias, gamma = block.__dict__["_fused"]
    x = image.half().contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", enabled=False):
        y = F.layer_norm(block.dwconv(x).permute(0, 2, 3, 1), weight.shape, weight, bias, block.norm.eps)
        return block.final(convnext_mlp(gemms, x, y, block.pwconv1, block.pwconv2, gamma))


def fuse_convnext(block: ConvNextBlock, gemms: DptFused) -> bool:
    """Run `block` in fp16 end to end, its MLP, layer scale and residual in two GEMMs; False if its widths do not fit.

    Autocast instead runs the LayerNorm in fp32 and casts its output, the MLP input and the residual sum back (about
    16 ms of copies in MEMFOF's 1080 x 1920 forward). `cudnn_hacc.route_convs` takes the convs.
    """
    if block.pwconv1.in_features % 8 or block.pwconv1.out_features % 8:
        return False
    weight, bias = block.norm.weight.detach().half(), block.norm.bias.detach().half()
    block.__dict__["_fused"] = gemms, weight, bias, block.gamma.detach().float().contiguous()
    override(block, _convnext_fused)
    return True


class BasicMotionEncoder(nn.Module):
    """Encodes the correlation features and the current flow; the flow is appended to the output."""

    def __init__(self, corr_channels: int, dim: int) -> None:
        """Build the encoder."""
        super().__init__()
        self.convc1 = nn.Conv2d(corr_channels, dim * 2, 1, padding=0)
        self.convc2 = nn.Conv2d(dim * 2, dim + dim // 2, 3, padding=1)
        self.convf1 = nn.Conv2d(2, dim, 7, padding=3)
        self.convf2 = nn.Conv2d(dim, dim // 2, 3, padding=1)
        self.conv = nn.Conv2d(dim * 2, dim - 2, 3, padding=1)

    def forward(self, flow: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        """Motion features `[B, dim, h, w]`."""
        cor = F.relu(self.convc2(F.relu(self.convc1(corr))))
        flo = F.relu(self.convf2(F.relu(self.convf1(flow))))
        return torch.cat([F.relu(self.conv(torch.cat([cor, flo], dim=1))), flow], dim=1)


class BasicUpdateBlock(nn.Module):
    """Motion encoder, then ConvNeXt blocks on [hidden | context | motion] -> new hidden state; all `dim` wide."""

    def __init__(self, dim: int, num_blocks: int, corr_channels: int) -> None:
        """Build the block."""
        super().__init__()
        self.encoder = BasicMotionEncoder(corr_channels, dim)
        self.refine = nn.ModuleList(ConvNextBlock(3 * dim, dim) for _ in range(num_blocks))

    def forward(self, net: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Updated hidden state."""
        inp = torch.cat([inp, self.encoder(flow, corr)], dim=1)
        for blk in self.refine:
            net = blk(torch.cat([net, inp], dim=1))
        return net


def coords_grid(b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Pixel coordinates `[B, 2, h, w]` (x, y), float32."""
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack([xs, ys])[None].expand(b, -1, -1, -1)
