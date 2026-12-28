"""ALIKED without its full-resolution 128-channel map (fastforks; the lightglue and flexglue kernels runners).

`extract_dense_map` upsamples the three coarse feature levels to the image size, concatenates them with the first
(a float32 `[B, 128, H, W]` map: 400 MB at 768 x 1024), feeds that to the score head's 1 x 1 convolution and
L2-normalizes it for SDDH, which reads only 3 x 3 patches around the keypoints and 16 bilinear samples per keypoint.
On an RTX 5060 Ti the concatenation, the convolution, the norm and the upsampling take about 7 ms per 768 x 1024
image. `install(aliked)` keeps the four levels as they are and:

- convolves each level with its slice of the score head's first (1 x 1, linear) convolution before upsampling it:
  8 channels upsampled instead of 32, the same map up to float32 rounding (the sum runs in another order);
- evaluates the descriptor map only at the pixels SDDH reads: the first level's values and the coarse levels
  bilinearly sampled at the pixel (`align_corners`, as their upsampling), normalized by their norm, then the patches
  and the samples' bilinear interpolation (zero padding) of those pixels as upstream's `grid_sample`.

`detection_maps` returns `(*levels, score_map, nms_scores)`; `forward` reads it. `graph_maps(aliked)` replays the
feature levels from a CUDA graph per input size. Scoring and NMS use ordinary allocator buffers. `fuse_stem(aliked)`
runs block1, its pool, the first level, the score head and its NMS in `aliked_stem` kernels; `fuse_describe(aliked)`
reads the patches and samples in `aliked_sddh` kernels; `fuse_deform(aliked)` runs the deformable convolutions of
block3 and block4 in `deform_conv` kernels.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.sampling import grid_sample
from fastforks._core.upload import device_tensor
from fastforks.kernels import aliked_sddh, aliked_stem
from fastforks.kernels import deform_conv as deform_kernels
from fastforks.shared.bn_fold import bn_scale_shift
from fastforks.shared.cuda_graphs import GraphCache

from .net.aliked import InputPadder, simple_nms

if TYPE_CHECKING:
    from collections.abc import Callable

    from .net.aliked import ALIKED, DKD, SDDH, DeformableConv2d, ResBlock

_EPS = 1e-12  # fixed: F.normalize's default eps (upstream's call)
_DIV_BY = 32  # fixed: extract_dense_map's padding
_K3, _ONE = (3, 3), (1, 1)  # fuse_deform: ResBlock's deformable convolutions (stride, padding, dilation 1)


def install(aliked: ALIKED) -> None:
    """Make `aliked` compute its maps and descriptors from the feature levels (`detection_maps` returns those)."""
    head = aliked.desc_head
    if head.conv2D or head.mask or head.kernel_size <= 1:
        msg = "the level-wise maps cover ALIKED's released SDDH (kernel_size 3, no mask, no conv2D)"
        raise NotImplementedError(msg)
    override(aliked, detection_maps, "detection_maps")
    override(aliked, forward)


def fuse_stem(aliked: ALIKED) -> None:
    """Run ALIKED's full-resolution stem and score head as `aliked_stem` kernels.

    After `install`, before `graph_maps`. block1, its pool, the first level and the score head run as two kernels
    instead of cuDNN convolutions, BatchNorm, SELU and upsampled sums: the score map up to rounding. Its NMS runs as
    one more kernel (`aliked_stem.nms`, the same bits). Covers the float32 ALIKED without descriptors (FlexGlue: float32
    FMA kernels; `detection_maps` returns the three coarse levels only) and the float16 one with descriptors
    (LightGlue: block1 and the first level on tensor cores in autocast's precision, the first level and the pool in
    float16 channels last, as autocast's; block2, the second level and block3's pool as one more such kernel).
    """
    if aliked.fp16 != aliked.describe:
        msg = "aliked_stem covers the float32 ALIKED without descriptors and the float16 one with them"
        raise NotImplementedError(msg)
    vars(aliked)["stem_params"] = aliked_stem.pack(aliked)
    projections = [aliked.conv1, aliked.conv2, aliked.conv3, aliked.conv4]
    weight = cast("torch.nn.Conv2d", aliked.score_head[0]).weight.detach()
    coarse = weight.split([p.out_channels for p in projections], dim=1)[1:]
    # the coarse levels' score-head slices as `_term` reads them: [C, 8] float16 for LightGlue's GEMMs
    vars(aliked)["term_weights"] = tuple(w.flatten(1).t().half() if aliked.describe else w for w in coarse)
    if aliked.describe:
        vars(aliked)["block2_params"] = aliked_stem.pack_block2(aliked)
    override(aliked, _fused_detection_maps, "detection_maps")


def _term(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A coarse level's score-head term: float32 `[B, 8, h, w]` (`aliked_stem.score` reads either layout).

    LightGlue's float16 channels-last level is one GEMM in its own layout, with float16 weights and float32
    accumulation: about a fifth of the time of the float32 convolution it replaces (a float copy, cuDNN's layout
    conversion and the convolution), at the precision cuDNN gave the largest level (TF32). FlexGlue's float32 level
    stays a convolution.
    """
    if x.dtype != torch.float16:
        return F.conv2d(x, weight)
    b, c, h, w = x.shape
    y = torch.mm(x.permute(0, 2, 3, 1).reshape(-1, c), weight, out_dtype=torch.float32)
    return y.view(b, h, w, -1).permute(0, 3, 1, 2)


def fuse_describe(aliked: ALIKED) -> None:
    """Read SDDH's patches and samples of the normalized map from the levels in `aliked_sddh` kernels (LightGlue).

    After `install`. The pixel gathers, coarse-level `grid_sample`s, concatenations and norms of `describe` become two
    kernel launches per image, and SDDH's 1 x 1 `sf_conv` and aggregation two float32 GEMMs on the samples' rows: the
    descriptors of `describe` with exact float32 convolutions, up to rounding (cuDNN runs `sf_conv` in TF32 by default).
    """
    if aliked.desc_head.kernel_size != aliked_sddh.PATCH:
        msg = "aliked_sddh covers SDDH's 3 x 3 patches"
        raise NotImplementedError(msg)
    vars(aliked)["fused_describe"] = True


def fuse_deform(aliked: ALIKED) -> None:
    """Run the deformable convolutions of block3 and block4 as `deform_conv` kernels (the float16 ALIKED: LightGlue).

    After `install`, before `graph_maps`. Each block's two 3 x 3 deformable convolutions with their BatchNorm become
    one kernel each (sampling and sums in float32, the BatchNorm as its epilogue) instead of the plain-PyTorch op's
    gathers and products; the offsets stay cuDNN convolutions. The levels come out channels last, as `aliked_sddh`
    reads them. The same maps up to float16 rounding: as close to the float32 model as autocast's path.
    """
    blocks = (aliked.block3, aliked.block4)
    convs = [(block.conv1, block.bn1) for block in blocks] + [(block.conv2, block.bn2) for block in blocks]
    reasons = [] if aliked.fp16 else ["covers the float16 ALIKED"]
    reasons += [r for conv, _ in convs if (r := _deform_reason(conv))]
    if reasons:
        msg = f"deform_conv {reasons[0]}"
        raise NotImplementedError(msg)
    for conv, bn in convs:
        rc = conv.regular_conv
        s, t = bn_scale_shift(bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
        if rc.bias is not None:
            t = t + rc.bias.float() * s
        vars(conv)["deform_params"] = (deform_kernels.pack_weight(rc.weight), s, t.contiguous(), rc.out_channels)
    for block in blocks:
        override(block, _deform_block)


def _deform_reason(conv: torch.nn.Module) -> str | None:
    """Why `conv` is not a convolution `fuse_deform` covers (None: it is)."""
    rc = getattr(conv, "regular_conv", None)
    if not isinstance(rc, torch.nn.Conv2d) or conv.mask or (rc.kernel_size, rc.stride, rc.padding) != (_K3, _ONE, _ONE):
        return "covers maskless 3 x 3 deformable convolutions with stride 1 and padding 1"
    return deform_kernels.fit_reason(rc.in_channels, 1)


def _deform(conv: DeformableConv2d, x: torch.Tensor) -> torch.Tensor:
    """`bn(conv(x))` of a `fuse_deform` convolution: channels-last float16."""
    limit = max(x.shape[2:]) / 4.0
    offsets = conv.offset_conv(x).clamp_(-limit, limit)
    offsets = offsets.contiguous(memory_format=torch.channels_last)  # PyTorch's own convolution on AMD GPUs may not be
    weight, s, t, out_channels = vars(conv)["deform_params"]
    return deform_kernels.deform_conv(x, offsets, weight, out_channels, _K3, _ONE, _ONE, _ONE, 1, None, s, t)


def _deform_block(self: ResBlock, x: torch.Tensor) -> torch.Tensor:
    """`ResBlock.forward` with `fuse_deform`'s kernels (under autocast)."""
    gate = cast("Callable[[torch.Tensor], torch.Tensor]", self.gate)
    conv1, conv2 = cast("tuple[DeformableConv2d, DeformableConv2d]", (self.conv1, self.conv2))
    x = x.contiguous(memory_format=torch.channels_last)
    out = _deform(conv2, gate(_deform(conv1, x)))
    out += x if self.downsample is None else self.downsample(x)
    return gate(out)


def _fused_detection_maps(self: ALIKED, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """`detection_maps` with block1, the first level and the score head in `aliked_stem` (`fuse_stem`).

    The coarse levels replay from `graph_maps`'s graph of the pool when there is one.
    """
    stem, head = vars(self)["stem_params"]
    h, w = image.shape[-2:]
    left, right, top, bottom = InputPadder(h, w, _DIV_BY)._pad  # noqa: SLF001
    offset, size = (top, left), (h + top + bottom, w + left + right)
    with torch.autocast(image.device.type, enabled=False):
        if self.describe:
            pooled, first, fine = aliked_stem.stem_fine(image, stem, offset, size)
            out: tuple[torch.Tensor, ...] = (fine,)
        else:
            pooled, first = aliked_stem.stem(image, stem, offset, size)
            out = ()
    cache: GraphCache | None = vars(self).get("maps_graphs")
    levels = None if cache is None else cache.run((image.device, image.dtype, tuple(image.shape)), pooled, post=_static)
    if levels is None:
        levels = _coarse_levels(self, pooled)
    del pooled
    with torch.autocast(image.device.type, enabled=False):
        t2, t3, t4 = (_term(x, weight) for x, weight in zip(levels, vars(self)["term_weights"], strict=True))
        score_map = aliked_stem.score(first, (t2, t3, t4), head, offset, (h, w))
    radius = self.dkd.radius
    nms = aliked_stem.nms(score_map) if radius == aliked_stem.NMS_RADIUS else simple_nms(score_map, radius)
    return *out, *levels, score_map, nms


def graph_maps(aliked: ALIKED, graphs: int = 2) -> GraphCache:
    """Replay ALIKED's feature levels from a CUDA graph per input size; returns the cache.

    The graph's static outputs are handed to the keypoint selection and descriptors without a copy: the caller runs one
    extraction at a time, and none of the extraction's outputs is a view of them.
    """
    # The cache holds the bound method weakly, so it releases the pool when the model goes away.
    # Keep the full-resolution stem and projection out of the Linux native graph's private pool; `fuse_stem`'s
    # kernels compute them outside any graph.
    coarse = "stem_params" in vars(aliked) or (
        sys.platform == "linux" and torch.cuda.get_allocator_backend() == "native"
    )
    override(aliked, _coarse_levels if coarse else _feature_levels, "feature_levels")
    forward = cast("Callable[[torch.Tensor], tuple[torch.Tensor, ...]]", aliked.feature_levels)
    cache = GraphCache(forward, graphs=graphs)
    vars(aliked)["maps_graphs"] = cache
    vars(aliked)["coarse_maps_graphs"] = coarse
    return cache


def _static(out: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """A graph's static outputs as they are: read before the next replay (`graph_maps`)."""
    return out


def _stem(self: ALIKED, image: torch.Tensor) -> torch.Tensor:
    return self.block1(InputPadder(image.shape[-2], image.shape[-1], _DIV_BY).pad(image))


def _coarse_blocks(self: ALIKED, pooled: torch.Tensor) -> tuple[torch.Tensor, ...]:
    x2 = self.block2(pooled)
    x3 = self.block3(self.pool4(x2))
    x4 = self.block4(self.pool4(x3))
    return x2, x3, x4


def _coarse_projections(self: ALIKED, blocks: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(self.gate(head(x)) for head, x in zip((self.conv2, self.conv3, self.conv4), blocks, strict=True))


def _feature_levels(self: ALIKED, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The four feature levels of the padded image, entirely eager or captured together."""
    with torch.autocast(image.device.type, dtype=torch.float16, enabled=self.fp16):
        x1 = _stem(self, image)
        blocks = _coarse_blocks(self, self.pool2(x1))
        return self.gate(self.conv1(x1)), *_coarse_projections(self, blocks)


def _coarse_levels(self: ALIKED, pooled: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The three lower-resolution levels used by the Linux native graph (and `fuse_stem`'s maps)."""
    params = vars(self).get("block2_params")
    with torch.autocast(pooled.device.type, dtype=torch.float16, enabled=self.fp16):
        if params is None:
            return _coarse_projections(self, _coarse_blocks(self, pooled))
        level2, x = aliked_stem.block2(pooled, params)  # x: block3's input, the 4 x 4 pool of block2's output
        x3 = self.block3(x)
        x4 = self.block4(self.pool4(x3))
        return level2, self.gate(self.conv3(x3)), self.gate(self.conv4(x4))


def _graph_feature_levels(self: ALIKED, image: torch.Tensor, cache: GraphCache) -> tuple[torch.Tensor, ...]:
    key = (image.device, image.dtype, tuple(image.shape))
    if not vars(self).get("coarse_maps_graphs", False):
        levels = cache.run(key, image, post=_static)
        return _feature_levels(self, image) if levels is None else levels

    with torch.autocast(image.device.type, dtype=torch.float16, enabled=self.fp16):
        x1 = _stem(self, image)
        pooled = self.pool2(x1)
    levels = cache.run(key, pooled, post=_static)
    if levels is None:
        levels = _coarse_levels(self, pooled)
    del pooled
    with torch.autocast(image.device.type, dtype=torch.float16, enabled=self.fp16):
        return self.gate(self.conv1(x1)), *levels


def detection_maps(self: ALIKED, image: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The feature levels, score map and NMS, with the score workspace outside the graph's pool."""
    cache: GraphCache | None = vars(self).get("maps_graphs")
    levels = _feature_levels(self, image) if cache is None else _graph_feature_levels(self, image, cache)
    padder = InputPadder(image.shape[-2], image.shape[-1], _DIV_BY)
    with torch.autocast(image.device.type, enabled=False):  # upstream's float32 score head
        first, rest = cast("torch.nn.Conv2d", self.score_head[0]), self.score_head[1:]
        weights = first.weight.split([x.shape[1] for x in levels], dim=1)
        ups = (None, self.upsample2, self.upsample8, self.upsample32)
        s = None
        for x, weight, up in zip(levels, weights, ups, strict=True):
            y = F.conv2d(x.float(), weight)
            y = y if up is None else up(y)
            s = y if s is None else s + y
        score_map = padder.unpad(torch.sigmoid(rest(s)))
    return *levels, score_map, simple_nms(score_map, self.dkd.radius)


def _keypoints(
    head: DKD, scores: torch.Tensor, suppressed: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """ALIKED threshold mode on one image. Only the surviving centres need subpixel offsets."""
    radius, side = head.radius, head.kernel_size
    inner = suppressed[0, 0, radius:-radius, radius:-radius]
    indices = (inner > head.scores_th).nonzero()
    if not len(indices):
        indices = (inner > scores.mean()).nonzero()
    if len(indices) > head.n_limit:
        rows, cols = (indices + radius).unbind(1)
        order = scores[0, 0, rows, cols].sort(descending=True).indices
        indices = indices[order[: head.n_limit]]
    y, x = indices.unbind(1)
    # The border was removed before selection. Tensor.unfold gives strided views. Using
    # nn.Unfold here would allocate 75 MiB of patches even for a sparse 768 x 1024 image.
    windows = scores[0, 0].unfold(0, side, 1).unfold(1, side, 1)
    patches = windows[y, x].flatten(1)
    weights = ((patches - patches.amax(1, keepdim=True)) / head.temperature).exp()
    head.hw_grid = head.hw_grid.to(scores)
    offsets = (weights @ head.hw_grid) / weights.sum(1, keepdim=True)
    h, w = scores.shape[-2:]
    wh = device_tensor([w - 1, h - 1], device=scores.device)
    centres = torch.stack((x, y), dim=1) + radius
    points = (centres + offsets) / wh * 2 - 1
    sampled = grid_sample(scores, points.view(1, 1, -1, 2), align_corners=True)
    return [points], [sampled[0, 0, 0]]


def forward(self: ALIKED, data: dict) -> dict:
    """`ALIKED.forward` on the level-wise `detection_maps`."""
    image = data["image"]
    maps = cast("tuple[torch.Tensor, ...]", self.detection_maps(image))  # this module's (or its graph's) outputs
    *levels, score_map, nms_scores = maps
    head = self.dkd
    if (
        score_map.shape[0] == 1
        and data.get("image_size") is None
        and head.top_k <= 0
        and head.scores_th > 0
        and head.radius > 0
        and min(score_map.shape[-2:]) >= head.kernel_size
    ):
        keypoints, kptscores = _keypoints(head, score_map, nms_scores)
    else:
        keypoints, kptscores, _ = head(score_map, image_size=data.get("image_size"), nms_scores=nms_scores)
    _, _, h, w = image.shape
    wh = device_tensor([w - 1, h - 1], device=image.device)
    out = {"keypoints": wh * (torch.stack(keypoints) + 1) / 2.0 + 0.0, "keypoint_scores": torch.stack(kptscores)}
    if self.describe:
        pad = InputPadder(h, w, _DIV_BY)._pad  # noqa: SLF001 - [left, right, top, bottom]
        run = _fused_describe if vars(self).get("fused_describe") else describe
        out["descriptors"] = torch.stack(run(self.desc_head, levels, (pad[2], pad[0]), (h, w), keypoints))
    return out


def describe(
    head: SDDH,
    levels: list[torch.Tensor],
    offset: tuple[int, int],
    size: tuple[int, int],
    keypoints: list[torch.Tensor],
) -> list[torch.Tensor]:
    """`SDDH.forward`'s descriptors on the normalized map of `levels` (its origin `offset` in them, its `size`)."""
    h, w = size
    wh = device_tensor([[w - 1, h - 1]], device=levels[0].device)
    max_offset = max(h, w) / 4.0
    ps, n_pos = head.kernel_size, head.n_pos
    steps = torch.arange(ps, device=levels[0].device)
    descriptors = []
    for ib, kptsi in enumerate(keypoints):
        image = (levels[0][ib], [x[ib : ib + 1].float() for x in levels[1:]], offset)  # the coarse levels cast once
        kptsi_wh = (kptsi / 2 + 0.5) * wh
        n_kpts = len(kptsi)
        if not n_kpts:
            weights = cast("torch.Tensor", head.agg_weights)
            descriptors.append(weights.new_empty((0, weights.shape[-1])))
            continue
        # get_patches' pixels: patch[n, :, a, b] = map[:, cy + a, cx + b], the corner clamped into the map
        corner = (kptsi_wh.long() - ps / 2 + 1).long()
        cx = corner[:, 0].clamp(min=0, max=w - 1 - ps)
        cy = corner[:, 1].clamp(min=0, max=h - 1 - ps)
        py = (cy[:, None, None] + steps[None, :, None]).expand(-1, ps, ps)
        px = (cx[:, None, None] + steps[None, None, :]).expand(-1, ps, ps)
        patch = _pixels(image, py.reshape(-1), px.reshape(-1))  # [C, N * ps * ps]
        patch = patch.reshape(-1, n_kpts, ps, ps).permute(1, 0, 2, 3)  # [N_kpts, C, ps, ps]
        off = head.offset_conv(patch).clamp(-max_offset, max_offset)  # [N_kpts, 2*n_pos, 1, 1]
        off = off[:, :, 0, 0].view(n_kpts, 2, n_pos).permute(0, 2, 1)  # [N_kpts, n_pos, 2]
        pos = kptsi_wh.unsqueeze(1) + off
        pos = 2.0 * pos / wh[None] - 1
        features = _bilinear(image, size, pos.reshape(-1, 2))  # [C, N_kpts * n_pos]
        features = features.reshape(-1, n_kpts, n_pos, 1).permute(1, 0, 2, 3)  # [N_kpts, C, n_pos, 1]
        features = torch.selu_(head.sf_conv(features)).squeeze(-1)  # [N_kpts, C, n_pos]
        descs = torch.einsum("ncp,pcd->nd", features, head.agg_weights)  # [N_kpts, C]
        descriptors.append(F.normalize(descs, p=2.0, dim=1))
    return descriptors


def _fused_describe(
    head: SDDH,
    levels: list[torch.Tensor],
    offset: tuple[int, int],
    size: tuple[int, int],
    keypoints: list[torch.Tensor],
) -> list[torch.Tensor]:
    """`describe` with the patches and samples read by `aliked_sddh` kernels (`fuse_describe`)."""
    h, w = size
    wh = device_tensor([[w - 1, h - 1]], device=levels[0].device)
    max_offset = max(h, w) / 4.0
    maps = aliked_sddh.prepare(levels)
    # sf_conv (1 x 1) and the aggregation as float32 GEMMs on the samples' rows (cuDNN would run the conv in TF32)
    sf_conv = head.sf_conv
    agg = cast("torch.Tensor", head.agg_weights).flatten(0, 1)  # [n_pos * C, C]
    descriptors = []
    for ib, kptsi in enumerate(keypoints):
        if not len(kptsi):
            weights = cast("torch.Tensor", head.agg_weights)
            descriptors.append(weights.new_empty((0, weights.shape[-1])))
            continue
        kptsi_wh = (kptsi / 2 + 0.5) * wh
        patch = aliked_sddh.patches(maps, ib, offset, size, kptsi_wh)  # [N_kpts, C, ps, ps]
        off = head.offset_conv(patch)  # [N_kpts, 2*n_pos, 1, 1], clamped in the kernel
        features = aliked_sddh.samples(maps, ib, offset, size, kptsi_wh, off, max_offset)  # [N_kpts, n_pos, C]
        features = torch.selu_(F.linear(features, sf_conv.weight[:, :, 0, 0], sf_conv.bias))  # [N_kpts, n_pos, C]
        descs = features.flatten(1) @ agg  # [N_kpts, C]
        descriptors.append(F.normalize(descs, p=2.0, dim=1))
    return descriptors


_Image = tuple[torch.Tensor, list[torch.Tensor], tuple[int, int]]  # first level, float32 coarse levels, map origin


def _pixels(image: _Image, ys: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
    """The normalized descriptor map of one image at the integer pixels `(ys, xs)`: `[C, P]` float32."""
    fine, coarse, offset = image
    hp, wp = fine.shape[-2:]
    rows, cols = ys + offset[0], xs + offset[1]
    grid = torch.stack((2.0 * cols / (wp - 1) - 1, 2.0 * rows / (hp - 1) - 1), dim=-1)[None, None]  # [1, 1, P, 2]
    parts = [fine[:, rows, cols].float()]
    parts += [  # the upsampling's (align_corners) value at the pixel
        grid_sample(x, grid, mode="bilinear", align_corners=True)[0, :, 0] for x in coarse
    ]
    x = torch.cat(parts)
    return x / x.norm(2, 0, keepdim=True).clamp_min(_EPS)


def _bilinear(image: _Image, size: tuple[int, int], grid: torch.Tensor) -> torch.Tensor:
    """`grid_sample` of the normalized map (align_corners, zero padding) at `[P, 2]` points: `[C, P]` float32."""
    h, w = size
    gx, gy = grid.unbind(-1)
    ix, iy = (gx + 1) / 2 * (w - 1), (gy + 1) / 2 * (h - 1)
    x0, y0 = ix.floor(), iy.floor()
    x1, y1 = x0 + 1, y0 + 1
    # grid_sampler_2d's corners (nw, ne, sw, se) and weights, stacked: [4, P]
    cx, cy = torch.stack((x0, x1, x0, x1)), torch.stack((y0, y0, y1, y1))
    wx0, wx1, wy0, wy1 = x1 - ix, ix - x0, y1 - iy, iy - y0
    weights = torch.stack((wx0, wx1, wx0, wx1)) * torch.stack((wy0, wy0, wy1, wy1))
    inside = (cx >= 0) & (cx <= w - 1) & (cy >= 0) & (cy <= h - 1)
    weights = torch.where(inside, weights, 0).reshape(-1)
    ys = cy.clamp(0, h - 1).long().reshape(-1)
    xs = cx.clamp(0, w - 1).long().reshape(-1)
    values = _pixels(image, ys, xs) * weights  # [C, 4 P]
    return values.unflatten(1, (4, -1)).sum(1)
