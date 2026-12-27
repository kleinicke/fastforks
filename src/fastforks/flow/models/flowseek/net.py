"""FlowSeek network (Poggi & Tosi, ICCV 2025) as mattpoggi/flowseek builds it (`core/flowseek.py`), size T.

Inference only.

Ported from mattpoggi/flowseek (Apache-2.0, see `LICENSE`; its SEA-RAFT parts are BSD-3-Clause, see
`LICENSE-BSD-3-Clause`) with the same module tree, so the released checkpoints load as they are (minus the batch-norm
tensors upstream stores twice, see `fastforks.flow._raft.BasicBlock`). The Depth Anything V2 network is
`fastforks.shared`'s. Changes: no torchvision / huggingface_hub import and no Depth Anything checkpoint at
construction (training-time initialisation; the released checkpoints contain every weight); no `.cuda()` (runs on
the input's device); the input is RGB in [0, 1] instead of [0, 255]; the flow is upsampled (and the upsampling
weights predicted) after the last iteration only, which is upstream's `final`; the uncertainty (`info`) channels of
the flow head are not returned; with `fp16=True` the networks run under fp16 autocast while the depth, the motion
bases, the correlation and its lookup stay float32.

- Depth Anything V2 (Small, frozen) on each image resized to 518 x 518: the last DPT fusion feature (`path_1`) and
  the relative depth. Three stride-2 convs (`merge_head`) turn the feature, resized to the image size, into 1/8
  features.
- Motion bases: 8 flow fields (16 channels) a camera motion would cause, from the depth of image 1: 3 translations
  (scaled by the inverse depth) and 5 rotation terms, each divided by its norm. `bnet` encodes them.
- SEA-RAFT (see the SEA-RAFT family) with twice as wide hidden state and context: the context encoder's and
  `bnet`'s outputs are concatenated; the feature encoder's maps are concatenated with the Depth Anything features
  before the correlation.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.mps import release
from fastforks._core.upload import device_tensor
from fastforks.flow._raft import (
    BasicUpdateBlock,
    ResNetFPN,
    conv3x3,
    convex_upsample,
    coords_grid,
    pyramid_lookup,
)
from fastforks.shared.depth_anything_v2 import DepthAnythingV2

if TYPE_CHECKING:
    from collections.abc import Callable

FACTOR = 8  # fixed: the encoders downsample by 8 (three stride-2 stages)
_MONO_SPLIT_MIN_PIXELS = 512 * 512
DA_SIZE = 518  # fixed: upstream resizes every image to 518 x 518 for Depth Anything
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Config:
    """Architecture of one FlowSeek size (the fields of upstream's `config/eval/*.json` that shape the network)."""

    blocks: tuple[int, int, int]  # BasicBlocks per stage: resnet18 (2, 2, 2)
    block_dims: tuple[int, int, int]
    initial_dim: int
    dim: int  # hidden state and context channels of each of the two branches (image pair, motion bases)
    radius: int  # correlation lookup radius
    levels: int  # correlation pyramid levels
    num_blocks: int  # ConvNeXt blocks in the update block
    da_features: int  # Depth Anything V2 DPT head width
    da_channels: tuple[int, int, int, int]


# fixed: upstream config/eval/flowseek-T.json and -S.json (resnet18, da_size vits; S = T with 12 iterations)
TINY = Config(
    blocks=(2, 2, 2),
    block_dims=(64, 128, 256),
    initial_dim=64,
    dim=128,
    radius=4,
    levels=4,
    num_blocks=2,
    da_features=64,
    da_channels=(48, 96, 192, 384),
)


class _FP32Conv(nn.Module):
    """A conv that makes the depth, always in fp32: the motion bases show the steps of an fp16 depth."""

    def __init__(self, conv: nn.Conv2d) -> None:
        """Take over `conv`'s weights, which `half_weights` rounds only in an `nn.Conv2d`."""
        super().__init__()
        self.weight, self.bias, self.padding = conv.weight, conv.bias, conv.padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`conv(x)`."""
        with torch.autocast(x.device.type, enabled=False):
            return F.conv2d(x.float(), self.weight, self.bias, padding=self.padding)


def _unit(x: torch.Tensor) -> torch.Tensor:
    """`x` divided by its norm over everything but the batch."""
    return x / torch.linalg.vector_norm(x, dim=(1, 2, 3), keepdim=True)


def motion_bases(disp: torch.Tensor) -> torch.Tensor:
    """Upstream `create_bases`: `[B, 1, H, W]` relative inverse depth -> `[B, 16, H, W]` flow bases of camera motion.

    Three translations (x, y, z), scaled by `2 * disp`, and five rotation terms, each normalised over the image.
    """
    b, _, h, w = disp.shape
    ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=disp.device)
    xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=disp.device)
    u, v = torch.meshgrid(xs, ys, indexing="xy")
    u = (u - 0.5).expand(b, 1, h, w)
    v = (v - 0.5).expand(b, 1, h, w)
    aspect = w / h
    zero, one = torch.zeros_like(disp), torch.ones_like(disp)
    trans = [torch.cat([-one, zero], dim=1), torch.cat([zero, -one], dim=1), torch.cat([u, v], dim=1)]
    rot = [
        torch.cat([zero, one], dim=1),
        torch.cat([u * v, v * v], dim=1),
        torch.cat([-one, zero], dim=1),
        torch.cat([-u * u, -u * v], dim=1),
        torch.cat([-v / aspect, u * aspect], dim=1),
    ]
    return torch.cat([2 * disp * _unit(t) for t in trans] + [_unit(r) for r in rot], dim=1)


class FlowSeek(nn.Module):
    """FlowSeek: `(image1, image2)` RGB in `[0, 1]`, any size -> flow `[B, 2, H, W]` (image1 to image2)."""

    def __init__(self, cfg: Config = TINY) -> None:
        """Build the network."""
        super().__init__()
        self.cfg = cfg
        wide = 2 * cfg.dim
        self.cnet = ResNetFPN(cfg, 6, wide)
        self.dav2 = DepthAnythingV2("vits", features=cfg.da_features, out_channels=list(cfg.da_channels))
        f = cfg.da_features
        convs = self.dav2.depth_head.scratch.output_conv2
        convs[0], convs[2] = _FP32Conv(convs[0]), _FP32Conv(convs[2])
        self.merge_head = nn.Sequential(
            nn.Conv2d(f, f // 2 * 3, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(f // 2 * 3, f * 2, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(f * 2, f * 2, 3, stride=2, padding=1),
        )
        self.bnet = ResNetFPN(cfg, 16, wide)
        self.init_conv = conv3x3(wide, wide)
        self.upsample_weight = nn.Sequential(
            nn.Conv2d(wide, wide, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(wide, 64 * 9, 1, padding=0)
        )
        self.flow_head = nn.Sequential(
            nn.Conv2d(wide, wide, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(wide, 6, 3, padding=1)
        )
        self.fnet = ResNetFPN(cfg, 3, wide)
        self.update_block = BasicUpdateBlock(wide, cfg.num_blocks, cfg.levels * (2 * cfg.radius + 1) ** 2)
        self.fp16 = False  # fp16 autocast for the networks (CUDA)
        self.corr = "volume"  # `pyramid_lookup`'s corr without `corr_fn`: "volume", "window" or "auto"
        self.half_resize = False  # `_full`: resize fp16 DPT features in fp16

    def _amp(self, device: torch.device) -> contextlib.AbstractContextManager:
        return torch.autocast(device.type, torch.float16) if self.fp16 else contextlib.nullcontext()

    def _mono(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Upstream's `DepthAnythingV2.forward`: the last DPT fusion feature of `x` and the depth of its first half."""
        dav2, head = self.dav2, self.dav2.depth_head
        ph, pw = x.shape[-2] // 14, x.shape[-1] // 14
        feats = dav2.pretrained.get_intermediate_layers(
            x, dav2.intermediate_layer_idx[dav2.encoder], return_class_token=True
        )
        maps = [
            head.resize_layers[i](head.projects[i](t[0].permute(0, 2, 1).reshape(x.shape[0], -1, ph, pw)))
            for i, t in enumerate(feats)
        ]
        s = head.scratch
        rn = [s.layer1_rn(maps[0]), s.layer2_rn(maps[1]), s.layer3_rn(maps[2]), s.layer4_rn(maps[3])]
        path = s.refinenet4(rn[3], size=rn[2].shape[2:])
        path = s.refinenet3(path, rn[2], size=rn[1].shape[2:])
        path = s.refinenet2(path, rn[1], size=rn[0].shape[2:])
        path = s.refinenet1(path, rn[0])
        out = F.interpolate(s.output_conv1(path.chunk(2)[0]), (ph * 14, pw * 14), mode="bilinear", align_corners=True)
        return path, F.relu(s.output_conv2(out))

    def _full(self, feature: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """The DPT feature resized to the image size for `merge_head`.

        Upstream resizes in fp32 and autocast casts the result to fp16 for the conv; with `half_resize` an fp16 feature
        is resized in fp16 (fp32 arithmetic, one rounding: the same values) without the fp32 map and the cast pass.
        """
        if self.half_resize and feature.dtype == torch.float16:
            with torch.autocast(feature.device.type, enabled=False):
                return F.interpolate(feature, (h, w), mode="bilinear", align_corners=False)
        return F.interpolate(feature.float(), (h, w), mode="bilinear", align_corners=False)

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        iters: int,
        corr_fn: Callable[[torch.Tensor, torch.Tensor], Callable[[torch.Tensor], torch.Tensor]] | None = None,
        upsample: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = convex_upsample,
    ) -> torch.Tensor:
        """Flow after `iters` updates, float32 `[B, 2, H, W]`."""
        cfg = self.cfg
        b, _, h, w = image1.shape
        device = image1.device
        both = torch.cat([image1, image2], dim=0)
        mean = device_tensor(MEAN, device=device).view(1, 3, 1, 1)
        std = device_tensor(STD, device=device).view(1, 3, 1, 1)
        small = F.interpolate(both, (DA_SIZE, DA_SIZE), mode="bilinear", align_corners=False)
        with self._amp(device):
            # upstream's normalisation (x / mean - std, not (x - mean) / std): the checkpoints were trained with it
            path, depth = self._mono(small / mean - std)
            if (
                self.fp16
                and path.device.type in ("cuda", "mps")
                and h * w >= _MONO_SPLIT_MIN_PIXELS
                and not torch.is_grad_enabled()
                and not (torch.compiler.is_compiling() or torch.jit.is_tracing())
            ):
                # The full-resolution FP32 resize and autocast input are both live in the merge head.
                mono = torch.cat([self.merge_head(self._full(feature, h, w)) for feature in path.split(1)])
            else:
                mono = self.merge_head(self._full(path, h, w))
        bases = motion_bases(F.interpolate(depth.float(), (h, w), mode="bilinear", align_corners=False))

        del path, depth, small

        # upstream InputPadder ('sintel' mode): centred replicate padding to multiples of 8
        ph, pw = -h % FACTOR, -w % FACTOR
        pads = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
        both = F.pad(2 * both - 1, pads, mode="replicate")
        bases = F.pad(bases, pads, mode="replicate")
        with self._amp(device):
            net, context = self.init_conv(self.cnet(torch.cat(both.chunk(2, dim=0), dim=1))).split(cfg.dim, dim=1)
            net_b, context_b = self.init_conv(self.bnet(bases)).split(cfg.dim, dim=1)
            del bases
            net = torch.cat([net, net_b], dim=1)
            context = torch.cat([context, context_b], dim=1)
            del net_b, context_b
            flow = self.flow_head(net)[:, :2].float()
            fmaps = torch.cat([self.fnet(both), mono], dim=1)  # batch norm in eval mode: per-image as upstream
        fmap1, fmap2 = (fmaps.float() if corr_fn is None else fmaps).chunk(2, dim=0)
        del fmaps, mono, both, mean, std
        release(fmap1)  # MPS: the encoders' cached buffers (5 GiB at 1080p) are of no use to the correlation volume
        lookup = (
            corr_fn(fmap1, fmap2)
            if corr_fn is not None
            else pyramid_lookup(fmap1, fmap2, cfg.levels, cfg.radius, self.corr)
        )
        grid = coords_grid(b, fmap1.shape[-2], fmap1.shape[-1], device)
        del fmap1, fmap2
        for _ in range(iters):
            corr = lookup(grid + flow)
            with self._amp(device):
                net = self.update_block(net, context, corr, flow)
                del corr
                delta = self.flow_head(net)[:, :2]
            flow = flow + delta.float()
            del delta
        del lookup, grid, context
        with self._amp(device):
            mask = 0.25 * self.upsample_weight(net)
        up = upsample(flow, mask.float())
        return up[..., pads[2] : pads[2] + h, pads[0] : pads[0] + w]
