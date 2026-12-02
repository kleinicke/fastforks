"""NLF-L in plain PyTorch: 3D pose per person box.

Each box becomes a virtual camera turned to it (`host.crop_cameras`); the crop is sampled in linear light from a
float16 image pyramid, `net.Network` and the localizer field (`net.Field`, evaluated once at load) give heatmaps of
the 24 SMPL joints, and `host.people` places the person in the image's camera.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from fastforks._core.checkpoint import load_strict
from fastforks.pose._runner import Pose3DRunner, in_buckets

from . import host, net

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

CHUNKS = {torch.float32: 8, torch.float16: 16}  # fixed: crops per network call (peak memory on MPS)


def fold_batch_norms(network: nn.Module) -> None:
    """Fold every batch norm into the convolution before it."""
    for unit in [m for m in network.modules() if isinstance(m, nn.Sequential) and len(m) > 1]:
        conv, norm = unit[0], unit[1]
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
            unit[0], unit[1] = fuse_conv_bn_eval(conv, norm), nn.Identity()


def pyramid(image: torch.Tensor) -> list[torch.Tensor]:
    """The image `[1, 3, H, W]` in [0, 1] as float16 linear light, then halved (`host.LEVELS` levels at most)."""
    linear = (image.float() * 255).half() * float(np.float16(1 / 255))
    levels = [linear.pow(host.DISPLAY_GAMMA)]
    while len(levels) < host.LEVELS and min(levels[-1].shape[-2:]) >= 2:  # noqa: PLR2004 - 2x2 pooling
        levels.append(F.avg_pool2d(levels[-1], 2, 2))
    return levels


def sample(levels: list[torch.Tensor], cameras: host.Crops) -> torch.Tensor:
    """The crops `[P, 3, 384, 384]` (float16) of the cameras from the image pyramid."""
    device = levels[0].device
    count = len(cameras.levels)
    side = torch.arange(host.SIZE, dtype=torch.float32, device=device)
    y, x = torch.meshgrid(side, side, indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), -1).reshape(-1, 3)
    out = torch.empty(count, 3, host.SIZE, host.SIZE, dtype=torch.float16, device=device)
    for level in np.unique(cameras.levels).tolist():
        which = np.nonzero(cameras.levels == level)[0]
        image = levels[level]
        homographies = torch.from_numpy(cameras.homographies[which]).to(device)
        seen = pixels @ homographies.transpose(1, 2)  # [K, 384 * 384, 3]
        position = seen[..., :2] / seen[..., 2:]
        size = torch.tensor([image.shape[-1], image.shape[-2]], dtype=torch.float32, device=device)
        grid = (position * (2 / (size - 1).clamp(min=1)) - 1).half()  # upstream rounds the grid to float16
        # sampled in float32: float16 grid_sample is wrong on some CPUs; the K crops share one tall grid
        got = F.grid_sample(
            image.float(), grid.float().reshape(1, -1, host.SIZE, 2), mode="bilinear", align_corners=True
        )
        crops = got.reshape(3, len(which), host.SIZE, host.SIZE).transpose(0, 1)
        out[torch.from_numpy(which).to(device)] = crops.half()
    return out.pow_(host.exponent())


class Portable(Pose3DRunner):
    """Plain PyTorch. float16: the network; the crops are float16 in both modes (as upstream), the decode float32."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network and evaluate the localizer field at the 24 SMPL joints."""
        super().__init__(ctx)
        state = ctx.state_dict(0, strip="")
        what = f"{ctx.variant.ref} checkpoint"
        with torch.device("meta"):
            network, field = net.Network(), net.Field()
        load_strict(network, net.backbone_state(state), what, assign=True, dtype=torch.float32)
        load_strict(field, net.field_state(state), what, assign=True, dtype=torch.float32)
        del state
        nodes, eigenvalues, joints = (np.load(p, allow_pickle=False) for p in ctx.weights()[1:4])
        field = field.to(ctx.device).eval()
        points = torch.from_numpy(np.ascontiguousarray(joints, np.float32)).to(ctx.device)
        self.weights, self.biases = field(points, nodes, eigenvalues)
        fold_batch_norms(network.eval())  # in float32, then the requested dtype
        self.net = network.to(ctx.device, ctx.torch_dtype)
        self.extra_shapes = host.extra_shapes()

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The crop network; the geometry around it runs partly in NumPy, so there is no `module()`."""
        return (self.net,)

    def _decoded(self, crops: torch.Tensor) -> torch.Tensor:
        """Crops -> `[N, 24, 6]`: 2D crop position, metric point and uncertainty of every joint."""
        got = net.decode(self.net(crops), self.weights, self.biases)
        return torch.cat((got.pixels, got.points, got.uncertainty[..., None]), -1)

    @torch.inference_mode()
    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """2D and 3D joints of the people in `boxes` `[P, 4]` `(x0, y0, x1, y1)`."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        height, width = image.shape[-2:]
        cameras = host.crop_cameras(boxes.float().cpu().numpy(), width, height)
        crops = sample(pyramid(image.to(self.ctx.device)), cameras).to(self.ctx.torch_dtype)
        got = (
            torch.cat([in_buckets(self._decoded, chunk) for chunk in crops.split(CHUNKS[self.ctx.torch_dtype])])
            .cpu()
            .numpy()
        )
        seen = host.people(got[..., :2], got[..., 2:5], got[..., 5], cameras, width, height)
        return {name: torch.from_numpy(np.ascontiguousarray(a)).to(self.ctx.device) for name, a in seen.items()}


RUNNERS = {"portable": Portable}
