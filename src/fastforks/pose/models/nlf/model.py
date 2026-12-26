"""NLF-L in plain PyTorch: 3D pose per person box.

Each box becomes a virtual camera turned to it (`host.crop_cameras`); the crop is sampled in linear light from a
float16 image pyramid, `net.Network` and the localizer field (`net.Field`, evaluated once at load) give heatmaps of
the 24 SMPL joints, and `host.people` places the person in the image's camera.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.runner import host as host_code
from fastforks._core.sampling import grid_sample
from fastforks._optimize import optimize
from fastforks.pose._runner import Forward, Pose3DRunner, direct_capture, in_buckets
from fastforks.shared.bn_fold import fuse_conv_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs

from . import host, net

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.pose._runner import Context

CHUNKS = {torch.float32: 8, torch.float16: 16}  # fixed: crops per network call (peak memory on MPS)


def fold_batch_norms(network: nn.Module) -> None:
    """Fold every batch norm into the convolution before it."""
    for unit in [m for m in network.modules() if isinstance(m, nn.Sequential) and len(m) > 1]:
        conv, norm = unit[0], unit[1]
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
            unit[0], unit[1] = fuse_conv_bn(conv, norm), nn.Identity()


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
        # a pixel whose ray runs along the image plane, or far outside, has no finite float16 position: it is outside
        grid = (position * (2 / (size - 1).clamp(min=1)) - 1).nan_to_num(nan=-2.0).clamp(-2.0, 2.0)
        grid = grid.half()  # upstream rounds the grid to float16
        # sampled in float32: float16 grid_sample is wrong on some CPUs; the K crops share one tall grid
        got = grid_sample(image.float(), grid.float().reshape(1, -1, host.SIZE, 2), mode="bilinear", align_corners=True)
        crops = got.reshape(3, len(which), host.SIZE, host.SIZE).transpose(0, 1)
        out[torch.from_numpy(which).to(device)] = crops.half()
    return out.pow_(host.exponent())


class Portable(Pose3DRunner):
    """Plain PyTorch. float16: the network; the crops are float16 in both modes (as upstream), the decode float32."""

    dtypes = ("float32", "float16")
    batch = None
    takes_intrinsics = True
    compiled_methods = ("_decoded",)  # the network and the field read-out; the box geometry around it is NumPy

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
        with torch.inference_mode(False):  # clones: `module()` runs outside inference mode
            self.weights, self.biases = (t.clone() for t in field(points, nodes, eigenvalues))
        fold_batch_norms(network.eval())  # in float32, then the requested dtype
        self.net = network.to(ctx.device, ctx.torch_dtype)
        cuda = ctx.device.type == "cuda"
        self.layout = torch.channels_last if cuda else torch.contiguous_format  # cuDNN: no transposes
        self.net.to(memory_format=self.layout)
        self.extra_shapes = host.extra_shapes()

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The crop network."""
        return (self.net,)

    def module(self) -> torch.nn.Module:
        """Crops `[B, 3, 384, 384]` (linear light with the gamma applied, in [0, 1]) -> `[B, 24, 6]`.

        Per joint: 2D crop position (2), metric point (3) and uncertainty (1). The box geometry before (the virtual
        cameras and their sampling) and after (the placement in the image) stays outside.
        """
        weights, biases, dtype = self.weights, self.biases, self.ctx.torch_dtype

        def fn(network: torch.nn.Module, crops: torch.Tensor) -> torch.Tensor:
            got = net.decode(network(crops.to(dtype)), weights, biases)
            return torch.cat((got.pixels, got.points, got.uncertainty[..., None]), -1)

        return Forward(self.net, fn, output_names=("joints",))

    def _decoded(self, crops: torch.Tensor) -> torch.Tensor:
        """Crops -> `[N, 24, 6]`: 2D crop position, metric point and uncertainty of every joint."""
        got = net.decode(self.net(crops), self.weights, self.biases)
        return torch.cat((got.pixels, got.points, got.uncertainty[..., None]), -1)

    @host_code
    def __call__(
        self, image: torch.Tensor, boxes: torch.Tensor | None, intrinsics: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """2D and 3D joints of the people in `boxes` `[P, 4]` `(x0, y0, x1, y1)`."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        return self.estimate_batch(image, [boxes], None if intrinsics is None else intrinsics[None])[0]

    @host_code
    @torch.inference_mode()
    def estimate_batch(
        self, images: torch.Tensor, boxes: list[torch.Tensor], intrinsics: torch.Tensor | None = None
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` on every image `[B, 3, H, W]` with its boxes: the crops of all of them in one network call."""
        height, width = images.shape[-2:]
        default = [host.default_intrinsics(width, height)] * len(boxes)
        given = default if intrinsics is None else intrinsics.cpu().numpy()
        cameras = [
            host.crop_cameras(b.float().cpu().numpy(), k, width, height) for b, k in zip(boxes, given, strict=True)
        ]
        parts = [sample(pyramid(images[i : i + 1].to(self.ctx.device)), c) for i, c in enumerate(cameras)]
        crops = torch.cat(parts) if len(parts) > 1 else parts[0]
        crops = crops.to(self.ctx.torch_dtype, memory_format=self.layout)
        # eager: the crops as they come; compiled (`compile()` replaces `_decoded`, `_ff_eager` marks its runner
        # class): padded to a person bucket, one graph each. Not by method identity: kernels runners' entry points
        # are wrapped at load as well (padding 5 crops to 8 cost 6 ms).
        run = in_buckets if hasattr(self, "_ff_eager") else (lambda f, c: f(c))
        chunks = crops.split(CHUNKS[self.ctx.torch_dtype])
        got = torch.cat([run(self._decoded, chunk) for chunk in chunks]).cpu().numpy()
        out = []
        for people, c, k in zip(np.split(got, np.cumsum([len(b) for b in boxes])[:-1]), cameras, given, strict=True):
            seen = host.people(people[..., :2], people[..., 2:5], people[..., 5], c, k)
            out.append({n: torch.from_numpy(np.ascontiguousarray(a)).to(self.ctx.device) for n, a in seen.items()})
        return out


class Kernels(Portable):
    """CUDA float16: the network through `fastforks._optimize` (fused conv + SiLU / residual / squeeze-excite).

    The network and the decoding replay a CUDA graph per number of crops where that is faster (one crop: the launches
    take longer than the kernels). The field read-out and the box geometry are the portable ones.
    """

    def __init__(self, ctx: Context) -> None:
        """The portable network, then its optimized version (replaces it: one set of weights)."""
        super().__init__(ctx)
        self.net = optimize(self.net, mode="kernels", device=ctx.device, family="cnn")
        self.graphs = SmallShapeGraphs(self._eager, pixels=host.SIZE**2, capture_warmup=not direct_capture(ctx))

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self.graphs.release()

    def _eager(self, crops: torch.Tensor) -> torch.Tensor:
        """Crops -> `[N, 24, 6]`, the features in float16 as in the portable float16 network."""
        native = cast("Callable[[torch.Tensor], torch.Tensor]", self.net.forward_native)  # set by `optimize`
        got = net.decode(native(crops), self.weights, self.biases)
        return torch.cat((got.pixels, got.points, got.uncertainty[..., None]), -1)

    def _decoded(self, crops: torch.Tensor) -> torch.Tensor:
        return self.graphs(crops)


RUNNERS = {"portable": Portable, "kernels": Kernels}
