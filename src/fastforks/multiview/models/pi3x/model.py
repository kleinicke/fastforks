"""Portable Pi3X runner with optional geometric conditioning."""

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks.multiview._pi3 import camera_rotation, outputs
from fastforks.multiview._runner import Context, Forward, Runner
from fastforks.multiview._weights import assign_inference_weights, pack_autocast_projections
from fastforks.shared.pi3.net.rope import RotaryPositionEmbedding2D
from fastforks.shared.pi3.resize import PATCH, network_size
from fastforks.shared.rope2d import eager_rotation, rotate_halves_

from .net.pi3x import Pi3X
from .params import Params


def _grid_rotation(layer: RotaryPositionEmbedding2D, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Look up y and x together, preserving the per-axis products and bounded table."""
    if not eager_rotation(tokens) or layer.grid_limit is None:
        return RotaryPositionEmbedding2D.forward(layer, tokens, positions)
    d = tokens.size(-1) // 2
    count = min(layer.grid_limit, tokens.size(-2) + 1)
    cos, sin = layer._compute_frequency_components(d, count, tokens.device, tokens.dtype)  # noqa: SLF001
    out = tokens.unflatten(-1, (2, d)).clone()
    rotate_halves_(out, F.embedding(positions, sin)[:, None], F.embedding(positions, cos)[:, None])
    return out.flatten(-2)


class Portable(Runner):
    """Pi3X predicts metric-scale points and poses, with the selected reference as origin."""

    Params = Params
    dtypes = ("float32", "bfloat16")
    mps_dtypes = ("float32", "float16")  # MPS autocast, distinct from the CUDA bfloat16 path
    intrinsics = "optional"
    cam_to_world = "optional"

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint into its inference network."""
        super().__init__(ctx)
        with torch.device("meta"):
            self.net = Pi3X(head_chunk_size=ctx.params.head_chunk_size)
        # Patch coordinates start at one, with zero reserved for special tokens.
        self.net.rope.grid_limit = ctx.params.pixel_limit // PATCH**2 + 1
        if ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            override(self.net.rope, _grid_rotation)
        state = ctx.state_dict()
        if ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            full_precision_heads = {"point_head", "conf_head", "camera_head", "metric_head"}
            for name, subnet in self.net.named_children():
                if name not in full_precision_heads:
                    pack_autocast_projections(subnet)
        assign_inference_weights(self.net, state, ctx.device, ())
        if (ctx.device.type, ctx.dtype) in {("cpu", "float32"), ("cuda", "bfloat16")}:
            override(self.net, _observed_depth_tokens, "depth_tokens")
        self.net.eval().requires_grad_(requires_grad=False)
        override(self.net.camera_head, camera_rotation, "svd_orthogonalize")

    def resize(self, images: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Resize each RGB view to the network patch grid."""
        h, w = images.shape[-2:]
        hn, wn = network_size(h, w, self.ctx.params.pixel_limit)
        if (hn, wn) != (h, w):
            images = F.interpolate(images, (hn, wn), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        return images, hn, wn

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        cam_to_world: torch.Tensor | None = None,
        depth_range: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict all views of one scene."""
        del depth_range
        return self.with_depth(images, intrinsics, cam_to_world, None)

    def with_depth(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,
        cam_to_world: torch.Tensor | None,
        depths: torch.Tensor | None,
        *,
        world_points: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run the upstream network on one scene with optional per-pixel z-depth hints."""
        h, w = images.shape[-2:]
        images, hn, wn = self.resize(images)
        supplied = intrinsics
        if depths is not None and (hn, wn) != (h, w):
            depths = F.interpolate(depths[:, None], (hn, wn), mode="nearest-exact")[:, 0]
        if intrinsics is not None:
            intrinsics = intrinsics.clone()
            intrinsics[:, :2, 2] += 0.5  # Pi3X samples rays at half-integer pixel centres.
            intrinsics[:, 0] *= wn / w
            intrinsics[:, 1] *= hn / h
        poses = None
        if cam_to_world is not None:
            poses = cam_to_world.clone()
            poses[:, :3, 3] -= cam_to_world[0, :3, 3]
            poses = poses.float()[None]
        device = images.device
        half = device.type == "mps" and self.ctx.dtype == "float16"  # weights stay float32: autocast, heads outside
        enabled = (device.type == "cuda" and self.ctx.dtype == "bfloat16") or half
        with torch.autocast(device.type, dtype=torch.float16 if half else torch.bfloat16, enabled=enabled):
            if intrinsics is None and poses is None and depths is None:
                pred = self.net(images[None])
            else:
                view_mask = torch.ones((1, len(images)), dtype=torch.bool, device=device)
                pred = self.net(
                    images[None],
                    intrinsics=None if intrinsics is None else intrinsics[None],
                    poses=poses,
                    depths=None if depths is None else depths[None],
                    mask_add_depth=view_mask & False if depths is None else (depths > 0).flatten(1).any(1)[None],
                    mask_add_ray=view_mask & (intrinsics is not None),
                    mask_add_pose=view_mask & (poses is not None),
                )
        maps = outputs(pred, hn, wn, h, w, world_points=world_points)
        maps["intrinsics"] = supplied if supplied is not None else _camera_intrinsics(pred["local_points"][0], h, w)
        return maps

    def video_window(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Stitching uses z-depth and cameras; avoid constructing the original-resolution world-point field."""
        return self.with_depth(images, None, None, None, world_points=False)

    def module(self) -> torch.nn.Module:
        """Expose the portable RGB and camera path."""
        return Forward(self.net, lambda _net, *inputs: self(*inputs))


def _camera_intrinsics(points: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Fit each focal length to the predicted rays with a centred principal point, as in upstream example_mm."""
    rays = F.normalize(points.float(), dim=-1)
    hn, wn = rays.shape[1:3]
    z = rays[..., 2].abs() + 1e-10
    x, y = rays[..., 0] / z, rays[..., 1] / z
    col = torch.arange(wn, device=points.device, dtype=rays.dtype) - (wn - 1) / 2
    row = torch.arange(hn, device=points.device, dtype=rays.dtype)[:, None] - (hn - 1) / 2
    fx = (x * col).sum((-2, -1)) / x.square().sum((-2, -1))
    fy = (y * row).sum((-2, -1)) / y.square().sum((-2, -1))
    k = rays.new_zeros((len(rays), 3, 3))
    k[:, 0, 0], k[:, 1, 1] = fx * (width / wn), fy * (height / hn)
    k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (width - 1) / 2, (height - 1) / 2, 1
    return k


def _observed_depth_tokens(net: Pi3X, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Encode the images with depth hints and restore view order before applying the existing validity mask."""
    if torch.compiler.is_compiling():
        return Pi3X.depth_tokens(net, x, mask)
    active = mask.reshape(-1).nonzero(as_tuple=True)[0]
    if len(active) == len(x):
        return Pi3X.depth_tokens(net, x, mask)
    tokens = net.depth_encoder(x.index_select(0, active), is_training=True)["x_norm_patchtokens"]
    return tokens.new_zeros((len(x), *tokens.shape[1:])).index_copy_(0, active, tokens)


RUNNERS = {"portable": Portable}
