"""Pi3X runners with optional geometric conditioning.

Kernels: Pi3's fp16 encoder, 36 blocks and output decoders on the CUDA kernels; the dense heads as fp16 convolutions
behind GroupNorm statistics, their last layer, the camera and the metric scale in fp32. The layers of the hints
(depth, rays, poses) run as in portable mode.
"""

from typing import Any

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks.multiview._pi3 import Pi3ViT, camera_rotation, outputs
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
    half: tuple[str, ...] = ()  # the subnets the kernels run in fp16

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint into its inference network."""
        super().__init__(ctx)
        with torch.device("meta"):
            self.net = Pi3X(head_chunk_size=ctx.params.head_chunk_size)
        # Patch coordinates start at one, with zero reserved for special tokens.
        self.net.rope.grid_limit = ctx.params.pixel_limit // PATCH**2 + 1
        packed = ctx.device.type == "cuda" and ctx.dtype != "float32"
        if packed:
            override(self.net.rope, _grid_rotation)
        state = ctx.state_dict()
        if packed:
            full_precision_heads = {"point_head", "conf_head", "camera_head", "metric_head"}
            for name, subnet in self.net.named_children():
                if name not in full_precision_heads and name not in self.half:
                    pack_autocast_projections(subnet)
        assign_inference_weights(self.net, state, ctx.device, self.half)
        if packed or (ctx.device.type, ctx.dtype) == ("cpu", "float32"):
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

    def predict(self, images: torch.Tensor, **hints: Any) -> dict[str, torch.Tensor]:  # noqa: ANN401 - `Pi3X.forward`
        """Upstream `Pi3X.forward` of one scene `[1, S, 3, hn, wn]` in `[0, 1]`."""
        return self.net(images, **hints)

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
                pred = self.predict(images[None])
            else:
                view_mask = torch.ones((1, len(images)), dtype=torch.bool, device=device)
                pred = self.predict(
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


# ------------------------------------------------------------------------------------------------ kernels
# kernels-only dependencies (after the portable part)
from fastforks._optimize import conv_ops  # noqa: E402
from fastforks.kernels import cudnn_hacc, group_silu  # noqa: E402
from fastforks.shared.qk_affine import RotaryKernels, token_positions  # noqa: E402

from .net.layers.conv_head import normalized_view_plane_uv  # noqa: E402

_POSE_BLOCKS = (1, 9, 17, 25, 33)  # a `pose_inject_blk` follows these


def _norm_relu(norm: torch.nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """`relu(norm(x))` of a channels-last fp16 map."""
    n, c, g = *x.shape[:2], norm.num_groups
    stats = group_silu.group_stats(x, g, norm.eps).view(n, g, 2).repeat_interleave(c // g, 1)
    scale = stats[..., 1] * norm.weight
    shift = norm.bias - stats[..., 0] * scale
    y = torch.empty_like(x)
    for i in range(n):
        conv_ops.epilogue(x[i : i + 1], act=conv_ops.RELU, scale=scale[i], shift=shift[i], out=y[i : i + 1])
    return y


class _DenseHead:
    """A `ConvHead` on fp16 channels-last maps, its last convs in fp32."""

    def __init__(self, head: Any) -> None:  # noqa: ANN401 - vendored ConvHead
        """Route the convolutions of `head` through the kernels (its own forward does not run afterwards)."""
        self.stages = [
            (up, conv, [tuple(r.layers) for r in residual]) for (up, conv), *residual in head.upsample_blocks
        ]
        self.outputs = [(first, last) for first, _, last in head.output_block]
        convs = [first for first, _ in self.outputs]
        for conv in convs:  # six zero channels behind the two UV channels: a multiple of eight, as the kernels take
            conv.weight.data = F.pad(conv.weight.data, (0, 0, 0, 0, 0, 6))
        for up, conv, blocks in self.stages:
            up.weight.data = F.pad(up.weight.data, (0, 0, 0, 0, 0, 0, 0, 6))
            convs += [up, conv, *(layers[i] for layers in blocks for i in (2, 5))]
        for conv in convs:
            conv.half()
        if cudnn_hacc.route_convs(convs) != len(convs):
            msg = "Pi3X: a convolution of the dense heads does not fit the kernels"
            raise ValueError(msg)

    @staticmethod
    def _with_uv(x: torch.Tensor, aspect: float) -> torch.Tensor:
        """`x` and its UV coordinates, padded to a multiple of eight channels."""
        n, _, h, w = x.shape
        uv = normalized_view_plane_uv(w, h, aspect, torch.float16, x.device).permute(2, 0, 1)
        return cudnn_hacc.cat([x, F.pad(uv, (0, 0, 0, 0, 0, 6)).expand(n, -1, -1, -1)])

    def __call__(self, tokens: torch.Tensor, rows: int, cols: int) -> list[torch.Tensor]:
        """Patch tokens `[N, rows * cols, C]` (fp16) -> `[N, K, 14 rows, 14 cols]` (fp32) per output."""
        x, aspect = tokens.unflatten(1, (rows, cols)).permute(0, 3, 1, 2), cols / rows
        for up, conv, blocks in self.stages:
            x = conv(up(self._with_uv(x, aspect)))
            for norm1, _, conv1, norm2, _, conv2 in blocks:
                x = cudnn_hacc.module_conv(conv2, _norm_relu(norm2, conv1(_norm_relu(norm1, x))), res=x)
        parts = []
        for view in x.split(1):  # full-size maps, one view at a time
            y = F.interpolate(view, (rows * PATCH, cols * PATCH), mode="bilinear", align_corners=False)
            y = self._with_uv(y, aspect)
            parts.append(
                [last(cudnn_hacc.module_conv(first, y, act=conv_ops.RELU).float()) for first, last in self.outputs]
            )
        return [torch.cat(p) for p in zip(*parts, strict=True)]


class Kernels(RotaryKernels, Pi3ViT, Portable):
    """Pi3's transformer on the kernels and the dense heads on the fp16 convolutions."""

    half = ("encoder", "decoder", "point_decoder", "conf_decoder", "camera_decoder", "register_token")

    def __init__(self, ctx: Context) -> None:
        """Convert the encoder and the dense heads."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        group_silu.load(ctx.device)
        self.point_head, self.conf_head = _DenseHead(self.net.point_head), _DenseHead(self.net.conf_head)
        vit = self.vit

        def encoder(_: torch.nn.Module, x: torch.Tensor, *, is_training: bool) -> dict[str, torch.Tensor]:
            del is_training
            with torch.autocast("cuda", enabled=False):
                return {"x_norm_patchtokens": vit.get_intermediate_layers(x.half(), 1)[0]}

        override(self.net.encoder, encoder)

    def predict(self, images: torch.Tensor, **hints: Any) -> dict[str, torch.Tensor]:  # noqa: ANN401 - `Pi3X.forward`
        """`Pi3X.forward`; the layers of the hints and the metric scale as in portable mode."""
        net = self.net
        b, s, _, hn, wn = images.shape
        rows, cols, special = hn // PATCH, wn // PATCH, net.patch_start_idx
        positions = token_positions(net, b * s, rows, cols, images.device)
        packed = torch.autocast("cuda", torch.bfloat16)
        with packed:
            patches, poses, _, posed, _ = net.encode((images - net.image_mean) / net.image_std, **hints)

        def inject(i: int, x: torch.Tensor) -> torch.Tensor:
            if i in _POSE_BLOCKS:
                tokens = x.view(b, s, -1, x.shape[-1])[:, :, special:]
                with packed:
                    block = net.pose_inject_blk[_POSE_BLOCKS.index(i)]
                    tokens += block(tokens.flatten(1, 2), poses, hn, wn, rows, cols).view_as(tokens)
            return x

        # `with_depth` gives poses for every view or none; a single view has no relative pose
        after = inject if posed is not None and bool(posed.all()) else None
        hidden, tables = self.trunk(patches, positions, b, after)
        del patches
        xy, z = self.point_head(self.head(net.point_decoder, hidden, tables)[:, special:], rows, cols)
        z = z.clamp(max=15.0).exp()
        local = torch.cat([xy * z, z], 1).permute(0, 2, 3, 1).view(b, s, hn, wn, 3)
        del xy, z
        (conf,) = self.conf_head(self.head(net.conf_decoder, hidden, tables)[:, special:], rows, cols)
        camera = self.head(net.camera_decoder, hidden, tables)[:, special:].float()
        poses = net.camera_head(camera, rows, cols).view(b, s, 4, 4)
        with packed:
            places = positions.view(b, -1, 2)
            token = net.metric_decoder(net.metric_token, hidden.view(b, -1, hidden.shape[-1]), places[:, :1], places)
        metric = net.metric_head(token.float()).exp().view(b, 1, 1)
        local *= metric[..., None, None]
        poses[..., :3, 3] *= metric[..., 0]
        points = torch.einsum("bnij,bnhwj->bnhwi", poses[..., :3, :3], local) + poses[..., None, None, :3, 3]
        return {"points": points, "local_points": local, "conf": conf.view(b, s, hn, wn, 1), "camera_poses": poses}


RUNNERS = {"portable": Portable, "kernels": Kernels}
