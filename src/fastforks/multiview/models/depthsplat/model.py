"""DepthSplat runners: weights -> network and the portable / kernels forward passes.

Upstream `EncoderDepthSplat.forward` (eval, the released re10k config: one scale, 1/4 features, ViT-S monocular
branch, SH degree 2) on all views at once: `MultiViewUniMatch` predicts every view's depth from the multi-view cost
volume (128 inverse-depth candidates between `1 / far` and `1 / near`; with more than 3 views each view matches its 2
nearest cameras, as upstream `local_mv_match = 2`), the DPT feature upsampler and the Gaussian head predict one Gaussian
per pixel, and `GaussianAdapter` turns them into world-space Gaussians.

Images are resized to the network size (long side `long_side`, bicubic antialiased; upstream: Lanczos
crops of the training size); the intrinsics are normalised by the input size (upstream's convention, pixel
centres at `(i + 0.5) / W`), which makes them independent of the resize. Depth and confidence (upstream's match
probability: the largest softmax weight over the depth candidates) are resized back (bilinear). The Gaussians stay at
the network resolution. The network is not scale invariant (its depth residual is added in inverse scene units), so
the scene is scaled to near = `Params.near` and depth, centres and scales are scaled back; upstream
takes the scene as given (its DTU protocol divides millimetres by 200). Upstream exports the camera-frame rotations and
the world covariance; here the rotations are rotated into the world frame (`R_c2w q`, `w x y z`, `w >= 0`), so scales +
rotations give upstream's covariance. The spherical harmonics are rotated as upstream (`e3nn`'s Wigner D matrices of
`R_c2w`, applied to the 3DGS-ordered coefficients; here written without `e3nn`: `D_l = Y_l(R S) pinv(Y_l(S))` on fixed
directions `S`).

fp16 and kernels: fp16 weights under autocast (upstream trains in fp32 / bf16 mixed); kernels adds the fast DINOv2
(flash attention, fused GEMMs) and fused convs. The Gaussian adapter runs in fp32.

Apple MLX (`portable_mlx`): the network is hand-written (`mlx_net.py`: UniMatch CNN and transformer, the DINOv2
branch, the plane-sweep cost volume, the U-Net, the two DPT upsamplers, the Gaussian head); the Gaussian decode above
stays on the host.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.half import half_forward
from fastforks._core.patch import override
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import device_tensor, to_device
from fastforks.multiview._plane_sweep import fused_costs, sample_costs, use_cost_maps
from fastforks.multiview._runner import (
    Forward,
    Runner,
    f64,
    invert,
    matrix_quaternion,
    project_harmonics,
    quaternion_product,
)
from fastforks.multiview._swin import (
    CrossAttention,
    cross_view_attention,
    reuse_projections,
    swin_transformer,
    window_attention,
)
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.shared.group_norm import fuse_group_silu
from fastforks.shared.instance_norm import fuse_unimatch_encoder

from .harmonics import degree2
from .net.dpt_head import DPTHead
from .net.ldm_unet.unet import QKVAttentionLegacy
from .net.matching import projected_grid, projected_rays, reference_cost_volume
from .net.mv_transformer import MultiViewFeatureTransformer, TransformerLayer, generate_shift_window_attn_mask
from .net.mv_unimatch import MultiViewUniMatch
from .params import C0, NEIGHBOURS, RAW_DIM, SH, SH_DEGREE, Params, network_size

if TYPE_CHECKING:
    import contextlib
    from collections.abc import Callable, Sequence

    from fastforks.multiview._runner import Context

_PORTABLE_WARP_BYTES = 128 * 1024**2  # upper target for one warped-feature tensor across a depth slice


class Net(nn.Module):
    """`EncoderDepthSplat`'s modules at inference (same attribute names: the checkpoint keys after `encoder.`)."""

    aligned: bool = False  # kernels: the wide maps first in the inputs of the Gaussian convs (`_align_head`)
    cat: Callable[..., torch.Tensor] = staticmethod(torch.cat)  # kernels: `cudnn_hacc.cat`

    def __init__(self, lowest: int) -> None:  # noqa: D107
        super().__init__()
        self.depth_predictor = MultiViewUniMatch(
            num_scales=1, upsample_factor=lowest, lowest_feature_resolution=lowest, vit_type="vits", unet_channels=128
        )
        self.feature_upsampler = DPTHead(
            in_channels=384, features=64, out_channels=[48, 96, 192, 384], downsample_factor=lowest,
            return_feature=True, num_scales=1,
        )  # fmt: skip
        self.gaussian_regressor = nn.Sequential(nn.Conv2d(69, 64, 3, 1, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 1, 1))
        self.gaussian_head = nn.Sequential(
            nn.Conv2d(132, RAW_DIM, 3, 1, 1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv2d(RAW_DIM, RAW_DIM, 3, 1, 1, padding_mode="replicate"),
        )

    def forward(
        self, images: torch.Tensor, k_norm: torch.Tensor, c2w: torch.Tensor, near: torch.Tensor, far: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upstream `EncoderDepthSplat.forward` up to the Gaussian head (b = 1).

        Args:
            images: `[1, V, 3, h, w]` in `[0, 1]`.
            k_norm: `[1, V, 3, 3]` intrinsics normalised by the image size.
            c2w: `[1, V, 4, 4]` camera-to-world.
            near: `[1, V]` nearest depth.
            far: `[1, V]` farthest depth.

        Returns:
            Depth `[V, h, w]`, match probability `[V, 1, h, w]`, raw Gaussian parameters `[V, RAW_DIM, h, w]`.
        """
        v = images.shape[1]
        nn_matrix = None
        if v > NEIGHBOURS + 1:
            xyz = c2w[:, :, :3, -1].float()
            if xyz.device.type == "mps":  # its rounding splits two equally near cameras: order them as the CPU
                xyz = xyz.cpu()
            dist = (xyz[:, :, None] - xyz[:, None]).norm(dim=-1)  # upstream torch.cdist (no ONNX conversion)
            nn_matrix = torch.argsort(dist)[:, :, : NEIGHBOURS + 1].to(c2w.device)
        res = self.depth_predictor(
            images, attn_splits_list=[2], min_depth=1.0 / far, max_depth=1.0 / near, intrinsics=k_norm,
            extrinsics=c2w, nn_matrix=nn_matrix,
        )  # fmt: skip
        depth = res["depth_preds"][-1][0]  # [V, h, w]
        features = self.feature_upsampler(
            res["features_mono_intermediate"], cnn_features=res["features_cnn_all_scales"][::-1],
            mv_features=res["features_mv"][0],
        )  # fmt: skip
        match_prob = res["match_probs"][-1].max(dim=1, keepdim=True)[0]
        del res
        match_prob = F.interpolate(match_prob, size=depth.shape[-2:], mode="nearest")
        img = images[0].to(features.dtype)
        # Both convolutions consume half. Cast before packing and replicate padding, which only copy values.
        head_prob = match_prob.to(features.dtype) if self.aligned else match_prob
        small = depth[:, None].to(features.dtype), head_prob
        out = self.gaussian_regressor(self.cat((features, img, *small) if self.aligned else (img, *small, features), 1))
        head_inputs = self.cat((out, *((features, img) if self.aligned else (img, features)), head_prob), 1)
        del out, img, features, head_prob, small
        raw = self.gaussian_head(head_inputs)[:, :RAW_DIM]
        return depth, match_prob, raw


def _net(ctx: Context) -> Net:
    sd = {k.removeprefix("encoder."): v for k, v in ctx.state_dict(key="state_dict").items()}
    net = Net(ctx.params.lowest)
    net.load_state_dict(sd, strict=True)
    return net.eval().requires_grad_(requires_grad=False).to(ctx.device)


def normalized_intrinsics(k: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """OpenCV pixel intrinsics of an `h x w` image -> upstream's normalised ones (pixel centres at `(i + 0.5) / w`)."""
    k = k.float().clone()
    k[:, :2, 2] += 0.5 * k[:, 2:, 2]
    k[:, 0] /= w
    k[:, 1] /= h
    return k


def _y2(d: torch.Tensor) -> torch.Tensor:
    """`e3nn` degree-2 real spherical harmonics (component normalisation) of unit vectors `[..., 3]` -> `[..., 5]`."""
    return degree2(d, torch.stack)


def _directions() -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed unit directions `S` `[3, N]` and `pinv(Y_2(S))` `[N, 5]` (float64)."""
    s = np.random.default_rng(0).standard_normal((3, 32))
    s /= np.linalg.norm(s, axis=0)
    y = _y2(torch.from_numpy(s.T)).numpy().T  # [5, N]
    return torch.from_numpy(s), torch.from_numpy(np.linalg.pinv(y))


_S, _P = _directions()  # constants (torch.compile / ONNX export see plain tensors)


def sh_rotation(r: torch.Tensor) -> torch.Tensor:
    """Upstream `rotate_sh`'s per-degree Wigner D matrices of rotations `[V, 3, 3]` -> block-diagonal `[V, SH, SH]`.

    `e3nn`: `D_0 = 1`, `D_1 = R` (its degree-1 basis is `x y z`), `D_2 Y_2(s) = Y_2(R s)` for every direction `s`.
    """
    # cast before the move: MPS has no float64
    s, p = to_device(_S.to(r.dtype), r.device), to_device(_P.to(r.dtype), r.device)
    d = r.new_zeros(r.shape[0], SH, SH)
    d[:, 0, 0] = 1
    d[:, 1:4, 1:4] = r
    harmonics = _y2((r @ s).transpose(1, 2))  # [V, N, 5]
    d[:, 4:9, 4:9] = project_harmonics(harmonics, p)
    return d


def gaussians(  # noqa: PLR0913, PLR0917 - network outputs, cameras and one limit
    raw: torch.Tensor,
    depth: torch.Tensor,
    images: torch.Tensor,
    k_norm: torch.Tensor,
    c2w: torch.Tensor,
    scale_max: float,
) -> dict[str, torch.Tensor]:
    """Upstream's Gaussian activations and `GaussianAdapter` (fp32) -> the `gaussians/*` fields, view-major.

    Args:
        raw: `[V, RAW_DIM, h, w]` Gaussian head output.
        depth: `[V, h, w]`.
        images: `[V, 3, h, w]` network input in `[0, 1]` (the SH DC initialisation).
        k_norm: `[V, 3, 3]` normalised intrinsics.
        c2w: `[V, 4, 4]` camera-to-world.
        scale_max: Upper limit of the scales.
    """
    v, _, h, w = raw.shape
    raw = raw.float().permute(0, 2, 3, 1).reshape(v, h * w, RAW_DIM)
    dev = raw.device
    ys, xs = ((torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n for n in (h, w))
    xy = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(1, h * w, 2)
    xy = xy + (raw[..., 1:3].sigmoid() - 0.5) / device_tensor((w, h), dtype=torch.float32, device=dev)
    scales, rot, sh = raw[..., 3:].split((3, 4, 3 * SH), -1)
    rot = rot / (rot.norm(dim=-1, keepdim=True) + 1e-8)  # x y z w, camera frame
    mask = torch.tensor([1.0] + [0.1 * 0.25**deg for deg in range(1, SH_DEGREE + 1) for _ in range(2 * deg + 1)])
    rgb = images.float().permute(0, 2, 3, 1).reshape(v, h * w, 3)
    dc = torch.tensor([1.0] + [0.0] * (SH - 1))  # the colour goes to degree 0
    sh = torch.addcmul(
        sh.reshape(v, h * w, 3, SH) * to_device(mask, dev), ((rgb - 0.5) / C0)[..., None], to_device(dc, dev)
    )
    c2w = c2w.float()
    # the per-pixel 3 x 3 (9 x 9) products as one GEMM per view (a bmm over pixels runs gemv-like cuBLAS kernels)
    rays = torch.cat((xy, torch.ones_like(xy[..., :1])), -1).expand(v, -1, -1) @ invert(k_norm.float()).mT
    rays = rays / rays[..., 2:]
    means = c2w[:, None, :3, 3] + (rays @ c2w[:, :3, :3].mT) * depth.float().reshape(v, h * w, 1)
    c2w64 = f64(c2w)[:, :3, :3]
    q = quaternion_product(matrix_quaternion(c2w64)[:, None], f64(rot.roll(1, -1)))
    q = (q * torch.where(q[..., :1] < 0, -1.0, 1.0)).float()
    harmonics = sh.reshape(v, h * w * 3, SH) @ sh_rotation(c2w64).float().mT
    return {
        "gaussians/means": means.reshape(-1, 3),
        "gaussians/scales": F.softplus(scales - 4.0).clamp(1e-10, scale_max).reshape(-1, 3),
        "gaussians/rotations": q.reshape(-1, 4),
        "gaussians/harmonics": harmonics.reshape(-1, 3, SH),
        "gaussians/opacities": raw[..., 0].sigmoid().reshape(-1),
    }


class _Common(Runner):
    intrinsics = "required"
    cam_to_world = "required"
    depth_range = "required"
    per_view = True
    min_views = 2
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def network(
        self, x: torch.Tensor, k: torch.Tensor, c2w: torch.Tensor, near: torch.Tensor, far: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`Net.forward` on views `[V, 3, h, w]` (near = `Params.near`): depth, probability, raw output."""
        raise NotImplementedError

    def forward(
        self, images: torch.Tensor, intrinsics: torch.Tensor, cam_to_world: torch.Tensor, depth_range: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The runner's inputs -> depth, confidence (input size) and the per-pixel Gaussians (network size)."""
        p = self.ctx.params
        n, _, h0, w0 = images.shape
        hn, wn = network_size(h0, w0, p)
        x = images
        if (hn, wn) != (h0, w0):
            x = F.interpolate(images, (hn, wn), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        k = normalized_intrinsics(intrinsics, h0, w0)
        c2w = cam_to_world.float()
        s = p.near / depth_range[0].float()  # the network is not scale invariant: depth residuals in 1 / scene units
        net_c2w = c2w.clone()
        net_c2w[:, :3, 3] *= s
        near, far = (depth_range[i].float().mul(s).expand(1, n) for i in (0, 1))
        depth, prob, raw = self.network(x, k, net_c2w, near, far)
        depth = depth.float() / s

        def up(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t.float(), (h0, w0), mode="bilinear", align_corners=False)[:, 0]

        maps = {"depth": up(depth[:, None]), "confidence": up(prob)}
        g = gaussians(raw, depth, x, k, c2w, p.scale_max)
        g["gaussians/scales"] = g["gaussians/scales"] / s  # upstream's clamp acts in the scaled scene
        return maps | g

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,
        cam_to_world: torch.Tensor | None,
        depth_range: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Depth and confidence of every view and the scene's Gaussians (one per network pixel), in the input frame."""
        if intrinsics is None or cam_to_world is None or depth_range is None:  # the core checks required inputs
            msg = "DepthSplat needs intrinsics, cam_to_world and depth_range"
            raise RuntimeError(msg)
        return self.forward(images, intrinsics, cam_to_world, depth_range)


class _Base(_Common):
    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = _net(ctx)
        self.half = ctx.dtype == "float16"
        if self.half:
            self.net.half().to(memory_format=torch.channels_last)

    def _amp(self) -> contextlib.AbstractContextManager[Any]:
        return torch.autocast(self.ctx.device.type, dtype=torch.float16, enabled=self.half)

    def network(
        self, x: torch.Tensor, k: torch.Tensor, c2w: torch.Tensor, near: torch.Tensor, far: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The torch network (autocast in fp16)."""
        with self._amp():
            return self.net(x[None], k[None], c2w[None], near, far)


def _chunked_cost_volume(  # noqa: PLR0913, PLR0917 - MultiViewUniMatch hook
    _net: MultiViewUniMatch,
    ref: torch.Tensor,
    targets: torch.Tensor,
    k: torch.Tensor,
    poses: torch.Tensor,
    candidates: torch.Tensor,
    grid_sample_disable_cudnn: bool,  # noqa: FBT001
) -> torch.Tensor:
    """Bound portable sampling workspace by slicing the depth axis before warping the target features."""
    # The half-input variant rounds each warped feature and product before summation. Keep that
    # rounding for the half variant and use the linear rearrangement for the float feature maps.
    if ref.dtype == targets.dtype == torch.float32 and use_cost_maps(ref, candidates.shape[1]):
        b, neighbors, channels, h, w = targets.shape
        if in_onnx_export():
            # Project all neighbours together as in the original network. TensorRT 11.4 cannot
            # build the per-neighbour slices of the camera matrices in this graph.
            camera = k.unsqueeze(1).expand(-1, neighbors, -1, -1).flatten(0, 1)
            depth = candidates.unsqueeze(1).expand(-1, neighbors, -1, h, w).flatten(0, 1)
            grid = projected_grid(camera, poses.flatten(0, 1), depth, h, w)
            queries = ref.unsqueeze(1).expand_as(targets).flatten(0, 1)
            costs = sample_costs(queries, targets.flatten(0, 1), grid) / channels**0.5
            return costs.unflatten(0, (b, neighbors)).mean(1)
        scores = []
        for i in range(neighbors):
            grid = projected_grid(k, poses[:, i], candidates, h, w)
            scores.append(sample_costs(ref, targets[:, i], grid) / channels**0.5)
        return torch.stack(scores, 1).mean(1)
    # grid_sample and the subsequent multiply each produce this many bytes per depth plane.
    bytes_per_plane = targets.numel() * targets.element_size()
    chunk = max(1, _PORTABLE_WARP_BYTES // bytes_per_plane)
    reuse_warp = ref.is_cuda and not (
        torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled()
    )
    if chunk >= candidates.shape[1]:
        return reference_cost_volume(
            ref, targets, k, poses, candidates, grid_sample_disable_cudnn, reuse_warp=reuse_warp
        )
    rays = None
    if reuse_warp:
        n = targets.shape[1]
        camera = k.unsqueeze(1).expand(-1, n, -1, -1).reshape(-1, 3, 3)
        rays = projected_rays(camera, poses.flatten(0, 1), *targets.shape[-2:])
    return torch.cat(
        [
            reference_cost_volume(
                ref, targets, k, poses, part, grid_sample_disable_cudnn, rays=rays, reuse_warp=reuse_warp
            )
            for part in candidates.split(chunk, dim=1)
        ],
        dim=1,
    )


class Portable(_Base):
    """Plain PyTorch: float32 = upstream modules; float16 (CUDA) = fp16 weights under autocast."""

    def __init__(self, ctx: Context) -> None:  # noqa: D107
        super().__init__(ctx)
        override(self.net.depth_predictor, _chunked_cost_volume, "cost_volume")
        if self.half and ctx.device.type == "cuda":
            override(self.net.depth_predictor.transformer, _portable_transformer)

    def module(self) -> torch.nn.Module:
        """The network with its input handling: the runner's inputs -> the maps and Gaussians of `__call__`."""
        return Forward(self.net, lambda _net, *inputs: self.forward(*inputs))


def _fused_cost_volume(
    _net: MultiViewUniMatch,
    ref: torch.Tensor,
    targets: torch.Tensor,
    k: torch.Tensor,
    poses: torch.Tensor,
    candidates: torch.Tensor,
    _grid_sample_disable_cudnn: bool,  # noqa: FBT001
) -> torch.Tensor:
    """`fused_costs` of the selected neighbours, without a warped [B, V, C, D, H, W] tensor."""
    return fused_costs(ref, targets.unbind(1), k, poses, candidates.flatten(2))


def _portable_transformer(
    self: MultiViewFeatureTransformer,
    multi_view_features: list[torch.Tensor],
    attn_num_splits: int,
    nn_matrix: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Project the keys and values before gathering nearest views, retaining the original softmax."""
    # Use the same window-first mask layout as MVSplat on export. TensorRT 11.4
    # otherwise changes shifted cross-attention scores on multi-view inputs.
    if in_onnx_export():
        return _transformer_forward(self, multi_view_features, attn_num_splits, nn_matrix, cross="sdpa")
    if not reuse_projections(len(multi_view_features)):
        return MultiViewFeatureTransformer.forward(
            self, multi_view_features, attn_num_splits=attn_num_splits, nn_matrix=nn_matrix
        )
    return _transformer_forward(self, multi_view_features, attn_num_splits, nn_matrix, cross="matmul")


def _transformer_forward(
    self: MultiViewFeatureTransformer,
    multi_view_features: list[torch.Tensor],
    attn_num_splits: int,
    nn_matrix: torch.Tensor | None = None,
    *,
    cross: CrossAttention = "fused",
) -> list[torch.Tensor]:
    """`MultiViewFeatureTransformer.forward` (swin): no `[N * B, m, L, C]` neighbour key / value stacks per layer."""
    _, _, h, w = multi_view_features[0].shape
    hs, ws = h // attn_num_splits, w // attn_num_splits
    mask = generate_shift_window_attn_mask(
        input_resolution=(h, w), window_size_h=hs, window_size_w=ws, shift_size_h=hs // 2, shift_size_w=ws // 2,
        device=multi_view_features[0].device,
    )  # fmt: skip
    layers = self.layers
    return swin_transformer(
        layers, multi_view_features, num_splits=attn_num_splits, mask=mask, nn_matrix=nn_matrix, cross=cross
    )


def fuse_network(net: Any, device: torch.device) -> None:  # noqa: ANN401 - DepthSplat's or ReSplat's encoder
    """Our kernels in the network that ReSplat shares: cost volume, ViT, multi-view transformer, norms."""
    from fastforks.kernels import (  # noqa: PLC0415 - kernels only
        cudnn_hacc,
        depthsplat_corr,
        dpt_fused,
        flash_hacc,
        group_silu,
        torch_ln,
    )

    for lib in (cudnn_hacc, depthsplat_corr, flash_hacc, group_silu):
        lib.load(device)
    predictor = net.depth_predictor
    override(predictor, _fused_cost_volume, "cost_volume")
    use_fast_vit(predictor.pretrained, fused=dpt_fused.load(device))
    torch_ln.half_norms(net)
    fuse_unimatch_encoder(net)  # the CNN's instance norms + ReLU / residual tails on fastbb, NHWC
    fuse_group_silu(net)  # the refiner UNet's GroupNorm + SiLU pairs, fp16 NHWC in one pass
    for layer in predictor.transformer.modules():
        if isinstance(layer, TransformerLayer):
            override(layer, window_attention, "window_attention")
    override(predictor.transformer, _transformer_forward)
    predictor.cat = cudnn_hacc.cat
    for m in net.modules():
        if isinstance(m, QKVAttentionLegacy):
            override(m, cross_view_attention)
        elif isinstance(m, DPTHead):
            m.cat = cudnn_hacc.cat
            override(m, half_forward)  # autocast would upsample in fp32


def _padded_cat(maps: Sequence[torch.Tensor], dim: int = 1) -> torch.Tensor:
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

    return cudnn_hacc.pad8(cudnn_hacc.cat(maps, dim))


def _align_head(net: Net) -> None:
    """The Gaussian convs with whole vectors of channels, their inputs as `Net.aligned` orders them."""
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

    regressor, head = cast("nn.Conv2d", net.gaussian_regressor[0]), cast("nn.Conv2d", net.gaussian_head[0])
    cudnn_hacc.reorder_inputs(regressor, (3, 1, 1, 64), (3, 0, 1, 2))
    cudnn_hacc.reorder_inputs(head, (64, 3, 64, 1), (0, 2, 1, 3))
    for conv in (regressor, head, cast("nn.Conv2d", net.gaussian_head[2])):
        cudnn_hacc.pad_weight(conv)
    net.aligned, net.cat = True, _padded_cat


class Kernels(_Base):
    """fp16: the fast DINOv2 (flash attention, fused GEMMs), fused convs."""

    def __init__(self, ctx: Context) -> None:  # noqa: D107
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

        fuse_network(self.net, ctx.device)
        _align_head(self.net)
        if cudnn_hacc.route_convs(self.net.modules()) == 0:
            msg = "DepthSplat kernels: no conv routed through cudnn_hacc"
            raise RuntimeError(msg)
        # about 2000 launches per call: WDDM's per-launch cost made Windows host-bound (wall 102 vs GPU 88 ms)
        after = cudnn_hacc.capture_after()
        self.graphs = SmallShapeGraphs(
            super().forward, pixels=sys.maxsize, enabled=ctx.params.cuda_graphs, capture_after=after
        )

    def forward(
        self, images: torch.Tensor, intrinsics: torch.Tensor, cam_to_world: torch.Tensor, depth_range: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """`_Base.forward`, replayed from the input shapes' CUDA graph once captured."""
        return self.graphs(images, intrinsics, cam_to_world, depth_range)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self.graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}
# MLX: `mlx.RUNNERS` (torch-free)
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, fp32_inputs=("k_norm", "c2w", "near", "far"))}
