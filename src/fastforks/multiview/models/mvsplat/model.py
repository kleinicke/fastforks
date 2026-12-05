"""MVSplat runners: weights -> network and the portable / kernels forward passes.

Upstream `EncoderCostVolume.forward` (eval, the released re10k config: 1/4 features, 128 inverse-depth candidates
between `1 / far` and `1 / near`, cost-volume U-Net with cross-view attention at 1/16, depth-refinement U-Net, SH
degree 4) on all views at once: the UniMatch CNN + multi-view swin transformer give per-view features, every view's
cost volume averages its correlations with all other views, the U-Nets refine it to a depth, and the Gaussian head
predicts one Gaussian per pixel, which `GaussianAdapter` turns into world-space Gaussians.

Images are resized to the network size (long side `long_side`, both sides multiples of 16, bicubic antialiased;
upstream: 256 x 256 crops); the intrinsics are normalised by the input size (upstream's convention, pixel centres at
`(i + 0.5) / W`). Depth and confidence (the largest softmax weight over the depth candidates) are resized back
(bilinear); the Gaussians stay at the network resolution. The network is not scale invariant (the depth residual is
added in inverse scene units), so the scene is scaled to near = `NEAR` (upstream's re10k bounds) and depth and
centres are scaled back. As upstream, a Gaussian's centre lies at the predicted depth along its unit ray (not at that
z), its scales are proportional to the depth, and its opacity is the sigmoid of the density head (upstream's opacity
mapping with `initial = final = 0` is the identity). Upstream exports the camera-frame rotations and the world
covariance; here the rotations are rotated into the world frame (`R_c2w q`, `w x y z`, `w >= 0`), so scales +
rotations give upstream's covariance. The spherical harmonics are rotated as upstream (`e3nn`'s Wigner D matrices of
`R_c2w`; here written without `e3nn`: `D_l = Y_l(R S) pinv(Y_l(S))` on fixed directions `S`, `Y_l` `e3nn`'s
polynomials).

fp16 and kernels: fp16 weights under autocast (upstream trains in fp32), the warped features and correlations in
fp16; kernels adds cuDNN fp16-accumulate convs and fp16-accumulate GEMMs. The Gaussian adapter runs in fp32.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.half import fp16_accumulate
from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.patch import is_base, override
from fastforks._core.sampling import grid_sample
from fastforks._core.tracing import exporting_for_mlx
from fastforks._core.upload import device_tensor, to_device
from fastforks._core.volume_ops import warp_dot
from fastforks.kernels import mvsplat_corr
from fastforks.kernels.cudnn_hacc import conv_half_acc
from fastforks.multiview._runner import Forward, Runner, f64, invert, project_harmonics
from fastforks.multiview._swin import window_attention
from fastforks.shared import mlx_wrap
from fastforks.shared.group_norm import fast_group_norms

from .harmonics import polynomials
from .net.backbone.multiview_transformer import (
    MultiViewFeatureTransformer,
    TransformerLayer,
    generate_shift_window_attn_mask,
)
from .net.backbone.unimatch.backbone import CNNEncoder
from .net.backbone.unimatch.position import PositionEmbeddingSine
from .net.backbone.unimatch.utils import merge_splits, split_feature
from .net.costvolume.ldm_unet.unet import QKVAttentionLegacy, UNetModel
from .params import (
    CANDIDATES,
    FEATURES,
    MEAN,
    NEAR,
    RAW_DIM,
    SCALE_MAX,
    SCALE_MIN,
    SH,
    SH_DEGREE,
    SPLITS,
    STD,
    Params,
    network_size,
)

if TYPE_CHECKING:
    import contextlib

    from fastforks.multiview._runner import Context

DEPTH_CHUNK = 32  # fixed: a memory bound (depth candidates warped at once, [V, C, D, h, w] volume)


Accumulate = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, int], None]  # a fused plane sweep (`correlation`)


def cuda_accumulate(feat: torch.Tensor, grid: torch.Tensor, out: torch.Tensor, offset: int) -> None:
    """`mvsplat_corr.accumulate` with the grid in the features' (CUDA autocast) precision, as `grid_sample` takes it."""
    mvsplat_corr.accumulate(feat, grid.to(feat.dtype), out, offset)


def _unet(channels: int, attention: tuple[int, ...], mult: tuple[int, ...]) -> UNetModel:
    return UNetModel(
        image_size=None, in_channels=channels, model_channels=channels, out_channels=channels, num_res_blocks=1,
        attention_resolutions=attention, channel_mult=mult, num_head_channels=32, dims=2, postnorm=True, num_frames=2,
        use_cross_view_self_attn=True,
    )  # fmt: skip


class Backbone(nn.Module):
    """Upstream `BackboneMultiview` (released config): CNN features and the multi-view swin transformer."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.backbone = CNNEncoder(output_dim=FEATURES, num_output_scales=0)
        self.transformer = MultiViewFeatureTransformer(num_layers=6, d_model=FEATURES, nhead=1, ffn_dim_expansion=4)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`[V, 3, h, w]` in `[0, 1]` -> transformer and CNN features, both `[V, C, h / 4, w / 4]`."""
        mean, std = (device_tensor(t, device=images.device).view(1, 3, 1, 1) for t in (MEAN, STD))
        cnn = self.backbone((images - mean) / std)[0]
        views = list(cnn.unbind(0))
        splits = [split_feature(x[None], num_splits=SPLITS) for x in views]
        pos = to_run_dtype(PositionEmbeddingSine(num_pos_feats=FEATURES // 2)(splits[0]), cnn.dtype)  # float32 table
        views = [merge_splits(x + pos, num_splits=SPLITS) for x in splits]
        return torch.cat(self.transformer(views, attn_num_splits=SPLITS), 0), cnn


class DepthPredictor(nn.Module):
    """Upstream `DepthPredictorMultiView` (released config; same module names)."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        c, d, f = 128, CANDIDATES, 32  # costvolume_unet_feat_dim, candidates, depth_unet_feat_dim
        cin = d + FEATURES
        self.corr_refine_net = nn.Sequential(
            nn.Conv2d(cin, c, 3, 1, 1), nn.GroupNorm(8, c), nn.GELU(), _unet(c, (4,), (1, 1, 1)),
            nn.Conv2d(c, d, 3, 1, 1),
        )  # fmt: skip
        self.regressor_residual = nn.Conv2d(cin, d, 1, 1, 0)
        self.depth_head_lowres = nn.Sequential(nn.Conv2d(d, d * 2, 3, 1, 1), nn.GELU(), nn.Conv2d(d * 2, d, 3, 1, 1))
        self.upsampler = nn.Sequential(
            nn.Conv2d(2 * FEATURES, FEATURES, 3, 1, 1),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True),
            nn.GELU(),
        )
        self.proj_feature = nn.Conv2d(FEATURES, f, 3, 1, 1)
        self.refine_unet = nn.Sequential(
            nn.Conv2d(3 + f + 2, f, 3, 1, 1), nn.GroupNorm(4, f), nn.GELU(), _unet(f, (16,), (1, 1, 1, 1, 1))
        )  # fmt: skip
        gin = f + 3 + FEATURES
        self.to_gaussians = nn.Sequential(
            nn.Conv2d(gin, RAW_DIM * 2, 3, 1, 1), nn.GELU(), nn.Conv2d(RAW_DIM * 2, RAW_DIM, 3, 1, 1)
        )  # fmt: skip
        self.to_disparity = nn.Sequential(nn.Conv2d(f, f * 2, 3, 1, 1), nn.GELU(), nn.Conv2d(f * 2, 2, 3, 1, 1))


def _poses(c2w: torch.Tensor) -> list[torch.Tensor]:
    """Upstream `prepare_feat_proj_data_lists`' relative poses: for view offset `i`, `inv(E_{v+i}) E_v` for each `v`.

    Covers upstream's two-view branch too (`inv(E1) E0` and its inverse).
    """
    inv = invert(c2w)  # affine camera matrices; shared closed form also exports to ONNX
    return [inv.roll(-i, 0) @ c2w for i in range(1, c2w.shape[0])]


def correlation(  # noqa: PLR0913 - camera geometry and execution precision
    feat: torch.Tensor,
    k: torch.Tensor,
    c2w: torch.Tensor,
    disp: torch.Tensor,
    *,
    dtype: torch.dtype,
    fused: Accumulate | None = None,
) -> torch.Tensor:
    """Upstream's plane-sweep cost volume, averaged over all other views.

    Args:
        feat: `[V, C, h, w]` features.
        k: `[V, 3, 3]` intrinsics in feature pixels (upstream: normalised intrinsics times `w`, `h`).
        c2w: `[V, 4, 4]` camera-to-world.
        disp: `[V, D]` inverse-depth candidates.
        dtype: dtype of the projected grid and input features.
        fused: sample and accumulate in one kernel, `(features, fp32 grid, volume, offset)` (`cuda_accumulate`, or
            `mvsplat_metal.accumulate` bound to its library): channels-last features, offset 1 writes the volume.

    Returns:
        `[V, D, h, w]` mean correlation (dot product / sqrt(C)) of every view's features with each other view's
        features warped to the candidate depths (`grid_sample`, bilinear, zeros, align_corners as upstream).
    """
    feat = feat.to(dtype)
    v, c, h, w = feat.shape
    d = disp.shape[1]
    dev = feat.device
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    grid = torch.stack((xs, ys, torch.ones_like(xs)), 0).float().view(1, 3, h * w)
    rays = invert(k.float()) @ grid  # [V, 3, hw]
    depth = (1.0 / disp.float()).view(v, 1, d, 1)
    if fused is not None:
        feat = feat.contiguous(memory_format=torch.channels_last)
        out = feat.new_empty(v, d, h, w, dtype=torch.float32)
    else:
        out = feat.new_zeros(v, d, h, w, dtype=torch.float32)
    poses = _poses(c2w.float())
    for i, pose in enumerate(poses, 1):
        pts = (pose[:, :3, :3] @ rays).unsqueeze(2) * depth + pose[:, :3, 3:, None]  # [V, 3, D, hw]
        pix = k.float() @ pts.view(v, 3, -1)
        pix = pix.view(v, 3, d, h * w)
        uv = pix[:, :2] / pix[:, 2:].clamp(min=1e-3)
        g = torch.stack((2 * uv[:, 0] / (w - 1) - 1, 2 * uv[:, 1] / (h - 1) - 1), -1)  # [V, D, hw, 2]
        if fused is not None:
            fused(feat, g, out, i)
            continue
        if exporting_for_mlx():  # one Metal kernel in the replay: no [V, C, D, h, w] warped volume
            out = out + warp_dot(feat, feat.roll(-i, 0), g)
            continue
        other = feat.roll(-i, 0)  # view j against view (j + i) % V
        for j in range(0, d, DEPTH_CHUNK):
            gj = g[:, j : j + DEPTH_CHUNK].reshape(v, -1, w, 2).to(feat.dtype)
            warped = grid_sample(other, gj, mode="bilinear", padding_mode="zeros", align_corners=True)
            warped = warped.view(v, c, -1, h, w)
            out[:, j : j + DEPTH_CHUNK] += (warped * feat[:, :, None]).sum(1, dtype=torch.float32)  # no layout copy
    return out / (len(poses) * c**0.5)


class Net(nn.Module):
    """`EncoderCostVolume`'s modules at inference (same attribute names: the checkpoint keys after `encoder.`)."""

    def __init__(self) -> None:  # noqa: D107
        super().__init__()
        self.backbone = Backbone()
        self.depth_predictor = DepthPredictor()
        self.fused_correlation: Accumulate | None = None

    def forward(
        self, images: torch.Tensor, k_norm: torch.Tensor, c2w: torch.Tensor, near: torch.Tensor, far: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upstream `EncoderCostVolume.forward` up to the Gaussian head (b = 1).

        Args:
            images: `[V, 3, h, w]` in `[0, 1]`.
            k_norm: `[V, 3, 3]` intrinsics normalised by the image size.
            c2w: `[V, 4, 4]` camera-to-world.
            near: `[V]` nearest depth.
            far: `[V]` farthest depth.

        Returns:
            Depth `[V, h, w]`, largest candidate probability `[V, 1, h, w]`, opacity `[V, h, w]`, raw Gaussian
            parameters `[V, RAW_DIM, h, w]`.
        """
        p = self.depth_predictor
        v = images.shape[0]
        for m in self.modules():  # cross-view attention over the views of this call (upstream: its context views)
            if isinstance(m, QKVAttentionLegacy):
                m.n_frames = v
        feat, cnn = self.backbone(images)
        h, w = feat.shape[-2:]
        k = k_norm.float().clone()
        k[:, 0] *= w
        k[:, 1] *= h
        lo, hi = 1.0 / far.float(), 1.0 / near.float()
        disp = lo[:, None] + torch.linspace(0.0, 1.0, CANDIDATES, device=feat.device)[None] * (hi - lo)[:, None]
        head: Any = p.depth_head_lowres[0]
        costs = correlation(feat, k, c2w, disp, dtype=head.weight.dtype, fused=self.fused_correlation)
        corr = torch.cat((to_run_dtype(costs, feat.dtype), feat), 1)  # .to: a no-op in the float32 MLX twin
        del costs
        corr = p.corr_refine_net(corr) + p.regressor_residual(corr)
        pdf = F.softmax(p.depth_head_lowres(corr).float(), dim=1)
        coarse = (disp[..., None, None] * pdf).sum(1, keepdim=True)
        pdf_max = F.interpolate(pdf.max(dim=1, keepdim=True)[0], scale_factor=4)
        disps = F.interpolate(coarse, scale_factor=4, mode="bilinear", align_corners=True)
        x = images.to(feat.dtype)
        up = p.upsampler(torch.cat((feat, cnn), 1))
        coarse_maps = (to_run_dtype(disps, x.dtype), to_run_dtype(pdf_max, x.dtype))  # .to: a no-op in the MLX twin
        refined = p.refine_unet(torch.cat((x, p.proj_feature(up), *coarse_maps), 1))
        raw = p.to_gaussians(torch.cat((refined, x, up), 1))
        delta, density = p.to_disparity(refined).float().split(1, dim=1)
        fine = (disps + delta).clamp(lo.view(v, 1, 1, 1), hi.view(v, 1, 1, 1))
        return 1.0 / fine[:, 0], pdf_max, density[:, 0].sigmoid(), raw


def _net(ctx: Context) -> Net:
    sd = ctx.state_dict(key="state_dict")
    sd = {k.removeprefix("encoder."): v for k, v in sd.items() if k.startswith("encoder.")}
    net = Net()
    net.load_state_dict(sd, strict=True)
    return net.eval().requires_grad_(requires_grad=False).to(ctx.device)


def normalized_intrinsics(k: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """OpenCV pixel intrinsics of an `h x w` image -> upstream's normalised ones (pixel centres at `(i + 0.5) / w`)."""
    k = k.float().clone()
    k[:, :2, 2] += 0.5 * k[:, 2:, 2]
    k[:, 0] /= w
    k[:, 1] /= h
    return k


def _y(d: torch.Tensor) -> list[torch.Tensor]:
    """`harmonics.polynomials` of unit vectors `[..., 3]`."""
    return polynomials(d, torch.stack)


def _directions() -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Fixed unit directions `S` `[3, N]` and `pinv(Y_l(S))` `[N, 2l + 1]` for l = 1..4 (float64)."""
    s = np.random.default_rng(0).standard_normal((3, 64))
    s /= np.linalg.norm(s, axis=0)
    return torch.from_numpy(s), [torch.from_numpy(np.linalg.pinv(y.numpy().T)) for y in _y(torch.from_numpy(s.T))]


_S, _P = _directions()  # constants (torch.compile / ONNX export see plain tensors)


def sh_rotation(r: torch.Tensor) -> torch.Tensor:
    """Upstream `rotate_sh`'s per-degree Wigner D matrices of rotations `[V, 3, 3]` -> block-diagonal `[V, SH, SH]`.

    `e3nn`: `D_0 = 1`, `D_l Y_l(s) = Y_l(R s)` for every direction `s`.
    """
    d = r.new_zeros(r.shape[0], SH, SH)
    d[:, 0, 0] = 1
    s = to_device(_S.to(r.dtype), r.device)  # cast on the CPU first: MPS has no float64
    for deg, (y, p) in enumerate(zip(_y((r @ s).transpose(1, 2)), _P, strict=True), 1):
        d[:, deg**2 : (deg + 1) ** 2, deg**2 : (deg + 1) ** 2] = project_harmonics(
            y, to_device(p.to(r.dtype), r.device)
        )
    return d


def matrix_quaternion(r: torch.Tensor) -> torch.Tensor:
    """Rotation matrices `[..., 3, 3]` -> unit quaternions `[..., 4]` `(w, x, y, z)` (use float64 for accuracy)."""
    m = r.flatten(-2).unbind(-1)

    def sign(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # copysign (no ONNX conversion of `signbit`)
        return torch.where(b < 0, -a, a)

    w = (1 + m[0] + m[4] + m[8]).clamp_min(0).sqrt()
    x = sign((1 + m[0] - m[4] - m[8]).clamp_min(0).sqrt(), m[7] - m[5])
    y = sign((1 - m[0] + m[4] - m[8]).clamp_min(0).sqrt(), m[2] - m[6])
    z = sign((1 - m[0] - m[4] + m[8]).clamp_min(0).sqrt(), m[3] - m[1])
    q = torch.stack((w, x, y, z), -1)
    return q / q.norm(dim=-1, keepdim=True)


def quaternion_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of `(w, x, y, z)` quaternions (`a b`: rotation `b`, then `a`)."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def gaussians(
    raw: torch.Tensor, depth: torch.Tensor, opacity: torch.Tensor, k_norm: torch.Tensor, c2w: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Upstream's Gaussian activations and `GaussianAdapter` (fp32) -> the `gaussians/*` fields, view-major.

    Args:
        raw: `[V, RAW_DIM, h, w]` Gaussian head output.
        depth: `[V, h, w]` (input units).
        opacity: `[V, h, w]`.
        k_norm: `[V, 3, 3]` normalised intrinsics.
        c2w: `[V, 4, 4]` camera-to-world (input units).
    """
    v, _, h, w = raw.shape
    raw = raw.permute(0, 2, 3, 1).reshape(v, h * w, RAW_DIM)
    dev = raw.device
    pixel = 1 / device_tensor((w, h), dtype=torch.float32, device=dev)
    ys, xs = ((torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n for n in (h, w))
    xy = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), -1).reshape(1, h * w, 2)
    xy = xy + (raw[..., :2].float().sigmoid() - 0.5) * pixel
    scales, rot, sh = raw[..., 2:].split((3, 4, 3 * SH), -1)
    k_inv = invert(k_norm.float())
    multiplier = 0.1 * (k_inv[:, :2, :2] @ pixel).sum(-1)  # [V]
    d = depth.float().reshape(v, h * w, 1)
    scales = (SCALE_MIN + (SCALE_MAX - SCALE_MIN) * scales.float().sigmoid()) * d * multiplier[:, None, None]
    rot = rot.float()
    rot = rot / (rot.norm(dim=-1, keepdim=True) + 1e-8)  # x y z w, camera frame
    mask = torch.tensor([1.0] + [0.1 * 0.25**deg for deg in range(1, SH_DEGREE + 1) for _ in range(2 * deg + 1)])
    sh = sh.reshape(v, h * w, 3, SH).float() * to_device(mask, dev)
    c2w = c2w.float()
    # the per-pixel 3 x 3 (9 x 9) products as one GEMM per view (a bmm over pixels runs gemv-like cuBLAS kernels)
    rays = torch.cat((xy, torch.ones_like(xy[..., :1])), -1).expand(v, -1, -1) @ k_inv.mT
    rays = rays / rays.norm(dim=-1, keepdim=True)  # upstream get_world_rays: unit directions
    means = c2w[:, None, :3, 3] + (rays @ c2w[:, :3, :3].mT) * d
    c2w64 = f64(c2w)[:, :3, :3]
    q = quaternion_product(matrix_quaternion(c2w64)[:, None], f64(rot.roll(1, -1)))
    q = (q * torch.where(q[..., :1] < 0, -1.0, 1.0)).float()
    harmonics = sh.reshape(v, h * w * 3, SH) @ sh_rotation(c2w64).float().mT
    return {
        "gaussians/means": means.reshape(-1, 3),
        "gaussians/scales": scales.reshape(-1, 3),
        "gaussians/rotations": q.reshape(-1, 4),
        "gaussians/harmonics": harmonics.reshape(-1, 3, SH),
        "gaussians/opacities": opacity.float().reshape(-1),
    }


class _Base(Runner):
    intrinsics = "required"
    cam_to_world = "required"
    depth_range = "required"
    per_view = True
    min_views = 2
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = _net(ctx)
        fast_group_norms(self.net)  # the depth refiner's full-size GroupNorms (channels-last in float16)
        self.half = ctx.dtype == "float16"
        if self.half:
            self.net.half().to(memory_format=torch.channels_last)
            for m in self.net.modules():
                if isinstance(m, UNetModel):
                    m.dtype = torch.float16  # its input cast (upstream: use_fp16)

    def _amp(self) -> contextlib.AbstractContextManager[Any]:
        return torch.autocast(self.ctx.device.type, dtype=torch.float16, enabled=self.half)

    def forward(
        self, images: torch.Tensor, intrinsics: torch.Tensor, cam_to_world: torch.Tensor, depth_range: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """The runner's inputs -> depth, confidence (input size) and the per-pixel Gaussians (network size)."""
        n, _, h0, w0 = images.shape
        hn, wn = network_size(h0, w0, self.ctx.params.long_side)
        x = images
        if (hn, wn) != (h0, w0):
            x = F.interpolate(images, (hn, wn), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        k = normalized_intrinsics(intrinsics, h0, w0)
        c2w = cam_to_world.float()
        s = NEAR / depth_range[0].float()  # the network is not scale invariant: depth residuals in 1 / scene units
        net_c2w = c2w.clone()
        net_c2w[:, :3, 3] *= s
        near, far = (depth_range[i].float().mul(s).expand(n) for i in (0, 1))
        with self._amp():
            depth, prob, opacity, raw = self.net(x, k, net_c2w, near, far)
        depth = depth.float() / s

        def up(t: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t.float(), (h0, w0), mode="bilinear", align_corners=False)[:, 0]

        return {"depth": up(depth[:, None]), "confidence": up(prob)} | gaussians(raw, depth, opacity, k, c2w)

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,
        cam_to_world: torch.Tensor | None,
        depth_range: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Depth and confidence of every view and the scene's Gaussians (one per network pixel), in the input frame."""
        if intrinsics is None or cam_to_world is None or depth_range is None:  # the core checks required inputs
            msg = "MVSplat needs intrinsics, cam_to_world and depth_range"
            raise RuntimeError(msg)
        return self.forward(images, intrinsics, cam_to_world, depth_range)


class Portable(_Base):
    """Plain PyTorch: float32 = upstream modules; float16 (CUDA) = fp16 weights under autocast."""

    def module(self) -> torch.nn.Module:
        """The network with its input handling: the runner's inputs -> the maps and Gaussians of `__call__`."""
        return Forward(self.net, lambda _net, *inputs: self.forward(*inputs))


def _hacc_forward(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return conv_half_acc(x.half(), self.weight, self.bias, list(self.padding), list(self.stride))  # ty: ignore


def _hacc_convs(module: nn.Module) -> int:
    """Route every fp16 Conv2d (groups 1, dilation 1, zero padding) through cuDNN fp16-accumulate convs."""
    n = 0
    for m in module.modules():
        if (
            is_base(m, nn.Conv2d)
            and m.groups == 1
            and m.dilation == (1, 1)
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
            and m.weight.dtype == torch.float16
        ):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
            override(m, _hacc_forward)
            n += 1
    return n


def _cross_attention_ffn(
    layer: TransformerLayer, source: torch.Tensor, target: torch.Tensor, kw: dict[str, Any]
) -> torch.Tensor:
    """Swin cross attention + FFN: query row `r` attends to rows `kw["rows"][r]` of `target` (the block's input)."""
    k, v = layer.k_proj(target), layer.v_proj(target)  # once per view, not once per view and neighbour
    message = window_attention(layer, layer.q_proj(source), k, v, with_shift=layer.with_shift, **kw)
    return source + layer.norm2(layer.mlp(torch.cat([source, layer.norm1(layer.merge(message))], dim=-1)))


def _transformer_forward(
    self: MultiViewFeatureTransformer, multi_view_features: list[torch.Tensor], attn_num_splits: int
) -> list[torch.Tensor]:
    """`MultiViewFeatureTransformer.forward` (swin): no `[N * B, N - 1, L, C]` key / value stacks per layer."""
    b, c, h, w = multi_view_features[0].shape
    views, hs, ws = len(multi_view_features), h // attn_num_splits, w // attn_num_splits
    if attn_num_splits != SPLITS:
        msg = f"MVSplat kernels: {attn_num_splits} attention splits, built for {SPLITS}"
        raise ValueError(msg)
    device = multi_view_features[0].device
    mask = generate_shift_window_attn_mask(
        input_resolution=(h, w), window_size_h=hs, window_size_w=ws, shift_size_h=hs // 2, shift_size_w=ws // 2,
        device=device,
    ).to(multi_view_features[0].dtype)  # fmt: skip
    x = torch.cat(multi_view_features).flatten(2).transpose(1, 2)  # [N * B, L, C]
    j, v = torch.arange(views - 1, device=device), torch.arange(views, device=device)
    others = j.view(1, -1) + (j.view(1, -1) >= v.view(-1, 1))  # upstream `batch_features`: the other views in order
    rows = (others.view(views, 1, -1) * b + torch.arange(b, device=device).view(1, b, 1)).flatten(0, 1)
    kw = {"num_splits": SPLITS, "h": h, "w": w, "attn_mask": mask, "rows": rows}
    for block in self.layers:
        y = block.self_attn(x, x, height=h, width=w, shifted_window_attn_mask=mask, attn_num_splits=attn_num_splits)
        x = _cross_attention_ffn(block.cross_attn_ffn, y, x, kw)
    return list(x.view(views * b, h, w, c).permute(0, 3, 1, 2).chunk(views))


class Kernels(_Base):
    """fp16: cuDNN fp16-accumulate convs, fp16-accumulate GEMMs, the swin windows as one fused attention."""

    def __init__(self, ctx: Context) -> None:  # noqa: D107
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

        cudnn_hacc.load(ctx.device)
        self.net.fused_correlation = cuda_accumulate
        if _hacc_convs(self.net) == 0:
            msg = "MVSplat kernels: no conv routed through cudnn_hacc"
            raise RuntimeError(msg)
        for layer in self.net.modules():
            if isinstance(layer, TransformerLayer):
                override(layer, window_attention, "window_attention")
            elif isinstance(layer, MultiViewFeatureTransformer):
                override(layer, _transformer_forward)

    def forward(
        self, images: torch.Tensor, intrinsics: torch.Tensor, cam_to_world: torch.Tensor, depth_range: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """`_Base.forward` with fp16-accumulate GEMMs."""
        with fp16_accumulate():
            return super().forward(images, intrinsics, cam_to_world, depth_range)


class MetalKernels(Portable):
    """PyTorch MPS with the plane sweep in one Metal kernel (`mvsplat_metal`: no warped `[V, C, D, h, w]` chunks)."""

    def __init__(self, ctx: Context) -> None:  # noqa: D107
        super().__init__(ctx)
        from fastforks._core import mps  # noqa: PLC0415 - device-specific adaptation
        from fastforks.kernels import mvsplat_metal  # noqa: PLC0415 - device-specific library

        mps.adapt(self.net)  # the convention of Metal runners (no 3-D or transposed convs here: a no-op)
        self.net.fused_correlation = functools.partial(mvsplat_metal.accumulate, mvsplat_metal.load(ctx.device))

    def module(self) -> torch.nn.Module:
        """The Metal plane sweep cannot be exported as a PyTorch module."""
        return Runner.module(self)


RUNNERS = {"portable": Portable, "kernels": Kernels, "kernels_mps": MetalKernels}  # MLX: `mlx.RUNNERS` (torch-free)
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the graph port the hand-written network replaced
_Mlx = mlx_wrap.port(Portable, kernels_fp16_only=True)
GRAPH_RUNNERS = {"portable_mlx": _Mlx, "kernels_mlx": _Mlx}
