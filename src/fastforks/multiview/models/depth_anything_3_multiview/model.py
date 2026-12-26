"""Depth Anything 3 on several views: depth, confidence and camera of every view in one pass.

Upstream `DepthAnything3.inference` without given poses. The network is the depth family's (`depth/models/
depth_anything_3`): its backbone alternates attention within a view and over all views, the DualDPT head decodes each
view, and the camera decoder turns the last camera token of each view into a pose and field of view. From three views
on, upstream picks the reference view from the class tokens (`saddle_balanced`) and moves it to the front. Poses are
re-expressed in the frame of the first view given; depth and translations share one unknown scale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.depth.models.depth_anything_3 import model as single
from fastforks.depth.models.depth_anything_3.net.reference_view_selector import (
    reorder_by_reference,
    restore_original_order,
    select_reference_view,
)
from fastforks.multiview._runner import Forward, Runner, TunableViews, invert
from fastforks.shared.cv2_resize import cv2_resize
from fastforks.shared.patches import positioned_tokens
from fastforks.shared.rope2d import rope_forward

from .params import PATCH, Params

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fastforks.multiview._runner import Context

_HEAD_VIEWS = 4  # fixed: views decoded at once (upstream 8): the head's memory stays below the backbone's
_SELECT_VIEWS = 3  # fixed: upstream THRESH_FOR_REF_SELECTION


def _rotation(q: torch.Tensor) -> torch.Tensor:
    """Upstream `quat_to_mat`: `[V, 4]` (x, y, z, w; any length) -> `[V, 3, 3]`."""
    i, j, k, r = q.unbind(-1)
    s = 2.0 / (q * q).sum(-1)
    rows = (
        1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * k + j * r),
        s * (i * j + k * r), 1 - s * (i * i + k * k), s * (j * k - i * r),
        s * (i * k - j * r), s * (j * k + i * r), 1 - s * (i * i + j * j),
    )  # fmt: skip
    return torch.stack(rows, -1).view(-1, 3, 3)


def outputs(maps: dict[str, torch.Tensor], pose: torch.Tensor, size: Sequence[int]) -> dict[str, torch.Tensor]:
    """Head maps `[V, h, w]` and pose encodings `[V, 9]` (translation, quaternion, fov) -> the runner's outputs."""
    pose = pose.float()
    c2w = torch.cat((_rotation(pose[:, 3:7]), pose[:, :3, None]), -1)
    last = device_tensor([[[0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32, device=pose.device)
    c2w = torch.cat((c2w, last.expand(len(pose), 1, 4)), 1)
    return {
        "depth": _upsample(maps["depth"], size),
        "confidence": _upsample(maps["conf"], size),
        "intrinsics": single._fov_intrinsics(pose[:, 7:9], *size),  # noqa: SLF001 - the depth family's helper
        "cam_to_world": invert(c2w[:1]) @ c2w,
    }


def _upsample(m: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    return F.interpolate(m[:, None].float(), size, mode="bilinear", align_corners=False)[:, 0]


class _Views(TunableViews, Runner):
    """The runner's inputs and outputs around the network pass."""

    per_view = True
    min_views = 1
    batch = None
    uint8_input = True
    Params = Params
    resize: Callable[..., torch.Tensor] = staticmethod(cv2_resize)

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,  # noqa: ARG002 - unused input of the common signature
        cam_to_world: torch.Tensor | None = None,  # noqa: ARG002
        depth_range: torch.Tensor | None = None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        """The runner's inputs -> the maps of `__call__`."""
        x = single._prepare(self.ctx, images, self.resize)  # noqa: SLF001 - the depth family's preprocessing
        maps = self._net(x)
        return outputs(maps, maps["pose"], images.shape[-2:])

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,
        cam_to_world: torch.Tensor | None,
        depth_range: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Depth and cameras of every view, in the frame of `images[0]`."""
        return self.forward(images, intrinsics, cam_to_world, depth_range)

    def decode(
        self, head: Callable[[list[torch.Tensor]], dict[str, torch.Tensor]], feats: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Run the head on `_HEAD_VIEWS` views at a time."""
        parts = [head([f[i : i + _HEAD_VIEWS] for f in feats]) for i in range(0, len(feats[0]), _HEAD_VIEWS)]
        return {name: torch.cat([p[name] for p in parts]) for name in parts[0]}


class Portable(_Views):
    """The upstream modules with fused SDPA attention: float32, or float16 (last convs and camera decoder float32)."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.half = ctx.dtype == "float16"
        self.net = single._net(ctx, "cpu" if self.half and ctx.device.type == "cuda" else ctx.device)  # noqa: SLF001
        self.branch: Any = self.net.main
        override(self.branch.backbone.pretrained.rope, rope_forward)
        if self.half:
            single._half_branch(self.branch)  # noqa: SLF001
            self.net.to(ctx.device)

    def _head(self, feats: list[torch.Tensor], ph: int, pw: int) -> dict[str, torch.Tensor]:
        p = single._decode(self.branch.head, feats, ph, pw)  # noqa: SLF001
        out = self.branch.head.scratch.output_conv2
        p = out[:-1](p)
        return single._activate(True, out[-1](p.float() if self.half else p).float(), None)  # noqa: FBT003, SLF001

    def _forward_crop(self, x: torch.Tensor, /) -> dict[str, torch.Tensor]:
        ph, pw = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        with torch.autocast(x.device.type, enabled=False):
            out, _ = self.branch.backbone((x.half() if self.half else x)[None])
            maps = self.decode(lambda feats: self._head(feats, ph, pw), [f[0][0] for f in out])
            maps["pose"] = self.branch.cam_dec(out[-1][1].float())[0]
        return maps

    def module(self) -> torch.nn.Module:
        """The network with its input handling: the runner's inputs -> the maps of `__call__`."""
        return Forward(self.net, lambda _net, *inputs: self.forward(*inputs))


class _ViewsBackbone(single._FastBackbone):  # noqa: SLF001 - the depth family's kernels backbone
    """The depth family's kernels backbone with global attention over all views."""

    def __call__(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """`[V, 3, h, w]` -> head tokens `[V, N, 2 C]` per layer (no camera token) and the last camera tokens."""
        vit: Any = self.vit
        s, h0, w0 = len(x), x.shape[-2] // PATCH, x.shape[-1] // PATCH
        rl_cos, rl_sin, rg_cos, rg_sin = self.rope(h0, w0)
        rg_cos, rg_sin = (t.repeat(s, 1, 1) for t in (rg_cos, rg_sin))
        outs, cam, order = [], None, None
        t = positioned_tokens(vit.patch_embed(x.half()), vit.cls_token, self.pos_embed(h0, w0))
        n, c = t.shape[1:]
        local = t
        for i, blk in enumerate(vit.blocks):
            if i == self.alt - 1 and s >= _SELECT_VIEWS:
                order = select_reference_view(t[None, :, :1].float())
                t = reorder_by_reference(t[None], order)[0]
            if i == self.alt:
                t[:1, 0] = vit.camera_token[0, 0]
                t[1:, 0] = vit.camera_token[0, 1]
            if i >= self.alt and i % 2 == 1:
                t = blk(t.reshape(1, s * n, c), self, i, (rg_cos, rg_sin)).view(s, n, c)
            else:
                t = blk(t, self, i, None if i < self.alt else (rl_cos, rl_sin))
                local = t
            if i in self.layers:
                views = (local, t) if order is None else [restore_original_order(v[None], order)[0] for v in (local, t)]
                outs.append(torch.cat([views[0][:, 1:], vit.norm(views[1][:, 1:])], -1))
                cam = torch.cat([v[:, 0] for v in views], -1)
        assert cam is not None  # noqa: S101 - the last block always feeds the head
        return outs, cam


class Kernels(_Views):
    """The depth family's kernels network: fused GEMMs / convs, flash attention, NHWC fp16 head."""

    resize = staticmethod(single.cv_resample.resize)

    def __init__(self, ctx: Context) -> None:
        """Build the network and convert it."""
        super().__init__(ctx)
        k = single.load_dpt_fused(ctx.device)
        single.dpt_resize.load(ctx.device)
        br: Any = single._net(ctx, "cpu").main  # noqa: SLF001 - converted on the CPU, as the depth family
        self.head = single._FusedHead(br, k, ctx.device)  # noqa: SLF001
        self.cam_dec = br.cam_dec.float().to(ctx.device)
        self.backbone = _ViewsBackbone(br, k, ctx.device, stream=False, libs=ctx.card.kernel_libs_on(ctx.device))

    def _forward_crop(self, x: torch.Tensor, /) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", enabled=False):
            feats, cam = self.backbone(x)
            maps = self.decode(lambda f: self.head(f, x.shape[-2] // PATCH, x.shape[-1] // PATCH), feats)
            maps["pose"] = self.cam_dec(cam[None].float())[0]
        return maps


RUNNERS = {"portable": Portable, "kernels": Kernels}
