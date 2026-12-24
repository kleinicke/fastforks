"""Pi3 runners: weights -> network and the portable / kernels forward passes.

Upstream `Pi3.forward` on all views at once. Images are resized to the network size (about `pixel_limit` pixels at the
input aspect ratio, both sides multiples of 14, as upstream `load_images_as_tensor`; bicubic antialiased instead of
PIL Lanczos) unless they already have it; maps are resized back (bilinear). Pi3 predicts one camera-to-world pose per
view in no fixed frame; the runner re-expresses poses and points in the frame of the first view (OpenCV axes, scale
as predicted: Pi3 normalises the scene). `depth` is the z of upstream's `local_points`, `confidence` the sigmoid of
upstream's `conf` logit (upstream's demo keeps points with confidence > 0.1).

The fp16 and kernels paths (`_Fast`): encoder and decoder in pure fp16 (no autocast); in the 36 alternating
frame / global decoder blocks the q/k LayerNorm + 2D RoPE run as 4 full passes (affine-free group_norm over q and k,
LN affine folded into per-token RoPE tables), the 15 head-decoder blocks apply RoPE the same way (no q/k norm); the
patch heads (`PatchHead`) and the camera head run in fp32 (upstream disables autocast there). Kernels: the shared
fast DINOv2 encoder and the `fastbb` head-dim-64 flash kernel with fp16 accumulation, fused GEMMs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.errors import OptionsError
from fastforks._core.patch import override
from fastforks.multiview._pi3 import camera_rotation, outputs
from fastforks.multiview._runner import Forward, Runner, TunableViews
from fastforks.multiview._weights import assign_inference_weights
from fastforks.shared import mlx_wrap
from fastforks.shared.host_blocks import StreamedModuleList
from fastforks.shared.pi3.net.rope import RotaryPositionEmbedding2D
from fastforks.shared.qk_affine import RotaryKernels, RotaryViT, Tables, staged_block, token_positions
from fastforks.shared.rope2d import rope_forward

from .net.pi3 import Pi3
from .params import PATCH, Params, network_size

if TYPE_CHECKING:
    from fastforks.multiview._runner import Context


def _net(ctx: Context) -> Pi3:
    if ctx.params.stream and (ctx.device.type != "cuda" or ctx.dtype != "float16"):
        msg = "Pi3 decoder streaming requires CUDA and float16"
        raise OptionsError(msg)
    if ctx.device.type == "cuda" and ctx.dtype == "float16" and not ctx.params.stream:
        with torch.device("meta"):
            net = Pi3()
        half = ("encoder.", "decoder.", "point_decoder.", "conf_decoder.", "camera_decoder.", "register_token")
        assign_inference_weights(net, ctx.state_dict(), ctx.device, half)
    else:
        net = Pi3()
        net.load_state_dict(ctx.state_dict(), strict=True)
    return net.eval().requires_grad_(requires_grad=False)


class _Common(Runner):
    """The runner's inputs and outputs around `predict` (the network itself is the subclass's)."""

    intrinsics = "unused"
    cam_to_world = "unused"
    depth_range = "unused"
    per_view = True
    min_views = 1
    batch = None
    Params = Params

    def resize(self, images: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        h0, w0 = images.shape[-2:]
        hn, wn = network_size(h0, w0, self.ctx.params.pixel_limit)
        if (hn, wn) != (h0, w0):
            images = F.interpolate(images, (hn, wn), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        return images, hn, wn

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Images `[1, S, 3, hn, wn]` in `[0, 1]` -> upstream prediction dict."""
        raise NotImplementedError

    def forward(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,  # noqa: ARG002 - unused input of the common signature
        cam_to_world: torch.Tensor | None = None,  # noqa: ARG002
        depth_range: torch.Tensor | None = None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        """The runner's inputs -> the maps of `__call__`."""
        h0, w0 = images.shape[-2:]
        x, hn, wn = self.resize(images)
        return outputs(self.predict(x[None]), hn, wn, h0, w0)

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None,
        cam_to_world: torch.Tensor | None,
        depth_range: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Depth, points and cameras of every view, in the frame of `images[0]`."""
        return self.forward(images, intrinsics, cam_to_world, depth_range)


class _Base(_Common):
    """The torch network (`net`)."""

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = _net(ctx)
        override(self.net.camera_head, camera_rotation, "svd_orthogonalize")
        for m in self.net.modules():  # conf_decoder is a deepcopy of point_decoder: its own RoPE
            if isinstance(m, RotaryPositionEmbedding2D):
                override(m, rope_forward)


def _sdpa_forward(self: Any, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:  # noqa: ANN401 - vendored DINOv2 Attention
    """The encoder's `MemEffAttention` without xFormers, as SDPA (upstream: explicit softmax(q k^T) v)."""
    del attn_bias
    b, n, c = x.shape
    qkv = self.qkv(x).view(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
    return self.proj(o.transpose(1, 2).reshape(b, n, c))


class _Fast(TunableViews, RotaryViT, _Base):
    """fp16 encoder + decoder with fused q/k-norm + RoPE, fp32 patch and camera heads (see the module docstring)."""

    dinov2 = "encoder"

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        net: Any = self.net  # vendored modules (untyped attributes)
        a0 = net.decoder[0].attn
        if a0.head_dim != 64 or net.camera_decoder.blocks[0].attn.head_dim != 64:  # noqa: PLR2004 - fused path
            msg = "Pi3 fast path: unexpected head dim"
            raise ValueError(msg)
        for b in net.encoder.blocks:
            override(b.attn, _sdpa_forward)
        if ctx.dtype == "float32":
            net.to(ctx.device)
            return
        for m in (net.encoder, net.decoder, net.point_decoder, net.conf_decoder, net.camera_decoder):
            m.half()
        net.register_token.data = net.register_token.data.half()
        if ctx.params.stream:
            for block in net.decoder:
                override(block, staged_block)
            net.decoder = StreamedModuleList(net.decoder, ctx.device)
        net.to(ctx.device)

    def head(self, dec: Any, h: torch.Tensor, tab: Tables) -> torch.Tensor:  # noqa: ANN401 - vendored TransformerDecoder
        """Upstream `TransformerDecoder.forward` (5 RoPE blocks, per view)."""
        h = dec.projects(h)
        for blk in dec.blocks:
            h = self.block(blk, h, tab)
        return dec.linear_out(h)

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Leave the camera SVD outside capture because it synchronizes with the host."""
        b, s, _, hn, wn = x.shape
        with torch.autocast("cuda", enabled=False):
            parts = self._net(x)
            local = parts["local_points"]
            poses = self.net.camera_head(parts["camera"], hn // PATCH, wn // PATCH).reshape(b, s, 4, 4)
            pts = torch.einsum("bnij,bnhwj->bnhwi", poses[..., :3, :3], local) + poses[..., None, None, :3, 3]
        return {"points": pts, "local_points": local, "conf": parts["conf"], "camera_poses": poses}

    def _forward_crop(self, x: torch.Tensor, /) -> dict[str, torch.Tensor]:
        """Run the fused encoder, decoders and dense heads on all views."""
        net: Any = self.net
        b, s, _, hn, wn = x.shape
        hp, wp = hn // PATCH, wn // PATCH
        with torch.autocast("cuda", enabled=False):
            xn = ((x - net.image_mean[None]) / net.image_std[None]).view(b * s, 3, hn, wn).to(self.dt)
            pt = self.patch_tokens(xn)
            del xn
            c = pt.shape[-1]
            reg = net.register_token.expand(b, s, -1, -1).reshape(b * s, -1, c)
            hidden = torch.cat([reg, pt.to(self.dt)], 1)
            del pt, reg
            p = hidden.shape[1]
            tf, tg = self.rope_tables(net.rope, token_positions(net, b * s, hp, wp, x.device), b)
            last: list[torch.Tensor] = []
            nd = len(net.decoder)
            for i, blk in enumerate(net.decoder):
                features, tab = (hidden.view(b * s, p, c), tf) if i % 2 == 0 else (hidden.view(b, s * p, c), tg)
                hidden = blk(features, tab, self) if self.ctx.params.stream else self.block(blk, features, tab)
                del features
                if i + 1 in (nd - 1, nd):
                    last.append(hidden.view(b * s, p, c))  # blocks never write their input in place
            hidden = torch.cat(last, -1)
            del last
            psi = net.patch_start_idx
            point_h = self.head(net.point_decoder, hidden, tf)
            conf_h = cam_h = None
            if torch.compiler.is_compiling():
                # Keep the original operator order when capturing the graph.
                conf_h = self.head(net.conf_decoder, hidden, tf)
                cam_h = self.head(net.camera_decoder, hidden, tf)
            lp = net.point_head([point_h[:, psi:].float()], (hn, wn)).reshape(b, s, hn, wn, -1)
            del point_h
            xy, z = lp.split([2, 1], dim=-1)
            z = torch.exp(z)
            local = torch.cat([xy * z, z], dim=-1)
            if conf_h is None:
                conf_h = self.head(net.conf_decoder, hidden, tf)
            conf = net.conf_head([conf_h[:, psi:].float()], (hn, wn)).reshape(b, s, hn, wn, -1)
            del conf_h
            if cam_h is None:
                cam_h = self.head(net.camera_decoder, hidden, tf)
        return {"local_points": local, "conf": conf, "camera": cam_h[:, psi:].float()}


class Portable(_Fast):
    """Plain PyTorch: float32 = upstream modules (SDPA in the encoder); float16 (CUDA) = the fused fp16 path."""

    dtypes = ("float32", "float16")

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Upstream `Pi3.forward` in fp32, or the fp16 path."""
        if self.ctx.dtype == "float32":
            with torch.autocast(x.device.type, enabled=False):
                return self.net(x)
        return super().predict(x)

    def module(self) -> torch.nn.Module:
        """The network with its input handling: the runner's inputs -> the maps of `__call__`."""
        if self.ctx.params.stream:
            msg = "Export requires resident Pi3 weights; reload with stream=False"
            raise NotImplementedError(msg)
        return Forward(self.net, lambda _net, *inputs: self.forward(*inputs))


class Kernels(RotaryKernels, _Fast):
    """The shared fast DINOv2, `fastbb` flash attention (fp16 accumulation), fused GEMMs."""


class _Upstream(Portable):
    """The upstream network in any dtype (the MLX graph replaces `net` whole)."""

    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Upstream `Pi3.forward`."""
        return self.net(x)


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Upstream)}
