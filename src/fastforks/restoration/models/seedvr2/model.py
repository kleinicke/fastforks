"""SeedVR2 runners: the converted checkpoints -> network and the authors' one-step restoration of one frame.

The call follows `projects/inference_seedvr2_{3b,7b}.py` with `sp_size = 1` and a one-frame clip: the image resized
by `scale` (bicubic, antialiased, clamped; upstream: torchvision `Resize` of the frame to `scale x` its area, the same
filter), mapped to `[-1, 1]`, VAE posterior sample, one transformer step from `[noise, latent, 1]` at t = 1000,
`noise - velocity`, VAE decode, clamped and mapped back to `[0, 1]`. Upstream then centre-crops the resized frame to
multiples of 16; here the core pads the input on the bottom and right (replicate) so that `scale x` the size is a
multiple of 16 and crops the output back, so every pixel is restored. Both noises (the VAE posterior sample, then the
diffusion noise) come from one CPU generator seeded with `seed` (upstream's default 666, drawn in the same order and
shapes), so a seed and size give the same noise on every device and in every mode.

`stream` (default on) keeps the transformer blocks in page-locked host memory and uploads one at a time on CUDA
(`fastforks.shared.host_blocks`); on MLX it keeps the blocks that fit in `MLX_RESIDENT_SHARE` of unified memory and
reads the others from the weight file per call (`net.mlx_net.Transformer`). `keep` (GiB, CUDA streaming) holds that
much of the blocks on the device instead, uploaded once and spread over the sequence: the uploads (7B: 15.2 GiB per
call at ~14 GB/s) outlast the computation, so 7B at 512 x 512 x2 takes 1866 -> 1774 ms with 4 GiB kept, 1737 ms with
8 (RTX 5060 Ti, kernels; the device memory stays held). `quant = "nf4"` quantises the blocks'
linear weights to NF4 at load (bitsandbytes' format, `fastforks.shared.nf4`) and expands each to bf16 per call: ~3.5x
smaller transformer, a small quality cost (measured 2026-11-14). Both are explicit options, printed when used,
never silent fallbacks. The kernels backend expands NF4 weights with one fused kernel (`fastforks.kernels.nf4`) and
runs the VAE's causal 3-D convolutions as 2-D ones with the kernel summed over time (`CausalConv3d.fold_time`): one
frame per call, so every 3-D window reads copies of the same frame (512 x 512 x2, 7B: 2868 -> 2036 ms, peak 3732 ->
3538 MiB, RTX 5060 Ti; closer to the golden than portable).
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.model import eager_in_compile
from fastforks._core.patch import override
from fastforks.kernels import nf4
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared.host_blocks import GROUP_PIXELS, interleave
from fastforks.shared.nf4 import code as nf4_code

from .net import BF, LATENT, SPATIAL, Net
from .net import load as build_net
from .net.dit import Plan, Transformer, rms, rms_affine
from .net.vae import CausalConv3d, ResnetBlock3D, State, Upsample3D
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


class Noise:
    """The posterior noise `[1, 16, t, h, w]` and the diffusion noise `[t, h, w, 16]` (bf16), redrawn per shape.

    One CPU generator seeded with `seed` draws both in float32, the posterior noise first, as upstream does with
    its seeded global generator.
    """

    def __init__(self, seed: int) -> None:
        """No noise drawn yet."""
        self.seed = seed
        self.key: tuple[tuple[int, int, int], torch.device] | None = None
        self.eps = self.z = torch.empty(0)

    @eager_in_compile
    def __call__(self, size: tuple[int, int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The two noises of latent size `(t, h, w)` on `device`."""
        if (size, device) != self.key:
            with torch.inference_mode(False):
                g = torch.Generator().manual_seed(self.seed)
                self.eps = torch.randn(1, LATENT, *size, generator=g).to(device, BF)
                self.z = torch.randn(*size, LATENT, generator=g).to(device, BF)
            self.key = (size, device)
        return self.eps, self.z


def _input(image: torch.Tensor, scale: int) -> torch.Tensor:
    h, w = image.shape[-2] * scale, image.shape[-1] * scale
    x = F.interpolate(image, (h, w), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    return (x * 2.0 - 1.0).to(BF)


def _output(y: torch.Tensor) -> torch.Tensor:
    return y.float().clamp_(-1.0, 1.0).mul_(0.5).add_(0.5)


def infer(net: Net, image: torch.Tensor, scale: int, noise: Noise) -> torch.Tensor:
    """One frame in [0, 1]. Its padded output size is a multiple of 16."""
    x = _input(image, scale)
    eps, z = noise((1, x.shape[-2] // SPATIAL, x.shape[-1] // SPATIAL), x.device)
    return _output(net(x, eps, z))


_Frame = tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[Plan, Plan]]


def _nf4_group(
    dit: Transformer, i: int, weights: Mapping[str, torch.Tensor], frames: list[_Frame], dequant: _Dequant
) -> None:
    """Share one phase of a quantized block at a time across independent frames.

    Keep video and text updates in their original precision. The last layer reads text
    only for attention, and the 3B transformer shares later projections across modalities.
    """
    last = i == dit.cfg.layers - 1
    c = dit.consts
    attention = dequant.expand(weights, "attn.")
    vs, vc, vg = c.get(i, "vid", 0)
    for j, (vid, txt, z, plans) in enumerate(frames):
        ta = rms(txt)
        if not (last and dit.cfg.last_vid_only):
            ts, tc, _ = c.get(i, "txt", 0)
            ta.mul_(tc).add_(ts)
        vo, to = dit.attention(attention, rms(vid).mul_(vc).add_(vs), ta, plans[i % 2], last=last)
        next_txt = txt
        if to is not None:
            next_txt = to.mul_(c.get(i, "txt", 0)[2]).add_(txt)
        frames[j] = vo.mul_(vg).add_(vid), next_txt, z, plans
    del attention

    shared = i >= dit.cfg.mm_layers
    mlp = dequant.expand(weights, "mlp.all." if shared else "mlp.vid.")
    vs, vc, vg = c.get(i, "vid", 1)
    for j, (vid, txt, z, plans) in enumerate(frames):
        vo = dit.mlp(mlp, rms(vid).mul_(vc).add_(vs), "vid")
        frames[j] = vo.mul_(vg).add_(vid), txt, z, plans
    if last:
        return
    if not shared:
        del mlp
        mlp = dequant.expand(weights, "mlp.txt.")
    ts, tc, tg = c.get(i, "txt", 1)
    for j, (vid, txt, z, plans) in enumerate(frames):
        to = dit.mlp(mlp, rms(txt).mul_(tc).add_(ts), "txt")
        frames[j] = vid, to.mul_(tg).add_(txt), z, plans


def _independent(net: Net, images: list[torch.Tensor], scale: int, noise: Noise) -> list[torch.Tensor]:
    """Share block uploads and NF4 expansions across independent frames, without temporal attention or batched GEMMs.

    Keep only the token states between blocks. The VAE and the transformer's workspaces see one image
    at a time. Every frame uses the same two seeded noise tensors as a separate public call.
    """
    dit = net.dit

    def enter(image: torch.Tensor) -> _Frame:
        h, w = image.shape[-2] * scale // SPATIAL, image.shape[-1] * scale // SPATIAL
        eps, z = noise((1, h, w), image.device)
        plans = dit._plans((1, h // 2, w // 2), image.device)  # noqa: SLF001 - exact window grids for this frame
        latent = net.encode(_input(image, scale), eps)
        x = torch.cat((z, latent, torch.ones_like(latent[..., :1])), -1)
        c = x.shape[-1]
        tokens = x.view(1, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, 4 * c)
        return (
            F.linear(tokens, dit.get_buffer("vid_in_proj_weight"), dit.get_buffer("vid_in_proj_bias")),
            dit.get_buffer("txt"),
            z,
            plans,
        )

    def step(i: int, weights: Mapping[str, torch.Tensor], frames: list[_Frame]) -> None:
        if isinstance(dit.dequant, _Dequant) and (len(frames) > 1 or i >= dit.cfg.mm_layers):
            _nf4_group(dit, i, weights, frames, dit.dequant)
            return
        for j, (vid, txt, z, plans) in enumerate(frames):
            next_vid, next_txt = dit.block(i, weights, vid, txt, plans[i % 2])
            frames[j] = next_vid, next_txt, z, plans

    def leave(frame: _Frame) -> torch.Tensor:
        vid, _, z, _ = frame
        h, w = z.shape[1:3]
        size = (1, h // 2, w // 2)
        if dit.cfg.out_norm:
            vid = (
                rms_affine(vid, dit.get_buffer("vid_out_norm"))
                .mul_(dit.consts.get_buffer("out_scale"))
                .add_(dit.consts.get_buffer("out_shift"))
            )
        out = F.linear(vid, dit.get_buffer("vid_out_proj_weight"), dit.get_buffer("vid_out_proj_bias"))
        pred = out.view(*size, 2, 2, LATENT).permute(0, 1, 3, 2, 4, 5).reshape(1, h, w, LATENT)
        return (z.float() - pred.float()).to(BF)

    return interleave(
        images,
        dit._block_tensors(images[0].device),  # noqa: SLF001 - consume views before advancing
        enter=enter,
        step=step,
        leave=leave,
        decode=lambda x: _output(net.decode(x)),
    )


def _announce(ctx: Context) -> None:
    if ctx.params.stream and ctx.device.type == "cuda":
        print(f"{ctx.variant.ref}: stream=True, transformer blocks are uploaded per block from pinned host memory")  # noqa: T201
    if ctx.params.quant != "none":
        print(f"{ctx.variant.ref}: quant={ctx.params.quant!r}, transformer block weights quantised at load")  # noqa: T201


def _build(ctx: Context) -> Net:
    dit, vae = ctx.weights()
    p = ctx.params
    return build_net(dit, vae, ctx.device, p.variant, stream=p.stream, quant=p.quant, keep=int(p.keep * 2**30))


class Portable(Runner):
    """Plain PyTorch: bf16 GEMMs, SDPA window attention and convolutions, float32 norms, RoPE and AdaSingle glue."""

    dtypes = ("bfloat16",)
    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        _announce(ctx)
        self.net = _build(ctx)
        self.noise = Noise(ctx.params.seed)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        return infer(self.net, image, self.ctx.params.scale, self.noise)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The restored frame, `scale x` the (padded) input size."""
        return {"image": self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[1, 3, H, W]` in `[0, 1]` -> `[1, 3, scale H, scale W]`.

        Call it once eagerly per input size before tracing: the seeded noise is drawn outside the graph (`Noise`).
        """
        return Forward(self.net, lambda _net, image: self._run(image))


_UPSAMPLE_BAND_BYTES = 128 * 1024**2


def _banded_upsample(m: Upsample3D, x: torch.Tensor, state: State) -> torch.Tensor:
    """Decode large single-frame features by row, keeping only the projected halo for each folded convolution."""
    batch, channels, frames, height, width = x.shape
    weight = m.conv.time_sum
    row_bytes = batch * channels * width * x.element_size() * 4
    if (
        not x.is_cuda
        or frames != 1
        or state is not State.DISABLED
        or weight is None
        or height * row_bytes < 2 * _UPSAMPLE_BAND_BYTES
    ):
        return Upsample3D.forward(m, x, state)

    rows = max(1, _UPSAMPLE_BAND_BYTES // (row_bytes * m.t))
    out = x.new_empty((batch, channels, 1, 2 * height, 2 * width))
    for start in range(0, height, rows):
        end = min(height, start + rows)
        # The folded 3x3 needs a one-pixel halo. One low-resolution row covers two output rows.
        top, bottom = max(0, start - 1), min(height, end + 1)
        count = bottom - top
        projected = m.upscale_conv(x[:, :, :, top:bottom])
        # The first video frame retains only temporal phase zero, matching Upsample3D's initial-frame crop.
        projected = projected.view(batch, 2, 2, m.t, channels, count, width)[:, :, :, 0]
        pixels = projected.permute(0, 3, 4, 1, 5, 2).reshape(batch, channels, 2 * count, 2 * width)
        band = F.conv2d(pixels, weight, m.conv.bias, padding=1)
        out[:, :, 0, 2 * start : 2 * end].copy_(band[:, :, 2 * (start - top) : 2 * (end - top)])
    return out


class Kernels(Runner):
    """Fold the VAE time kernels for independent frames and fuse the NF4 expansion."""

    batch = None
    batch_pixels = GROUP_PIXELS
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and install the kernel."""
        super().__init__(ctx)
        _announce(ctx)
        self.net = _build(ctx)
        if (ctx.params.stream or ctx.params.quant == "nf4") and ctx.device.type == "cuda":
            self.tile_batch = 8
        # This reduces the native allocator's VAE peak. On cudaMallocAsync, the changed lifetime also changed
        # the full-resolution output during validation, so preserve the original evaluation order there.
        early_release = (
            sys.platform == "linux"
            and ctx.device.type == "cuda"
            and ctx.variant.ref == "seedvr2-3b@1"
            and ctx.user_weights is None
            and ctx.user_state is None
            and ctx.params.stream
            and ctx.params.keep == 0
            and ctx.params.quant == "none"
            and torch.cuda.get_allocator_backend() == "native"
        )
        for m in self.net.vae.modules():
            if isinstance(m, CausalConv3d):
                m.fold_time()  # `infer` restores one frame per call
            if isinstance(m, Upsample3D):
                override(m, _banded_upsample)
            if early_release and isinstance(m, ResnetBlock3D):
                m.release_first_activation = True
        if ctx.params.quant == "nf4":
            nf4.load(ctx.device)
            self.net.dit.dequant = _Dequant(ctx.device)
        self.noise = Noise(ctx.params.seed)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Restore independent images in the same order as the input."""
        scale = self.ctx.params.scale
        if image.shape[0] == 1 and not self._share_single():
            return {"image": infer(self.net, image, scale, self.noise)}
        return {"image": torch.cat(self.run_tiles(list(image.split(1))))}

    def run_tiles(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        """Bound each group by the padded shapes, including shorter edge tiles."""
        result = []
        start = pixels = 0
        for i, tile in enumerate(tiles):
            area = tile.shape[-2] * tile.shape[-1]
            if i > start and (i - start == self.tile_batch or pixels + area > GROUP_PIXELS):
                result.extend(self._group(tiles[start:i]))
                start, pixels = i, 0
            pixels += area
        return result + self._group(tiles[start:])

    def _share_single(self) -> bool:
        dit = self.net.dit
        return isinstance(dit.dequant, _Dequant) and dit.cfg.mm_layers < dit.cfg.layers

    def _group(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        scale = self.ctx.params.scale
        if len(tiles) == 1 and not self._share_single():
            return [infer(self.net, tiles[0], scale, self.noise)]
        return _independent(self.net, tiles, scale, self.noise)


class _Dequant:
    """`fastforks.kernels.nf4.dequant` into one reused bf16 buffer per weight size (no allocator churn).

    A buffer is overwritten by the next weight of its size; the GEMM that read it was queued before on the same stream.
    """

    def __init__(self, device: torch.device) -> None:
        self.code = nf4_code(device)
        self.pool: dict[int, torch.Tensor] = {}

    def expand(self, weights: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
        """Expand the requested projections once. Each needs its own buffer while the group uses it."""
        result = dict(weights)
        for key, q in weights.items():
            if key.startswith(prefix) and key.endswith(".q"):
                name = key.removesuffix(".q")
                scale = weights[name + ".absmax"]
                out = torch.empty(q.numel() * 2, dtype=BF, device=q.device)
                nf4.dequant(q, scale, self.code, out)
                result[name + ".weight"] = out.view(scale.shape[0], -1)
        return result

    def __call__(self, q: torch.Tensor, absmax: torch.Tensor) -> torch.Tensor:
        n = q.numel() * 2
        out = self.pool.get(n)
        if out is None:
            out = self.pool[n] = torch.empty(n, dtype=BF, device=q.device)
        nf4.dequant(q, absmax, self.code, out)
        return out.view(absmax.shape[0], -1)


RUNNERS = {"portable": Portable, "kernels": Kernels}
