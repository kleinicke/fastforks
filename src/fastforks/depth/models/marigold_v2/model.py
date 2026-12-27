"""Marigold V2 runners: the lean checkpoint -> network and the portable / kernels forward passes.

Both follow the authors' `run.py` (depth, `Log-stage2`): the image in `[-1, 1]`, each side enlarged to the next
multiple of 16 (upstream: OpenCV Lanczos; here bicubic, antialiased: the rare enlargement is at most 15 px per
side), VAE posterior sample (upstream `latent_dist.sample()`; the noise comes from a CPU generator seeded with `seed`,
float32, so a seed and input size give the same noise on every device and in every mode), one rectified-flow step at
the checkpoint's fixed timestep, `latent - velocity`, VAE decode, mean of the three channels, resized back to the input
size (bilinear). The output is log depth up to an unknown scale and shift (`kind = "affine_invariant_log"`), in
`[-1, 1]` as the decoder clamps it.

`long_side` (ours) scales the longest side first; `stream` (default on, CUDA only) keeps the 60 transformer blocks
pinned on the host and uploads one at a time (~1-3 GB of device memory instead of ~9.5 GB, ~0.4 % time); printed when
on, off with `stream=False`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.model import eager_in_compile
from fastforks._core.runner import host
from fastforks.depth._runner import Forward, Runner
from fastforks.kernels import nf4, vit_gemm
from fastforks.shared.host_blocks import image_groups, interleave

from .net import BF, PATCH, Block, Net
from .net import load as build_net
from .net.nf4 import NF4Linear
from .params import HEAD_DIM, HEADS, LATENT_CHANNELS, VAE_SCALE, Params, network_size

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from fastforks.depth._runner import Context


def prepare(image: torch.Tensor, long_side: int) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> network input in `[-1, 1]` (float32)."""
    size = network_size(*image.shape[-2:], long_side)
    if size != tuple(image.shape[-2:]):
        image = F.interpolate(image, size, mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    return image * 2.0 - 1.0


def finish(d: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """Decoded `[B, 1, h, w]` -> log depth `[B, H, W]` (float32)."""
    d = d.float()
    if tuple(d.shape[-2:]) != tuple(size):
        d = F.interpolate(d, size, mode="bilinear", align_corners=False)
    return d[:, 0]


class Noise:
    """Seeded standard-normal latent noise from a CPU generator (float32), redrawn when the shape changes."""

    def __init__(self, seed: int) -> None:
        """No noise drawn yet."""
        self.seed = seed
        self.key: tuple[tuple[int, ...], torch.device] | None = None
        self.z = torch.empty(0)

    @eager_in_compile
    def __call__(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """The noise of `shape` on `device`."""
        if (shape, device) != self.key:
            with torch.inference_mode(False):
                g = torch.Generator().manual_seed(self.seed)
                self.z = torch.randn(shape, generator=g, dtype=torch.float32).to(device)
            self.key = (shape, device)
        return self.z


def infer(
    predict: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], image: torch.Tensor, params: Params, noise: Noise
) -> torch.Tensor:
    """The authors' single-step inference on `image [B, 3, H, W]` in `[0, 1]` -> log depth `[B, H, W]`."""
    x = prepare(image, params.long_side)
    b, h, w = x.shape[0], x.shape[-2] // VAE_SCALE, x.shape[-1] // VAE_SCALE
    z = noise((b, LATENT_CHANNELS, h, w), x.device)
    return finish(predict(x, z), image.shape[-2:])


_log = logging.getLogger(__name__)


def _announce(ctx: Context) -> None:
    if ctx.params.stream and ctx.device.type == "cuda":
        print(f"{ctx.variant.ref}: stream=True, transformer blocks are uploaded per block from pinned host memory")  # noqa: T201


class Portable(Runner):
    """Plain PyTorch: NF4 weights expanded per linear by a table gather, bf16 GEMMs, float32 glue."""

    dtypes = ("bfloat16",)
    compiled_methods = ("_encode", "_decode")
    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        _announce(ctx)
        self.net = build_net(ctx, stream=ctx.params.stream, exact_mask=ctx.params.exact_mask)
        self.noise = Noise(ctx.params.seed)

    def _encode(self, image: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.net.vae.encode(image, noise)

    def _decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.net.vae.decode(latent)

    def _predict(self, image: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.net.forward_with_vae(image, noise, encode=self._encode, decode=self._decode)

    @host
    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant log depth of one image."""
        return {"depth": infer(self._predict, image, self.ctx.params, self.noise)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[1, 3, H, W]` in `[0, 1]` -> log depth `[1, H, W]`.

        Call it once eagerly per input size before tracing: the seeded noise is drawn outside the graph (`Noise`).
        """
        return Forward(self.net, lambda net, image: infer(net, image, self.ctx.params, self.noise))


_State = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _Expanded(NF4Linear):
    """One local BF16 expansion, with the original projection's LoRA and fused epilogues."""

    def __init__(self, layer: NF4Linear) -> None:
        torch.nn.Module.__init__(self)
        self.fused = layer.fused
        self.bias, self.lora_a, self.lora_b = layer.bias, layer.lora_a, layer.lora_b
        self.fp16, self.matrix = layer.fp16, layer.weight()

    def weight(self) -> torch.Tensor:
        """All images use the same expansion before advancing to the next layer."""
        return self.matrix


def _group_block(block: Block, states: list[_State], freq: torch.Tensor) -> None:
    """Consume one projection at a time. Preserve single-image GEMMs, reductions and attention."""
    img = [state[0] for state in states]
    txt = [state[1] for state in states]
    im = block._mods(block.get_buffer("img_mod"))  # noqa: SLF001 - same two modulations as Block.forward
    tm = block._mods(block.get_buffer("txt_mod"))  # noqa: SLF001
    n_txt = txt[0].shape[1]
    total = n_txt + img[0].shape[1]
    xi = [block._mod(x, im[0]) for x in img]  # noqa: SLF001
    xt = [block._mod(x, tm[0]) for x in txt]  # noqa: SLF001

    def qk(tp: NF4Linear, ip: NF4Linear, tw: torch.Tensor, iw: torch.Tensor) -> list[torch.Tensor]:
        dest = [torch.empty(1, total, HEADS, HEAD_DIM, dtype=x.dtype, device=x.device) for x in xi]
        for inputs, layer, norm, offset in ((xt, tp, tw, 0), (xi, ip, iw, n_txt)):
            proj = _Expanded(layer)
            for x, out in zip(inputs, dest, strict=True):
                proj.rms_rope(x, norm, freq, out, offset)
            del proj
        return [v.transpose(1, 2) for v in dest]

    q = qk(block.add_q, block.to_q, block.get_buffer("naq"), block.get_buffer("nq"))
    k = qk(block.add_k, block.to_k, block.get_buffer("nak"), block.get_buffer("nk"))
    proj = _Expanded(block.add_v)
    v = [proj.bf(x) for x in xt]
    del proj
    xt.clear()
    proj = _Expanded(block.to_v)
    for i, x in enumerate(xi):
        v[i] = torch.cat([v[i], proj.bf(x)], 1).unflatten(-1, (HEADS, HEAD_DIM)).transpose(1, 2)
    del proj
    xi.clear()
    mask = torch.ones(1, 1, 1, total, dtype=torch.bool, device=freq.device) if block.exact_mask else None
    outputs = [
        F.scaled_dot_product_attention(a, b, c, attn_mask=mask).transpose(1, 2).flatten(2, 3)
        for a, b, c in zip(q, k, v, strict=True)
    ]
    del q, k, v

    def update(
        xs: list[torch.Tensor],
        mods: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        sl: slice,
        layers: tuple[NF4Linear, NF4Linear, NF4Linear],
    ) -> None:
        out = _Expanded(layers[0])
        for a, x in zip(outputs, xs, strict=True):
            out.gate_res(a[:, sl], mods[0][2], x)
        del out
        up = _Expanded(layers[1])
        mid = [up.gelu(block._mod(x, mods[1])) for x in xs]  # noqa: SLF001
        del up
        down = _Expanded(layers[2])
        for m, x in zip(mid, xs, strict=True):
            down.gate_res(m, mods[1][2], x)

    update(img, im, slice(n_txt, None), (block.to_out, block.img_fc1, block.img_fc2))
    if not block.last:
        update(txt, tm, slice(None, n_txt), (block.to_add_out, block.txt_fc1, block.txt_fc2))


def _independent(net: Net, images: torch.Tensor, params: Params, noise: Noise) -> torch.Tensor:
    """Share weight expansion and any host transfers while preserving independent samples and attention."""
    dit = net.dit
    net.lut()
    height, width = network_size(*images.shape[-2:], params.long_side)
    h, w = height // VAE_SCALE, width // VAE_SCALE
    hp, wp = h // PATCH, w // PATCH
    z = noise((1, LATENT_CHANNELS, h, w), images.device)
    freq = dit.freqs(hp, wp)

    def enter(image: torch.Tensor) -> _State:
        latent = net.vae.encode(prepare(image, params.long_side), z)
        patches = latent.view(1, LATENT_CHANNELS, hp, PATCH, wp, PATCH)
        packed = patches.permute(0, 2, 4, 1, 3, 5).reshape(1, hp * wp, -1)
        return dit.img_in(packed.to(BF), keep_bf=True).float(), dit.get_buffer("txt").clone(), latent

    def leave(state: _State) -> torch.Tensor:
        img, _, latent = state
        x = F.layer_norm(img.float(), img.shape[-1:], eps=1e-6) * dit.get_buffer("out_scale1p") + dit.get_buffer(
            "out_shift"
        )
        pred = F.linear(x.to(BF), dit.get_buffer("proj_w"), dit.get_buffer("proj_b"))
        patches = pred.view(1, hp, wp, LATENT_CHANNELS, PATCH, PATCH)
        return latent - patches.permute(0, 3, 1, 4, 2, 5).reshape_as(latent)

    if dit.host is None:
        blocks = cast("Iterable[Block]", dit.blocks)
    else:
        blocks = (
            Block(t, i, last=i == dit.n - 1, fused=dit.fused, exact_mask=dit.exact_mask, fp16=dit.fp16)
            for i, t in enumerate(dit.host.run(images.device))
        )
    return torch.cat(
        interleave(
            images.split(1),
            blocks,
            enter=enter,
            step=lambda _i, block, states: _group_block(block, states, freq),
            leave=leave,
            decode=lambda x: finish(net.vae.decode(x).mean(dim=1, keepdim=True), images.shape[-2:]),
        )
    )


class Kernels(Runner):
    """Portable with fused kernels (`nf4`) for the NF4 expansion and the epilogues, products in fp16 (`NF4Linear`)."""

    replays = False  # no CUDA graphs
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and install the kernel."""
        super().__init__(ctx)
        _announce(ctx)
        nf4.load(ctx.device)
        NF4Linear.dequant, NF4Linear.epi, NF4Linear.gemm = _dequant, nf4, vit_gemm.load(ctx.device).gemm
        self.net = build_net(ctx, stream=ctx.params.stream, fused=True, exact_mask=ctx.params.exact_mask)
        self.noise = Noise(ctx.params.seed)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant log depth of independent images."""
        depth, dit = self._depth(image), self.net.dit
        if dit.fp16 and not torch.isfinite(depth).all():
            _log.warning("%s: a value above the float16 range; bfloat16 from here on", self.ctx.variant.ref)
            dit.use_fp16(fp16=False)
            depth = self._depth(image)
        return {"depth": depth}

    def _depth(self, image: torch.Tensor) -> torch.Tensor:
        params = self.ctx.params
        if image.shape[0] == 1:
            return infer(self.net, image, params, self.noise)
        # Bound token states by the actual VAE input, including long_side upscaling or downscaling.
        h, w = network_size(*image.shape[-2:], params.long_side)
        groups = image_groups(image, pixels=h * w)
        outputs = [
            _independent(self.net, x, params, self.noise) if x.shape[0] > 1 else infer(self.net, x, params, self.noise)
            for x in groups
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _dequant(lin: NF4Linear) -> torch.Tensor:
    q, absmax, bias = (cast("torch.Tensor", t) for t in (lin.q, lin.absmax, lin.bias))  # registered buffers
    # A linear consumes the expansion on the current stream. PyTorch's allocator
    # reuses the storage after the GEMM and isolates concurrent inference streams.
    out = torch.empty(q.numel() * 2, dtype=torch.half if lin.fp16 else BF, device=q.device)
    out = nf4.dequant(q, absmax, cast("torch.Tensor", NF4Linear.code), out).view(bias.numel(), -1)
    if lin.fp16 and lin.lora_a is not None:
        out.addmm_(cast("torch.Tensor", lin.lora_b).half(), cast("torch.Tensor", lin.lora_a).half())
    return out


RUNNERS = {"portable": Portable, "kernels": Kernels}
