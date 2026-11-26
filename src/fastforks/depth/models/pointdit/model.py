"""PointDiT runners: DINOv3 features (`fastforks.features`) -> a few Euler steps of the point-map DiT.

As upstream's wild-image path (`engine.py`, `--eval_wild_images`): keep the aspect ratio and resize (bilinear,
`align_corners=False`, no antialias) to the multiple-of-16 size whose token count is closest to `tokens` (training:
512 x 512 = 1024 tokens), predict, and resize the point map back with nearest. `generate`: the ODE starts from zeros,
`steps` Euler steps on `linspace(0, 1, steps + 1)` (the last one returns the prediction itself). The DINOv3 features
(the patch tokens of 4 equally spaced blocks, final LayerNorm) are computed once per image.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core import registry
from fastforks._core.checkpoint import check_fits, load_state_dict
from fastforks._core.errors import OptionsError
from fastforks._core.model import load_variant
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.features._api import TASK, FeaturesModel
from fastforks.kernels.dpt_fused import DEEP_K, DptFused
from fastforks.kernels.fastbb import Flash64
from fastforks.kernels.pointdit_norm import normalize_rope
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.depth_anything_v2.fast_vit import _flash, _fp16_accumulate
from fastforks.shared.host_blocks import StreamedModuleList

from .net import (
    CONFIGS,
    HEAD,
    PATCH,
    Block,
    PointDiT,
    checkpoint_shapes,
    encoder_layers,
    rms,
    rope_angles,
    sample,
    unpatchify,
)

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "b" or "l"
    encoder: str  # fastforks.features DINOv3 id
    tokens: int  # target token count of the resize (upstream: (img_size / 16)^2)
    steps: int  # Euler steps (upstream eval: 3)
    stream: bool  # stage backbone blocks once per image and denoiser blocks once per Euler step


def network_size(h: int, w: int, tokens: int) -> tuple[int, int]:
    """Upstream's wild-image size: aspect kept, sides rounded to multiples of 16, about `tokens` patches."""
    f = (tokens * PATCH**2 / (h * w)) ** 0.5
    return max(PATCH, round(h * f / PATCH) * PATCH), max(PATCH, round(w * f / PATCH) * PATCH)


_GRAPHS = 8  # fixed: graph cache policy (sampler graphs and RoPE tables kept per model)
_GRAPH_WORK = 2**22  # fixed: largest token stream (B x N x C) sampled through a CUDA graph
_ALIGN = 64  # fixed: the FFN width is zero-padded to this multiple for the `dpt_fused` tiles (PointDiT-L: 2730)


def _pad_ffn(blk: Block) -> None:
    """Zero-pad the SwiGLU width to `_ALIGN`: padded gates are silu(0) * 0 = 0 and meet zero `w3` columns."""
    f = blk.w3.shape[1]
    pad = -f % _ALIGN
    if pad:
        w, b = blk.w12, blk.b12
        blk.w12 = torch.cat([F.pad(u, (0, 0, 0, pad)) for u in w.chunk(2, 0)]).contiguous()
        blk.b12 = torch.cat([F.pad(u, (0, pad)) for u in b.chunk(2, -1)], -1).contiguous()
        blk.w3 = F.pad(blk.w3, (0, pad)).contiguous()


class Portable(Runner):
    """Plain PyTorch: `fastforks.features` DINOv3 portable and the folded DiT (SDPA), float32 or fp16 on CUDA."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    encoder_mode: ClassVar[Literal["portable", "kernels"]] = "portable"

    def __init__(self, ctx: Context) -> None:
        """Build the DINOv3 backbone from its checkpoint (read once, on the device) and the folded DiT."""
        super().__init__(ctx)
        p = ctx.params
        if p.stream and ctx.device.type != "cuda":
            msg = "PointDiT stream=True requires CUDA for block transfers"
            raise OptionsError(msg)
        self.cfg = CONFIGS[p.arch]
        self.layers = encoder_layers(self.cfg)
        card, variant = registry.resolve(TASK, p.encoder)
        path = ctx.weights()[0]
        state = load_state_dict(path)  # DINOv3 transfers its folded encoder directly from the host
        ln = (state["norm.weight"].to(ctx.device, copy=True), state["norm.bias"].to(ctx.device, copy=True))
        dtype = None if self.encoder_mode == "kernels" else ctx.dtype
        self.encoder = load_variant(
            TASK, card, variant, FeaturesModel, mode=self.encoder_mode, device=ctx.device, dtype=dtype,
            weights=path, state=state, options={"stream": p.stream},
        )  # fmt: skip
        del state
        sd = ctx.state_dict(1, key="model_ema1", strip="net.")
        with torch.device("meta"):
            own = {k: torch.empty(s) for k, s in checkpoint_shapes(self.cfg).items()}
        check_fits(own, sd, f"{ctx.variant.ref} checkpoint")
        half = self.encoder_mode == "kernels" or ctx.dtype == "float16"
        with torch.no_grad():  # constants only
            self.net = PointDiT(
                sd,
                ln,
                self.cfg,
                p.steps,
                device=ctx.device,
                dtype=torch.float16 if half else torch.float32,
                stream=p.stream,
            )
        del sd
        if self.encoder_mode == "kernels":
            for blk in self.net.layers:
                _pad_ffn(blk)
        if p.stream:
            self.net.blocks = StreamedModuleList(self.net.layers, ctx.device)  # ty: ignore[invalid-assignment] - callable blocks

    def _sample(self, cond: torch.Tensor, h: int, w: int) -> torch.Tensor:
        return sample(self.net, cond, h, w)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """The DINOv3 backbone's hidden states of the resized, normalised image."""
        return self.encoder._runner(scale(x, self.ctx.io), self.layers)["hidden_states"]  # noqa: SLF001

    def _dit(self, hidden: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """The sampler on the backbone's states: points `[B, gh * 16, gw * 16, 3]`."""
        return unpatchify(self._sample(self.net.condition(hidden, gh, gw), gh, gw), gh, gw)

    def points(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` in `[0, 1]` -> points `[B, H, W, 3]` float32 at the input size."""
        size = image.shape[-2:]
        nh, nw = network_size(*size, self.ctx.params.tokens)
        x = image if (nh, nw) == tuple(size) else F.interpolate(image, (nh, nw), mode="bilinear", align_corners=False)
        pts = self._dit(self._encode(x), nh // PATCH, nw // PATCH)
        if (nh, nw) != tuple(size):
            pts = F.interpolate(pts.permute(0, 3, 1, 2), size, mode="nearest").permute(0, 2, 3, 1)
        return pts.contiguous()

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant point map and its z of a batch."""
        pts = self.points(image)
        return {"points": pts, "depth": pts[..., 2].contiguous()}

    def module(self) -> torch.nn.Module:
        """Backbone + DiT: `[B, 3, H, W]` in `[0, 1]` -> the depth map (point z) `[B, H, W]`, as the model call."""
        nets = torch.nn.ModuleDict({"encoder": self.encoder._runner.module(), "dit": self.net})  # noqa: SLF001
        return Forward(nets, lambda _net, image: self.points(image)[..., 2]).eval()

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The backbone's networks and the DiT."""
        return (*self.encoder._runner.networks(), self.net)  # noqa: SLF001


class Kernels(Portable):
    """DINOv3 kernels and the DiT on `dpt_fused` GEMMs, fused RMSNorm/RoPE + flash attention, CUDA graphs.

    fp16 weights and stream. The GEMM epilogues take the folded biases, the per-step gates (`scale`) and the
    residual; RoPE runs in place on the packed q / k (q also takes the softmax scale 2^-3) alongside their RMSNorm
    (float32 statistics); SwiGLU's gate in place. The whole sampler (`steps` x blocks) replays one CUDA graph per input
    shape, captured on the shape's second call.
    """

    encoder_mode = "kernels"

    def __init__(self, ctx: Context) -> None:
        """The portable setup in fp16 + the kernels."""
        super().__init__(ctx)
        self.k = DptFused(ctx.device)
        self.attn = Flash64("fh")
        self._cs: dict[tuple[int, int], torch.Tensor] = {}
        self._cache = GraphCache(self._sample_k, graphs=_GRAPHS, capture_warmup=self._sample_warmup)
        self._lock = threading.Lock()

    def _sample_warmup(self, *_inputs: torch.Tensor) -> bool:
        """Keep the checked warm-up until the sampler attention has finished its overflow probes."""
        return sys.platform != "linux" or self.attn.probe > 0

    def _table(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """fp32 `[h * w, 2, 32]`: cos | sin of the first half (the second half repeats it), as `rope_qk_h` reads it."""
        found = self._cs.get((h, w))
        if found is None:
            a = rope_angles(h, w, device)
            found = torch.stack((a.cos(), a.sin()), 1).contiguous()
            if type(found) is torch.Tensor:  # not a traced one
                if len(self._cs) >= _GRAPHS:
                    del self._cs[next(iter(self._cs))]
                self._cs[h, w] = found
        return found

    def _block(self, blk: Block, x: torch.Tensor, s: int, cs: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        heads, k = self.cfg.heads, self.k
        qkv = k.gemm(rms(x, blk.a1[s]), blk.qkv_w, blk.qkv_b[s]).view(b, n, 3, heads, HEAD)
        normalize_rope(qkv, blk.qk_norm, cs)
        x = k.gemm(_flash(qkv, 1.0, self.attn), blk.proj_w, blk.proj_b, scale=blk.g1[s], res=x)
        del qkv
        g, u = k.gemm(rms(x, blk.a2[s]), blk.w12, blk.b12[s]).chunk(2, -1)
        hid = F.silu(g, inplace=True).mul_(u)
        if blk.w3.shape[1] >= DEEP_K:  # deep down GEMMs: cuBLAS (fp32 accumulate)
            return x.addcmul_(F.linear(hid, blk.w3, blk.b3), blk.g2h[s])
        return k.gemm(hid, blk.w3, blk.b3, scale=blk.g2[s], res=x, out=x)

    def _sample_k(self, cond: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
        """`sample` on the kernels: `cond` `[B, N, C]` float32 -> point tokens float32."""
        net, k = self.net, self.k
        c16 = cond.half()
        z = None
        for s, (step, one_minus_t) in enumerate(net.schedule):
            x = c16 if z is None else k.gemm(z.half(), net.wp, res=c16, acc32=True)
            for blk in net.blocks:
                x = blk(x, self._block, s, cs)
            out = k.gemm(rms(x, 1.0), net.final_w[s], net.final_b[s], acc32=True).float()
            z = out.mul_(step / one_minus_t) if z is None else z.add_(out.sub_(z), alpha=step / one_minus_t)
        if z is None:  # steps >= 1 (the card's sampler)
            msg = "no sampling steps"
            raise ValueError(msg)
        return z

    def release_graphs(self) -> None:
        """Drop every CUDA graph and free its memory pool on the device (`torch.cuda.empty_cache`)."""
        with self._lock:
            self._cache.release()
        self.encoder.release_graphs()

    def _sample(self, cond: torch.Tensor, h: int, w: int) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False), _fp16_accumulate(), self._lock:
            if (
                not self.ctx.params.stream and cond.numel() <= _GRAPH_WORK
            ):  # larger calls: launches are cheap next to the GEMMs, no graph memory
                key = (tuple(cond.shape), h, w)
                static = self._cache.static_inputs(key)
                # Capture owns an immutable RoPE input. Replays pass it back without a copy and do not depend on
                # the eager table cache, which also sees geometries that will never be captured.
                cs = self._table(h, w, cond.device) if static is None else static[1]
                z = self._cache.run(key, cond, cs)
                if z is not None:
                    return z
            else:
                cs = self._table(h, w, cond.device)
            return self._sample_k(cond, cs)

    def module(self) -> torch.nn.Module:
        """Kernels export nothing."""
        raise NotImplementedError

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """No portable networks."""
        return ()


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv3 MLX engine and the hand-written DiT (`mlx_net`), NumPy in and out."""

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    cache_mb = 128  # the default: 256 / 512 end to end changed warm by under 2 % and raised the peak

    def __init__(self, ctx: Context) -> None:
        """Load the DINOv3 MLX engine and convert (or read the cached) DiT."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, mx, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p = ctx.params
        self.cfg = CONFIGS[p.arch]
        self.layers = encoder_layers(self.cfg)
        card, variant = registry.resolve(TASK, p.encoder)
        # the features variant's own weight file (the same bytes as this variant's first): its conversion is cached
        self.encoder = load_variant(TASK, card, variant, FeaturesModel, mode="portable", device="mlx", dtype=ctx.dtype)
        cfg, steps = self.cfg, p.steps

        def build() -> dict[str, Any]:
            sd = ctx.state_dict(1, key="model_ema1", strip="net.")
            folded = mlx_net.prepare({k: v.detach().float().numpy() for k, v in sd.items()}, cfg, steps)
            return {k: mx.array(v) for k, v in folded.items()}

        p32 = converted(ctx, f"{mlx_net.LAYOUT}-s{steps}", build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.engine = mlx_net.Engine(p32, cfg, steps, ctx.dtype)
        self.dino = self.encoder._runner.engine  # noqa: SLF001  # ty: ignore[unresolved-attribute] - the features MLX runner's
        self.ln = (self.dino.p["norm.weight"].astype(mx.float32), self.dino.p["norm.bias"].astype(mx.float32))
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"pointdit: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, _intrinsics: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Affine-invariant point map and its z of a `[B, 3, H, W]` float32 batch in `[0, 1]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.features.models.dinov3 import mlx_net as dino_net  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        size = image.shape[-2:]
        nh, nw = network_size(*size, self.ctx.params.tokens)
        x = mlx_net.resize_input(mx.array(image), (nh, nw))
        x = (x - mx.array(self.norm[0])) / mx.array(self.norm[1])
        eng = self.dino
        h, w = nh // PATCH, nw // PATCH
        cos, sin = eng.rope(h, w)
        _, *hs = dino_net.forward(eng.p, eng.cfg, self.layers, eng.scale, x, cos, sin)
        z = self.engine.sample(self.engine.condition(hs, self.ln, h, w), h, w)
        pts = mlx_net.unpatchify(z, h, w)
        mx.eval(pts)
        out = np.asarray(pts)
        if (nh, nw) != tuple(size):  # nearest, torch's source index floor(dst * in / out)
            rows = np.minimum(
                (np.arange(size[0], dtype=np.float32) * np.float32(nh / size[0])).astype(np.int64), nh - 1
            )
            cols = np.minimum(
                (np.arange(size[1], dtype=np.float32) * np.float32(nw / size[1])).astype(np.int64), nw - 1
            )
            out = out[:, rows][:, :, cols]
        return {"points": out, "depth": np.ascontiguousarray(out[..., 2])}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxPortable,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_encode", "_dit"), fp32_methods=("_encode",)),
    "kernels_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_encode", "_dit"), fp32_methods=("_encode",)),
}
