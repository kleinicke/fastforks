"""DINOv3 ViT runners: HF-format checkpoints (`facebook/dinov3-*-pretrain-lvd1689m`) on `net.DINOv3ViT`.

Outputs as `transformers` `DINOv3ViTModel`: `hidden_states[0]` = embeddings `[cls, 4 registers, patches]`,
`hidden_states[i]` = output of block i (no norm), `last_hidden_state` = final LayerNorm, `pooler_output` = its cls.
fp16 (portable on CUDA, kernels) folds a stream scale of 8 into the weights of ViT-B / L / H+ (see `net`).
"""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING, cast

import torch

from fastforks._core.errors import BackendUnavailableError, OptionsError
from fastforks.features._runner import Forward, Runner, TunableFeatures
from fastforks.kernels import torch_ln, vit_gemm
from fastforks.kernels.dpt_fused import DEEP_K, DptFused
from fastforks.kernels.fastbb import Flash64
from fastforks.kernels.fastbb import load as load_kernels
from fastforks.shared import mlx_wrap
from fastforks.shared.arena import upload
from fastforks.shared.cuda_graphs import CAPTURE_LOCK, GraphCache, capture_stream
from fastforks.shared.depth_anything_v2.fast_vit import HEAD_DIM, _flash, _fp16_accumulate
from fastforks.shared.host_blocks import StreamedModuleList
from fastforks.shared.patches import patch_rows

from .config import CONFIGS, PATCH, REGISTERS
from .net import DINOv3ViT, rope_table
from .params import Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

    from .net import _Layer


_WIDE = 768  # ViT-B and wider: fp16 residual stream past 65504 without the scale


def _stream_scale(arch: str) -> float:
    return 8.0 if CONFIGS[arch].hidden_size >= _WIDE else 1.0


def _state(ctx: Context) -> dict[str, torch.Tensor]:
    """Read CPU weights for folding and packing before one final device transfer."""
    if ctx.params.stream and ctx.device.type != "cuda":
        msg = "stream=True requires CUDA for DINOv3 block transfers"
        raise OptionsError(msg)
    return {key: value.cpu() for key, value in ctx.state_dict().items()}


def epilogue_rows(net: DINOv3ViT) -> DINOv3ViT:
    """Reorder the packed weights for the `vit_gemm` epilogues (on the host, before the upload), under new names.

    `qkv_weight` / `qkv_bias` -> `qkv_rope_*` (`vit_gemm.rope_rows`), `gate_up_*` -> `gate_up_swiglu_*`
    (`vit_gemm.swiglu_rows`); the plain forward of `net` no longer runs (no buffer it reads is left).
    """
    for blk in net.blocks():
        a, m = blk.attention, blk.mlp
        width = cast("torch.Tensor", a.qkv_weight).shape[0] // 3
        for part in ("weight", "bias"):
            t = getattr(a, f"qkv_{part}")
            delattr(a, f"qkv_{part}")
            a.register_buffer(f"qkv_rope_{part}", vit_gemm.rope_rows(t, width), persistent=False)
            if hasattr(m, f"gate_up_{part}"):  # gated (ViT-H+)
                t = getattr(m, f"gate_up_{part}")
                delattr(m, f"gate_up_{part}")
                m.register_buffer(f"gate_up_swiglu_{part}", vit_gemm.swiglu_rows(t), persistent=False)
    return net


def _network(
    ctx: Context,
    stream_scale: float,
    dtype: torch.dtype | None = None,
    sd: dict[str, torch.Tensor] | None = None,
    *,
    epilogues: bool = False,
) -> DINOv3ViT:
    """The packed network on the inference device from the host checkpoint in `dtype` (default float32).

    Built on the meta device (no allocation, no init). `epilogues`: weights in `epilogue_rows` order.
    """
    with torch.device("meta"):
        net = DINOv3ViT(CONFIGS[ctx.params.arch])
    sd = _state(ctx) if sd is None else sd
    net = net.load(sd, stream_scale, f"{ctx.variant.ref} checkpoint", dtype).eval().pack()
    if epilogues:
        net = epilogue_rows(net)
    if ctx.params.stream:
        net.layer = StreamedModuleList(net.layer, ctx.device)  # ty: ignore[invalid-assignment] - also an iterable of callable blocks
        return net.to(ctx.device)
    if ctx.device.type == "cuda":
        upload(net, ctx.device)
        return net
    return net.to(ctx.device)


def _init(runner: Runner, arch: str) -> None:
    cfg = CONFIGS[arch]
    runner.hidden_size, runner.num_layers = cfg.hidden_size, cfg.num_layers
    runner.num_prefix_tokens, runner.num_register_tokens = 1 + REGISTERS, REGISTERS


def _outputs(last: torch.Tensor, hs: torch.Tensor | None) -> dict[str, torch.Tensor]:
    last = last.float()
    out = {"last_hidden_state": last, "pooler_output": last[:, 0]}
    if hs is not None:
        out["hidden_states"] = hs
    return out


class Portable(TunableFeatures):
    """Plain PyTorch with SDPA attention: float32 (HF's maths), or fp16 weights / activations (stream scale 8)."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.half = ctx.dtype == "float16"
        self.acc = self.half and ctx.params.fp16_accumulate
        # fp16 weights (no per-call autocast casts); packed qkv. The stream scale also in the float32 twin of a float16
        # MLX replay (insid3's exported encoder): its residual stream overflows float16 there too
        scale = _stream_scale(ctx.params.arch) if mlx_wrap.run_dtype(ctx) == "float16" else 1.0
        self.net = _network(ctx, scale, torch.float16 if self.half else None)
        _init(self, ctx.params.arch)

    def _run(self, x: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        with _fp16_accumulate() if self.acc else contextlib.nullcontext():
            return _outputs(*self.net.run(x.half() if self.half else x, layers))

    def _capture_features(self, image: torch.Tensor) -> tuple[dict[str, torch.Tensor], object]:
        out = self._run(image, ())
        h, w = image.shape[-2:]
        return out, self.net.rope(h // PATCH, w // PATCH, self.ctx.torch_dtype, image.device)

    def module(self) -> torch.nn.Module:
        """The network: normalised `[B, 3, h, w]` (sides multiples of 16) -> `last_hidden_state` `[B, N, C]`."""
        if self.ctx.params.stream:
            msg = "Export requires resident weights; reload with stream=False"
            raise NotImplementedError(msg)
        return Forward(self.net, lambda _net, x: self._run(x, ())["last_hidden_state"])


# flash attention precision (fastbb `flash64_*`): ViT-S / B have q / k outliers up to 2e3 (q k^T 2x / 36x the fp16
# range on COCO: "hh" gives NaN, which `Flash64` would catch, and loses accuracy below the range), so they use "fh"
# (fp32 q k^T); ViT-L / H+ run "hh"
_KERNELS_ATTN = {"vits16": "fh", "vitb16": "fh", "vitl16": "hh", "vith16plus": "hh"}


# CUDA graphs (`-graph`): one per input shape and layer set while the call is CPU launch bound, i.e. up to this
# many activations B * N * C (every ViT up to 512 px, ViT-S up to 1024 px);
# larger calls are GPU bound and run eagerly (the same kernels)
# below this many tokens B * N the SwiGLU product is written with the packed gate / up row stride: cuBLAS then runs
# the down GEMM as before the fused epilogue (same algorithm, bit-identical outputs)
_SWIGLU_TOKENS = 1024  # fixed: the former dense-SwiGLU crossover
_GRAPH_WORK = 1 << 21  # fixed: launch-bound threshold, measured
# graphs kept per model: at most this many, each with at most `_GRAPH_BYTES / _GRAPHS` of outputs (last_hidden_state +
# the requested hidden states, fp16; the intermediates share one memory pool, not counted). A shape is captured on its
# second call; when the cache is full, a graph unused for `_GRAPH_STALE` graph-sized calls makes room, else the new
# shape runs eagerly
# (shapes cycling through more than `_GRAPHS` keep `_GRAPHS` graphs instead of recapturing on every call)
_GRAPHS = 8  # fixed: graph cache policy, not architecture
_GRAPH_BYTES = 256 << 20  # fixed: graph cache policy
_GRAPH_STALE = 64  # fixed: graph cache policy
_ROPE_SIZES = 8  # fixed: cache policy, RoPE tables kept (one per patch grid; video at one size always hits)
_SEEN = 64  # fixed: shapes remembered for the second-call rule


class Kernels(Runner):
    """fastbb + dpt_fused + vit_gemm: fp16 weights / activations, fused-epilogue GEMMs, packed qkv, flash attention.

    The block GEMMs are fp16-accumulate GEMMs with their epilogues fused: qkv + bias + RoPE (`vit_gemm`: q / k of the
    patch tokens rotated, q also takes the softmax scale 2^-3, so the attention runs with scale 1), projection + bias
    with LayerScale and the residual, up + bias + GELU, down + bias with LayerScale and the residual added in place
    (ViT-H+: one gate / up GEMM whose epilogue writes the SwiGLU product (`vit_gemm`); `DEEP_K` down GEMMs: cuBLAS +
    `addcmul_`). The patch embedding is a GEMM on the unfolded patches.
    LayerNorm uses the same fp16 arithmetic across a token grid, with a single-read kernel on measured targets.
    Stream scale 8 for ViT-B / L / H+. Outputs float32.

    Small calls (`_GRAPH_WORK`) replay a CUDA graph per input shape and layer set, captured on the shape's second
    call (outputs up to `_GRAPH_BYTES / _GRAPHS`); the model keeps up to `_GRAPHS` of them (see `_GRAPH_STALE`) until
    `release_graphs()` or until it is deleted. `GraphCache` orders calls from several threads or
    streams, so they never read each other's buffers.
    """

    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the fp16 network on the device and pack qkv."""
        super().__init__(ctx)
        arch = ctx.params.arch
        cfg = CONFIGS[arch]
        if cfg.hidden_size // cfg.num_heads != HEAD_DIM:
            msg = f"fastbb flash attention needs head_dim {HEAD_DIM}"
            raise BackendUnavailableError(msg)  # mode="auto" falls back to portable
        s = _stream_scale(arch)
        sd = _state(ctx)
        self.scales = [  # LayerScale in fp32 (the GEMM epilogue's scale), folded as `DINOv3ViT.load` folds it
            (
                sd[f"layer.{i}.layer_scale1.lambda1"].to(ctx.device).float() / s,
                sd[f"layer.{i}.layer_scale2.lambda1"].to(ctx.device).float() / s,
            )
            for i in range(cfg.num_layers)
        ]
        self.net = _network(ctx, s, torch.float16, sd, epilogues=True)  # built in fp16: no float32 copy
        self.cfg, self.attn = cfg, Flash64(_KERNELS_ATTN[arch])
        self.kernels = load_kernels(ctx.device)
        self.k = DptFused(ctx.device)
        self.vit = vit_gemm.load(ctx.device)
        self._rope: dict[tuple[int, int], torch.Tensor] = {}
        self._layers: tuple[int, ...] = ()  # the layer set of the call in flight (set under `_lock`)
        self._cache = GraphCache(self._graph_forward, graphs=_GRAPHS, stale=_GRAPH_STALE, seen=_SEEN)
        self._lock = threading.Lock()
        _init(self, arch)

    def _rope_table(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """fp32 `[h * w, 2, 32]`: cos | sin of the first half (the second half repeats it), as `vit_gemm` reads it."""
        if (h, w) not in self._rope:
            if len(self._rope) >= _ROPE_SIZES:
                del self._rope[next(iter(self._rope))]
            cos, sin = rope_table(h, w, HEAD_DIM, self.cfg.rope_theta, device, self.net.periods)
            self._rope[h, w] = torch.stack((cos[:, : HEAD_DIM // 2], sin[:, : HEAD_DIM // 2]), 1).contiguous()
        return self._rope[h, w]

    def _block(self, blk: _Layer, x: torch.Tensor, i: int, cs: torch.Tensor, norm: torch_ln.GridNorm) -> torch.Tensor:
        """`x` is read, not written (a kept hidden state); the MLP residual is added in place on the new stream."""
        b, n, _ = x.shape
        k, a, m = self.k, blk.attention, blk.mlp
        s1, s2 = self.scales[i]
        w, bias = cast("torch.Tensor", a.qkv_rope_weight), cast("torch.Tensor", a.qkv_rope_bias)
        rope = (cs, n, n - cs.shape[0], HEAD_DIM**-0.5)
        qkv = self.vit.gemm(norm(blk.norm1, x), w, bias, rope=rope).view(b, n, 3, self.cfg.num_heads, HEAD_DIM)
        o = _flash(qkv, 1.0, self.attn)
        x = k.gemm(o, a.o_proj.weight, a.o_proj.bias, scale=s1, res=x)
        del qkv, o  # release attention buffers before the larger MLP allocations
        y = norm(blk.norm2, x)
        if self.cfg.gated:  # SwiGLU (ViT-H+): one gate / up GEMM writes silu(gate) * up
            w, bias = cast("torch.Tensor", m.gate_up_swiglu_weight), cast("torch.Tensor", m.gate_up_swiglu_bias)
            out = None
            if b * n < _SWIGLU_TOKENS:  # short sequences: the down GEMM's operand keeps the packed row stride
                out = y.new_empty((b, n, w.shape[0]))[..., : w.shape[0] // 2]
            hid = self.vit.gemm(y, w, bias, swiglu=True, out=out)
        else:
            hid = k.gemm(y, m.up_proj.weight, m.up_proj.bias, act=k.gelu)
        if m.down_proj.in_features >= DEEP_K:
            return x.addcmul_(m.down_proj(hid), blk.layer_scale2.lambda1)
        return k.gemm(hid, m.down_proj.weight, m.down_proj.bias, scale=s2, res=x, out=x)

    def _tokens(self, image: torch.Tensor) -> torch.Tensor:
        """`net.tokens` with the patch convolution (kernel == stride) as one GEMM on the unfolded fp16 patches."""
        e = self.net.embeddings
        b = image.shape[0]
        cols = patch_rows(image, PATCH)
        conv = e.patch_embeddings
        w = conv.weight.view(conv.weight.shape[0], -1)
        p = self.k.gemm(cols, w, conv.bias, acc32=True)  # fp32 sums: the stream starts exact
        return torch.cat([e.cls_token.expand(b, -1, -1), e.register_tokens.expand(b, -1, -1), p], 1)

    def _forward(
        self, image: torch.Tensor, layers: tuple[int, ...], cs: torch.Tensor | None = None
    ) -> list[torch.Tensor]:
        """fp16 `[last_hidden_state, *hidden states at layers]` (hidden states still divided by the stream scale)."""
        net = self.net
        if cs is None:
            cs = self._rope_table(image.shape[-2] // PATCH, image.shape[-1] // PATCH, image.device)
        t = self._tokens(image)
        # Token and residual outputs are dense. Both the upload arena and streamed blocks align every weight.
        norm = torch_ln.dense_grid_forward(net.norm, t)
        hs = [t] if 0 in layers else []
        for i, blk in enumerate(net.layer):
            t = blk(t, self._block, i, cs, norm)
            if i + 1 in layers:
                hs.append(t)
        return [norm(net.norm, t), *hs]

    def release_graphs(self) -> None:
        """Drop every CUDA graph and free its memory pool on the device (`torch.cuda.empty_cache`)."""
        self._cache.release()

    def _graph_forward(self, image: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        cs = self._rope_table(image.shape[-2] // PATCH, image.shape[-1] // PATCH, image.device)
        # The raw RoPE kernel captures this address. Keep the actual table alive even when the FIFO evicts it.
        return self._forward(image, self._layers, cs), cs

    def _graph_float(self, captured: tuple[list[torch.Tensor], torch.Tensor]) -> dict[str, torch.Tensor]:
        return self._float(captured[0])

    def _float(self, outs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Copy the graph or eager outputs directly into their final FP32 tensors."""
        last = outs[0].float()
        hs = None
        if len(outs) > 1:
            hs = last.new_empty((last.shape[0], len(outs) - 1, *last.shape[1:]))
            for i, t in enumerate(outs[1:]):
                hs[:, i].copy_(t).mul_(self.net.stream_scale)
        return _outputs(last, hs)

    def _eager(self, image: torch.Tensor, layers: tuple[int, ...]) -> list[torch.Tensor]:
        """`_forward` on the capture stream: no extra cuBLAS workspace (32 MB) on the caller's stream."""
        cur = torch.cuda.current_stream(image.device)
        side = capture_stream(image.device)
        with CAPTURE_LOCK, torch.cuda.stream(side):
            side.wait_stream(cur)
            outs = self._forward(image, layers)
        cur.wait_stream(side)
        for o in outs:
            o.record_stream(cur)  # freed after the caller's copy-out
        return outs

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Features of a resized, normalised batch."""
        b, _, h, w = image.shape
        work = b * (1 + REGISTERS + (h // PATCH) * (w // PATCH)) * self.cfg.hidden_size
        with torch.autocast("cuda", enabled=False), _fp16_accumulate():
            if (
                not self.ctx.params.stream
                and work <= _GRAPH_WORK
                and (1 + len(layers)) * work * 2 * _GRAPHS <= _GRAPH_BYTES
            ):
                with self._lock:  # `_layers` is the argument of the graph forward
                    self._layers = layers
                    outs = self._cache.run((tuple(image.shape), layers), image, post=self._graph_float)
                if outs is None:  # first call of the shape / cache busy / capture failed
                    outs = self._float(self._eager(image, layers))
            else:
                outs = self._float(self._forward(image, layers))
            return outs


RUNNERS = {"portable": Portable, "kernels": Kernels}
