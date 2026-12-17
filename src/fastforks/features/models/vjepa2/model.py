"""V-JEPA 2 runner: the encoder of Hugging Face `VJEPA2Model` (facebook/vjepa2-*, `skip_predictor`) in plain PyTorch.

Conv3d patch embedding (kernel = stride (2, 16, 16), written as one GEMM), 24 / 40 pre-norm blocks (LayerNorm eps 1e-6,
multi-head attention with 3D rotary position embedding on q and k, GELU MLP, no LayerScale), a final LayerNorm. There is
no cls token and no absolute position embedding. The rotary ids come from the actual `(t, h, w)` token grid (HF fixes
them to the square `crop_size / 16` grid; identical at the native size), so the network runs at any clip size.

Outputs follow the other features families: `hidden_states[0]` = the patch embedding, `hidden_states[i]` = output of
block i (no norm), `last_hidden_state` = the final LayerNorm. HF defines no pooler; `pooler_output` is the mean of the
normalised tokens. An image call is repeated to one tubelet (2 frames), as HF does for a single frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks.features._runner import Forward, Runner
from fastforks.kernels import vjepa2_ops
from fastforks.kernels.dpt_fused import ACT_GELU, DptFused
from fastforks.kernels.fastbb import Flash64

from .params import Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

_PATCH, _TUBELET = 16, 2
_THETA = 10000.0  # fixed: RoPE base of the V-JEPA 2 encoder, same for every size
# fp16 q k^T and p v accumulators (`Flash64` widens them after an overflow). ViT-L, 64 frames at 256 px, RTX 5060 Ti,
# cuBLAS GEMMs: 216 ms ("hh") vs 272 ms ("ff"); error of the output vs float32 0.025 vs 0.021 (portable 0.021).
_FLASH = "hh"


class _Block(torch.nn.Module):
    def __init__(self, c: int, mlp: int) -> None:
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(c, eps=1e-6)
        self.qkv = torch.nn.Linear(c, 3 * c)
        self.proj = torch.nn.Linear(c, c)
        self.norm2 = torch.nn.LayerNorm(c, eps=1e-6)
        self.fc1 = torch.nn.Linear(c, mlp)
        self.fc2 = torch.nn.Linear(mlp, c)


class _Encoder(torch.nn.Module):
    def __init__(self, p: Params) -> None:
        super().__init__()
        self.patch = torch.nn.Linear(3 * _TUBELET * _PATCH * _PATCH, p.hidden)  # the Conv3d, flattened (c, t, y, x)
        self.blocks = torch.nn.ModuleList(_Block(p.hidden, p.mlp) for _ in range(p.depth))
        self.norm = torch.nn.LayerNorm(p.hidden, eps=1e-6)
        self.heads = p.heads


def _fuse(sd: dict[str, torch.Tensor], depth: int) -> dict[str, torch.Tensor]:
    """HF `encoder.*` keys -> the `_Encoder` keys (q, k, v fused; the predictor is dropped)."""
    g = "encoder."
    out = {
        "patch.weight": sd[f"{g}embeddings.patch_embeddings.proj.weight"].flatten(1),
        "patch.bias": sd[f"{g}embeddings.patch_embeddings.proj.bias"],
        "norm.weight": sd[f"{g}layernorm.weight"],
        "norm.bias": sd[f"{g}layernorm.bias"],
    }
    for i in range(depth):
        s, d = f"{g}layer.{i}.", f"blocks.{i}."
        for k in ("weight", "bias"):
            out[f"{d}qkv.{k}"] = torch.cat([sd[f"{s}attention.{n}.{k}"] for n in ("query", "key", "value")])
            out[f"{d}proj.{k}"] = sd[f"{s}attention.proj.{k}"]
            for a, b in (("norm1", "norm1"), ("norm2", "norm2"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                out[f"{d}{a}.{k}"] = sd[f"{s}{b}.{k}"]
    return out


def _rope(gt: int, gh: int, gw: int, dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """`cos`, `sin` `[N, dim]` (fp32) of the 3D rotary embedding for a `gt x gh x gw` token grid (HF layout).

    The first three `2 * ((dim // 3) // 2)` channels hold frame, row and column; the rest is not rotated. Each part
    repeats its frequencies as a block (`repeat(1, 1, 1, 2)` in HF), not interleaved.
    """
    d = 2 * ((dim // 3) // 2)
    omega = 1.0 / _THETA ** (torch.arange(d // 2, dtype=torch.float32, device=device) / (d / 2.0))
    ids = torch.cartesian_prod(*(torch.arange(n, device=device, dtype=torch.float32) for n in (gt, gh, gw)))
    freq = ids.unsqueeze(-1) * omega  # [N, 3, d / 2]
    cos = freq.cos().repeat(1, 1, 2).flatten(1)
    sin = freq.sin().repeat(1, 1, 2).flatten(1)
    pad = dim - 3 * d
    return (
        torch.cat([cos, cos.new_ones(len(cos), pad)], 1),
        torch.cat([sin, sin.new_zeros(len(sin), pad)], 1),
    )


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = torch.stack((-x[..., 1::2], x[..., 0::2]), -1).flatten(-2)
    return x * cos + r * sin


def _block(b: _Block, x: torch.Tensor, heads: int, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    n, c = x.shape[1], x.shape[2]
    qkv = F.linear(F.layer_norm(x, (c,), b.norm1.weight, b.norm1.bias, 1e-6), b.qkv.weight, b.qkv.bias)
    q, k, v = qkv.view(x.shape[0], n, 3, heads, c // heads).permute(2, 0, 3, 1, 4)
    o = F.scaled_dot_product_attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v)
    x = x + F.linear(o.transpose(1, 2).reshape(x.shape[0], n, c), b.proj.weight, b.proj.bias)
    y = F.layer_norm(x, (c,), b.norm2.weight, b.norm2.bias, 1e-6)
    return x + F.linear(F.gelu(F.linear(y, b.fc1.weight, b.fc1.bias)), b.fc2.weight, b.fc2.bias)


class Portable(Runner):
    """Plain PyTorch, SDPA attention: float32 or fp16 weights / activations (fp32 rotary tables)."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    video = True
    tubelet = _TUBELET
    num_prefix_tokens = 0

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the encoder weights."""
        super().__init__(ctx)
        p = ctx.params
        with ctx.checkpoint_build(checked=True) as apply_state:
            net = _Encoder(p)
            apply_state(net, _fuse(ctx.state_dict(), p.depth))
        self.half = ctx.dtype == "float16"
        self.net = (net.half() if self.half else net).to(ctx.device).eval()
        self.hidden_size, self.num_layers = p.hidden, p.depth

    def _run(self, x: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """`x` `[B, 3, h, w]` (repeated to one tubelet) or `[B, T, 3, h, w]` clips."""
        net = self.net
        if x.ndim == 4:  # noqa: PLR2004
            x = x.unsqueeze(1).expand(-1, _TUBELET, -1, -1, -1)
        b, t, _, h, w = x.shape
        gt, gh, gw = t // _TUBELET, h // _PATCH, w // _PATCH
        x = x.half() if self.half else x
        patches = (
            x.reshape(b, gt, _TUBELET, 3, gh, _PATCH, gw, _PATCH)
            .permute(0, 1, 4, 6, 3, 2, 5, 7)
            .reshape(b, gt * gh * gw, -1)
        )
        tok = net.patch(patches)
        cos, sin = _rope(gt, gh, gw, self.hidden_size // net.heads, tok.device)
        cos, sin = cos.to(tok.dtype), sin.to(tok.dtype)
        hs = tok.new_empty((b, len(layers), *tok.shape[1:]), dtype=torch.float32) if layers else None
        index = 0
        if hs is not None and 0 in layers:
            hs[:, index].copy_(tok)
            index += 1
        for i, blk in enumerate(net.blocks, 1):
            tok = self._block(blk, tok, cos, sin)  # ty: ignore[invalid-argument-type]
            if hs is not None and i in layers:
                hs[:, index].copy_(tok)
                index += 1
        last = net.norm(tok).float()
        out = {"last_hidden_state": last, "pooler_output": last.mean(1)}
        if hs is not None:
            out["hidden_states"] = hs
        return out

    def _block(self, b: _Block, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return _block(b, x, self.net.heads, cos, sin)

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Features of a resized, normalised image batch `[B, 3, h, w]` or clip batch `[B, T, 3, h, w]`."""
        return self._run(image, layers)

    def module(self) -> torch.nn.Module:
        """The network: normalised `[B, 3, h, w]` (one tubelet) or `[B, T, 3, h, w]` -> `last_hidden_state`."""
        return Forward(self.net, lambda _net, x: self._run(x, ())["last_hidden_state"])


class Kernels(Portable):
    """fp16: the RoPE of q and k as one kernel in place on the packed qkv, flash attention on its views, fused GEMMs.

    `vjepa2_ops.rope_qk` rotates q and k in the packed `[B, N, 3, heads, 64]` projection with the portable path's fp16
    roundings (bit-identical); `fastbb`'s `Flash64` (`_FLASH`) attends straight on the strided q / k / v views (no
    transposes). The GEMMs are `dpt_fused` fp32-accumulate GEMMs with their epilogues fused (qkv + bias, projection +
    bias + residual, fc1 + bias + erf GELU, fc2 + bias + residual in place). LayerNorm runs in PyTorch fp16.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the fp16 network and load the kernels.

        Raises:
            BackendUnavailableError: A head dimension the kernels do not implement (not 64).
        """
        super().__init__(ctx)
        if self.hidden_size // self.net.heads != vjepa2_ops.HEAD_DIM:
            msg = f"the V-JEPA 2 kernels need a head dimension of {vjepa2_ops.HEAD_DIM}"
            raise BackendUnavailableError(msg)
        self.ops = vjepa2_ops.load(ctx.device)
        self.attn = Flash64(_FLASH)
        self.k = DptFused(ctx.device)

    def _block(self, b: _Block, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """`x` is read, not written (a kept hidden state); the MLP residual is added in place on the new stream."""
        bs, n, c = x.shape
        h, k = self.net.heads, self.k
        y = F.layer_norm(x, (c,), b.norm1.weight, b.norm1.bias, 1e-6)
        qkv = k.gemm(y, b.qkv.weight, b.qkv.bias, acc32=True).view(bs, n, 3, h, c // h)
        del y
        vjepa2_ops.rope_qk_(self.ops, qkv, cos, sin)
        o = self.attn(*qkv.unbind(2), (c // h) ** -0.5).view(bs, n, c)
        del qkv
        x = k.gemm(o, b.proj.weight, b.proj.bias, res=x, acc32=True)
        del o
        y = F.layer_norm(x, (c,), b.norm2.weight, b.norm2.bias, 1e-6)
        hid = k.gemm(y, b.fc1.weight, b.fc1.bias, act=ACT_GELU, acc32=True)
        del y
        return k.gemm(hid, b.fc2.weight, b.fc2.bias, res=x, out=x, acc32=True)

    def module(self) -> torch.nn.Module:
        """No exportable module: the kernels are not PyTorch operations.

        Raises:
            NotImplementedError: Always (export `mode="portable"`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)


RUNNERS = {"portable": Portable, "kernels": Kernels}


def __getattr__(name: str) -> object:
    """`GRAPH_RUNNERS` (FASTFORKS_MLX_GRAPH=1, tools/mlx_core_ab.py): the exported-graph port the hand net replaced."""
    if name != "GRAPH_RUNNERS":
        raise AttributeError(name)
    from fastforks.shared import mlx_wrap  # noqa: PLC0415 - imports torch

    class _Graph(Portable):
        def _last(self, x: torch.Tensor) -> torch.Tensor:
            return self._run(x, ())["last_hidden_state"]

        def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:  # noqa: ARG002
            last = self._last(image).float()
            return {"last_hidden_state": last, "pooler_output": last.mean(1)}

    return {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("_last",))}
