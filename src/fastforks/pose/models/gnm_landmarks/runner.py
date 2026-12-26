"""What the runners of the GNM Prediction families share: building, accelerating and running the networks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.depth_anything_v2 import FastViT

from . import net, weights

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: ImageNet normalisation


def _encode(
    vit: Any,  # noqa: ANN401 - vendored DINOv2 module
    x: torch.Tensor,
) -> torch.Tensor:
    """The normed tokens `[B, 2 + N, D]` of the ViT, block by block with SDPA."""
    t = vit.prepare_tokens_with_masks(x)
    for b in vit.blocks:
        q, k, v = b.attn.qkv(b.norm1(t)).unflatten(-1, (3, b.attn.num_heads, -1)).permute(2, 0, 3, 1, 4)
        t = t + b.attn.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
        t = t + b.mlp.fc2(F.gelu(b.mlp.fc1(b.norm2(t)), approximate="tanh"))
    return vit.norm(t)


class Network:
    """The network of both runners: encoder and decoder from Google's file, in the runner's dtype."""

    ctx: Context

    def _build(self) -> None:
        ctx, p = self.ctx, self.ctx.params
        state = weights.read(ctx.weights()[0], p)
        with torch.device("meta"):
            encoder = net.vit(p.size) if p.encoder == "vitl" else net.ConvEncoder(p.dim)
            decoder = (net.LandmarkDecoder if p.head == "landmarks" else net.MeshDecoder)(p)
        what = f"{ctx.variant.ref} checkpoint"
        for module, prefix in ((encoder, "vit." if p.encoder == "vitl" else "encoder."), (decoder, "decoder.")):
            part = {k.removeprefix(prefix): state.pop(k) for k in list(state) if k.startswith(prefix)}
            load_strict(module, part, what, assign=True)
            module.eval().to(ctx.device, ctx.torch_dtype)
        self.encoder, self.decoder = encoder, decoder
        self.mean, self.std = (torch.tensor(v, device=ctx.device)[:, None, None] for v in (_MEAN, _STD))
        self.graphs: SmallShapeGraphs[torch.Tensor] | None = None
        self.fast: FastViT | None = None

    def _accelerate(self) -> None:
        """Kernels mode: flash attention and fused matrix products in the ViT; a CUDA graph per number of faces."""
        ctx, p = self.ctx, self.ctx.params
        if p.encoder == "vitl":
            from fastforks.kernels import dpt_fused  # noqa: PLC0415 - kernels only

            self.fast = FastViT(self.encoder, fused=dpt_fused.load(ctx.device))
        self.graphs = SmallShapeGraphs(self._network, pixels=4 * p.size**2, capture_warmup=True)

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The encoder and the decoder."""
        return (self.encoder, self.decoder)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        if self.graphs is not None:
            self.graphs.release()

    def _tokens(self, crops: torch.Tensor) -> torch.Tensor:
        x = ((crops - self.mean) / self.std).to(self.ctx.torch_dtype)
        if self.fast is not None:
            return self.fast.vit.norm(self.fast.run_blocks(self.fast.tokens(x), None))
        return _encode(self.encoder, x) if self.ctx.params.encoder == "vitl" else self.encoder(x)

    def _network(self, crops: torch.Tensor, *extra: torch.Tensor) -> torch.Tensor:
        """Crops in 0..1 (and the camera features) -> one float32 row per face."""
        raise NotImplementedError

    def _run(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self._network(*inputs) if self.graphs is None else self.graphs(*inputs)
