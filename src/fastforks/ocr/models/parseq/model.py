"""PARSeq runners: checkpoint -> network and the portable recogniser.

Inference as upstream `read.py` (`strhub`, `SceneTextDataModule.get_transform`): the whole image resized to
`32 x 128` (Pillow bicubic, bit-exact: `fastforks.shared.pil_resize`), `/ 255`, `(x - 0.5) / 0.5`, greedy
autoregressive decoding with one refinement pass, softmax, the text up to the first end token.
The 94-character charset: digits, Latin letters, ASCII punctuation (no space).

`portable`: the network in plain PyTorch, float32 or float16. On CUDA the second call of a batch size replays the
encoder and 26 autoregressive steps as a CUDA graph (`cuda_graphs`). The refinement uses the same context length as
eager early stopping. `module()` is the plain network and exports unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.runner import host
from fastforks._core.upload import device_tensor, to_host
from fastforks.ocr._runner import Forward, Runner, levels
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.pil_resize import pil_bicubic, pil_bicubic_cuda

from .lean import AddLN, LeanDecoding, fused_add_ln, torch_add_ln
from .net import IMAGE, PARSeq
from .params import CHARSET, Params

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.ocr._runner import Context


def to_input(image: torch.Tensor, *, fused: bool = False) -> torch.Tensor:
    """`[B, 3, H, W]` RGB uint8 (or float in [0, 1]) -> the network input `[B, 3, 32, 128]` float32 in `[-1, 1]`."""
    x = levels(image).flip(1) if image.dtype != torch.uint8 else image
    resize = pil_bicubic_cuda if fused else pil_bicubic
    x = resize(x, IMAGE) if tuple(x.shape[-2:]) != IMAGE else x.float()
    return x.div_(255).sub_(0.5).div_(0.5)


class Portable(Runner):
    """PARSeq in plain PyTorch, float32 or float16."""

    fused_resize = False
    images = 16  # fixed: crops per network call (memory bound)
    Params = Params
    dtypes = ("float32", "float16")
    compiled_methods = ("_logits",)

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        p = ctx.params
        self.dtype = ctx.torch_dtype
        net = PARSeq(p.dim, p.enc_heads, p.dec_heads)
        net.load_state_dict(ctx.state_dict())
        self.net = net.eval().to(ctx.device, self.dtype)
        graphed = p.cuda_graphs and ctx.device.type == "cuda"
        # CUDA: decoding with precomputed position / token tables (`lean`, same math, fewer launches)
        self._lean = LeanDecoding(self.net, self._add_ln()) if ctx.device.type == "cuda" and LEAN else None
        self._graphs = GraphCache(self._graph_ar, graphs=2) if graphed else None
        # the refinement: one graph per context length (the length follows the text, so a few lengths repeat)
        self._refine_graphs = GraphCache(self._refine_float, graphs=12) if graphed else None

    def _add_ln(self) -> AddLN:
        return torch_add_ln

    def _refine_float(
        self, context: torch.Tensor, memory: torch.Tensor, queries: torch.Tensor, cloze: torch.Tensor
    ) -> torch.Tensor:
        return self.net._refine(context, memory, queries, cloze).float()  # noqa: SLF001 - PARSeq split path

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
        """All 26 decoding steps, float32 logits, for the MLX port."""
        return self.net(x, stop=False).float()

    def _graph_ar(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the AR loop and save the original batch-wide early-stop length for refinement."""
        if self._lean is not None:
            memory, tgt, _ = self._lean(x, stop=False)
            queries = self.net.pos_queries[:, : tgt.shape[1]].expand(x.shape[0], -1, -1)
            cloze = self._lean.cloze
        else:
            memory, queries, mask, tgt, _ = self.net._autoregressive(x, stop=False)  # noqa: SLF001 - PARSeq split path
            cloze = self.net._cloze_mask(mask)  # noqa: SLF001
        first = (tgt == self.net.eos).int().argmax(-1)
        # Index zero is BOS, so argmax returns zero only if this item has no EOS in the saved targets.
        stop = torch.where(first > 0, first, tgt.shape[1]).amax()
        return memory, queries, cloze, tgt, stop

    def _refine_graph(
        self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Borrow the saved tensors within the graph lock and return freshly allocated logits."""
        memory, queries, cloze, tgt, stop = state
        context = tgt[:, : int(stop)].contiguous()
        if self._refine_graphs is not None:
            key = (context.device, context.dtype, tuple(context.shape), memory.dtype, tuple(memory.shape))
            out = self._refine_graphs.run(key, context, memory, queries, cloze)
            if out is not None:
                return out
        return self._refine_float(context, memory, queries, cloze)

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        if self._graphs is not None:
            self._graphs.release()
        if self._refine_graphs is not None:
            self._refine_graphs.release()

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        """float32 logits `[B, 26, 95]` of network inputs `[B, 3, 32, 128]` (`to_input`)."""
        x = x.to(self.dtype)
        if self._graphs is not None:
            out = self._graphs.run((x.device, x.dtype, tuple(x.shape)), x, post=self._refine_graph)
            if out is not None:
                return out
        return (self._lean.forward(x) if self._lean is not None else self.net(x)).float()

    @host
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor | list[str]]:
        """The text of a `[1, 3, H, W]` RGB crop (one line), as one quad over the whole image."""
        return self.read_batch([image])[0]

    @host
    def read_batch(self, images: Sequence[torch.Tensor]) -> list[dict[str, torch.Tensor | list[str]]]:
        """`__call__` of every crop, in one network call."""
        x = torch.cat([to_input(image, fused=self.fused_resize) for image in images])
        p, ids = (t.numpy() for t in to_host(*self._logits(x).softmax(-1).max(-1)))
        texts, scores = [], []
        for row, prob in zip(ids.tolist(), p, strict=True):
            end = row.index(0) if 0 in row else len(row)  # the text stops at the first end token
            texts.append("".join(CHARSET[i - 1] for i in row[:end]))
            scores.append(prob[: end + 1].mean())  # the characters and the end token, as upstream's `Tokenizer._filter`
        corners = [[[[0, 0], [w, 0], [w, h], [0, h]]] for h, w in (image.shape[-2:] for image in images)]
        boxes = device_tensor(corners, dtype=torch.float32, device=x.device)
        score = device_tensor([[float(s)] for s in scores], dtype=torch.float32, device=x.device)
        return [{"boxes": b, "texts": [t], "scores": s} for b, t, s in zip(boxes, texts, score, strict=True)]

    def module(self) -> torch.nn.Module:
        """The network with its normalisation: `[B, 3, 32, 128]` RGB in `[0, 1]` -> logits `[B, 26, 95]`."""

        def forward(net: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
            return net((image * 2 - 1).to(self.dtype), stop=False).float()

        return Forward(self.net, forward)


class Kernels(Portable):
    """Fixed-point CUDA resampling; the residual add + LayerNorm pairs of the CUDA decoding on `torch_ln` (fp16)."""

    fused_resize = True
    module = Runner.module

    def _add_ln(self) -> AddLN:
        return fused_add_ln if self.dtype == torch.float16 else torch_add_ln


class _Decoding(Portable):
    """The full 26-step decoding as one graph (no data-dependent early exit), for the MLX port."""

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        return self._decode(x.to(self.dtype))


LEAN = True  # fixed: A/B switch, CUDA decoding on `lean.LeanDecoding`
RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Decoding, attrs=(), methods=("_decode",))}
