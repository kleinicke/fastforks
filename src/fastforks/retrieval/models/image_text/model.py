"""CLIP and SigLIP 2 runners: the transformers `CLIPModel` / `SiglipModel` towers, image and text in one space.

As the Hugging Face processors + models (transformers 5.19), on `[B, 3, H, W]` float images:

- CLIP image: uint8 pixels, shortest side to 224 (bicubic, antialiased; the long side by truncation), centre crop
  224 x 224, `/ 255`, CLIP mean / std; descriptor = the projected pooled cls token, L2-normalised
- SigLIP 2 image: the whole image to 256 x 256 (bilinear, antialiased; the aspect ratio is not kept), `/ 255`,
  `(x - 0.5) / 0.5`; descriptor = the attention-pooled embedding, L2-normalised
- CLIP text: byte-level BPE (`fastforks.shared.clip_tokenizer`, the checkpoint's vocabulary), `[sot, ..., eot]` of at
  most 77 tokens (padded only to the longest text of a batch: the tower is causal), the embedding at the end token,
  projected, L2-normalised
- SigLIP 2 text: the Gemma SentencePiece tokenizer (the checkpoint's `tokenizer.json`, run by the `tokenizers`
  library) on the lower-cased text, end token 1, padded with 0 to 64 tokens (the checkpoint is trained on padded
  text, there is no attention mask), the embedding of the last position, L2-normalised

`scale` and `bias` are the checkpoint's `logit_scale.exp()` and `logit_bias`.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.preprocess import resize_levels
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor, to_device
from fastforks.retrieval._runner import Forward, Runner, scale
from fastforks.shared.cuda_graphs import GraphCache, graph_replay_allowed
from fastforks.shared.seginfer import pretrained
from fastforks.shared.text_cache import TextCache

from .common import TEXT_BATCH, Params, Texts, crop_start

if TYPE_CHECKING:
    from fastforks.retrieval._runner import Context

_TEXT_LENGTHS = (16, 32)  # fixed: token widths a text batch is padded to for graph replay (then the context)
_MAX_CACHED_VALUES = 1 << 25  # fixed: largest text matrix kept for the next call (128 MB: 65 536 labels x 512)


def _tensor(x: Any) -> torch.Tensor:  # noqa: ANN401 - a tensor or a transformers output holding the pooled features
    return x if isinstance(x, torch.Tensor) else x.pooler_output


class Portable(Texts, Runner):
    """transformers' network in the compute dtype (SDPA attention)."""

    uint8_input = True
    Params = Params
    dtypes = ("float32", "float16")
    batch = None
    text = True
    compiled_methods = ("__call__", "_text_features")

    def __init__(self, ctx: Context) -> None:
        """Build the network from the pinned config and weights, and the tokenizer from the vocabulary files."""
        super().__init__(ctx)
        if ctx.params.open_clip:
            from .openclip import build  # noqa: PLC0415

            net = build(ctx)
        else:
            net = pretrained(ctx, config=0, weights=1)
        self._tokenizer()
        self.net: Any = net
        if self.sigmoid:  # half of the weights: 256 000 words, of which a batch of texts reads a few hundred
            words = self.net.text_model.embeddings.token_embedding
            self.words = words.weight.detach().to(ctx.torch_dtype)  # stays in host memory
            words.weight = None
        self.net.to(ctx.device, ctx.torch_dtype)
        self._text_cache = TextCache[tuple[str, ...], torch.Tensor](ctx.device, size=4)
        self._long_text_cache = TextCache[tuple[str, ...], torch.Tensor](ctx.device, size=1)  # over TEXT_BATCH texts
        self.scale = float(self.net.logit_scale.exp())
        self.bias = float(self.net.logit_bias) if self.sigmoid else 0.0

    def pixels(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` in [0, 1] -> the normalised network input `[B, 3, size, size]` (module docstring)."""
        s = self.ctx.params.size
        h, w = image.shape[-2:]
        if self.sigmoid:
            size = (s, s)
        else:
            short = min(h, w)
            size = (max(s, int(s * h / short)), max(s, int(s * w / short)))
        x = resize_levels(image, size, cubic=not self.sigmoid)
        if not self.sigmoid:  # centre crop
            top, left = (crop_start(side - s, open_clip=self.ctx.params.open_clip) for side in size)
            x = x[..., top : top + s, left : left + s]
        return scale(x / 255, self.ctx.io)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        x = self.pixels(image).to(self.ctx.torch_dtype)
        return F.normalize(_tensor(self.net.get_image_features(pixel_values=x)).float(), dim=-1)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        return {"descriptor": self._features(image)}

    def tokens(self, texts: list[str]) -> torch.Tensor:
        """Token ids `[N, L]` int64 on the device (module docstring).

        SigLIP 2 pads every text to the context. CLIP's text tower is causal, so the end-token embedding does not depend
        on what follows it: the batch is padded only to its longest text (the same embeddings, far fewer tokens).
        """
        return device_tensor(self.rows(texts), device=self.ctx.device)

    def _text_inputs(self, texts: list[str]) -> torch.Tensor:
        """The text tower's input: `tokens` for CLIP, their embeddings `[N, L, C]` for SigLIP 2."""
        if not self.sigmoid:
            return self.tokens(texts)
        ids, index = np.unique(self.rows(texts), return_inverse=True)
        words = to_device(self.words[torch.from_numpy(ids)], self.ctx.device)
        return F.embedding(device_tensor(index.reshape(len(texts), -1), device=self.ctx.device), words)

    def _text_features(self, x: torch.Tensor) -> torch.Tensor:
        """Unit embeddings of a batch of `_text_inputs`."""
        if self.sigmoid:  # transformers' `SiglipTextModel.forward` after the token table
            net = self.net.text_model
            h = net.encoder(inputs_embeds=net.embeddings(inputs_embeds=x)).last_hidden_state
            out = net.head(net.final_layer_norm(h)[:, -1])
        else:
            out = _tensor(self.net.get_text_features(input_ids=x))
        return F.normalize(out.float(), dim=-1)

    @host  # tokenizer and a loop over text batches; the network call `_text_features` is compiled
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Unit text embeddings `[N, dim]` float32 of `texts`."""
        key = tuple(texts)
        if len(key) * self.ctx.params.dim > _MAX_CACHED_VALUES:
            return self._encode_texts(key)
        cache = self._text_cache if len(key) <= TEXT_BATCH else self._long_text_cache
        return cache.get(key, self._encode_texts).clone()  # callers may mutate the result

    def _encode_texts(self, texts: tuple[str, ...]) -> torch.Tensor:
        groups = (list(texts[i : i + TEXT_BATCH]) for i in range(0, len(texts), TEXT_BATCH))
        return torch.cat([self._text_features(self._text_inputs(group)) for group in groups])

    def module(self) -> torch.nn.Module:
        """The image tower with its pre-processing: `[B, 3, H, W]` in `[0, 1]` -> descriptors `[B, dim]`."""
        return Forward(self.net, lambda _net, image: self._features(image))


_QUICK_GELU = 1.702  # fixed: CLIP's quick_gelu, y * sigmoid(1.702 y) = silu(1.702 y) / 1.702


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _layer(lay: Any, hidden_states: torch.Tensor, *_: Any, **__: Any) -> torch.Tensor:  # noqa: ANN401 - a transformers encoder layer; its mask (None) and kwargs
    """The encoder layer's forward with fused GEMMs (the vision tower has no attention mask)."""
    from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    a, m = lay.self_attn, lay.mlp
    x = hidden_states
    b, n, c = x.shape
    h = a.num_heads
    q, k, v = lin(lay.layer_norm1(x), lay.ff_qkv, lay.ff_bqkv).view(b, n, 3, h, c // h).permute(2, 0, 3, 1, 4)
    o = F.scaled_dot_product_attention(q, k, v, scale=a.scale).transpose(1, 2).reshape(b, n, c)
    x = lin(o, lay.ff_o, a.out_proj.bias, res=x)
    y = lin(lay.layer_norm2(x), lay.ff_1, lay.ff_b1, act=lay.ff_act)
    return lin(y, lay.ff_2, m.fc2.bias, res=x)


class Kernels(Portable):
    """fp16: the image tower's encoder layers with fused GEMM epilogues (`fvm_conv`), replayed from a CUDA graph.

    Each vision encoder layer runs one qkv GEMM, SDPA, and `_optimize.conv_ops.lin` GEMMs with bias / activation
    (CLIP's QuickGELU via rescaled SiLU, BioCLIP's GELU, SigLIP's tanh GELU) / residual epilogues;
    the embeddings, the pooling and the projection are transformers' modules. The image tower
    after the resize runs from one CUDA graph per batch size (captured on its second call). The text tower is the
    portable one.
    """

    def __init__(self, ctx: Context) -> None:
        """The portable network with the fused filters attached to the vision layers; the graph cache."""
        from fastforks._optimize.conv_ops import GELU, GELU_TANH, SILU  # noqa: PLC0415 - kernels mode only

        super().__init__(ctx)
        vcfg = self.net.config.vision_config
        act = {"quick_gelu": SILU, "gelu": GELU, "gelu_pytorch_tanh": GELU_TANH}[vcfg.hidden_act]
        for lay in self.net.vision_model.encoder.layers:
            a, m = lay.self_attn, lay.mlp
            with torch.no_grad():
                wqkv = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight])
                bqkv = torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]).half()
                f = _QUICK_GELU if act == SILU else 1.0
                bufs = {"ff_qkv": _w4(wqkv), "ff_bqkv": bqkv, "ff_o": _w4(a.out_proj.weight)}
                bufs |= {"ff_1": _w4(m.fc1.weight.float() * f), "ff_b1": (m.fc1.bias.float() * f).half()}
                bufs["ff_2"] = _w4(m.fc2.weight.float() / f)
            for k, v in bufs.items():
                lay.register_buffer(k, v, persistent=False)
            del a.q_proj, a.k_proj, a.v_proj  # the fused filters replace them (one copy of the weights)
            for mod, name in ((a.out_proj, "weight"), (m.fc1, "weight"), (m.fc1, "bias"), (m.fc2, "weight")):
                mod.register_parameter(name, None)
            lay.ff_act = act
            override(lay, _layer)
        self.graphs = GraphCache(self._descriptor, graphs=2, capture_warmup=sys.platform != "linux")
        self.text_graphs = GraphCache(super()._text_features, graphs=3, capture_warmup=sys.platform != "linux")

    def _descriptor(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised fp16 network input -> unit descriptors `[B, dim]` float32."""
        return F.normalize(_tensor(self.net.get_image_features(pixel_values=x)).float(), dim=-1)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        x = self.pixels(image).to(self.ctx.torch_dtype)
        out = self.graphs.run((x.device, x.shape[0]), x) if x.is_cuda else None
        return self._descriptor(x) if out is None else out

    def _text_features(self, x: torch.Tensor) -> torch.Tensor:
        """The text tower from one CUDA graph per batch size (eager without one).

        The texts are padded to the next of `_TEXT_LENGTHS` (the context at most); the tower is causal, so the end-token
        embedding of each text is the same.
        """
        n, length = x.shape[:2]
        if not x.is_cuda or length > self.ctx.params.context:
            return super()._text_features(x)
        width = next(w for w in (*_TEXT_LENGTHS, self.ctx.params.context) if w >= length)
        if width > length:  # token ids: SigLIP 2's texts have the context's length
            x = F.pad(x, (0, width - length))  # eager and replay run the same shapes (the same bits)
        out = self.text_graphs.run((x.device, n, width), x) if graph_replay_allowed() else None
        return super()._text_features(x) if out is None else out

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self.graphs.release()
        self.text_graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: the kernels are not PyTorch operations.

        Raises:
            NotImplementedError: Always (export `mode="portable"`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)


RUNNERS = {"portable": Portable, "kernels": Kernels}  # Apple MLX: `mlx.py`


class _Graph(Portable):
    """The image tower behind one tensor method (the exported-graph port runs it on MLX; the text tower stays torch)."""

    def _descriptor(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(_tensor(self.net.get_image_features(pixel_values=x)).float(), dim=-1)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        return self._descriptor(self.pixels(image).to(self.ctx.torch_dtype))


def __getattr__(name: str) -> object:
    """`GRAPH_RUNNERS` (FASTFORKS_MLX_GRAPH=1, tools/mlx_core_ab.py): the exported-graph port of the image tower.

    Built on demand: `mlx_wrap` imports torch, which an MLX run does not need (the retrieval API does, however).
    """
    if name == "GRAPH_RUNNERS":
        from fastforks.shared import mlx_wrap  # noqa: PLC0415

        return {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("_descriptor",))}
    raise AttributeError(name)
