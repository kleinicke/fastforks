"""One CUDA graph for a single BART decoder step, with Transformers still driving beam search.

The beams of a request attend as the queries of one batch: to the image and prompt they share, whose keys and values are
refreshed once per request, and to one history of all beams' tokens, where a mask names the tokens each beam descends
from. A step appends to the history and permutes that mask. The image and prompt are padded behind a second mask, so
that prompts of similar lengths share a graph. No global Transformers dispatch or model config changes.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from transformers import DynamicCache, EncoderDecoderCache, StaticCache
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

from fastforks._core.patch import base_type, override
from fastforks.shared.cuda_graphs import GraphCache

_PROMPT_STEP = 32  # fixed: the encoder's length is padded to a multiple of it; 577 are the image, few tasks take > 30


class BeamCache(EncoderDecoderCache):
    """Transformers' growing caches. All beams see one image: a reorder leaves its keys and values where they are."""

    def __init__(self, config: Any) -> None:  # noqa: ANN401 - Transformers config
        """No tokens yet."""
        super().__init__(DynamicCache(config=config), DynamicCache(config=config))

    def reorder_cache(self, beam_idx: Any) -> None:  # noqa: ANN401 - Transformers' `LongTensor`
        """Permute the beams' own tokens."""
        self.self_attention_cache.reorder_cache(beam_idx)


class _History(StaticCache):
    """The tokens of all beams, one after the other: `beams` per step."""

    beams: int

    def get_seq_length(self, layer_idx: int = 0) -> Any:  # noqa: ANN401 - a tensor, as in `StaticCache`
        """Return the number of steps."""
        return super().get_seq_length(layer_idx) // self.beams


class _Static(EncoderDecoderCache):
    """The history and the keys and values of the image and prompt, padded behind `prompt_mask`."""

    prompt_mask: torch.Tensor


def _heads(module: Any, t: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - Transformers module
    return t.reshape(1, -1, module.num_heads, module.head_dim).transpose(1, 2)


def _attention(module: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - Transformers callback
    state = kwargs.get("past_key_values")
    if not isinstance(state, _Static):
        return base_type(module).forward(module, *args, **kwargs)
    x = args[0] if args else kwargs["hidden_states"]
    if kwargs.get("key_value_states") is None:
        k, v = (_heads(module, proj(x)) for proj in (module.k_proj, module.v_proj))
        k, v = state.self_attention_cache.update(k, v, module.layer_idx)
        mask = kwargs["attention_mask"]
    else:
        source: Any = state.cross_attention_cache.layers[module.layer_idx]
        k, v, mask = source.keys, source.values, state.prompt_mask
    out = F.scaled_dot_product_attention(_heads(module, module.q_proj(x)), k, v, mask, scale=module.scaling)
    return module.out_proj(out.transpose(1, 2).reshape(x.shape)), None


class _Request(EncoderDecoderCache):
    """The generation loop owns this request's cursor and selected parent beams."""

    def __init__(self, step: DecoderGraph, first: torch.Tensor, order: torch.Tensor) -> None:
        super().__init__(DynamicCache(config=step.config), DynamicCache(config=step.config))
        self.step = step
        self.first = first
        self.order = order
        self.length = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:  # noqa: ARG002 - Cache API
        """Return the host cursor without a synchronization."""
        return self.length

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        """Apply the permutation inside the next replay."""
        self.order = beam_idx


def _decoder(module: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - Transformers callback
    state = kwargs.get("past_key_values")
    if not isinstance(state, _Request):
        return base_type(module).forward(module, *args, **kwargs)
    out = state.first if not state.length else state.step.run(kwargs["input_ids"], state.order)
    state.length += 1
    return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=out, past_key_values=state)


class DecoderGraph:
    """Bounded single-shape decoder. A first request and unsupported captures use native generation."""

    def __init__(self, net: Any) -> None:  # noqa: ANN401 - Transformers model
        """Install per-instance dispatch only for the two private cache types."""
        self.decoder = net.model.language_model.decoder
        self.config = net.config.text_config
        self.start = net.generation_config.decoder_start_token_id
        for layer in self.decoder.layers:
            override(layer.self_attn, _attention)
            override(layer.encoder_attn, _attention)
        override(self.decoder, _decoder)
        self.graph = GraphCache(self._tick, graphs=1, measure=False)  # the tokens of a text need the graph to stay
        self.key: tuple[int, int] | None = None
        self.cache: _Static | None = None
        self.mask: torch.Tensor | None = None

    def release(self) -> None:
        """Free graph-owned buffers and the persistent cross and self attention caches."""
        self.graph.release()
        self.cache = self.mask = self.key = None

    def _tick(self, ids: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        if self.cache is None or self.mask is None:
            msg = "Cannot capture before allocating the decoder cache"
            raise RuntimeError(msg)
        if len(ids) > 1:
            self.mask.copy_(self.mask.index_select(2, order))
        own = self.cache.get_seq_length() * len(ids) + torch.arange(len(ids), device=ids.device)
        self.mask[0, 0].scatter_(1, own[:, None], 0.0)
        return self.decoder(
            input_ids=ids,
            attention_mask=self.mask,
            past_key_values=self.cache,
            encoder_hidden_states=self.mask,  # only says that there is an encoder: its keys and values are cached
            use_cache=True,
        ).last_hidden_state

    def _cross(self, encoded: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        attns = [layer.encoder_attn for layer in self.decoder.layers]
        return [(_heads(a, a.k_proj(encoded)), _heads(a, a.v_proj(encoded))) for a in attns]

    def _init(self, encoded: torch.Tensor, beams: int) -> None:
        size = self.config.max_position_embeddings * beams
        history = _History(config=self.config, max_cache_len=size)
        history.beams = beams
        self.mask = encoded.new_empty(1, 1, beams, size)
        self.cache = _Static(history, DynamicCache(config=self.config))
        pad = -encoded.shape[1] % _PROMPT_STEP
        self.cache.prompt_mask = encoded.new_zeros(1, 1, beams, encoded.shape[1] + pad)
        for i, (k, v) in enumerate(self._cross(encoded)):
            self.cache.cross_attention_cache.update(F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad)), i)

    def prepare(self, encoded: torch.Tensor, beams: int) -> dict[str, object]:
        """Run the decoder start token, returning an empty dict for the ordinary generation path."""
        n = encoded.shape[1]
        key = (beams, -(-n // _PROMPT_STEP))
        if self.key is not None and self.key != key:
            self.release()
        if self.graph.defer_first_request(key):
            return {}
        if self.key != key:
            self._init(encoded, beams)
            self.key = key

        def reset(_inputs: tuple[torch.Tensor, ...]) -> None:
            # GraphCache has ordered the previous request, including on other CUDA streams.
            if self.cache is None or self.mask is None:
                msg = "Decoder cache was released before replay"
                raise RuntimeError(msg)
            self.cache.self_attention_cache.reset()
            self.mask.fill_(-torch.inf)
            self.cache.prompt_mask.fill_(-torch.inf)[..., :n] = 0.0
            layers: Any = self.cache.cross_attention_cache.layers
            for layer, (k, v) in zip(layers, self._cross(encoded), strict=True):
                layer.keys[:, :, :n].copy_(k)
                layer.values[:, :, :n].copy_(v)

        ids = torch.full((beams, 1), self.start, device=encoded.device, dtype=torch.long)
        order = ids.new_zeros(beams)
        first = self.graph.run(key, ids, order, before_replay=reset)
        if first is None:
            return {}
        return {"past_key_values": _Request(self, first, order)}

    def run(self, ids: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        """Advance one token inside the same locked request."""
        out = self.graph.run(self.key, ids, order) if self.key is not None else None
        if out is None:
            msg = "Florence-2 decoder graph lost during generation"
            raise RuntimeError(msg)
        return out
