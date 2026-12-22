"""One CUDA graph for a single BART decoder step, with Transformers still driving beam search.

The source of every beam is the same image and prompt. Refresh cross-attention keys and values
once per request. Reorder only the self-attention history, using device-side lengths so padding
does not participate in attention. No global Transformers dispatch or model config changes.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.nn.attention.varlen import varlen_attn
from transformers import DynamicCache, EncoderDecoderCache, StaticCache
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

from fastforks._core.patch import base_type, override
from fastforks.shared.cuda_graphs import GraphCache


class _History(StaticCache):
    """Fixed storage with a live prefix length for each beam."""

    starts: torch.Tensor
    offsets: torch.Tensor
    valid: torch.Tensor
    capacity: int


def _attention(module: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - Transformers callback
    state = kwargs.get("past_key_values")
    if not isinstance(state, EncoderDecoderCache) or not isinstance(state.self_attention_cache, _History):
        return base_type(module).forward(module, *args, **kwargs)
    x = args[0] if args else kwargs["hidden_states"]
    cache = state.self_attention_cache
    shape = (len(x), 1, module.num_heads, module.head_dim)
    q = module.q_proj(x).view(shape)
    k = module.k_proj(x).view(shape).transpose(1, 2)
    v = module.v_proj(x).view(shape).transpose(1, 2)
    k, v = cache.update(k, v, module.layer_idx)

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.transpose(1, 2).reshape(-1, module.num_heads, module.head_dim)

    out = varlen_attn(
        q[:, 0],
        flat(k),
        flat(v),
        cache.starts,
        cache.offsets,
        1,
        cache.capacity,
        seqused_k=cache.valid,
        scale=module.scaling,
    )
    return module.out_proj(cast("torch.Tensor", out).reshape(x.shape)), None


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
        override(self.decoder, _decoder)
        self.graph = GraphCache(self._tick, graphs=1, measure=False)  # the tokens of a text need the graph to stay
        self.key: tuple[int, int] | None = None
        self.cache: EncoderDecoderCache | None = None
        self.source: torch.Tensor | None = None
        self.positions: torch.Tensor | None = None

    def release(self) -> None:
        """Free graph-owned buffers and the persistent cross and self attention caches."""
        self.graph.release()
        self.cache = self.source = self.positions = self.key = None

    def _tick(self, ids: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        if self.cache is None or self.positions is None:
            msg = "Cannot capture before allocating the decoder cache"
            raise RuntimeError(msg)
        history: Any = self.cache.self_attention_cache
        pos = history.get_seq_length()
        history.valid = (self.positions[:1] + pos + 1).int().repeat(len(ids))
        if len(ids) > 1 and history.is_initialized:
            for layer in history.layers:
                for t in (layer.keys, layer.values):
                    t.copy_(t.index_select(0, order))
        mask = (self.positions <= pos).view(1, 1, 1, -1).expand(len(ids), -1, -1, -1)
        return self.decoder(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=self.cache,
            encoder_hidden_states=self.source,
            use_cache=True,
        ).last_hidden_state

    def _init(self, x: torch.Tensor) -> None:
        cap = self.config.max_position_embeddings
        history = _History(config=self.config, max_cache_len=cap)
        history.starts = torch.arange(len(x) + 1, device=x.device, dtype=torch.int32)
        history.offsets = history.starts * cap
        history.capacity = cap
        self.positions = torch.arange(cap, device=x.device)
        self.source = x.clone()
        self.cache = EncoderDecoderCache(history, DynamicCache(config=self.config))

    def prepare(self, encoded: torch.Tensor, beams: int) -> dict[str, object]:
        """Run the decoder start token, returning an empty dict for the ordinary generation path."""
        key = (beams, encoded.shape[1])
        if self.key is not None and self.key != key:
            self.release()
        if self.graph.defer_first_request(key):
            return {}
        x = encoded.expand(beams, -1, -1).contiguous()
        if self.key != key:
            self._init(x)
            self.key = key

        def reset(_inputs: tuple[torch.Tensor, ...]) -> None:
            # GraphCache has ordered the previous request, including on other CUDA streams.
            if self.cache is None:
                msg = "Decoder cache was released before replay"
                raise RuntimeError(msg)
            self.cache.self_attention_cache.reset()
            for i, layer in enumerate(self.decoder.layers):
                a = layer.encoder_attn
                prev: Any = self.cache.cross_attention_cache.layers[i]
                for proj, t in ((a.k_proj, prev.keys), (a.v_proj, prev.values)):
                    t.copy_(proj(x).view(beams, x.shape[1], a.num_heads, -1).transpose(1, 2))

        ids = torch.full((beams, 1), self.start, device=x.device, dtype=torch.long)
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
