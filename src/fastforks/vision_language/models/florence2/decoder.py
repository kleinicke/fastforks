"""Florence-2's text decoder with beam search, a token of all beams per step, replayed from a CUDA graph.

A step does all that Transformers' `generate` does between two tokens (its BART layers, `_beam_search`, the forced first
and last token, no repeated three tokens), on the device: the host only reads whether the search has ended, a step
behind. Greedy search is the search with one beam. The beams of a request attend as the queries of one batch: to the
image and prompt they share, whose keys and values are computed once per request, and to one history of all beams'
tokens, where a mask names the tokens each beam descends from. The history grows in levels, as attention costs what
fits, not what is in it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from fastforks.shared.cuda_graphs import GraphCache

from .encoder import feed_forward, packed

if TYPE_CHECKING:
    from collections.abc import Callable

    from .encoder import Linear

_PROMPT_STEP = 32  # fixed: the encoder's length is padded to a multiple of it; 577 are the image, few tasks take > 30
_LEVELS = 128, 512  # tokens of a history; the next is all that the model allows
_NEVER = -1e9  # fixed: Transformers' score of a beam that is out


class _State(NamedTuple):
    """The buffers of a request that a step reads and writes; `size` tokens a beam."""

    history: torch.Tensor  # [layer, size * beams, key or value, head, channel], a step's beams next to each other
    seen: torch.Tensor  # [1, 1, beam, size * beams]: 0 at a beam's own tokens, else -inf
    prompt: torch.Tensor  # [layer, encoder tokens, key or value, head, channel]
    prompt_mask: torch.Tensor  # [1, 1, beams, encoder tokens]
    step: torch.Tensor  # [1]: tokens before the current one
    limit: torch.Tensor  # [1]: tokens of a finished text
    parents: torch.Tensor  # [beam]: the beam of the step before that each beam continues
    ids: torch.Tensor  # [2, beam, size + 1]: the running and the finished texts
    scores: torch.Tensor  # [2, beam]
    lengths: torch.Tensor  # [beam]: of the finished texts; 0: none yet
    hope: torch.Tensor  # [1]: whether a running beam may still beat a finished one

    @property
    def size(self) -> int:
        return self.ids.shape[2] - 1


def _reader(flag: torch.Tensor) -> Callable[[], bool]:
    """Reads `flag` as it is now, once the device gets there."""
    if not flag.is_cuda:
        return lambda: bool(flag)
    host, copied = flag.to("cpu", non_blocking=True), torch.cuda.Event()
    copied.record()

    def read() -> bool:
        copied.synchronize()
        return bool(host)

    return read


class Decoder:
    """Generates the text of one encoded prompt; a repeated number of beams and prompt length replays graphs."""

    def __init__(self, net: Any, config: Any, linear: Linear, *, graphs: bool) -> None:  # noqa: ANN401 - `net`'s BART
        """Pack the layers that read the same input; `config`: the checkpoint's `generation_config.json`."""
        self.net, self.words = net.decoder, net.shared.weight
        self.config, self.linear = config, linear
        self.most = self.net.embed_positions.weight.shape[0] - self.net.embed_positions.offset
        layers = self.net.layers
        self.own = [packed(m.q_proj, m.k_proj, m.v_proj) for m in (layer.self_attn for layer in layers)]
        self.cross = [packed(m.k_proj, m.v_proj) for m in (layer.encoder_attn for layer in layers)]
        # the tokens of a text need the graph to stay
        self.graph = GraphCache(self._step, graphs=len(_LEVELS) + 1, measure=False) if graphs else None
        self.key: tuple[int, int] | None = None
        self.states: dict[int, _State] = {}
        self.size = 0  # the state in use

    def release(self) -> None:
        """Free the graphs and the buffers."""
        if self.graph is not None:
            self.graph.release()
        self.states.clear()
        self.key = None

    def _state(self, size: int, beams: int, prompt: int, like: torch.Tensor) -> _State:
        """The buffers for texts of `size` tokens."""
        if size not in self.states:
            m = self.net.layers[0].self_attn
            heads, n = (2, m.num_heads, m.head_dim), len(self.net.layers)
            shared = next(iter(self.states.values()), None)
            whole = like.new_zeros(1, dtype=torch.long)
            self.states[size] = _State(
                history=like.new_zeros(n, size * beams, *heads),
                seen=like.new_empty(1, 1, beams, size * beams),
                prompt=like.new_zeros(n, prompt, *heads) if shared is None else shared.prompt,
                prompt_mask=like.new_empty(1, 1, beams, prompt) if shared is None else shared.prompt_mask,
                step=whole,
                limit=whole.clone(),
                parents=whole.new_empty(beams),
                ids=whole.new_empty(2, beams, size + 1),
                scores=like.new_empty((2, beams), dtype=torch.float32),
                lengths=whole.new_empty(beams),
                hope=whole.new_empty(1, dtype=torch.bool),
            )
        return self.states[size]

    def _start(self, s: _State, encoded: torch.Tensor, limit: int) -> None:
        n, beams = encoded.shape[1], len(s.parents)
        for layer, out in zip(self.cross, s.prompt, strict=True):
            out[:n].copy_(self.linear(encoded, *layer).view(n, *out.shape[1:]))
        s.prompt_mask.fill_(-torch.inf)[..., :n] = 0.0
        s.seen.fill_(-torch.inf)
        s.step.zero_()
        s.limit.fill_(limit)
        torch.arange(beams, out=s.parents)
        s.ids.fill_(self.config.decoder_start_token_id)
        s.scores.fill_(_NEVER)[0, 0] = 0.0  # the beams start equal: only the first counts
        s.lengths.zero_()
        s.hope.fill_(True)  # noqa: FBT003

    @staticmethod
    def _grow(old: _State, new: _State) -> None:
        """Take over a request whose history is full."""
        new.seen.fill_(-torch.inf)
        n = old.history.shape[1]
        new.history[:, :n].copy_(old.history)
        new.seen[..., :n].copy_(old.seen)
        new.ids[..., : old.size + 1].copy_(old.ids)
        for name in ("step", "limit", "parents", "scores", "lengths", "hope"):
            getattr(new, name).copy_(getattr(old, name))

    def _hidden(self, s: _State, ids: torch.Tensor) -> torch.Tensor:
        """The decoder's last hidden state `[beam, C]` of the tokens `ids`, which join the history."""
        beams, at = len(ids), self.net.embed_positions
        own = s.step * beams + torch.arange(beams, device=ids.device)
        if beams > 1:
            s.seen.copy_(s.seen.index_select(2, s.parents))
        s.seen[0, 0].scatter_(1, own[:, None], 0.0)
        x = self.net.layernorm_embedding(F.embedding(ids, self.words) + at.weight.index_select(0, s.step + at.offset))
        for layer, qkv, past, prompt in zip(self.net.layers, self.own, s.history, s.prompt, strict=True):
            m = layer.self_attn
            q, new = self.linear(x, *qkv).view(beams, 3, *past.shape[2:]).split((1, 2), 1)
            past.index_copy_(0, own, new)
            x = layer.self_attn_layer_norm(self._attend(m, q, past, s.seen, x))
            m = layer.encoder_attn
            x = layer.encoder_attn_layer_norm(
                self._attend(m, self.linear(x, m.q_proj.weight, m.q_proj.bias), prompt, s.prompt_mask, x)
            )
            x = layer.final_layer_norm(feed_forward(self.linear, layer, x))
        return x

    def _attend(self, m: Any, q: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor, res: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
        k, v = (kv[:, i].transpose(0, 1)[None] for i in (0, 1))
        q = q.view(1, -1, m.num_heads, m.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, mask, scale=m.scaling)
        return self.linear(y.transpose(1, 2).reshape(res.shape), m.out_proj.weight, m.out_proj.bias, res)

    def _log_probs(self, s: _State, ids: torch.Tensor) -> torch.Tensor:
        """The scores `[beam, vocabulary]` of the next token after the running texts `ids`."""
        step, positions = s.step, torch.arange(ids.shape[1], device=ids.device)
        last = ids.index_select(1, step)
        p = F.log_softmax(self.linear(self._hidden(s, last[:, 0]), self.words).float(), -1)
        words = torch.arange(p.shape[1], device=p.device)
        cfg = self.config
        first, end = ((words == t).float().log_() for t in (cfg.forced_bos_token_id, cfg.forced_eos_token_id))
        p = torch.where(step == 0, first, p)
        p = torch.where(step + 2 == s.limit, end, p)
        # after a pair of tokens, no token that followed it before
        before = ids.index_select(1, (step - 1).clamp_(min=0))
        seen = (ids[:, :-2] == before) & (ids[:, 1:-1] == last) & (positions[2:] <= step)
        banned = torch.where(seen, ids[:, 2:], p.shape[1])
        return F.pad(p, (0, 1)).scatter_(1, banned, -torch.inf)[:, :-1]

    def _step(self, _step: torch.Tensor) -> torch.Tensor:
        """Continue every beam by a token, as `GenerationMixin._beam_search`; whether the search has ended."""
        s = self.states[self.size]
        beams, eos = len(s.parents), self.config.eos_token_id
        p = self._log_probs(s, s.ids[0])
        best, at = (p + s.scores[0, :, None]).view(-1).topk(2 * beams)  # enough if every beam ends
        parents, words = at // p.shape[1], at % p.shape[1]
        s.step.add_(1)
        ids = s.ids[0].index_select(0, parents).index_copy_(1, s.step, words[:, None])
        ends = (words == eos) | (s.step + 1 >= s.limit)
        running = best + ends * _NEVER
        go = running.topk(beams).indices
        # the best texts that ended, of the best `beams`, compete with those that ended before
        full, late = (s.lengths > 0).all(), torch.arange(2 * beams, device=ids.device) >= beams
        ended = best / s.step + full * _NEVER + ~s.hope * _NEVER + (~ends | late) * _NEVER
        scores, keep = torch.cat((s.scores[1], ended)).topk(beams)
        lengths = torch.cat((s.lengths, torch.where(ends & ~late, s.step + 1, 0))).index_select(0, keep)
        s.ids.copy_(torch.stack((ids.index_select(0, go), torch.cat((s.ids[1], ids)).index_select(0, keep))))
        s.scores.copy_(torch.stack((running.index_select(0, go), scores)))
        s.lengths.copy_(lengths)
        s.parents.copy_(parents.index_select(0, go))
        full = lengths > 0
        worst = torch.where(full, scores.min(), _NEVER)
        s.hope.logical_and_((s.scores[0, :1] / s.step > worst).any())
        return ~s.hope | full.all() | ends.all()

    def _advance(self, s: _State, restart: Any = None) -> torch.Tensor | None:  # noqa: ANN401 - a callable
        """A step from its graph, or None; `restart` refills the buffers before a capture, whose steps change them."""
        if self.graph is None:
            return None
        key = self.key, s.size
        if restart is not None and key not in self.graph.graphs:
            restart()
        return self.graph.run(key, s.step, before_replay=None if restart is None else lambda _: restart())

    def __call__(self, encoded: torch.Tensor, beams: int, limit: int) -> torch.Tensor:
        """The token ids of the best text of at most `limit` new tokens, its start token included."""
        n = encoded.shape[1]
        key = beams, -(-n // _PROMPT_STEP)
        if self.key != key:
            self.release()
            self.key = key
        old: _State | None = None
        for size in (*(x for x in _LEVELS if x < self.most), self.most):
            s, self.size = self._state(size, beams, key[1] * _PROMPT_STEP, encoded), size

            def restart(s: _State = s, old: _State | None = old) -> None:
                if old is None:
                    self._start(s, encoded, limit + 1)
                else:
                    self._grow(old, s)

            done = self._advance(s, restart)
            eager = done is None
            if eager:
                restart()
            last, before = min(size, limit), None
            for step in range(0 if old is None else old.size, last):
                if done is None:
                    done = self._step(s.step) if eager else self._advance(s)
                if done is None:
                    msg = "Florence-2's decoder graph was lost during a text"
                    raise RuntimeError(msg)
                ended, done = _reader(done), None
                wait = eager or step + 1 == last
                if step + 1 == limit or (before is not None and before()) or (wait and ended()):
                    return s.ids[1, 0, : int(s.lengths[0])].clone()
                before = None if wait else ended  # a replay follows at once: a step too many does not change the text
            old = s
        raise AssertionError  # `limit` is at most the last size
