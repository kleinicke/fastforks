"""Florence-2 on Apple MLX: the image tower, encoder and decoder in MLX (`mlx_net`), the search on the host.

The image tower, the BART encoder and the cached decoder run on the GPU; the beam search is transformers'
`_beam_search` (v5, batch 1) on NumPy: the same candidate selection, finished-hypothesis bookkeeping, length penalty,
early stopping and logits processors (no repeated trigram, forced first and last token), on float32 log-probabilities
in every run dtype. Greedy decoding (`num_beams=1`) is transformers' `_sample` without sampling. The processor
(tokenizer, image resizing, task parsing) is transformers' own, so the token ids follow the PyTorch runner's.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.mlx import DTYPES, mx
from fastforks._core.runner import host
from fastforks.vision_language._runner import Runner

from .model import processor as load_processor
from .model import prompt_ids
from .params import Params

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Context

_NEG = np.float32(-1e9)  # transformers' stand-in for "no score" in the beam search
_TRIGRAM = 3


def _generation_config(ctx: Context) -> dict[str, Any]:
    index = next(i for i, w in enumerate(ctx.variant.weights) if w.name.endswith(".generation_config.json"))
    return json.loads(ctx.weights()[index].read_text())


def _process(scores: np.ndarray, seqs: np.ndarray, cur: int, max_length: int, cfg: dict[str, Any]) -> np.ndarray:
    """Transformers' logits processors of this checkpoint on `[rows, vocab]` scores of the rows `seqs`."""
    n = cfg.get("no_repeat_ngram_size", 0)
    if n == _TRIGRAM and cur >= _TRIGRAM:
        for row, s in enumerate(seqs[:, :cur]):  # tokens that already followed the last two tokens
            hit = (s[:-2] == s[-2]) & (s[1:-1] == s[-1])
            scores[row, s[2:][hit]] = -np.inf
    if cfg.get("forced_bos_token_id") is not None and cur == 1:
        scores[:] = -np.inf
        scores[:, cfg["forced_bos_token_id"]] = 0
    if cfg.get("forced_eos_token_id") is not None and cur == max_length - 1:
        scores[:] = -np.inf
        scores[:, cfg["forced_eos_token_id"]] = 0
    return scores


def _top(values: np.ndarray, k: int) -> np.ndarray:
    """Indices of the `k` largest values, largest first (the lowest index first among equal values).

    A partition around the k-th value, not a sort of the whole row: `[beams * vocab]` values per step.
    """
    n = values.size
    if n <= 4 * k:
        return np.argsort(-values, kind="stable")[:k]
    threshold = np.partition(values, n - k)[n - k]
    above = np.flatnonzero(values > threshold)
    chosen = np.concatenate([above, np.flatnonzero(values == threshold)[: k - above.size]])
    return chosen[np.argsort(-values[chosen], kind="stable")]


class _Search:
    """One generation: the decoder's logits for a set of rows, and transformers' search over them."""

    def __init__(self, runner: MlxPortable, encoded: mx.array, max_length: int) -> None:
        self.net = runner.net
        self.cfg = runner.generation
        self.max_length = max_length
        self.cross = runner.net.decoder.cross(encoded)
        self.cache = runner.net.decoder.new_cache()
        self.start = self.cfg["decoder_start_token_id"]
        self.eos = self.cfg["eos_token_id"]
        self.pad = self.cfg["pad_token_id"]

    def logits(self, last: np.ndarray, *, log: bool = False) -> np.ndarray:
        """Float32 logits (`log`: log-probabilities) `[rows, vocab]` of the next token after `last` (one id per row)."""
        out = self.net.decoder(mx.array(last.astype(np.int32)), self.cache, self.cross)
        return np.array(out - mx.logsumexp(out, axis=-1, keepdims=True) if log else out)

    def greedy(self) -> np.ndarray:
        """`_sample` without sampling: the best processed logit, until eos or `max_length`."""
        seq = np.full((1, self.max_length), self.pad, np.int64)
        seq[0, 0] = self.start
        cur = 1
        while True:
            scores = _process(self.logits(seq[:, cur - 1]), seq, cur, self.max_length, self.cfg)
            token = int(np.argmax(scores[0]))
            seq[0, cur] = token
            cur += 1
            if token == self.eos or cur >= self.max_length:
                return seq[0, :cur]

    def beams(self, nb: int) -> np.ndarray:  # noqa: PLR0915 - one transformers loop, step by step
        """`_beam_search` of one prompt: the best finished hypothesis (configured early stopping and length penalty)."""
        cfg, max_length = self.cfg, self.max_length
        early = cfg.get("early_stopping", False)
        penalty = float(cfg.get("length_penalty", 1.0))
        keep = 2 * nb  # (the number of eos tokens + 1) * num_beams candidates per step
        pad_mask = np.arange(keep) < nb
        run_seqs = np.full((nb, max_length), self.pad, np.int64)
        run_seqs[:, 0] = self.start
        fin_seqs = run_seqs.copy()
        run_scores = np.zeros(nb, np.float32)
        run_scores[1:] = _NEG
        fin_scores = np.full(nb, _NEG, np.float32)
        run_hist = np.full((nb, max_length - 1), -1, np.int32)
        fin_hist = run_hist.copy()
        finished = np.zeros(nb, bool)
        unsatisfied = True
        cur = 1
        while True:
            logp = self.logits(run_seqs[:, cur - 1], log=True)
            logp = _process(logp, run_seqs, cur, max_length, cfg)
            vocab = logp.shape[-1]
            flat = (logp + run_scores[:, None]).reshape(-1)
            top = _top(flat, keep)
            top_scores, parent, token = flat[top], top // vocab, top % vocab
            top_seqs, top_hist = run_seqs[parent].copy(), run_hist[parent].copy()
            top_seqs[:, cur] = token
            top_hist[:, cur - 1] = parent
            hits = (token == self.eos) | (cur + 1 >= max_length)
            running = top_scores + hits.astype(np.float32) * _NEG
            nxt = _top(running, nb)
            new_seqs, new_scores, new_hist = top_seqs[nxt], running[nxt], top_hist[nxt]
            # finished hypotheses
            just = hits & pad_mask
            score = top_scores / np.float32((cur + 1 - 1) ** penalty)
            score = score + np.float32(all(finished) and early is True) * _NEG
            score = score + np.float32(not unsatisfied) * _NEG
            score = score + (~just).astype(np.float32) * _NEG
            merged_scores = np.concatenate([fin_scores, score])
            best = _top(merged_scores, nb)
            fin_seqs = np.concatenate([fin_seqs, top_seqs])[best]
            fin_hist = np.concatenate([fin_hist, top_hist])[best]
            finished = np.concatenate([finished, just])[best]
            fin_scores = merged_scores[best]
            parents = new_hist[:, cur - 1]
            run_seqs, run_scores, run_hist = new_seqs, new_scores, new_hist
            self.cache.reorder(mx.array(parents.astype(np.int32)))
            cur += 1
            # can the running beams still beat the finished ones?
            length = (max_length - 1) if (early == "never" and penalty > 0.0) else (cur - 1)
            best_running = run_scores[0] / np.float32(length**penalty)
            worst = np.where(finished, fin_scores.min(), _NEG)
            unsatisfied = bool(unsatisfied and np.any(best_running > worst))
            if not (unsatisfied and not (all(finished) and early is True) and not all(hits)):
                break
        count = int((fin_hist[0] != -1).sum())
        return fin_seqs[0, : 1 + count]


class MlxPortable(Runner):
    """Florence-2 on MLX: `mlx_net` for the networks, transformers' search and processor on the host."""

    dtypes = ("float32", "float16")
    Params = Params
    compiled_methods = ()

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.identity = object()
        self.processor = load_processor(ctx)
        arrays, config = mlx_net.load(ctx)
        self.net = _Net(mlx_net, arrays, config)
        self.dtype = DTYPES[ctx.dtype]
        self.max_length = config["text"]["max_position_embeddings"]
        self.generation = _generation_config(ctx)

    def vision(self, pixels: torch.Tensor) -> mx.array:
        """Normalised `[1, 3, 768, 768]` pixels -> the projected image tokens."""
        x = mx.array(pixels.numpy()).transpose(0, 2, 3, 1).astype(self.dtype)
        return self.net.vision(x)

    @host
    def encode(self, image: torch.Tensor) -> mx.array:
        """Preprocess one RGB image (transformers' image processor) and run the image tower."""
        import torch  # noqa: PLC0415 - transformers' image processor takes tensors

        levels = image if image.dtype == torch.uint8 else image.mul(255).round_().to(torch.uint8)
        pixels = self.processor.image_processor(images=levels[0], return_tensors="pt").pixel_values
        features = self.vision(pixels)
        mx.eval(features)
        return features

    @host
    def __call__(
        self,
        features: mx.array,
        size: tuple[int, int],
        prompt: str,
        beams: int,
        limit: int,
    ) -> tuple[torch.Tensor, str, dict[str, object]]:
        """Generate and decode a single task response."""
        import torch  # noqa: PLC0415 - the results are tensors; the processor needs torch anyway

        if limit > self.max_length:
            msg = f"max_new_tokens must be at most {self.max_length}"
            raise InputError(msg)
        task, x = prompt_ids(self.processor, prompt, self.max_length)
        words = mx.array(x[:, self.processor.num_image_tokens :].numpy().astype(np.int32))
        encoded = self.net.encoder(features, words)
        search = _Search(self, encoded, 1 + limit)
        seq = search.beams(beams) if beams > 1 else search.greedy()
        ids = torch.from_numpy(seq.astype(np.int64))
        text = self.processor.tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        parsed = self.processor.post_process_generation(text, task=task, image_size=size)
        return ids, text, parsed


class _Net:
    """The three networks of one checkpoint."""

    def __init__(self, module: Any, arrays: dict[str, mx.array], config: dict[str, Any]) -> None:  # noqa: ANN401
        self.vision = module.Vision(arrays, config["vision"])
        self.encoder = module.Encoder(arrays, config["text"])
        self.decoder = module.Decoder(arrays, config["text"])


RUNNERS = {"portable_mlx": MlxPortable}
