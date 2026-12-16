"""Retrieval API: `list_models`, `model_card`, `load`, the model / result types, and the `top_k` / `pairs` search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.linux_graph_defaults import TextBatch
from fastforks._core.model import Backend
from fastforks._core.outputs import NumpyOutputs
from fastforks.shared.unique_indices import unique_edges

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch

    from fastforks.retrieval._runner import Runner
else:
    torch = lazy("torch")


__all__ = ["Backend", "RetrievalModel", "RetrievalResult", "list_models", "load", "model_card", "pairs", "top_k"]

TASK = "retrieval"

_PARTIAL_MIN = 2048  # avoid partition overhead on small NumPy searches
_CHUNK = 1 << 26  # query x database scores per matmul chunk (256 MB of float32)


@dataclass(frozen=True)
class RetrievalResult(NumpyOutputs):
    """Output of a retrieval model, on the model's device.

    Attributes:
        descriptor: Global descriptor `[dim]` float32 of unit L2 length (`[B, dim]` for a batch); the dot product of
            two descriptors is their cosine similarity.
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    descriptor: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)


class RetrievalModel(core.Model):
    """A loaded retrieval model. Call it with an image (or a batch).

    Besides the attributes of `fastforks.Model`:

    Attributes:
        dim: Descriptor size.
    """

    _list_images = 1

    _runner: Runner

    @property
    def dim(self) -> int:
        """Descriptor size (the card's `params.dim`, a variant's own `params.dim` first)."""
        return int({**self.card.params, **self.variant.params}["dim"])

    def __call__(self, image: ImageLike) -> RetrievalResult:
        """Global descriptor of an image (resized to the network size as the card's `[params]` say).

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`).

        Returns:
            The result; a batch gives `[B, dim]` descriptors.

        Raises:
            InputError: Unsupported or too small image.
        """
        x = to_rgb_batch(image, self._device, keep_uint8=self._runner.uint8_input)
        self._check_size(x)

        def run(chunk: torch.Tensor) -> dict[str, torch.Tensor]:
            return self._check_outputs(self._runner(chunk), {"descriptor": (chunk.shape[0], self.dim)})

        d = self._batched(run, x, graph_input=image)["descriptor"]
        return RetrievalResult(d if is_batch(image) else d[0], self.variant.ref, self.backend, self.options)

    def encode_image(self, image: ImageLike) -> torch.Tensor:
        """Unit descriptor(s) of an image (batch), `model(image).descriptor` (text model: the text space)."""
        return self(image).descriptor

    def encode_text(self, texts: str | Sequence[str]) -> torch.Tensor:
        """Unit embeddings of texts in the space of the image descriptors (models with a text tower: CLIP, SigLIP 2).

        Args:
            texts: One string or a list of strings (truncated to the model's context; empty strings are allowed).

        Returns:
            `[N, dim]` float32 (`[dim]` for one string) on the model's device; dot products with image descriptors
            are the image-text cosine similarities.

        Raises:
            InputError: The model has no text tower, or `texts` is empty or not strings.
        """
        if not self._runner.text:
            msg = (
                f"{self.variant.ref} has no text tower (the CLIP and SigLIP 2 models, ids ending in '-text', have one)"
            )
            raise InputError(msg)
        one = isinstance(texts, str)
        items = [texts] if one else list(texts) if isinstance(texts, (list, tuple)) else []
        if not items or not all(isinstance(t, str) for t in items):
            msg = f"texts must be a string or a non-empty list of strings, got {texts!r:.80}"
            raise InputError(msg)
        with self._session(graph_input=TextBatch(len(items))):
            out: Any = self._runner.encode_text(items)  # an array from an array runner
        self._check_outputs({"descriptor": out}, {"descriptor": (len(items), self.dim)})
        if arrays.is_array(out):  # an array runner: the container `fastforks.set_outputs` chose
            out = self._finish(out, arrays.get_outputs())
        return cast("torch.Tensor", out[0] if one else out)  # an array under NumPy outputs

    def zero_shot(self, image: ImageLike, labels: Sequence[str], template: str = "a photo of a {}.") -> torch.Tensor:
        """Label probabilities of an image (batch) from the texts `template.format(label)` (zero-shot classification).

        CLIP: a softmax over `labels` (they sum to 1); SigLIP 2: an independent probability per label (sigmoid of
        the scaled cosine similarity plus the checkpoint's bias; they need not sum to 1).

        Args:
            image: As the call.
            labels: Class names (at least one).
            template: Prompt with one `{}` for the label.

        Returns:
            `[L]` (`[B, L]` for a batch) float32 probabilities, in the order of `labels`.

        Raises:
            InputError: As `encode_text` and the call.
        """
        if isinstance(labels, str) or not labels or "{}" not in template:
            msg = (
                f"labels must be a non-empty list of strings and the template must contain '{{}}', got {labels!r:.60},"
                f" {template!r:.60}"
            )
            raise InputError(msg)
        r = self._runner
        sim = self.encode_image(image).reshape(-1, self.dim) @ self.encode_text([template.format(x) for x in labels]).T
        logits: Any = sim * r.scale + r.bias
        p: Any
        if arrays.is_array(logits):
            p = _probabilities(logits, sigmoid=r.sigmoid)
        else:
            p = logits.sigmoid() if r.sigmoid else logits.softmax(-1)
        return cast("torch.Tensor", p if is_batch(image) else p[0])

    def search(
        self, text: str | Sequence[str], images: torch.Tensor | RetrievalResult, k: int = 10
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The `k` stored images most similar to a text query (`top_k` of the text embedding on the descriptors).

        Args:
            text: One query string, or a list of them.
            images: Descriptors `[N, dim]` of the images to search, from this model's calls.
            k: Images per query (at most `N`).

        Returns:
            `(scores, index)`, both `[k]` (`[Q, k]` for a list of queries), best first.

        Raises:
            InputError: As `encode_text` and `top_k`.
        """
        s, i = top_k(self.encode_text(text), images, k)
        return (s[0], i[0]) if isinstance(text, str) else (s, i)


def _probabilities(logits: np.ndarray, *, sigmoid: bool) -> np.ndarray:
    """`logits.sigmoid()` / `logits.softmax(-1)` of a float32 array (overflow-free forms)."""
    if sigmoid:
        e = np.exp(-np.abs(logits))
        return np.where(logits >= 0, 1 / (1 + e), e / (1 + e)).astype(np.float32)
    e = np.exp(logits - logits.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def _matrix(x: torch.Tensor | RetrievalResult, name: str) -> Any:  # noqa: ANN401 - a tensor or an array
    t: Any = x.descriptor if isinstance(x, RetrievalResult) else x
    if arrays.is_array(t):
        floating = bool(np.issubdtype(t.dtype, np.floating)) and t.size > 0
    else:
        floating = arrays.is_tensor(t) and t.is_floating_point() and t.numel() > 0
    if not floating or t.ndim not in {1, 2}:
        msg = f"{name} must be a non-empty float tensor [dim] or [N, dim] (or a RetrievalResult), got {t!r:.80}"
        raise InputError(msg)
    return t.reshape(-1, t.shape[-1])


def _stable_top(scores: np.ndarray, k: int) -> np.ndarray:
    """Partial top-k with the same stable index order as sorting every database row."""
    # Sorting the whole row wins for small inputs or a large requested fraction.
    if scores.size < _PARTIAL_MIN or scores.shape[1] < max(128, 4 * k):
        return np.argsort(-scores, axis=1, kind="stable")[:, :k]
    candidates = np.argpartition(-scores, k, axis=1)[:, : k + 1].copy()
    # The first k elements are unordered. Sort by row first to preserve ties inside the selection.
    indices = np.sort(candidates[:, :k], axis=1)
    selected = np.take_along_axis(scores, indices, 1)
    order = np.argsort(-selected, axis=1, kind="stable")
    result = np.take_along_axis(indices, order, 1)
    # A tie across the boundary can change which rows partition selected.
    extra = np.take_along_axis(scores, candidates[:, k:], 1)[:, 0]
    last = selected.min(axis=1)
    ambiguous = (extra == last) | np.isnan(last)
    if ambiguous.any():
        tied = scores if ambiguous.all() else scores[ambiguous]
        result[ambiguous] = np.argsort(-tied, axis=1, kind="stable")[:, :k]
    return result


def _top_k_arrays(q: Any, db: Any, k: int, *, own: bool) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401 - arrays
    """`top_k` of float32 matrices in NumPy (ties: the lower row first)."""
    scores, index = [], []
    rows = max(1, _CHUNK // db.shape[0])
    db = db.astype(np.float32, copy=False)
    for i in range(0, q.shape[0], rows):
        s = q[i : i + rows].astype(np.float32, copy=False) @ db.T
        if own:  # never the query itself
            s[np.arange(s.shape[0]), np.arange(i, i + s.shape[0])] = -np.inf
        j = _stable_top(s, k)
        scores.append(np.take_along_axis(s, j, 1))
        index.append(j.astype(np.int64))
    return np.concatenate(scores), np.concatenate(index)


def top_k(
    query: torch.Tensor | RetrievalResult, database: torch.Tensor | RetrievalResult | None = None, k: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `k` most similar database descriptors of each query (exact search: matmul + top-k on their device).

    NumPy descriptors (`fastforks.set_outputs("numpy")`) are searched in NumPy and give arrays; a tensor on either side
    makes it a torch search.

    Args:
        query: Descriptors `[Q, dim]` (or one `[dim]`), e.g. `RetrievalResult.descriptor`.
        database: Descriptors `[N, dim]` on the same device; `None`: the queries themselves, each without itself.
        k: Neighbours per query (at most `N`, `N - 1` without a database).

    Returns:
        `(scores, index)`, both `[Q, k]`, best first: the dot products (cosine similarities of unit descriptors) as
        float32 and the database rows as int64.

    Raises:
        InputError: Not float tensors `[dim]` / `[N, dim]`, different sizes or devices, or `k` out of range.
    """
    q = _matrix(query, "query")
    db = q if database is None else _matrix(database, "database")
    host = arrays.is_array(q) and arrays.is_array(db)
    if not host and (arrays.is_array(q) or arrays.is_array(db)):  # one tensor, one array: search where the tensor is
        q, db = (arrays.to_torch(x, other.device) if arrays.is_array(x) else x for x, other in ((q, db), (db, q)))
    if db.shape[1] != q.shape[1] or (not host and db.device != q.device):
        where = "" if host else f" ({q.device} / {db.device})"
        msg = f"query [{q.shape[1]}] and database [{db.shape[1]}]{where} do not match"
        raise InputError(msg)
    n = db.shape[0] - (database is None)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n:
        msg = f"k must be an integer in [1, {n}], got {k!r}"
        raise InputError(msg)
    if host:
        return cast("tuple[torch.Tensor, torch.Tensor]", _top_k_arrays(q, db, k, own=database is None))
    scores, index = [], []
    rows = max(1, _CHUNK // db.shape[0])
    for i in range(0, q.shape[0], rows):
        s = q[i : i + rows].float() @ db.float().T
        if database is None:  # never the query itself
            s[torch.arange(s.shape[0], device=s.device), torch.arange(i, i + s.shape[0], device=s.device)] = -torch.inf
        v, j = s.topk(k, dim=1)
        scores.append(v)
        index.append(j)
    return torch.cat(scores), torch.cat(index)


def pairs(descriptors: torch.Tensor | RetrievalResult, k: int = 20) -> torch.Tensor:
    """Image pairs to match for structure from motion: each image with its `k` most similar others.

    As hloc's `pairs_from_retrieval`, but each unordered pair once: `[i, j]` with `i < j`, sorted.

    Args:
        descriptors: `[N, dim]` descriptors of all images.
        k: Neighbours per image (at most `N - 1`).

    Returns:
        `[P, 2]` int64 image indices on the descriptors' device.

    Raises:
        InputError: As `top_k`.
    """
    j: Any = top_k(descriptors, None, k)[1]
    if arrays.is_array(j):
        i = np.broadcast_to(np.arange(j.shape[0])[:, None], j.shape)
        if j.shape[0] <= 1 << 31:
            keys = np.unique((np.minimum(i, j).astype(np.int64, copy=False) << 32) | np.maximum(i, j))
            return cast("torch.Tensor", np.stack((keys >> 32, keys & 0xFFFFFFFF), axis=-1))
        edges = np.stack((np.minimum(i, j), np.maximum(i, j)), -1).reshape(-1, 2)
        return cast("torch.Tensor", np.unique(edges, axis=0))
    i = torch.arange(j.shape[0], device=j.device)[:, None].expand_as(j)
    return unique_edges(i, j, vertex_count=j.shape[0])


def bench_inputs(model: RetrievalModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic image `[1, 3, H, W]` (resized by the model as usual)."""
    return (synthetic_image(size.height, size.width, input_device(model)),), {}


list_models, model_card, load = task_api(TASK, RetrievalModel)
