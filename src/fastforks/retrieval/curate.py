"""Dataset curation: near-duplicate groups and outliers of an image folder, from global image embeddings.

```python
from fastforks import retrieval

cur = retrieval.curate("photos/")  # DINOv2 image embeddings of every image under photos/ (recursive)
cur.groups  # near-duplicate groups: lists of indices into cur.paths, the one to keep first (most pixels)
cur.outliers  # indices of images unlike the rest (low k-NN density), least dense first
cur.save("photos_report/")  # curation.json, keep.txt, duplicates.txt, outliers.txt; copy=True copies the kept files
```

Every image is embedded once (a features model's `pooler_output`, or a retrieval model's descriptor, unit length).
Two images whose cosine similarity reaches `duplicate` are linked; the connected sets (union-find) are the groups.
The k-NN density of an image is the mean cosine of its `k` nearest kept images; an image whose density lies more
than `outlier_z` robust deviations (1.4826 MAD, at least 0.05: a folder of one scene has a tiny spread) below the
median is an outlier. Nothing is ever deleted or moved: `save` writes lists and, on request, copies.

DINOv2's class token tells copies (resized, recompressed, re-exposed: cosine >= 0.996 on Mip-NeRF 360 garden) from
neighbouring frames of a video (<= 0.976); SigLIP 2 embeds what is shown, not the instance (copies 0.98 - 0.994,
neighbouring frames up to 0.986), so with it lower `duplicate` only to group similar shots.

Text search ("find the photos of a dog") needs a text tower: embed the folder with a CLIP / SigLIP 2 text model
(`retrieval.load("siglip2-b16-256-text")`) and use `model.search`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import decode_image, to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    import torch.nn.functional as tf

    from fastforks._core.model import Model
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Curation", "curate"]

DEFAULT_MODEL = "dinov2-vits14"
"""Embeddings of `curate`: DINOv2 ViT-S/14 (Apache-2.0 code and weights)."""
_MIN_SPREAD = 0.05  # the robust deviation of the densities is at least this cosine
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".ppm", ".pgm")


@dataclass(frozen=True, repr=False)
class Curation:
    """Near-duplicates and outliers of a set of images.

    Attributes:
        paths: The images, in natural order (indices below refer to this list).
        embeddings: `[N, D]` float32 unit-length image embeddings (CPU).
        groups: Near-duplicate groups (2 or more images each): lists of indices, the image to keep first (the most
            pixels, then the first in order), groups sorted by that first index.
        keep: `[N]` bool: every image that is not a non-first member of a group.
        density: `[N]` float32 k-NN density (mean cosine to the `k` nearest kept images); a group member has its
            group's.
        outliers: Indices of the kept images whose density lies more than `outlier_z` robust deviations below the
            median, least dense first.
        unreadable: Files that could not be decoded (left out of everything else), with the reason.
        model: The embedding model.
        duplicate: The cosine similarity that links two images.
        outlier_z: The outlier threshold in robust deviations.
        seconds: Time per stage (`embed`, `search`).
    """

    paths: list[str]
    embeddings: torch.Tensor
    groups: list[list[int]]
    keep: torch.Tensor
    density: torch.Tensor
    outliers: list[int]
    unreadable: dict[str, str]
    model: str
    duplicate: float
    outlier_z: float
    seconds: dict[str, float] = field(default_factory=dict)

    __repr__ = short_repr

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready report: counts, groups and outliers by path (no embeddings)."""
        return {
            "model": self.model,
            "images": len(self.paths),
            "kept": int(self.keep.sum()),
            "duplicate": self.duplicate,
            "outlier_z": self.outlier_z,
            "groups": [[self.paths[i] for i in g] for g in self.groups],
            "outliers": [{"path": self.paths[i], "density": round(float(self.density[i]), 4)} for i in self.outliers],
            "unreadable": self.unreadable,
            "seconds": {k: round(v, 3) for k, v in self.seconds.items()},
        }

    def save(self, folder: str | os.PathLike[str], *, copy: bool = False) -> Path:
        """Write the report into `folder`: `curation.json`, `keep.txt`, `duplicates.txt`, `outliers.txt`.

        `duplicates.txt` has one group per line (tab-separated, the one to keep first). With `copy`, the kept images
        are also copied into `folder/keep/` (their paths below the common folder of all images). Never deletes,
        moves or overwrites a file.

        Returns:
            The folder.

        Raises:
            InputError: A file to write exists already.
        """
        out = Path(folder)
        names = ["curation.json", "keep.txt", "duplicates.txt", "outliers.txt"]
        root = Path(os.path.commonpath([Path(p).parent for p in self.paths])) if self.paths else out
        kept = [p for p, k in zip(self.paths, self.keep.tolist(), strict=True) if k]
        targets = [out / n for n in names] + ([out / "keep" / Path(p).relative_to(root) for p in kept] if copy else [])
        if clash := [str(t) for t in targets if t.exists()]:
            msg = f"{len(clash)} files exist already (never overwritten), e.g. {clash[0]}; choose an empty folder"
            raise InputError(msg)
        out.mkdir(parents=True, exist_ok=True)
        (out / "curation.json").write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        (out / "keep.txt").write_text("".join(f"{p}\n" for p in kept))
        (out / "duplicates.txt").write_text("".join("\t".join(self.paths[i] for i in g) + "\n" for g in self.groups))
        (out / "outliers.txt").write_text("".join(f"{self.paths[i]}\n" for i in self.outliers))
        for src, dst in zip(kept, targets[len(names) :], strict=False):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return out


def curate(  # noqa: PLR0913 - the stages' options
    images: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    model: str | Model = DEFAULT_MODEL,
    duplicate: float = 0.985,
    k: int = 10,
    outlier_z: float = 3.0,
    size: int | None = None,
    batch: int = 32,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> Curation:
    """Group near-duplicates and find outliers among images (see the module docstring).

    Args:
        images: A folder (its image files, recursively) or a list of image files.
        model: A features model id (`features.list_models()`: its `pooler_output`) or a retrieval model id
            (`retrieval.list_models()`: its descriptor), or a loaded one.
        duplicate: Cosine similarity at which two images count as near-duplicates (in (0, 1]; higher: stricter;
            the default suits the default model, see the module docstring).
        k: Neighbours of the density and of the duplicate search (an image links to at most `k` others directly).
        outlier_z: Robust deviations below the median density for an outlier; `inf`: none.
        size: Side of the square network input of a features model (pixels); default its native resolution (the
            number at the end of a SigLIP 2 id, else 224). Retrieval models resize as their card says.
        batch: Images per forward pass.
        mode: Backend of the model.
        device: Of the model (default CUDA when there is one).

    Returns:
        The `Curation`.

    Raises:
        InputError: No images, fewer than 2 readable ones, options out of range, an unknown model id.
    """
    if not 0 < duplicate <= 1 or k < 1 or outlier_z <= 0 or batch < 1 or (size is not None and size < 32):  # noqa: PLR2004
        msg = (
            f"need 0 < duplicate <= 1, k >= 1, outlier_z > 0, batch >= 1 and size >= 32 (or None), got {duplicate!r},"
            f" {k!r}, {outlier_z!r}, {batch!r}, {size!r}"
        )
        raise InputError(msg)
    paths = _paths(images)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    net, name = _load(model, mode, dev)
    side = size or _native(name)
    emb, pixels, unreadable = _embed(net, paths, side, batch, dev)
    del net
    ok = [p for p in paths if p not in unreadable]
    if len(ok) < 2:  # noqa: PLR2004
        msg = f"need at least 2 readable images, got {len(ok)} of {len(paths)}"
        raise InputError(msg)
    seconds = {"embed": time.perf_counter() - t0}
    t0 = time.perf_counter()
    groups, keep = _groups(emb, np.array(pixels), duplicate, k)
    density = _density(emb, keep, groups, k)
    outliers = _outliers(density, keep, outlier_z)
    seconds["search"] = time.perf_counter() - t0
    return Curation(
        ok, emb.float().cpu(), groups, keep, density, outliers, unreadable, name, duplicate, outlier_z, seconds
    )


_DIGITS = re.compile(r"(\d+)")


def _natural(text: str) -> tuple[list[int | str], str]:
    return [int(t) if t.isdigit() else t.casefold() for t in _DIGITS.split(text)], text


def _paths(images: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[str]:
    if isinstance(images, (str, os.PathLike)):
        root = Path(images)
        if not root.is_dir():
            msg = f"{root}: not a folder; pass a folder of images or a list of image files"
            raise InputError(msg)
        found = [
            str(p)
            for p in root.rglob("*")
            if p.suffix.lower() in IMAGE_SUFFIXES
            and p.is_file()
            and not any(s.startswith(".") for s in p.relative_to(root).parts)
        ]
        if not found:
            msg = f"{root}: no images in it or below it (looked for {', '.join(IMAGE_SUFFIXES)})"
            raise InputError(msg)
        return sorted(found, key=_natural)
    out = [os.fspath(p) for p in images]
    if len(set(out)) != len(out):
        msg = "images lists a file twice"
        raise InputError(msg)
    return out


def _load(model: str | Model, mode: str, dev: torch.device) -> tuple[Any, str]:
    from fastforks import features, retrieval  # noqa: PLC0415 - the task packages import this module lazily

    if not isinstance(model, str):
        variant = getattr(model, "variant", None)
        return model, getattr(variant, "ref", type(model).__name__)
    task = retrieval if model in retrieval.list_models() else features
    net = task.load(model, mode=mode, device=dev)  # ty: ignore[invalid-argument-type]
    return net, net.variant.ref


def _native(name: str) -> int:
    m = re.search(r"-(\d{3})(?=-|@|$)", name)  # siglip2-b16-256, pe-core-l14-336, clip-h14-378-dfn5b
    return int(m.group(1)) if m else 224


def _decode(path: str) -> np.ndarray | str:
    try:
        return decode_image(path)
    except InputError as e:
        return str(e)


def _embed(
    net: Any,  # noqa: ANN401 - a features or retrieval model (or a stand-in with their call)
    paths: list[str],
    side: int,
    batch: int,
    dev: torch.device,
) -> tuple[torch.Tensor, list[int], dict[str, str]]:
    """Unit embeddings `[N_ok, D]`, pixel counts of the readable images and the unreadable files.

    Each photo is reduced (resized, or described) right after its decode: one full-size float image at a time.
    """
    is_features = not hasattr(net, "dim")  # RetrievalModel.dim: the descriptor size
    out: list[torch.Tensor] = []
    pixels: list[int] = []
    bad: dict[str, str] = {}
    pool = ThreadPoolExecutor(min(16, os.cpu_count() or 1))
    try:
        ahead = deque(pool.submit(_decode, p) for p in paths[:batch])  # decoded while the network runs
        ims: list[torch.Tensor] = []
        for i, p in enumerate(paths):
            im = ahead.popleft().result()
            if i + batch < len(paths):
                ahead.append(pool.submit(_decode, paths[i + batch]))
            if isinstance(im, str):
                bad[p] = im
            else:
                x = to_rgb_batch(im, dev)
                pixels.append(x.shape[-2] * x.shape[-1])
                if is_features:  # one square batch (SigLIP / CLIP squash, as their image processors)
                    # antialiasing overshoots [0, 1] by an ulp; models refuse that
                    ims.append(tf.interpolate(x, (side, side), mode="bilinear", antialias=True).clamp(0, 1))
                else:  # retrieval models keep their own resize, one image each
                    ims.append(net(x[0]).descriptor)
                del x
            del im
            if len(ims) == batch or (ims and i == len(paths) - 1):
                e = net(torch.cat(ims), size=(side, side)).pooler_output if is_features else torch.stack(ims)
                out.append(tf.normalize(e.float(), dim=-1))
                ims = []
    finally:
        pool.shutdown(cancel_futures=True)
    emb = torch.cat(out) if out else torch.zeros(0, 1, device=dev)
    return emb, pixels, bad


def _groups(emb: torch.Tensor, pixels: np.ndarray, duplicate: float, k: int) -> tuple[list[list[int]], torch.Tensor]:
    """Union-find over the top-k links of at least `duplicate`; the member with the most pixels first."""
    from fastforks.retrieval._api import top_k  # noqa: PLC0415

    n = len(emb)
    scores, index = top_k(emb, None, min(k, n - 1))
    rows, cols = torch.nonzero(scores >= duplicate, as_tuple=True)
    edges = torch.stack([rows, index[rows, cols]], 1).cpu().numpy()
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    groups = []
    for r in np.unique(roots):
        members = np.flatnonzero(roots == r)
        if len(members) > 1:
            order = sorted(members.tolist(), key=lambda i: (-pixels[i], i))
            groups.append(order)
    groups.sort(key=lambda g: g[0])
    keep = torch.ones(n, dtype=torch.bool)
    for g in groups:
        keep[g[1:]] = False
    return groups, keep


def _density(emb: torch.Tensor, keep: torch.Tensor, groups: list[list[int]], k: int) -> torch.Tensor:
    """Mean cosine to the `k` nearest kept images (the kept images among themselves; members take their group's)."""
    from fastforks.retrieval._api import top_k  # noqa: PLC0415

    kept = torch.nonzero(keep)[:, 0]
    density = torch.zeros(len(emb))
    if len(kept) < 2:  # noqa: PLR2004
        return density
    scores, _ = top_k(emb[kept.to(emb.device)], None, min(k, len(kept) - 1))
    density[kept] = scores.mean(1).float().cpu()
    for g in groups:
        density[g[1:]] = float(density[g[0]])
    return density


def _outliers(density: torch.Tensor, keep: torch.Tensor, z: float) -> list[int]:
    kept = torch.nonzero(keep)[:, 0]
    if len(kept) < 3 or not np.isfinite(z):  # noqa: PLR2004
        return []
    d = density[kept].double()
    med = d.median()
    mad = 1.4826 * (d - med).abs().median()
    low = (med - d) > z * mad.clamp_min(_MIN_SPREAD)
    out = kept[low]
    return out[density[out].argsort()].tolist()
