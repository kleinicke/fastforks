"""`retrieval.curate` on a synthetic folder with injected near-duplicates and outliers (a stand-in embedding)."""

from __future__ import annotations

import importlib
import json
import weakref
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.nn.functional as tf
from PIL import Image

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks.retrieval import curate
from fastforks.retrieval.curate import _native, _outliers

if TYPE_CHECKING:
    from pathlib import Path


class _Embed:
    """4x4 average colours minus grey: smooth images with different layouts get different embeddings."""

    def __call__(self, x: torch.Tensor, size: tuple[int, int]) -> SimpleNamespace:
        assert x.shape[-2:] == size
        return SimpleNamespace(pooler_output=(tf.adaptive_avg_pool2d(x, 4) - 0.5).flatten(1))


def _image(rng: np.random.Generator, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    return rng.uniform(0, 1, (4, 4, 3)) if base is None else np.clip(base + rng.normal(0, noise, base.shape), 0, 1)


def _save(small: np.ndarray, path: Path, size: tuple[int, int] = (96, 64)) -> None:
    Image.fromarray((small * 255).astype(np.uint8)).resize(size, Image.BILINEAR).save(path)


def _folder(tmp_path: Path) -> tuple[Path, list[set[str]], set[str]]:
    """3 clusters of 10 related images, 3 near-duplicate pairs (re-sized, darker copies), 2 unrelated images."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    (root / "sub").mkdir(parents=True)
    dups, outliers = [], set()
    for c in range(3):
        base = _image(rng)
        for i in range(10):
            _save(_image(rng, base, 0.12), root / f"c{c}_{i}.png")
        small = _image(rng, base, 0.12)
        _save(small, root / f"c{c}_orig.png", (192, 128))  # the larger one: kept
        _save(small * 0.97, root / "sub" / f"c{c}_copy.jpg")
        dups.append({str(root / f"c{c}_orig.png"), str(root / "sub" / f"c{c}_copy.jpg")})
    for j in range(2):
        g = np.linspace(0, 1, 16).reshape(4, 4)
        odd = np.stack([g, g.T, 1 - g], -1) if j == 0 else np.stack([1 - g.T, g, g * 0], -1)
        _save(odd, root / f"odd{j}.png")
        outliers.add(str(root / f"odd{j}.png"))
    (root / "broken.jpg").write_bytes(b"not a jpeg")
    (root / "notes.txt").write_text("not an image")
    return root, dups, outliers


def test_curate_finds_duplicates_and_outliers(tmp_path: Path) -> None:
    root, dups, outliers = _folder(tmp_path)
    cur = curate(root, model=_Embed(), duplicate=0.98, k=5, device="cpu", batch=7)
    assert len(cur.paths) == 3 * 12 + 2  # broken.jpg is reported, notes.txt is not an image
    assert list(cur.unreadable) == [str(root / "broken.jpg")]
    found = [{cur.paths[i] for i in g} for g in cur.groups]
    assert sorted(map(sorted, found)) == sorted(map(sorted, dups))
    for g in cur.groups:
        assert cur.paths[g[0]].endswith("orig.png")  # the most pixels first
        assert not cur.keep[g[1]]
    assert int(cur.keep.sum()) == len(cur.paths) - 3
    assert {cur.paths[i] for i in cur.outliers} == outliers
    assert torch.allclose(cur.embeddings.norm(dim=1), torch.ones(len(cur.paths)))


def test_curate_keeps_one_full_size_image_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch of 24 MP photos as full-size float tensors would need ~9 GB: each is resized right after decoding."""
    mod = importlib.import_module("fastforks.retrieval.curate")  # the package attribute is the function
    root, _, _ = _folder(tmp_path)
    alive: list[weakref.ref] = []

    def decode(image: object, device: torch.device) -> torch.Tensor:
        x = to_rgb_batch(image, device)
        alive.append(weakref.ref(x))
        return x

    class _Counting(_Embed):
        def __call__(self, x: torch.Tensor, size: tuple[int, int]) -> SimpleNamespace:
            assert sum(r() is not None for r in alive) <= 1
            return super().__call__(x, size)

    monkeypatch.setattr(mod, "to_rgb_batch", decode)
    cur = curate(root, model=_Counting(), duplicate=0.98, k=5, device="cpu", batch=16)
    assert len(alive) == len(cur.paths)


def test_curate_save_never_overwrites(tmp_path: Path) -> None:
    root, _, _ = _folder(tmp_path)
    cur = curate(root, model=_Embed(), duplicate=0.98, k=5, device="cpu")
    out = cur.save(tmp_path / "report", copy=True)
    report = json.loads((out / "curation.json").read_text())
    assert report["kept"] == int(cur.keep.sum())
    assert len(report["groups"]) == 3
    assert len((out / "keep.txt").read_text().splitlines()) == report["kept"]
    assert (out / "keep" / "c0_orig.png").is_file()
    assert not (out / "keep" / "sub" / "c0_copy.jpg").exists()
    assert (out / "keep" / "odd0.png").is_file()
    assert (root / "sub" / "c0_copy.jpg").is_file()  # nothing deleted
    with pytest.raises(InputError, match="never overwritten"):
        cur.save(out)


@pytest.mark.parametrize(
    ("name", "side"),
    [
        ("siglip2-b16-256", 256),
        ("siglip2-so400m14-378@1", 378),
        ("pe-core-l14-336", 336),
        ("clip-h14-378-dfn5b", 378),
        ("dinov2-vitb14-reg", 224),
        ("clip-l14-openai", 224),
        ("c-radio-v4-so400m", 224),
    ],
)
def test_curate_feeds_each_model_its_own_size(name: str, side: int) -> None:
    assert _native(name) == side


def test_curate_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="not a folder"):
        curate(tmp_path / "missing", model=_Embed(), device="cpu")
    with pytest.raises(InputError, match="no images"):
        curate(tmp_path, model=_Embed(), device="cpu")
    with pytest.raises(InputError, match="0 < duplicate"):
        curate(tmp_path, model=_Embed(), duplicate=0, device="cpu")
    _save(np.zeros((4, 4, 3)), tmp_path / "one.png")
    with pytest.raises(InputError, match="at least 2 readable"):
        curate(tmp_path, model=_Embed(), device="cpu")
    pair = [tmp_path / "one.png", tmp_path / "one.png"]
    with pytest.raises(InputError, match="twice"):
        curate(pair, model=_Embed(), device="cpu")


def test_outliers_need_a_real_gap() -> None:
    """One scene: densities within a few hundredths of each other are no outliers, an unrelated image is."""
    d = torch.tensor([0.92, 0.93, 0.91, 0.925, 0.915, 0.93, 0.84, 0.3])  # 0.84: an end of the orbit; 0.3: another scene
    keep = torch.ones(len(d), dtype=torch.bool)
    assert _outliers(d, keep, 3.0) == [7]
    keep[7] = False
    assert _outliers(d, keep, 3.0) == []
