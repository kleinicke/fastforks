"""AnyLine: the card and the line-art helpers (Gaussian blur, median, small-object removal) vs references."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fastforks._core import registry
from fastforks.edges.models.anyline.model import gaussian_blur, median_above, remove_small


def test_card() -> None:
    cards = {v.id: c for c, v in registry.cards("edges").values() if c.family == "anyline"}
    assert sorted(cards) == ["anyline"]
    assert cards["anyline"].options["short_side"] == 1280


def _components(fg: np.ndarray) -> np.ndarray:
    """4-connected component sizes per pixel of a 2D bool mask (breadth-first search)."""
    size = np.zeros(fg.shape, int)
    seen = np.zeros(fg.shape, bool)
    h, w = fg.shape
    for i, j in zip(*np.nonzero(fg), strict=True):
        if seen[i, j]:
            continue
        todo, comp = [(i, j)], []
        seen[i, j] = True
        while todo:
            a, b = todo.pop()
            comp.append((a, b))
            for c, d in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                if 0 <= c < h and 0 <= d < w and fg[c, d] and not seen[c, d]:
                    seen[c, d] = True
                    todo.append((c, d))
        for a, b in comp:
            size[a, b] = len(comp)
    return size


def test_remove_small_is_exact() -> None:
    g = torch.Generator().manual_seed(0)
    for p in (0.0, 0.3, 0.45, 0.55, 0.7, 1.0):  # empty / full and components of varied sizes near percolation
        fg = torch.rand(3, 40, 56, generator=g) < p
        want = np.stack([_components(m) >= 12 for m in fg.numpy()]) & fg.numpy()
        assert (remove_small(fg).numpy() == want).all()


def test_gaussian_blur_and_median() -> None:
    cv2 = __import__("cv2")
    x = torch.rand(1, 3, 37, 50, generator=torch.Generator().manual_seed(1)) * 255
    want = cv2.GaussianBlur(x[0].permute(1, 2, 0).numpy(), (0, 0), 2.0)
    torch.testing.assert_close(gaussian_blur(x)[0].permute(1, 2, 0), torch.from_numpy(want), rtol=0, atol=1e-3)
    v = torch.tensor([[1.0, 5, 4, 9, 2, 7], [0, 1, 2, 3, 3, 3], [4, 6, 0, 0, 0, 0]])
    got = median_above(v, 3).tolist()
    assert got[0] == np.median([5, 4, 9, 7])
    assert math.isnan(got[1])
    assert got[2] == 5


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 2, 3, 1001, 65536])
def test_median_on_the_gpu_equals_the_sorted_one(n: int) -> None:
    """The median from histograms of the bits is the exact one: spread, squeezed, repeated, large and no values."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x = torch.rand(n, generator=torch.Generator().manual_seed(n)) * 255
    v = torch.stack((x, x**3 / 255**2, x.floor(), (x / 9).exp(), x * 0))
    torch.testing.assert_close(median_above(v.cuda(), 3).cpu(), median_above(v, 3), rtol=0, atol=0, equal_nan=True)


def test_exported_median_matches_sorted_values() -> None:
    """The export-only sort-free median handles even, odd, repeated, and empty selections."""

    class Median(torch.nn.Module):
        def forward(self, values: torch.Tensor) -> torch.Tensor:
            return median_above(values, 3)

    values = torch.tensor(
        [
            [1.0, 5, 4, 9, 2, 7],
            [0, 1, 2, 3, 3, 3],
            [4, 6, 0, 0, 0, 0],
            [7, 7, 7, 7, 4, 1],
            [3.1, 3.2, 4.2, 4.3, 5.1, 5.2],
        ]
    )
    model = Median().eval()
    exported = torch.export.export(model, (values,)).module()
    torch.testing.assert_close(exported(values), model(values), rtol=0, atol=1e-6, equal_nan=True)
