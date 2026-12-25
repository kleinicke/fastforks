"""Foreground colours of a cut-out (`MattingResult.foreground`, `save(image=)`), without weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks._core.errors import InputError
from fastforks.matting import MattingResult
from fastforks.matting.foreground import _sum

if TYPE_CHECKING:
    from pathlib import Path


def _scene() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A soft disc on another colour, both changing slowly: the photo, its alpha and the true colours."""
    y, x = torch.meshgrid(torch.arange(120.0), torch.arange(160.0), indexing="ij")
    alpha = ((50 - torch.hypot(y - 60, x - 80)) / 12 + 0.5).clamp(0, 1)
    fg = torch.stack([0.8 + x / 1000, 0.3 + y / 800, 0.2 + x / 1200])
    bg = torch.stack([0.1 + y / 900, 0.7 - x / 900, 0.8 - y / 700])
    return alpha * fg + (1 - alpha) * bg, alpha, fg


def test_foreground_colours() -> None:
    """In half-transparent pixels the error on a new background falls to a fifth; opaque pixels stay as they are."""
    photo, alpha, fg = _scene()
    r = MattingResult(alpha, "test@1", "portable")
    got = r.foreground(photo)
    assert isinstance(got, torch.Tensor)
    soft = (alpha > 0.05) & (alpha < 0.95)
    before, after = ((alpha * (c - fg).abs())[:, soft].mean() for c in (photo, got))
    assert after < before / 5
    torch.testing.assert_close(got[:, alpha == 1], photo[:, alpha == 1])
    batch = MattingResult(alpha.expand(2, -1, -1), "test@1", "portable").foreground(photo.expand(2, -1, -1, -1))
    torch.testing.assert_close(batch[1], got)
    host = r.to("numpy").foreground(photo)
    np.testing.assert_allclose(host, got.numpy())
    with pytest.raises(InputError, match="does not match the alpha"):
        r.foreground(photo[:, :-1])


def test_window_sums() -> None:
    """The running sums equal plain window sums, also at the borders and for windows larger than the image."""
    x = torch.rand(2, 30, 41)
    for n in (6, 90):
        padded = torch.nn.functional.pad(x[None].double(), (n // 2, n - 1 - n // 2) * 2)
        want = torch.nn.functional.avg_pool2d(padded, n, 1)[0] * n * n
        torch.testing.assert_close(_sum(x, n).double(), want, atol=1e-3, rtol=0)


def test_save_a_cut_out(tmp_path: Path) -> None:
    photo, alpha, _ = _scene()
    r = MattingResult(alpha, "test@1", "portable")
    r.save(tmp_path / "cut.png", image=photo)
    rgba = np.asarray(Image.open(tmp_path / "cut.png"))
    assert rgba.shape == (120, 160, 4)
    np.testing.assert_allclose(rgba[..., 3] / 255, alpha, atol=0.003)
    np.testing.assert_allclose(rgba[60, 80, :3] / 255, photo[:, 60, 80], atol=0.003)
    r.save(tmp_path / "alpha.npy")
    assert np.load(tmp_path / "alpha.npy").shape == (120, 160)
    with pytest.raises(InputError, match="png"):
        r.save(tmp_path / "cut.jpg", image=photo)
