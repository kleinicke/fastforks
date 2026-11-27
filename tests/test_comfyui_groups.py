"""The ComfyUI nodes of the task groups (integrations/comfyui/nodes_*.py): conversions and runs with stub models."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import torch

from test_comfyui import COMMERCIAL_PACK, PACK, pack  # noqa: F401 - the `pack` fixture

if TYPE_CHECKING:
    import pytest

_ = COMMERCIAL_PACK


def test_commercial_publish_copies_every_module() -> None:
    """The commercial pack bundles the implementation with `cp ../comfyui/*.py`: no module may be left out."""
    readme = (PACK.parent / "comfyui-commercial" / "README.md").read_text(encoding="utf-8")
    assert "cp ../comfyui/*.py fastforks_comfyui/" in readme
    for f in PACK.glob("*.py"):
        if f.name != "__init__.py":
            assert re.fullmatch(r"[a-z_]+\.py", f.name), f.name  # a plain module the glob copies, not a data file


def test_pca_image_and_quads(pack: Any) -> None:  # noqa: F811
    """PCA map: RGB in [0, 1] at the requested size; a constant map is gray. Quads are drawn in green."""
    convert = pack.convert
    grid = torch.randn(16, 3, 4)
    out = convert.pca_image(grid, (6, 8))
    assert out.shape == (3, 6, 8)
    assert out.min() >= 0
    assert out.max() <= 1
    assert torch.allclose(convert.pca_image(torch.ones(5, 2, 2), (4, 4)), torch.full((3, 4, 4), 0.5))
    img = torch.zeros(3, 20, 20)
    drawn = convert.draw_quads(img, torch.tensor([[[2.0, 2.0], [17.0, 2.0], [17.0, 17.0], [2.0, 17.0]]]), width=1)
    assert drawn.shape == img.shape
    assert drawn[1].max() == 1
    assert drawn[0].max() == 0


def test_vision_nodes_run(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Calibrate, OCR and Features read the result fields of their library tasks."""
    vision = pack.nodes_vision if hasattr(pack, "nodes_vision") else pack.nodes.nodes_vision
    for module in (vision, pack.nodes):  # no ComfyUI progress bar here
        monkeypatch.setattr(module, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(2, 20, 20, 3)
    base = {"model": "m", "backend": "auto", "dtype": "auto"}

    calib = SimpleNamespace(
        intrinsics=torch.eye(3),
        vfov=torch.tensor(0.7),
        roll=None,
        pitch=None,
        gravity=None,
    )

    class Calib:
        device = torch.device("cpu")

        def __call__(self, _x: torch.Tensor) -> Any:
            return calib

    monkeypatch.setattr(vision, "load", lambda *_a, **_k: Calib())
    (text,) = vision.Calibrate().run(image=img, **base)
    got = json.loads(text)
    assert len(got) == 2
    assert set(got[0]) == {"intrinsics", "vfov"}  # roll / pitch / gravity only where the model gives them

    ocr = SimpleNamespace(
        boxes=torch.tensor([[[2.0, 2.0], [17.0, 2.0], [17.0, 9.0], [2.0, 9.0]]]),
        texts=["hello"],
        scores=torch.tensor([0.9]),
    )

    class Ocr:
        device = torch.device("cpu")

        def __call__(self, _x: torch.Tensor) -> Any:
            return ocr

    monkeypatch.setattr(vision, "load", lambda *_a, **_k: Ocr())
    texts, boxes, overlay = vision.OCR().run(image=img, line_width=1, **base)
    assert texts == "hello\n\nhello"
    assert json.loads(boxes)[0][0]["text"] == "hello"
    assert overlay.shape == img.shape

    class Feat:
        device = torch.device("cpu")

        def __call__(self, _x: torch.Tensor, *, size: Any) -> Any:
            assert size == 56
            return SimpleNamespace(feature_map=lambda: torch.randn(8, 4, 4))

    monkeypatch.setattr(vision, "load", lambda *_a, **_k: Feat())
    (maps,) = vision.Features().run(image=img, size=56, **base)
    assert maps.shape == img.shape
    _ = Path
