"""The ComfyUI nodes of the task groups (integrations/comfyui/nodes_*.py): conversions and runs with stub models."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from test_comfyui import COMMERCIAL_PACK, PACK, pack  # noqa: F401 - the `pack` fixture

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


def test_geometry_helpers(pack: Any, tmp_path: Path) -> None:  # noqa: F811
    """Depth files in every format and unit, quoted Windows paths, and collision-free output names."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    convert = pack.convert
    d = np.full((4, 5), 2000, dtype=np.uint16)
    Image.fromarray(d).save(tmp_path / "d.png")
    np.save(tmp_path / "d.npy", d.astype(np.float32) / 1000)
    got = convert.read_depth(tmp_path / "d.png", "millimetres")
    assert got.shape == (4, 5)
    assert torch.allclose(got, torch.full((4, 5), 2.0))
    assert torch.allclose(convert.read_depth(tmp_path / "d.npy"), torch.full((4, 5), 2.0))
    with pytest.raises(ValueError, match="cannot read"):
        convert.read_depth(tmp_path / "d.exr")
    quoted = f'  "{tmp_path / "d.png"}"  '
    assert convert.resolve_file(quoted) == tmp_path / "d.png"
    assert convert.resolve_file("d.npy", tmp_path / "nowhere", tmp_path) == tmp_path / "d.npy"
    with pytest.raises(FileNotFoundError):
        convert.resolve_file("missing.png", tmp_path)
    first = convert.unique_path(tmp_path / "out", "my scene:1", ".ply")
    first.touch()
    assert first.name == "my_scene_1_00001.ply"
    assert convert.unique_path(tmp_path / "out", "my scene:1", ".ply").name == "my_scene_1_00002.ply"


def test_geometry_nodes_run(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Match, Multiview and DepthCompletion with stub models: outputs, JSON, files and path safety."""
    import sys  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    for module in (geo, pack.nodes):
        monkeypatch.setattr(module, "each", lambda n, fn: [fn(i) for i in range(n)])
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    base = {"model": "m", "backend": "auto", "dtype": "auto"}
    a, b = torch.rand(1, 20, 24, 3), torch.rand(1, 16, 20, 3)

    pts1, pts2 = torch.tensor([[2.0, 3.0], [10.0, 8.0], [5.0, 5.0]]), torch.tensor([[3.0, 3.0], [9.0, 7.0], [1.0, 1.0]])
    verified = SimpleNamespace(
        points1=pts1,
        points2=pts2,
        scores=torch.tensor([0.9, 0.8, 0.1]),
        inliers=torch.tensor([True, True, False]),
        inlier_ratio=0.67,
        geometry=SimpleNamespace(F=torch.eye(3), ok=True),
    )

    class Matcher:
        device = torch.device("cpu")
        sparse = True

        def __call__(self, _a: torch.Tensor, _b: torch.Tensor) -> Any:
            return SimpleNamespace(verify=lambda: verified)

    monkeypatch.setattr(geo, "load", lambda *_a, **_k: Matcher())
    shown, info = geo.Match().run(image1=a, image2=b, matches=100, max_lines=10, line_width=1, **base)
    assert shown.shape == (1, 20, 44, 3)  # side by side, as tall as the taller image
    got = json.loads(info)[0]
    assert got["inliers"] == [True, True, False]
    assert got["ok"] is True
    with pytest.raises(ValueError, match="needs one of each"):
        geo.Match().run(
            image1=a.expand(2, -1, -1, -1),
            image2=b.expand(3, -1, -1, -1),
            matches=100,
            max_lines=10,
            line_width=1,
            **base,
        )

    result = SimpleNamespace(
        depth=torch.rand(2, 16, 16),
        kind="metric",
        views=[0, 1],
        intrinsics=torch.eye(3).expand(2, 3, 3),
        cam_to_world=torch.eye(4).expand(2, 4, 4),
        save=lambda path: Path(path).write_text("ply"),
    )

    class Multi:
        device = torch.device("cpu")

        def __call__(self, views: torch.Tensor, *, reference: int) -> Any:
            assert views.shape[0] == 2
            assert reference == 1
            return result

    monkeypatch.setattr(geo, "load", lambda *_a, **_k: Multi())
    two = torch.rand(2, 16, 16, 3)
    kw = {"images": two, "reference": 1, "filename_prefix": "fastforks/scene", **base}
    depth, cams, path = geo.Multiview().run(export="ply", **kw)
    assert depth.shape == (2, 16, 16, 3)
    assert json.loads(cams)["kind"] == "metric"
    assert Path(path) == tmp_path / "out" / "fastforks" / "scene_00001.ply"
    assert Path(path).read_text() == "ply"
    assert geo.Multiview().run(export="none", **kw)[2] == ""
    with pytest.raises(ValueError, match="inside ComfyUI's output"):
        geo.Multiview().run(export="ply", **{**kw, "filename_prefix": "../escape"})
    with pytest.raises(ValueError, match="reference is view 5"):
        geo.Multiview().run(export="none", **{**kw, "reference": 5})

    (tmp_path / "in").mkdir()
    np.save(tmp_path / "in" / "sparse.npy", np.full((4, 4), 1500.0, dtype=np.float32))

    class Complete:
        device = torch.device("cpu")

        def __call__(self, _x: torch.Tensor, *, prompt_depth: torch.Tensor) -> Any:
            assert torch.allclose(prompt_depth, torch.full((4, 4), 1.5))
            return SimpleNamespace(depth=torch.rand(16, 16), inverse_depth=None)

    monkeypatch.setattr(geo, "load", lambda *_a, **_k: Complete())
    (dense,) = geo.DepthCompletion().run(image=b, depth_file="sparse.npy", unit="millimetres", **base)
    assert dense.shape == (1, 16, 16, 3)  # the stub's depth size


def test_volume_node_runs(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """VolumeSegment reads a file, writes labels into the output folder and previews one labelled slice."""
    import sys  # noqa: PLC0415

    vol_mod = pack.nodes_volume if hasattr(pack, "nodes_volume") else pack.nodes.nodes_volume
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "ct.nii.gz").touch()
    vol = np.random.default_rng(0).uniform(-500, 500, (6, 8, 8)).astype(np.float32)
    labels = torch.zeros(6, 8, 8, dtype=torch.uint8)
    labels[4, 2:5, 2:5] = 3
    monkeypatch.setattr(vol_mod.volume, "read_nifti", lambda p: (vol, SimpleNamespace(path=str(p))))
    result = SimpleNamespace(
        labels=labels,
        class_names={3: "liver", 7: "spleen"},
        save=lambda path: Path(path).write_text("nii"),
    )

    class Seg:
        device = torch.device("cpu")

        def __call__(self, x: np.ndarray, *, meta: Any) -> Any:
            assert x.shape == (6, 8, 8)
            assert meta.path.endswith("ct.nii.gz")
            return result

    monkeypatch.setattr(vol_mod, "load", lambda *_a, **_k: Seg())
    kw = {"model": "m", "backend": "auto", "dtype": "auto", "filename_prefix": "fastforks/labels"}
    path, classes, shown = vol_mod.VolumeSegment().run(volume_path="ct.nii.gz", preview_slice="most labelled", **kw)
    assert Path(path) == tmp_path / "out" / "fastforks" / "labels_00001.nii.gz"
    assert Path(path).read_text() == "nii"
    assert json.loads(classes) == {"3": "liver"}  # only the labels that occur
    assert shown.shape == (1, 8, 8, 3)
    assert shown[0, 3, 3, 0] != shown[0, 3, 3, 1]  # coloured on the labelled slice
    with pytest.raises(FileNotFoundError):
        vol_mod.VolumeSegment().run(volume_path="nope.nii", preview_slice="middle", **kw)
