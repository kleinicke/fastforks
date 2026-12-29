"""The Gaussian-splat preparation nodes: blur filter and the SfM model -> training dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fastforks.matching.colmap import ColmapImage, ColmapModel, read_colmap_model
from fastforks.stereo.geometry.cameras import Pinhole, PinholeOpenCV
from test_comfyui import COMMERCIAL_PACK, pack  # noqa: F401 - the `pack` fixture

_ = COMMERCIAL_PACK


def _mod(pack: Any) -> Any:  # noqa: F811
    return pack.nodes_gsprep if hasattr(pack, "nodes_gsprep") else pack.nodes.nodes_gsprep


def _size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _photo(seed: int, size: tuple[int, int] = (48, 32)) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def _folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)


def test_sharp_filter_drops_the_blurry_photos(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Blurred copies score lower; the kept photos are copied under the same names."""
    mod = _mod(pack)
    _folders(monkeypatch, tmp_path)
    photos = tmp_path / "in" / "p"
    photos.mkdir(parents=True)
    for i in range(4):
        image = _photo(i)
        (image.filter(ImageFilter.GaussianBlur(3)) if i == 3 else image).save(photos / f"{i}.png")
    folder, scores = mod.SharpFilter().run(images_folder="p", keep_fraction=0.75, min_score=0.0, filename_prefix="x/s")
    info = json.loads(scores)
    assert info["dropped"] == ["3.png"]
    assert sorted(f.name for f in Path(folder).iterdir()) == ["0.png", "1.png", "2.png"]
    assert info["scores"]["3.png"] < min(info["scores"][f"{i}.png"] for i in range(3))
    with pytest.raises(ValueError, match="min_score"):
        mod.SharpFilter().run(images_folder="p", keep_fraction=1.0, min_score=1e6, filename_prefix="x/s")


def test_undistort_keeps_pinholes_and_straightens_lenses(pack: Any) -> None:  # noqa: F811
    """A pinhole is untouched; a lens with k1 = 0 resamples to the same pixels; barrel distortion moves the border."""
    mod = _mod(pack)
    image = _photo(0, (64, 48))
    same, cam = mod.undistort(image, Pinhole(64, 48, 50.0, 50.0, 31.5, 23.5))
    assert same is image
    assert cam.cx == 31.5
    flat, _ = mod.undistort(image, PinholeOpenCV(64, 48, 50.0, 50.0, 31.5, 23.5))
    assert np.abs(np.asarray(flat, int) - np.asarray(image, int)).max() <= 1
    lens = PinholeOpenCV(64, 48, 50.0, 50.0, 31.5, 23.5, k1=-0.3)
    out, new = mod.undistort(image, lens)
    assert (out.size, new.fx) == (image.size, 50.0)
    assert np.asarray(out, int)[24, 32].tolist() == np.asarray(image, int)[24, 32].tolist()  # the centre stays
    assert np.abs(np.asarray(out, int) - np.asarray(image, int)).max() > 0


def test_gaussian_splat_dataset_roundtrip(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """The written COLMAP text model reads back with the same poses and points; images and transforms match."""
    mod = _mod(pack)
    _folders(monkeypatch, tmp_path)
    photos = tmp_path / "in" / "p"
    photos.mkdir(parents=True)
    (tmp_path / "in" / "m").mkdir()
    cam = PinholeOpenCV(48, 32, 40.0, 41.0, 23.0, 15.0, k1=-0.1)
    images = {}
    for i in range(2):
        _photo(i).save(photos / f"{i}.png")
        w2c = np.eye(4)
        w2c[:3, 3] = (0.1 * i, 0.0, 1.0)
        images[i + 1] = ColmapImage(f"{i}.png", 1, w2c, np.zeros((0, 2)), np.zeros(0, np.int64))
    xyz = np.array([[0.0, 0.0, 2.0], [1.0, 0.5, 3.0]])
    model = ColmapModel(
        tmp_path,
        {1: cam},
        images,
        np.array([5, 7]),
        xyz,
        np.array([[1, 2, 3], [4, 5, 6]], np.uint8),
        np.array([0.5, 0.25]),
    )
    monkeypatch.setattr(mod.convert, "read_colmap_model", lambda _p: model)
    out, stats = mod.GaussianSplatDataset().run(
        model_path="m", images_folder="p", downscale="2, 4", filename_prefix="x/d"
    )
    assert json.loads(stats)["images"] == 2
    root = Path(out)
    assert _size(root / "images" / "0.png") == (48, 32)
    assert _size(root / "images_2" / "1.png") == (24, 16)
    assert _size(root / "images_4" / "1.png") == (12, 8)
    back = read_colmap_model(root / "sparse" / "0")
    assert isinstance(back.cameras[1], Pinhole)
    assert (back.cameras[1].fx, back.cameras[1].cx) == (40.0, 23.5)
    assert np.allclose(back.images[2].world_to_cam, images[2].world_to_cam, atol=1e-9)
    assert np.allclose(back.points, xyz)
    assert back.point_ids.tolist() == [5, 7]
    frames = json.loads((root / "transforms.json").read_text())["frames"]
    assert [f["file_path"] for f in frames] == ["images/0.png", "images/1.png"]
    assert frames[0]["cx"] == 24.0
    assert (root / "sparse_pc.ply").is_file()
    with pytest.raises(ValueError, match="integers"):
        mod.GaussianSplatDataset().run(model_path="m", images_folder="p", downscale="a", filename_prefix="x/d")
    with pytest.raises(ValueError, match="at least 2"):
        mod.GaussianSplatDataset().run(model_path="m", images_folder="p", downscale="1", filename_prefix="x/d")


@pytest.mark.parametrize(
    "name", ["../../secret/a.png", "{root}/secret/a.png", "x/../../../secret/a.png", "..\\a.png", "C:a.png"]
)
def test_a_model_cannot_name_images_outside_the_photo_folder(
    pack: Any,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
) -> None:
    """The names in a COLMAP model are paths the node reads and writes: none may leave its folders."""
    mod = _mod(pack)
    _folders(monkeypatch, tmp_path)
    for d in ("in/p", "in/m", "secret"):
        (tmp_path / d).mkdir(parents=True)
    _photo(0).save(tmp_path / "secret" / "a.png")
    before = (tmp_path / "secret" / "a.png").read_bytes()
    (tmp_path / "in/m/cameras.txt").write_text("1 SIMPLE_RADIAL 48 32 40 24 16 0.1\n")
    (tmp_path / "in/m/images.txt").write_text(f"1 1 0 0 0 0 0 0 1 {name.format(root=tmp_path.as_posix())}\n\n")
    (tmp_path / "in/m/points3D.txt").write_text("")
    with pytest.raises(ValueError, match="leaves the photo folder"):
        mod.GaussianSplatDataset().run(model_path="m", images_folder="p", downscale="", filename_prefix="x/d")
    assert (tmp_path / "secret" / "a.png").read_bytes() == before
    assert list(tmp_path.rglob("*.png")) == [tmp_path / "secret" / "a.png"]
