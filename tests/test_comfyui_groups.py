"""The ComfyUI nodes of the task groups (integrations/comfyui/nodes_*.py): conversions and runs with stub models."""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import fastforks
from fastforks._core.labels import label_set
from fastforks.depth import DepthResult
from fastforks.detection._tracks import ObjectTracks
from fastforks.pose import Anonymized, PoseVideo
from fastforks.promptable_segmentation import VideoInstances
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


def test_video_features(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Video features: the clip goes to `video` once; the embedding is JSON, the map has one frame per tubelet."""
    vision = pack.nodes_vision if hasattr(pack, "nodes_vision") else pack.nodes.nodes_vision
    monkeypatch.setattr(vision, "each", lambda n, fn: [fn(i) for i in range(n)])
    seen = {}

    class Vid:
        device = torch.device("cpu")

        def video(self, x: torch.Tensor, *, size: Any) -> Any:
            seen["shape"], seen["size"] = tuple(x.shape), size
            return SimpleNamespace(pooler_output=torch.arange(3.0), feature_map=lambda: torch.randn(8, 2, 4, 4))

    monkeypatch.setattr(vision, "load", lambda *_a, **_k: Vid())
    clip = torch.rand(4, 32, 48, 3)
    emb, maps = vision.VideoFeatures().run(
        frames=clip, model="vjepa2-vitl-fpc64-256", backend="auto", dtype="auto", size=0
    )
    assert seen == {"shape": (4, 3, 32, 48), "size": None}
    assert emb == "[0.0, 1.0, 2.0]"
    assert maps.shape == (2, 32, 48, 3)


def test_text_query_and_verify_faces(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Text query: ranked images and JSON per query; verify faces: input checks before any model work."""
    vision = pack.nodes_vision if hasattr(pack, "nodes_vision") else pack.nodes.nodes_vision

    class Ret:
        device = torch.device("cpu")

        def encode_image(self, x: torch.Tensor) -> torch.Tensor:
            return x.mean().reshape(1)

        def search(self, texts: list[str], desc: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
            idx = desc.reshape(-1).argsort(descending=True)[:k]
            return torch.stack([desc.reshape(-1)[idx]] * len(texts)), torch.stack([idx] * len(texts))

    monkeypatch.setattr(vision, "load", lambda *_a, **_k: Ret())
    imgs = torch.stack([torch.full((8, 8, 3), v) for v in (0.1, 0.9, 0.5)])
    out, ranked = vision.TextQuery().run(
        image=imgs, text="a\nb", model="m", backend="auto", dtype="auto", mode="search", k=2, template="{}"
    )
    assert torch.equal(ranked[:, 0, 0, 0], torch.tensor([0.9, 0.5]))
    assert '"query"' in out
    with pytest.raises(ValueError, match="text is empty"):
        vision.TextQuery().run(
            image=imgs, text=" \n", model="m", backend="auto", dtype="auto", mode="search", k=2, template="{}"
        )
    with pytest.raises(ValueError, match="image_b has 2 images"):
        vision.VerifyFaces().run(image_a=imgs, image_b=imgs[:2], model="m", backend="auto", dtype="auto", threshold=0.3)


def test_geometry_helpers(pack: Any, tmp_path: Path) -> None:  # noqa: F811
    """Depth files in every format and unit, and collision-free output names."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    convert = pack.convert
    d = np.full((4, 5), 2000, dtype=np.uint16)
    Image.fromarray(d).save(tmp_path / "d.png")
    np.save(tmp_path / "d.npy", d.astype(np.float32) / 1000)
    got = convert.read_depth(tmp_path / "d.png", "mm")
    assert got.shape == (4, 5)
    assert torch.allclose(got, torch.full((4, 5), 2.0))
    assert torch.allclose(convert.read_depth(tmp_path / "d.npy"), torch.full((4, 5), 2.0))
    with pytest.raises(ValueError, match="cannot read"):
        convert.read_depth(tmp_path / "d.exr")
    first = convert.unique_path(tmp_path / "out", "my scene:1", ".ply")
    first.touch()
    assert first.name == "my_scene_1_00001.ply"
    assert convert.unique_path(tmp_path / "out", "my scene:1", ".ply").name == "my_scene_1_00002.ply"


def test_paths_stay_in_comfyui_folders(pack: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Paths are relative to the input, then the output folder; outside them only in the folders the owner lists."""
    convert = pack.convert
    inp, out, other = tmp_path / "in", tmp_path / "out", tmp_path / "other"
    for d in (inp / "sub", out, other):
        d.mkdir(parents=True)
    for f in (inp / "sub" / "a.npy", out / "b.npy", other / "c.npy"):
        f.touch()
    roots = (inp, out)
    assert convert.resolve_path(' "sub\\a.npy" ', "f", folders=roots) == inp / "sub" / "a.npy"  # quotes, Windows "\"
    assert convert.resolve_path("b.npy", "f", folders=roots) == out / "b.npy"
    assert convert.resolve_path(str(inp / "sub" / "a.npy"), "f", folders=roots) == inp / "sub" / "a.npy"
    assert convert.resolve_path("sub", "f", kind="folder", folders=roots) == inp / "sub"
    for outside in (str(other / "c.npy"), "../other/c.npy", "C:\\data\\c.npy", "~/c.npy"):
        with pytest.raises(ValueError, match=f"depth_file: .* list its folder under `{convert.PATHS_KEY}`"):
            convert.resolve_path(outside, "depth_file", folders=roots)
    with pytest.raises(ValueError, match="depth_file: empty; type the name of a file"):
        convert.resolve_path(' "" ', "depth_file", folders=roots)
    with pytest.raises(FileNotFoundError, match="f: 'sub' is a folder; a file is needed"):
        convert.resolve_path("sub", "f", folders=roots)
    with pytest.raises(FileNotFoundError, match=r"f: no file 'x\.npy' in"):
        convert.resolve_path("x.npy", "f", folders=roots)
    monkeypatch.setattr(pack.fp, "get_input_directory", lambda: str(inp), raising=False)
    monkeypatch.setattr(pack.fp, "get_output_directory", lambda: str(out), raising=False)
    monkeypatch.delitem(pack.fp.paths, convert.PATHS_KEY, raising=False)
    assert convert.comfy_folders() == (str(inp), str(out))
    monkeypatch.setitem(pack.fp.paths, convert.PATHS_KEY, [str(other)])
    assert convert.resolve_path(str(other / "c.npy"), "f") == other / "c.npy"
    assert convert.resolve_path("c.npy", "f") == other / "c.npy"
    with pytest.raises(ValueError, match="outside the allowed folders"):
        convert.resolve_path(str(tmp_path / "secret"), "f")


def test_geometry_nodes_run(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811, PLR0915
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
    shown, info, homography, pose = geo.Match().run(
        image1=a, image2=b, max_matches=100, max_lines=10, line_width=1, focal=30.0, **base
    )
    assert shown.shape == (1, 20, 44, 3)  # side by side, as tall as the taller image
    got = json.loads(info)[0]
    assert got["inliers"] == [True, True, False]
    assert got["ok"] is True
    assert json.loads(homography)[0]["ok"] is False  # three matches: no model, no crash
    assert json.loads(pose)[0]["ok"] is False
    _, _, _, no_pose = geo.Match().run(image1=a, image2=b, max_matches=100, max_lines=10, line_width=1, **base)
    assert json.loads(no_pose) == [None]  # no focal length: no pose

    def too_few() -> Any:
        msg = "too few matches"
        raise pack.nodes.fastforks.FastforksError(msg)

    failing = SimpleNamespace(verify=too_few, matches=lambda: (pts1[:2], pts2[:2]))
    monkeypatch.setattr(Matcher, "__call__", lambda *_: failing)
    _, info, *_ = geo.Match().run(image1=a, image2=b, max_matches=100, max_lines=10, line_width=1, **base)
    failed = json.loads(info)[0]
    assert failed.keys() == got.keys()  # the same keys on success and failure
    assert (failed["ok"], failed["error"], got["error"]) == (False, "too few matches", None)
    with pytest.raises(ValueError, match="needs one of each"):
        geo.Match().run(
            image1=a.expand(2, -1, -1, -1),
            image2=b.expand(3, -1, -1, -1),
            max_matches=100,
            max_lines=10,
            line_width=1,
            **base,
        )

    result = SimpleNamespace(
        depth=torch.stack([torch.ones(16, 16), torch.full((16, 16), 2.0)]),  # a near and a far view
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
    kw = {"images": two, "reference_view": 1, "filename_prefix": "fastforks/scene", **base}
    depth, cams, path, raw = geo.Multiview().run(export="ply", **kw)
    assert depth.shape == raw.shape == (2, 16, 16, 3)
    assert raw[0].max() < raw[1].min()  # the depths themselves
    assert depth[0].min() == 1.0  # one scale for all views: the near one white, the far one black
    assert depth[1].max() == 0.0
    assert json.loads(cams)["kind"] == "metric"
    assert Path(path) == tmp_path / "out" / "fastforks" / "scene_00001.ply"
    assert Path(path).read_text() == "ply"
    assert geo.Multiview().run(export="none", **kw)[2] == ""
    with pytest.raises(ValueError, match="inside ComfyUI's output"):
        geo.Multiview().run(export="ply", **{**kw, "filename_prefix": "../escape"})
    with pytest.raises(ValueError, match="reference_view: 5 is not one of the 2 views"):
        geo.Multiview().run(export="none", **{**kw, "reference_view": 5})

    (tmp_path / "in").mkdir()
    np.save(tmp_path / "in" / "sparse.npy", np.full((4, 4), 1500.0, dtype=np.float32))

    class Complete:
        device = torch.device("cpu")

        def __call__(self, _x: torch.Tensor, *, prompt_depth: torch.Tensor) -> Any:
            assert torch.allclose(prompt_depth, torch.full((4, 4), 1.5))
            return SimpleNamespace(depth=5 + torch.rand(16, 16), inverse_depth=None)

    monkeypatch.setattr(geo, "load", lambda *_a, **_k: Complete())
    dense, raw = geo.DepthCompletion().run(image=b, depth_file="sparse.npy", unit="mm", **base)
    assert dense.shape == raw.shape == (1, 16, 16, 3)  # the stub's depth size
    assert raw.min() >= 5  # metres, not scaled or clamped


def test_register_clouds_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Register clouds: PLYs from the input folder, the transform as JSON, the merged PLY in the output folder."""
    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    node = pack.NODE_CLASS_MAPPINGS["FastforksRegisterClouds"]
    spec = node.INPUT_TYPES()
    assert all("tooltip" in opts for _, opts in spec["required"].values())
    assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)
    assert "FastforksRegisterClouds" in pack.commercial.NODE_CLASS_MAPPINGS
    gen = torch.Generator().manual_seed(0)
    u = torch.rand(800, 2, generator=gen)
    cloud = torch.stack([u[:, 0], u[:, 1], 0.3 * torch.sin(4 * u[:, 0]) * torch.cos(3 * u[:, 1])], 1)
    (tmp_path / "in").mkdir()
    rgb = torch.full((800, 3), 200, dtype=torch.uint8)
    fastforks.stereo.geometry.write_ply(tmp_path / "in" / "a.ply", cloud, rgb)
    fastforks.stereo.geometry.write_ply(tmp_path / "in" / "b.ply", cloud + torch.tensor([0.02, 0.0, 0.0]), rgb)
    kw = {"source_file": "a.ply", "target_file": "b.ply", "filename_prefix": "reg/scan"}
    text, path = geo.RegisterClouds().run(mode="icp", voxel=0.02, **kw)
    out = json.loads(text)
    assert abs(out["matrix"][0][3] - 0.02) < 0.005
    assert Path(path).parent == tmp_path / "out" / "reg"
    xyz, colors = fastforks.stereo.geometry.read_ply(path)
    assert xyz.shape == (1600, 3) and colors is not None  # noqa: PT018
    seen: dict[str, Any] = {}

    def register(a: torch.Tensor, b: torch.Tensor, *, voxel: float | None) -> Any:
        seen.update(voxel=voxel, n=len(a))
        r, t = torch.eye(3), torch.zeros(3)
        return fastforks.stereo.geometry.Registration(r, t, torch.tensor(0.5), torch.tensor(0.01), torch.tensor(42))

    monkeypatch.setattr(geo.geometry, "register", register)
    text, _ = geo.RegisterClouds().run(mode="global", voxel=0.0, **kw)
    assert (seen, json.loads(text)["matches"]) == ({"voxel": None, "n": 800}, 42)
    (tmp_path / "in" / "c.ply").write_text("nope")
    with pytest.raises(Exception, match="not a PLY"):
        geo.RegisterClouds().run(mode="global", voxel=0.0, **(kw | {"target_file": "c.ply"}))


def test_hand_eye_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Hand-eye calibration: a JSON of poses from the input folder in, the recovered camera -> gripper out."""
    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    node = pack.NODE_CLASS_MAPPINGS["FastforksHandEyeCalibration"]
    assert all("tooltip" in opts for _, opts in node.INPUT_TYPES()["required"].values())
    assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)
    assert "FastforksHandEyeCalibration" in pack.commercial.NODE_CLASS_MAPPINGS
    gen = torch.Generator().manual_seed(1)

    def pose(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        m = torch.eye(4, dtype=torch.float64)
        m[:3, :3], m[:3, 3] = torch.linalg.matrix_exp(r), t
        return m

    def skew(w: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((), dtype=torch.float64)
        return torch.stack([z, -w[2], w[1], w[2], z, -w[0], -w[1], w[0], z]).view(3, 3)

    x = pose(
        skew(torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)), torch.tensor([0.02, 0.01, 0.05], dtype=torch.float64)
    )
    y = pose(
        skew(torch.tensor([0.0, 0.5, 0.1], dtype=torch.float64)), torch.tensor([0.6, 0.1, 0.0], dtype=torch.float64)
    )
    robot, board = [], []
    for _ in range(8):
        w = torch.randn(3, generator=gen, dtype=torch.float64) * 0.5
        g = pose(
            skew(w),
            torch.randn(3, generator=gen, dtype=torch.float64) * 0.1 + torch.tensor([0.4, 0, 0.3], dtype=torch.float64),
        )
        robot.append(g)
        board.append(torch.linalg.inv(x) @ torch.linalg.inv(g) @ y)  # G X B = Y
    (tmp_path / "p.json").write_text(
        json.dumps({"robot_poses": [m.tolist() for m in robot], "board_poses": [m.tolist() for m in board]})
    )
    (text,) = geo.HandEyeCalibration().run(poses_file="p.json", mode="eye_in_hand", refine="auto")
    out = json.loads(text)
    assert torch.allclose(torch.tensor(out["matrix"]), x.float(), atol=1e-4) and out["used"] == 8  # noqa: PT018
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(ValueError, match="robot_poses"):
        geo.HandEyeCalibration().run(poses_file="bad.json", mode="eye_in_hand", refine="auto")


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
    path, classes, shown = vol_mod.VolumeSegment().run(volume_path="ct.nii.gz", preview_slice="most_labelled", **kw)
    assert Path(path) == tmp_path / "out" / "fastforks" / "labels_00001.nii.gz"
    assert Path(path).read_text() == "nii"
    assert json.loads(classes) == {"3": "liver"}  # only the labels that occur
    assert shown.shape == (1, 8, 8, 3)
    assert shown[0, 3, 3, 0] != shown[0, 3, 3, 1]  # coloured on the labelled slice
    with pytest.raises(FileNotFoundError):
        vol_mod.VolumeSegment().run(volume_path="nope.nii", preview_slice="middle", **kw)


def test_sfm_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811, PLR0915
    """SfM: two model dropdowns in both packs, loaded models and progress reach `sfm.reconstruct`, a unique folder."""
    import sys  # noqa: PLC0415

    sfm_mod = pack.nodes_sfm if hasattr(pack, "nodes_sfm") else pack.nodes.nodes_sfm
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    (tmp_path / "in" / "photos").mkdir(parents=True)
    bars: list[tuple[int, int]] = []

    class Bar:
        def __init__(self, total: int) -> None:
            assert total == 4

        def update_absolute(self, done: int, total: int) -> None:
            bars.append((done, total))

    utils = SimpleNamespace(ProgressBar=Bar)
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    node = pack.NODE_CLASS_MAPPINGS["FastforksSfM"]
    spec = node.INPUT_TYPES()["required"]
    matchers, retrievals = spec["matcher"][0], spec["retrieval"][0]
    assert sfm_mod.sfm.DEFAULT_MATCHER in {pack.nodes.model_id(m) for m in matchers}
    assert retrievals[-1] == sfm_mod.NO_RETRIEVAL
    com = pack.commercial.NODE_CLASS_MAPPINGS["FastforksSfM"].INPUT_TYPES()["required"]
    assert set(com["matcher"][0]) <= set(matchers)  # the commercial pack lists a subset
    assert all("[non-commercial]" not in m for m in com["matcher"][0])
    assert node.VALIDATE_INPUTS(matcher=matchers[0], retrieval=sfm_mod.NO_RETRIEVAL) is True
    assert node.VALIDATE_INPUTS(matcher="nonsense-model") != True  # noqa: E712 - a reason, not True
    assert "no MLX path" in node.VALIDATE_INPUTS(backend="mlx portable")  # an old name maps, then a clear refusal
    assert "mlx" not in spec["backend"][0]
    assert all("tooltip" in opts for _, opts in spec.values())

    loaded: list[str] = []
    monkeypatch.setattr(sfm_mod, "load", lambda label, _b, dtype: loaded.append((label, dtype)) or label)
    seen: dict[str, Any] = {}

    def reconstruct(src: Path, out: Path, **kw: Any) -> Any:
        seen.update(kw, src=src, out=out)
        kw["progress"]("retrieval", 0)
        kw["progress"]("matching", 1)
        db = SimpleNamespace(images=5, pairs=7, verified=6, seconds={"matching": 1.0})
        return SimpleNamespace(database=db, models=1, registered=5, points=99, seconds=2.0, model=out / "sparse" / "0")

    monkeypatch.setattr(sfm_mod.sfm, "reconstruct", reconstruct)
    kw = {
        "images_folder": "photos",
        "matcher": matchers[0],
        "retrieval": sfm_mod.NO_RETRIEVAL,
        "backend": "auto",
        "dtype": "auto",
        "pairs_per_image": 5,
        "ransac_px": 4.0,
        "single_camera": True,
        "mapper": "global",
        "filename_prefix": "fastforks/sfm",
    }
    path, stats = node().run(**kw)
    assert loaded == [(matchers[0], "auto")]  # no retrieval model loaded for "none"
    assert seen["retrieval"] is None
    assert seen["matcher"] == matchers[0]
    assert (seen["mapper"], seen["k"], seen["single_camera"]) == ("global", 5, True)
    assert seen["src"] == tmp_path / "in" / "photos"
    assert Path(path) == tmp_path / "out" / "fastforks" / "sfm_00001" / "sparse" / "0"
    assert json.loads(stats)["registered_images"] == 5
    assert bars[0] == (0, 4)
    assert bars[-1] == (4, 4)

    loaded.clear()
    node().run(**{**kw, "retrieval": retrievals[0], "dtype": "float16", "backend": "portable"})
    assert loaded == [(matchers[0], "float16"), (retrievals[0], "float16")]  # retrieval honours the dtype
    assert seen["mode"] == "portable"
    with pytest.raises(ValueError, match="no MLX path"):
        node().run(**{**kw, "backend": "mlx"})
    monkeypatch.setattr(
        sfm_mod.sfm,
        "reconstruct",
        lambda *_a, **_k: SimpleNamespace(
            database=SimpleNamespace(images=3, pairs=3, verified=0), models=0, model=None, seconds=0.0
        ),
    )
    with pytest.raises(ValueError, match="registered no model"):
        node().run(**kw)


def test_stereo_calibration(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Stereo with a calibration file passes `rig=` per pair and can return depth (near = white); depth needs a rig."""
    nodes = pack.nodes
    seen: list[Any] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, left: torch.Tensor, right: torch.Tensor, **kw: Any) -> Any:  # noqa: ARG002
            seen.append(kw)
            z = torch.linspace(1.0, 4.0, 12).reshape(3, 4)
            z[0, 0] = float("nan")
            return types.SimpleNamespace(disparity=1 / z, depth=lambda: z)

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    inp = tmp_path / "in"
    inp.mkdir()
    (inp / "rig.yaml").write_text("x")
    monkeypatch.setattr(sys.modules["folder_paths"], "get_input_directory", lambda: str(inp), raising=False)
    monkeypatch.setattr(sys.modules["folder_paths"], "get_output_directory", lambda: str(tmp_path), raising=False)
    img = torch.rand(2, 3, 4, 3)
    kw = {"left": img, "right": img, "model": "m", "backend": "auto", "dtype": "auto"}
    with pytest.raises(ValueError, match="needs a calibration"):
        nodes.Stereo().run(**kw, output="depth")
    out, raw = nodes.Stereo().run(**kw, batch_size=4, calibration="rig.yaml", output="depth")
    assert (raw[1, 0, 0, 0], raw[1, 2, 3, 0]) == (0, 4)  # unknown, and the depth itself
    assert seen == [{"rig": str(inp / "rig.yaml")}] * 2
    assert out.shape[0] == 2
    assert out[0, 1, 1, 0] > out[0, 2, 3, 0]  # nearer = whiter
    assert out[0, 0, 0, 0] == 0


def _pipelines(pack: Any, monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    """The pipelines module with `load` returning the label and no ComfyUI progress bar."""
    mod = pack.nodes_pipelines if hasattr(pack, "nodes_pipelines") else pack.nodes.nodes_pipelines
    monkeypatch.setattr(mod, "each", lambda n, fn: [fn(i) for i in range(n)])
    monkeypatch.setattr(mod, "load", lambda label, *_a: SimpleNamespace(label=label, device=torch.device("cpu")))
    return mod


def test_pipeline_nodes_inputs(pack: Any) -> None:  # noqa: F811
    """The four pipeline nodes: per-pack defaults, no mlx backend, a tooltip on every input."""
    for key in ("Stitch", "Stabilize", "Measure", "TwoPhotoDepth"):
        node, com = pack.NODE_CLASS_MAPPINGS[f"Fastforks{key}"], pack.commercial.NODE_CLASS_MAPPINGS[f"Fastforks{key}"]
        spec = node.INPUT_TYPES()
        assert all("tooltip" in opts for part in spec.values() for _, opts in part.values()), key
        assert "mlx" not in spec["required"]["backend"][0]
        assert "no MLX path" in node.VALIDATE_INPUTS(backend="mlx")
        for name, helper in node.dropdowns().items():
            default = spec["required"][name][1]["default"]
            assert pack.nodes.model_id(default) == helper.DEFAULT
            safe = com.INPUT_TYPES()["required"][name][1]["default"]
            assert pack.nodes.commercial(pack.nodes.model_id(safe)), (key, name)
            assert pack.nodes.model_id(safe) == (helper.COMMERCIAL_DEFAULT or helper.DEFAULT)
            if not pack.nodes.commercial(helper.DEFAULT):
                assert "[non-commercial]" in default
                assert default not in com.INPUT_TYPES()["required"][name][0]


def test_stitch_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Stitch passes the photos, pairs and focal length; NaN of photos left out become null in the JSON."""
    mod = _pipelines(pack, monkeypatch)
    seen: dict[str, Any] = {}

    def stitch(photos: list[torch.Tensor], **kw: Any) -> Any:
        seen.update(kw, photos=photos)
        nan = float("nan")
        return SimpleNamespace(
            image=torch.rand(3, 5, 9),
            mask=torch.ones(5, 9, dtype=torch.bool),
            rotations=torch.eye(3).expand(3, 3, 3).double(),
            focals=torch.tensor([100.0, 101.0, nan]).double(),
            gains=torch.tensor([1.0, 0.9, nan]).double(),
            used=torch.tensor([True, True, False]),
            projection="cylindrical",
            scale=100.0,
            origin=(-1.0, -0.2),
        )

    monkeypatch.setattr(mod, "stitch", stitch)
    kw = {"model": "m", "backend": "auto", "dtype": "auto", "projection": "auto", "blend": "feather", "max_size": 0}
    pano, mask, cameras = mod.Stitch().run(images=torch.rand(3, 6, 8, 3), pairs="loop", focal_px=0.0, **kw)
    assert len(seen["photos"]) == 3
    assert seen["photos"][0].shape == (3, 6, 8)
    assert seen["pairs"] == [(0, 1), (1, 2), (2, 0)]
    assert (seen["focal"], seen["max_size"], seen["matcher"].label) == (None, None, "m")
    assert pano.shape == (1, 5, 9, 3)
    assert mask.shape == (1, 5, 9)
    info = json.loads(cameras)
    assert info["focals"][2] is None
    assert info["used"] == [True, True, False]
    assert info["size"] == [9, 5]
    mod.Stitch().run(images=torch.rand(2, 6, 8, 3), pairs="all", focal_px=900.0, **kw)
    assert (seen["pairs"], seen["focal"]) == (None, 900.0)
    with pytest.raises(ValueError, match="images: a panorama needs at least two"):
        mod.Stitch().run(images=torch.rand(1, 6, 8, 3), pairs="all", focal_px=0.0, **kw)


def test_stabilize_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Stabilize: RGB frames in, uint8 frames back as floats, borders as a mask, black borders = no crop limit."""
    mod = _pipelines(pack, monkeypatch)
    seen: dict[str, Any] = {}

    def stabilize(frames: torch.Tensor, **kw: Any) -> Any:
        seen.update(kw, frames=frames)
        t = frames.shape[0]
        covered = torch.ones(t, 4, 6, dtype=torch.bool)
        covered[:, 0] = False
        return SimpleNamespace(
            frames=torch.full((t, 3, 4, 6), 255, dtype=torch.uint8),
            mask=covered,
            warps=torch.eye(3).expand(t, 3, 3).double(),
            zoom=1.1,
            inliers=torch.tensor([0.9, 0.0][: t - 1]),
        )

    monkeypatch.setattr(mod, "stabilize", stabilize)
    kw = {"model": "m", "backend": "auto", "dtype": "auto", "smoothing": 10.0, "max_crop": 0.2, "motion": "affine"}
    frames, borders, stats = mod.Stabilize().run(frames=torch.rand(3, 4, 6, 4), borders="crop", max_size=960, **kw)
    assert seen["frames"].shape == (3, 3, 4, 6)  # alpha dropped, CHW as torch frames are
    assert (seen["max_crop"], seen["motion"], seen["max_size"], seen["flow"].label) == (0.2, "affine", 960, "m")
    assert frames.shape == (3, 4, 6, 3)
    assert frames.max() == 1
    assert borders[:, 0].min() == 1
    assert borders[:, 1:].max() == 0
    info = json.loads(stats)
    assert (info["frames"], info["zoom"], info["still_pairs"]) == (3, 1.1, 1)
    mod.Stabilize().run(frames=torch.rand(2, 4, 6, 3), borders="black", max_size=0, **kw)
    assert (seen["max_crop"], seen["max_size"]) == (None, None)


def test_measure_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Measure: mask and pixel pairs reach `depth.measure`, a focal length becomes centred intrinsics, JSON nulls."""
    mod = _pipelines(pack, monkeypatch)
    seen: dict[str, Any] = {}

    def measure(image: torch.Tensor, mask: torch.Tensor | None, **kw: Any) -> Any:
        seen.update(kw, image=image, mask=mask)
        sizes = (0.5, 0.3, 0.2, 0.1, 0.01) if mask is not None else (None,) * 5
        d = None if kw["between"] is None else torch.tensor([1.5, float("nan")])[: kw["between"].shape[0]]
        return SimpleNamespace(
            **dict(zip(("length", "width", "height", "area", "volume"), sizes, strict=True)),
            camera_distance=2.0 if mask is not None else None,
            distances=d,
            mask=mask,
        )

    monkeypatch.setattr(mod, "measure", measure)
    node = mod.Measure
    ids = node.ids()
    own = [m for m in ids if {"points", "intrinsics"} & set(fastforks.model_card(m).outputs)]
    mid = node.DEFAULT if node.DEFAULT in ids else own[0]
    img = torch.rand(1, 40, 60, 3)
    obj = torch.zeros(1, 40, 60)
    obj[:, 10:30, 20:40] = 1
    kw = {"image": img, "model": mid, "backend": "auto", "dtype": "auto", "plane": "auto", "erode": 2}
    preview, text = node().run(**kw, between="1,2; 50,30", focal_px=0.0, mask=obj)
    assert seen["mask"].dtype == torch.bool
    assert int(seen["mask"].sum()) == 400
    assert seen["between"].tolist() == [[[1.0, 2.0], [50.0, 30.0]]]
    assert (seen["intrinsics"], seen["plane"], seen["erode"], seen["model"].label) == (None, "auto", 2, mid)
    assert preview.shape == (1, 40, 60, 3)
    (info,) = json.loads(text)
    assert (info["length"], info["volume"], info["distances"]) == (0.5, 0.01, [1.5])
    _, text = node().run(**{**kw, "plane": "none"}, between="1,2; 3,4; 5,6; 7,8", focal_px=0.0)
    assert seen["mask"] is None
    assert seen["plane"] is None
    assert json.loads(text)[0]["distances"] == [1.5, None]
    for between, match in (("1,2", "between: 1 points"), ("", "mask: nothing to measure")):
        with pytest.raises(ValueError, match=match):
            node().run(**kw, between=between, focal_px=0.0)
    with pytest.raises(ValueError, match="mask: 30x20 pixels"):
        node().run(**kw, between="", focal_px=0.0, mask=torch.ones(1, 20, 30))
    takes_k = [m for m in ids if pack.nodes._inputs.of(m).get("intrinsics") in {"required", "optional"}]
    if takes_k:
        node().run(**{**kw, "model": takes_k[0]}, between="1,2; 3,4", focal_px=500.0)
        assert seen["intrinsics"].tolist() == [[500.0, 0.0, 29.5], [0.0, 500.0, 19.5], [0.0, 0.0, 1.0]]
    if no_k := [m for m in own if m not in takes_k]:
        with pytest.raises(ValueError, match=r"focal_px: .* takes no camera intrinsics"):
            node().run(**{**kw, "model": no_k[0]}, between="1,2; 3,4", focal_px=500.0)
    if blind := [m for m in ids if m not in own]:
        with pytest.raises(ValueError, match=r"focal_px: .* estimates no camera"):
            node().run(**{**kw, "model": blind[0]}, between="1,2; 3,4", focal_px=0.0)


def test_two_photo_depth_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Depth from two photos: focal length -> per-photo intrinsics, metric depth preview, pose JSON and a PLY."""
    mod = _pipelines(pack, monkeypatch)
    monkeypatch.setattr(sys.modules["folder_paths"], "get_output_directory", lambda: str(tmp_path), raising=False)
    seen: dict[str, Any] = {}
    z = torch.linspace(1.0, 4.0, 12).reshape(3, 4)
    z[0, 0] = float("nan")

    def from_photos(first: torch.Tensor, second: torch.Tensor, **kw: Any) -> Any:
        seen.update(kw, first=first, second=second)
        if "k1" in kw:
            geometry = SimpleNamespace(R=torch.eye(3), t=torch.tensor([1.0, 0.0, 0.0]), inliers=torch.ones(30) > 0)
        else:
            geometry = SimpleNamespace(F=torch.zeros(3, 3), inliers=torch.ones(30) > 0)
        stereo = SimpleNamespace(depth=lambda: z, disparity=1 / z, save=lambda p: Path(p).write_text("ply"))
        return SimpleNamespace(
            stereo=stereo,
            image=torch.rand(3, 3, 4),
            matches=SimpleNamespace(points1=torch.zeros(40, 2), geometry=geometry),
            scale=0.5,
            flipped=False,
            H1=None if "k1" in kw else torch.eye(3),
            H2=None if "k1" in kw else torch.eye(3),
        )

    monkeypatch.setattr(mod, "from_photos", from_photos)
    node = mod.TwoPhotoDepth
    spec = node.INPUT_TYPES()["required"]
    model, matcher = spec["model"][1]["default"], spec["matcher"][1]["default"]
    assert node.VALIDATE_INPUTS(model=model, matcher=matcher, backend="auto") is True
    assert node.VALIDATE_INPUTS(matcher="no-such-model") is not True
    kw = {"model": model, "matcher": matcher, "backend": "auto", "dtype": "auto", "max_size": 1280}
    a, b = torch.rand(1, 6, 8, 3), torch.rand(1, 10, 12, 3)
    depth, cameras, path, model_3d, raw = node().run(
        first=a, second=b, focal_px=7.0, baseline=0.1, save_ply=True, filename_prefix="fastforks/pair", **kw
    )
    assert seen["k1"].tolist() == [[7.0, 0.0, 3.5], [0.0, 7.0, 2.5], [0.0, 0.0, 1.0]]
    assert seen["k2"][0, 2] == 5.5
    assert (seen["baseline"], seen["model"].label, seen["matcher"].label) == (0.1, model, matcher)
    assert depth.shape == (1, 3, 4, 3)
    assert depth[0, 0, 1, 0] > depth[0, 2, 3, 0]  # nearer = whiter
    assert depth[0, 0, 0, 0] == raw[0, 0, 0, 0] == 0  # unknown = black
    assert raw.max() > 1  # the depth itself
    info = json.loads(cameras)
    assert info["translation"] == pytest.approx([0.1, 0.0, 0.0])
    assert (info["calibrated"], info["matches"], info["inliers"], info["size"]) == (True, 40, 30, [4, 3])
    assert Path(path) == tmp_path / "fastforks" / "pair_00001.ply"
    assert Path(path).read_text() == "ply"
    assert model_3d == path  # FILE_3D outside ComfyUI: the path
    seen.clear()
    depth, cameras, path, model_3d, raw = node().run(
        first=a, second=b, focal_px=0.0, baseline=1.0, save_ply=False, filename_prefix="x", **kw
    )
    assert "k1" not in seen
    assert (path, model_3d) == ("", None)
    assert json.loads(cameras)["fundamental"] == [[0.0] * 3] * 3
    with pytest.raises(ValueError, match="save_ply: a point cloud needs the scale"):
        node().run(first=a, second=b, focal_px=0.0, baseline=1.0, save_ply=True, filename_prefix="x", **kw)
    with pytest.raises(ValueError, match="first: 2 images"):
        node().run(
            first=torch.rand(2, 6, 8, 3),
            second=b,
            focal_px=0.0,
            baseline=1.0,
            save_ply=False,
            filename_prefix="x",
            **kw,
        )


def test_scene_nodes_run(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811, PLR0915
    """MultiviewMesh and VideoScene with stub models: listed models, fusion options, mesh files, frame sources."""
    scene = pack.nodes_scene if hasattr(pack, "nodes_scene") else pack.nodes.nodes_scene
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    utils = SimpleNamespace(ProgressBar=lambda _n: SimpleNamespace(update=lambda _k: None))
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    for name in ("FastforksMultiviewMesh", "FastforksVideoScene"):  # only models with depth and cameras
        listed = {pack.nodes.model_id(m) for m in pack.NODE_CLASS_MAPPINGS[name].INPUT_TYPES()["required"]["model"][0]}
        assert "vggt-1b" in listed
        assert "pi3" in listed
        assert "mapanything-apache" in pack.commercial.NODE_CLASS_MAPPINGS[name].ids()
    mesh = pack.nodes.fastforks.stereo.geometry.Mesh(
        torch.tensor([[0.0, 0, 1], [1, 0, 1], [0, 1, 1]]), torch.tensor([[0, 1, 2]]), None
    )
    seen: dict[str, Any] = {}

    def fuse(r: Any, **kw: Any) -> Any:
        seen.update(r=r, **kw)
        return mesh

    monkeypatch.setattr(scene.multiview, "fuse", fuse)
    base = {"model": "m", "backend": "auto", "dtype": "auto"}

    def result(n: int) -> Any:
        return SimpleNamespace(
            depth=torch.linspace(1, 2, n)[:, None, None].expand(n, 8, 8),
            kind="metric",
            views=tuple(range(0, 3 * n, 3)),
            intrinsics=torch.eye(3).expand(n, 3, 3),
            cam_to_world=torch.eye(4).expand(n, 4, 4),
            to=lambda device: ("moved", str(device)),
            save_scene=lambda folder, fmt: Path(folder, fmt).mkdir(parents=True),
        )

    class Multi:
        device = torch.device("cpu")

        def __call__(self, views: torch.Tensor, *, reference: int) -> Any:
            assert (views.shape, reference) == ((2, 3, 8, 8), 1)
            return result(2)

    monkeypatch.setattr(scene, "load", lambda *_a, **_k: Multi())
    opts = {"voxel_size": 0.0, "min_agree": 3, "tolerance": 0.02, "min_weight": 2.0, "remove_islands": 0, "smooth": 0}
    kw = {"images": torch.rand(2, 8, 8, 3), "reference_view": 1, "filename_prefix": "fastforks/mesh", **base, **opts}
    depth, cams, path, model_3d = scene.MultiviewMesh().run(format="glb", **kw)
    assert model_3d == path  # no comfy_api (an older ComfyUI): the path
    assert depth.shape == (2, 8, 8, 3)
    assert json.loads(cams)["views"] == [0, 3]
    assert Path(path) == tmp_path / "out" / "fastforks" / "mesh_00001.glb"
    assert Path(path).read_bytes()[:4] == b"glTF"
    assert (seen["voxel_size"], seen["min_agree"], seen["tolerance"], seen["min_weight"]) == (None, 1, 0.02, 2.0)
    assert scene.MultiviewMesh().run(format="stl", **kw)[2].endswith("mesh_00001.stl")
    types = SimpleNamespace(File3D=lambda p: ("File3D", p))  # ComfyUI's FILE_3D, for Preview 3D (Advanced)
    monkeypatch.setitem(sys.modules, "comfy_api", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "comfy_api.latest", SimpleNamespace(Types=types))
    assert scene.MultiviewMesh().run(format="obj", **kw)[3] == (
        "File3D",
        str(tmp_path / "out/fastforks/mesh_00001.obj"),
    )
    with pytest.raises(ValueError, match="reference_view: 5"):
        scene.MultiviewMesh().run(format="ply", **{**kw, "reference_view": 5})

    frames = torch.rand(7, 8, 8, 3)

    def video_scene(model: Any, seq: Any, **kw: Any) -> Any:
        seen.update(model=model, seq=[seq[t] for t in range(len(seq))], **kw)
        return result(20)

    monkeypatch.setattr(scene.multiview, "video_scene", video_scene)
    vkw = {"step": 0.0, "max_gap": 30, "window": 8, "overlap": 4, "voxel_size": 0.5, **base}
    vkw |= {"filename_prefix": "fastforks/video"}
    depth, cams, scene_path, mesh_path, model_3d = scene.VideoScene().run(
        frames=frames, export="colmap_scene", mesh="ply", **vkw
    )
    assert model_3d == ("File3D", mesh_path)
    assert depth.shape == (16, 8, 8, 3)  # at most 16 previewed keyframes
    assert seen["step"] is None  # 0: every frame
    assert (seen["window"], seen["overlap"], seen["voxel_size"], seen["r"]) == (8, 4, 0.5, ("moved", "cpu"))
    assert seen["seq"][2].shape == (3, 8, 8)
    assert json.loads(cams)["views"] == list(range(0, 60, 3))  # the keyframes' frame indices
    assert (Path(scene_path) / "colmap").is_dir()
    assert Path(mesh_path) == tmp_path / "out" / "fastforks" / "video_00001.ply"
    (tmp_path / "in" / "clip").mkdir(parents=True)
    for name in ("b.png", "a.jpg", "notes.txt"):
        (tmp_path / "in" / "clip" / name).touch()
    out = scene.VideoScene().run(frames_folder="clip", export="none", mesh="none", **vkw)
    assert out[2:] == ("", "", None)
    assert [Path(p).name for p in seen["seq"]] == ["a.jpg", "b.png"]  # sorted, frames only
    with pytest.raises(ValueError, match="empty"):
        scene.VideoScene().run(export="none", mesh="none", **vkw)


def test_volume_post_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """VolumePost: cleans only when asked, names statistics and mesh files by label_names, previews one slice."""
    vol_mod = pack.nodes_volume if hasattr(pack, "nodes_volume") else pack.nodes.nodes_volume
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    monkeypatch.setattr(pack.mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "labels.nii.gz").touch()
    labels = np.zeros((6, 8, 8), np.float32)
    labels[1:5, 2:6, 2:6] = 3
    labels[0, 0, 0] = 3  # an island
    meta = SimpleNamespace(spacing=(2.0, 1.0, 1.0), shape=(6, 8, 8))
    monkeypatch.setattr(vol_mod.volume, "read_nifti", lambda _p: (labels, meta))
    post = sys.modules["fastforks.volume._post"]  # scanner coordinates without nibabel
    monkeypatch.setattr(post, "index_to_world", lambda m: np.diag([*m.spacing, 1.0]))
    written: list[Any] = []
    monkeypatch.setattr(vol_mod.volume, "write_nifti", lambda path, lab, _m: written.append((path, lab.clone())))
    kw = {"labels_path": "labels.nii.gz", "smooth": 0, "filename_prefix": "fastforks/labels"}
    kw |= {"preview_slice": "most_labelled", "largest": False, "fill_holes": False}
    monkeypatch.setitem(sys.modules, "comfy_api", SimpleNamespace())
    types_ = SimpleNamespace(File3D=lambda p: ("File3D", p))
    monkeypatch.setitem(sys.modules, "comfy_api.latest", SimpleNamespace(Types=types_))
    path, stats, folder, shown, model = vol_mod.VolumePost().run(min_ml=0.0, meshes="none", **kw)
    assert (Path(path), folder, written, model) == (tmp_path / "in" / "labels.nii.gz", "", [], None)  # nothing cleaned
    assert json.loads(stats)["3"]["voxels"] == 65
    assert shown.shape == (1, 8, 8, 3)
    path, stats, folder, _, model = vol_mod.VolumePost().run(
        min_ml=0.01, meshes="ply", label_names='{"3": "liver/left"}', **kw
    )
    assert Path(path) == tmp_path / "out" / "fastforks" / "labels_00001.nii.gz" == Path(written[0][0])
    got = json.loads(stats)["liver/left"]
    assert (got["voxels"], got["intensity"]) == (64, None)
    assert got["volume_ml"] == pytest.approx(0.128)
    assert [p.name for p in Path(folder).iterdir()] == ["liver_left.ply"]
    assert model == ("File3D", str(Path(folder).parent / f"{Path(folder).name}.ply"))  # all labels, next to the folder
    tri = vol_mod.Mesh(torch.zeros(3, 3), torch.tensor([[0, 1, 2]]))
    whole = vol_mod.combined({3: tri, 1: vol_mod.Mesh(torch.ones(3, 3), torch.tensor([[0, 2, 1]]))})
    assert whole.faces.tolist() == [[0, 1, 2], [3, 5, 4]]
    palette = (vol_mod._palette(3) * 255).round()
    assert whole.colors.tolist() == [palette[3].tolist()] * 3 + [palette[1].tolist()] * 3  # the preview's colours


def _bars(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """ComfyUI's progress bar as a stub; the returned list records `("bar", total)`, `(k,)` and `(done, total)`."""
    events: list[tuple[Any, ...]] = []

    class Bar:
        def __init__(self, total: int) -> None:
            events.append(("bar", total))

        def update(self, k: int) -> None:
            events.append((k,))

        def update_absolute(self, done: int, total: int) -> None:
            events.append((done, total))

    utils = SimpleNamespace(ProgressBar=Bar)
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    return events


def _cancel_at(monkeypatch: pytest.MonkeyPatch, n: int) -> type[Exception]:
    """ComfyUI's cancel check raising its interrupt at the `n`-th call (from 0); returns the exception class."""
    interrupt = type("Interrupt", (Exception,), {})
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "InterruptProcessingException", interrupt, raising=False)
    calls = iter(range(1 << 20))

    def check() -> None:
        if next(calls) == n:
            raise interrupt

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", check)
    return interrupt


def _video(pack: Any, monkeypatch: pytest.MonkeyPatch, loads: list[Any] | None = None) -> Any:  # noqa: F811
    """The video module with `load` returning the label (and recording its arguments), a stub progress bar."""
    mod = pack.nodes_video if hasattr(pack, "nodes_video") else pack.nodes.nodes_video
    _bars(monkeypatch)

    def load(label: str, *args: Any) -> Any:
        if loads is not None:
            loads.append((label, *args))
        return SimpleNamespace(label=label, device=torch.device("cpu"))

    monkeypatch.setattr(mod, "load", load)
    return mod


def test_video_nodes_inputs(pack: Any) -> None:  # noqa: F811
    """The three video nodes: commercial defaults in both packs, no mlx backend, a tooltip on every input."""
    for key in ("TrackObjects", "TrackSegment", "TrackPoses", "Anonymize"):
        node, com = pack.NODE_CLASS_MAPPINGS[f"Fastforks{key}"], pack.commercial.NODE_CLASS_MAPPINGS[f"Fastforks{key}"]
        spec = node.INPUT_TYPES()
        assert all("tooltip" in opts for part in spec.values() for _, opts in part.values()), key
        assert "mlx" not in spec["required"]["backend"][0]
        assert "no MLX path" in node.VALIDATE_INPUTS(backend="mlx")
        assert node.VALIDATE_INPUTS(**{n: spec["required"][n][1]["default"] for n in node.dropdowns()}) is True
        for name, helper in node.dropdowns().items():
            default = spec["required"][name][1]["default"]
            assert com.INPUT_TYPES()["required"][name][1]["default"] == default
            if default == "none":
                continue
            assert pack.nodes.commercial(pack.nodes.model_id(default)), (key, name)  # one workflow for both packs
            assert pack.nodes.model_id(default) == helper.DEFAULT
    poses = pack.NODE_CLASS_MAPPINGS["FastforksTrackPoses"].INPUT_TYPES()["required"]["model"][0]
    assert "rtmpose-m" in poses
    assert not {"rtmo-s", "retinaface-resnet50"} & {pack.nodes.model_id(e) for e in poses}  # bottom-up, faces
    faces = {
        pack.nodes.model_id(e)
        for e in pack.NODE_CLASS_MAPPINGS["FastforksAnonymize"].INPUT_TYPES()["required"]["faces"][0]
    }
    assert {"retinaface-resnet50", "yunet-n"} <= faces
    assert "rtmpose-m" not in faces
    assert "unknown-model" in pack.NODE_CLASS_MAPPINGS["FastforksTrackSegment"].VALIDATE_INPUTS(
        detector="unknown-model"
    )


def test_track_segment_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Track and segment: frames as `[T, 3, H, W]`, id colours where a track is, the mask of one id, JSON per frame."""
    mod = _video(pack, monkeypatch)
    labels = torch.zeros(2, 4, 5, dtype=torch.int32)
    labels[0, :2, :2], labels[1, :2, :2], labels[1, 3, 4] = 1, 1, 2
    tracks = (
        ObjectTracks(torch.tensor([1]), torch.tensor([[0.0, 0, 2, 2]]), torch.tensor([0.9]), torch.tensor([0])),
        ObjectTracks(
            torch.tensor([1, 2]),
            torch.tensor([[0.0, 0, 2, 2], [4, 3, 5, 4]]),
            torch.tensor([0.8, 0.5]),
            torch.tensor([0, 0]),
        ),
    )
    held = (torch.tensor([False]), torch.tensor([False, True]))
    seen: dict[str, Any] = {}

    def segment(frames: torch.Tensor, text: str, **kw: Any) -> Any:
        seen.update(kw, frames=frames, text=text)
        return VideoInstances(labels, tracks, held, torch.tensor([1, 2]), ("person",))

    monkeypatch.setattr(mod, "segment_instances", segment)
    kw = {"detector": "d", "segmenter": "s", "backend": "auto", "dtype": "auto", "score_threshold": 0.3, "hold": 5}
    frames = torch.rand(2, 4, 5, 3)
    preview, mask, js = mod.TrackSegment().run(frames=frames, classes="person", track_id=2, **kw)
    assert len(seen["frames"]) == 2
    assert seen["frames"][1].shape == (3, 4, 5)
    assert seen["detector"].label == "d"
    assert seen["segmenter"].label == "s"
    assert seen["hold"] == 5
    assert preview.shape == (2, 4, 5, 3)
    assert torch.equal(preview[0, 3, 4], frames[0, 3, 4])  # no track: the frame unchanged
    assert not torch.equal(preview[0, 0, 0], frames[0, 0, 0])
    assert mask.shape == (2, 4, 5)
    assert mask.sum() == 1
    assert mask[1, 3, 4] == 1
    rows = json.loads(js)
    assert [len(r) for r in rows] == [1, 2]
    assert rows[1][1] == {
        **rows[1][1],
        "id": 2,
        "held": True,
        "class_name": "person",
    }
    _, all_mask, _ = mod.TrackSegment().run(frames=frames, classes="person", track_id=0, **kw)
    assert all_mask.sum() == (labels > 0).sum()


def test_track_poses_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Track poses: smoothing off at min_cutoff 0, skeletons drawn per frame, OpenPose JSON with the track ids."""
    mod = _video(pack, monkeypatch)
    kp = torch.tensor([[[float(2 + k % 5), float(2 + k // 5)] for k in range(17)]])
    r = PoseVideo(
        (torch.tensor([3]), torch.tensor([3])),
        (torch.tensor([[0.0, 0, 10, 10]]),) * 2,
        (kp, kp + 1),
        (torch.ones(1, 17), torch.ones(1, 17)),
        label_set("coco-keypoints-17"),
        ((5, 6), (5, 7)),
        (12, 16),
    )
    seen: dict[str, Any] = {}
    monkeypatch.setattr(mod, "track_poses", lambda frames, **kw: seen.update(kw, frames=frames) or r)
    kw = {"detector": "d", "model": "m", "backend": "auto", "dtype": "auto", "score_threshold": 0.5, "beta": 5.0}
    preview, keypoints, openpose = mod.TrackPoses().run(
        frames=torch.rand(2, 12, 16, 3), min_cutoff=0.0, fps=25.0, keypoint_threshold=0.3, line_width=2, **kw
    )
    assert seen["min_cutoff"] is None
    assert seen["fps"] == 25.0
    assert len(seen["frames"]) == 2
    assert seen["frames"][1].shape == (3, 12, 16)
    assert preview.shape == (2, 12, 16, 3)
    assert preview.amax() > 0
    assert json.loads(keypoints)[1][0]["id"] == 3
    frames = json.loads(openpose)
    assert len(frames) == 2
    assert frames[0]["people"][0]["person_id"] == [3]
    assert len(frames[0]["people"][0]["pose_keypoints_2d"]) == 18 * 3
    assert (frames[0]["canvas_width"], frames[0]["canvas_height"]) == (16, 12)


def test_anonymize_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Anonymize: the face model loaded with the tracker's floor for video, no people model for none, uint8 to 0-1."""
    loads: list[Any] = []
    mod = _video(pack, monkeypatch, loads)
    seen: dict[str, Any] = {}

    def anon(images: torch.Tensor, **kw: Any) -> Any:
        seen.update(kw, images=images)
        mask = torch.zeros(2, 4, 5, dtype=torch.bool)
        mask[0, 0, 0] = True
        return Anonymized(
            torch.full((2, 3, 4, 5), 255, dtype=torch.uint8), mask, (torch.tensor([[0.0, 0, 1, 1]]), torch.zeros(0, 4))
        )

    monkeypatch.setattr(mod, "anonymize", anon)
    kw = {"backend": "auto", "dtype": "auto", "method": "pixelate", "blocks": 8, "margin": 0.2, "hold": 15}
    images, mask, faces = mod.Anonymize().run(
        images=torch.rand(2, 4, 5, 3), faces="f", people="none", score_threshold=0.5, video=True, **kw
    )
    assert loads == [("f", "auto", "auto", {"score_threshold": 0.1})]
    assert seen["people"] is None
    assert seen["video"]
    assert seen["method"] == "pixelate"
    assert images.shape == (2, 4, 5, 3)
    assert images.dtype == torch.float32
    assert images.max() == 1
    assert mask.sum() == 1
    assert json.loads(faces) == [[[0.0, 0.0, 1.0, 1.0]], []]
    loads.clear()
    mod.Anonymize().run(images=torch.rand(1, 4, 5, 3), faces="f", people="p", score_threshold=0.6, video=False, **kw)
    assert loads == [("f", "auto", "auto", {"score_threshold": 0.6}), ("p", "auto", "auto", None)]


def test_video_nodes_read_frames_with_progress_and_cancel(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Track and segment, Track poses, Anonymize: the pipelines read `[3, H, W]` frames one at a time, each read a
    progress step and a cancel check (not one check before the whole clip)."""
    from fastforks.pose.anonymize import _images  # noqa: PLC0415

    mod = _video(pack, monkeypatch)
    bars = _bars(monkeypatch)

    def read(frames: Any, *_a: Any, **_k: Any) -> Any:
        assert _images(frames) is frames  # anonymize takes the frames as frames, not as one image
        for t in range(len(frames)):
            assert frames[t].shape == (3, 4, 5)
        msg = "read"
        raise RuntimeError(msg)

    kw = {"backend": "auto", "dtype": "auto", "score_threshold": 0.5}
    runs = {
        "segment_instances": (
            mod.TrackSegment,
            {"classes": "dog", "detector": "d", "segmenter": "s", "hold": 5, "track_id": 0},
        ),
        "track_poses": (
            mod.TrackPoses,
            {
                "detector": "d",
                "model": "m",
                "min_cutoff": 0.0,
                "beta": 1.0,
                "fps": 25.0,
                "keypoint_threshold": 0.3,
                "line_width": 2,
            },
        ),
        "anonymize": (
            mod.Anonymize,
            {
                "faces": "f",
                "people": "none",
                "method": "pixelate",
                "blocks": 8,
                "margin": 0.2,
                "video": True,
                "hold": 5,
            },
        ),
    }
    for name, (node, args) in runs.items():
        monkeypatch.setattr(mod, name, read)
        key = "images" if name == "anonymize" else "frames"
        bars.clear()
        with pytest.raises(RuntimeError, match="read"):
            node().run(**{key: torch.rand(3, 4, 5, 3)}, **kw, **args)
        passes = 1 if name == "anonymize" else 2  # detection, then the masks / poses
        assert bars == [("bar", 3 * passes), (1,), (1,), (1,)], name
        interrupt = _cancel_at(monkeypatch, 2)  # the node's check before the call, then the frame reads
        bars.clear()
        with pytest.raises(interrupt):
            node().run(**{key: torch.rand(3, 4, 5, 3)}, **kw, **args)
        assert bars == [("bar", 3 * passes), (1,)], name  # cancelled at the second frame
        monkeypatch.setattr(
            sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted", lambda: None
        )


def test_removal_and_parallax_nodes_report_progress_and_cancel(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Remove video objects and Parallax: the library's `progress` moves ComfyUI's bar and checks for a cancel; the
    Parallax clip fits 2 GB at 1080p (float IMAGE + MASK per frame)."""
    mod = _effects(pack, monkeypatch)
    bars = _bars(monkeypatch)

    def remove(frames: torch.Tensor, _masks: Any = None, *, progress: Any, **_kw: Any) -> Any:
        for done in range(1, 4):
            progress(done, 3)
        t, _, h, w = frames.shape
        mask = torch.zeros(t, h, w, dtype=torch.bool)
        return SimpleNamespace(frames=torch.zeros(t, 3, h, w, dtype=torch.uint8), mask=mask, inpainted=mask)

    monkeypatch.setattr(mod, "remove_objects", remove)
    kw = {"flow": "f", "inpaint": "l", "segmenter": "s", "detector": "d", "backend": "auto", "dtype": "auto"}
    kw |= {"dilate": 4, "max_size": 0, "text": "", "box": "", "points": "", "mask": torch.ones(2, 6, 8)}
    mod.RemoveObjects().run(frames=torch.rand(2, 6, 8, 3), **kw)
    assert bars[-3:] == [(1, 3), (2, 3), (3, 3)]
    interrupt = _cancel_at(monkeypatch, 2)  # the node's check, then each step: stops at the second
    with pytest.raises(interrupt):
        mod.RemoveObjects().run(frames=torch.rand(2, 6, 8, 3), **kw)

    h, w, f = 16, 20, 20.0
    k = torch.tensor([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    mod = _effects(pack, monkeypatch, _DepthStub(depth=torch.full((h, w), 2.0), intrinsics=k))
    bars = _bars(monkeypatch)
    monkeypatch.setattr(
        sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted", lambda: None
    )
    pkw = {"model": "m", "inpaint": "lama", "backend": "auto", "dtype": "auto", "path": "orbit", "amount": 0.2}
    mod.Parallax().run(image=torch.rand(1, h, w, 3), frames=12, fill="stretch", **pkw)
    assert bars[-1] == (12, 12)
    top = mod.Parallax.INPUT_TYPES()["required"]["frames"][1]["max"]
    assert top * 1920 * 1080 * (3 + 1) * 4 <= 2.1e9  # float32 IMAGE + MASK: about 2 GB


def _locate(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:  # noqa: F811
    """The localisation module with stub models and ComfyUI's input / output folders in `tmp_path`."""
    mod = pack.nodes_locate if hasattr(pack, "nodes_locate") else pack.nodes.nodes_locate
    monkeypatch.setattr(mod, "load", lambda label, *_a: SimpleNamespace(label=label, device=torch.device("cpu")))
    fp = sys.modules["folder_paths"]
    for name in ("input", "output"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(fp, f"get_{name}_directory", lambda n=name: str(tmp_path / n), raising=False)
    return mod


def test_locate_nodes_inputs(pack: Any) -> None:  # noqa: F811
    """Localize, Change detection, Curate, Anomaly inspector: commercial defaults, no mlx, a tooltip on every input."""
    for key in ("Localize", "ChangeDetection", "Curate", "AnomalyInspector"):
        node, com = pack.NODE_CLASS_MAPPINGS[f"Fastforks{key}"], pack.commercial.NODE_CLASS_MAPPINGS[f"Fastforks{key}"]
        spec = node.INPUT_TYPES()
        assert all("tooltip" in opts for part in spec.values() for _, opts in part.values()), key
        assert "mlx" not in spec["required"]["backend"][0]
        assert "no MLX path" in node.VALIDATE_INPUTS(backend="mlx")
        for name, helper in node.dropdowns().items():
            default = spec["required"][name][1]["default"]
            assert com.INPUT_TYPES()["required"][name][1]["default"] == default
            assert pack.nodes.commercial(pack.nodes.model_id(default)), (key, name)  # one workflow for both packs
            assert pack.nodes.model_id(default) == helper.DEFAULT
            assert node.VALIDATE_INPUTS(**{name: default}) is True
            assert node.VALIDATE_INPUTS(**{name: "no-such-model"}) is not True


def test_localize_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Localize: paths in ComfyUI's folders, one Localizer for the batch, focal length -> K, a JSON entry per photo."""
    mod = _locate(pack, monkeypatch, tmp_path)
    sparse = tmp_path / "output" / "sfm" / "sparse" / "0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 8 6 10 10 4 3\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 sub/a.png\n\n")
    (sparse / "points3D.txt").write_text("")
    (tmp_path / "input" / "photos").mkdir()
    seen: dict[str, Any] = {"calls": []}

    class Loc:
        def __init__(self, model: Any, images: Path | None, **kw: Any) -> None:
            seen.update(kw, model=model, images=images)

        def __call__(self, query: torch.Tensor, **kw: Any) -> Any:
            seen["calls"].append((query.shape, kw))
            return SimpleNamespace(to_dict=lambda: {"ok": True, "num_inliers": 7})

    monkeypatch.setattr(mod, "Localizer", Loc)
    spec = mod.Localize.INPUT_TYPES()["required"]
    kw = {"matcher": spec["matcher"][1]["default"], "backend": "auto", "dtype": "auto", "references": 5}
    out = mod.Localize().run(
        images=torch.rand(2, 6, 8, 3),
        model_path="sfm/sparse/0",
        images_folder="photos",
        retrieval="none",
        ransac_px=4.0,
        focal_px=10.0,
        **kw,
    )
    assert json.loads(out[0]) == [{"ok": True, "num_inliers": 7}] * 2
    assert (seen["model"].path, seen["images"]) == (tmp_path / "output/sfm/sparse/0", tmp_path / "input/photos")
    assert (seen["matcher"].label, seen["retrieval"], seen["mode"]) == (kw["matcher"], None, "auto")
    shape, call = seen["calls"][0]
    assert shape == (3, 6, 8)
    assert (call["k"], call["threshold"]) == (5, 4.0)
    assert call["K"].tolist() == [[10.0, 0.0, 3.5], [0.0, 10.0, 2.5], [0.0, 0.0, 1.0]]
    seen["calls"].clear()
    mod.Localize().run(
        images=torch.rand(1, 6, 8, 3),
        model_path="sfm/sparse/0",
        images_folder=" ",
        retrieval=spec["retrieval"][1]["default"],
        ransac_px=8.0,
        focal_px=0.0,
        **kw,
    )
    assert seen["images"] is None
    assert seen["retrieval"].label == spec["retrieval"][1]["default"]
    assert seen["calls"][0][1]["K"] is None
    with pytest.raises(ValueError, match="no MLX path"):
        mod.Localize().run(**{**kw, "backend": "mlx"}, images=torch.rand(1, 6, 8, 3), model_path="sfm/sparse/0",
                           images_folder="", retrieval="none", ransac_px=8.0, focal_px=0.0)  # fmt: skip
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 ../a.png\n\n")
    with pytest.raises(ValueError, match="leaves the photo folder"):
        mod.Localize().run(**kw, images=torch.rand(1, 6, 8, 3), model_path="sfm/sparse/0", images_folder="photos",
                           retrieval="none", ransac_px=8.0, focal_px=0.0)  # fmt: skip


def test_change_detection_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Change detection: the matcher only to align, the features or none; mask, score, tinted preview and JSON."""
    mod = _locate(pack, monkeypatch, tmp_path)
    seen: dict[str, Any] = {}
    mask = torch.zeros(40, 60, dtype=torch.bool)
    mask[10:30, 10:40] = True

    def detect(before: torch.Tensor, after: torch.Tensor, **kw: Any) -> Any:
        seen.update(kw, before=before, after=after)
        return SimpleNamespace(
            mask=mask,
            score=mask.float() * 0.8,
            aligned=torch.zeros(3, 40, 60),
            boxes=torch.tensor([[10.0, 10.0, 39.0, 29.0]]),
            to_dict=lambda: {"boxes": [{"x0": 10, "y0": 10, "x1": 39, "y1": 29}]},
        )

    monkeypatch.setattr(mod, "detect_changes", detect)
    node = mod.ChangeDetection
    spec = node.INPUT_TYPES()["required"]
    assert node.VALIDATE_INPUTS(matcher="romav1", features="none", backend="auto") is True
    kw = {"backend": "auto", "dtype": "auto", "threshold": 0.0, "min_area": 0.01, "max_size": 512}
    before, after = torch.full((1, 40, 60, 3), 0.5), torch.rand(1, 30, 50, 3)
    m, score, preview, aligned, info = node().run(
        before=before, after=after, align="warp", matcher="romav1", features=spec["features"][1]["default"], **kw
    )
    assert seen["matcher"].label == "romav1"
    assert seen["features"].label == spec["features"][1]["default"]
    assert (seen["align"], seen["threshold"], seen["min_area"], seen["max_size"]) == ("warp", None, 0.01, 512)
    assert (seen["before"].shape, seen["after"].shape) == ((3, 40, 60), (3, 30, 50))
    assert m.shape == score.shape == (1, 40, 60)
    assert m.sum() == 600
    assert score.max() == pytest.approx(0.8)
    assert preview.shape == aligned.shape == (1, 40, 60, 3)
    assert preview[0, 0, 59].tolist() == pytest.approx([0.5] * 3, abs=0.01)  # unchanged, off the box
    assert preview[0, 20, 25, 0] > preview[0, 20, 25, 1] + 0.2  # changed: tinted red
    assert preview[0, 10, 25, 1] > preview[0, 10, 25, 0]  # the box outline (green)
    assert json.loads(info)["boxes"][0]["x1"] == 39
    node().run(before=before, after=after, align="none", matcher="romav1", features="none", **{**kw, "threshold": 0.4})
    assert (seen["matcher"], seen["features"], seen["threshold"]) == (None, None, 0.4)
    assert seen["device"] == torch.device("cpu")
    with pytest.raises(ValueError, match="after: 2 images"):
        node().run(before=before, after=torch.rand(2, 30, 50, 3), align="none", matcher="romav1", features="none", **kw)


def test_curate_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Curate: the folder from ComfyUI's input folder, a new output folder per run, the options passed, no deletes."""
    mod = _locate(pack, monkeypatch, tmp_path)
    (tmp_path / "input" / "photos").mkdir()
    seen: dict[str, Any] = {}

    def curate(src: Path, **kw: Any) -> Any:
        seen.update(kw, src=src)

        def save(folder: Path, *, copy: bool) -> Path:
            seen["copy"] = copy
            folder.mkdir(parents=True)
            (folder / "curation.json").write_text("{}")
            return folder

        return SimpleNamespace(to_dict=lambda: {"images": 3, "groups": [[0, 1]], "outliers": [2]}, save=save)

    monkeypatch.setattr(mod, "curate", curate)
    monkeypatch.setattr(mod.Curate, "_load", classmethod(lambda _c, m, *_a: SimpleNamespace(label=m, device="cpu")))
    model = mod.Curate.INPUT_TYPES()["required"]["model"][1]["default"]
    kw = {"model": model, "backend": "auto", "dtype": "auto", "images_folder": "photos", "duplicate": 0.97}
    kw |= {"neighbours": 4, "outlier_z": 2.5, "filename_prefix": "fastforks/cur"}
    report, folder = mod.Curate().run(copy_kept=True, **kw)
    assert seen["src"] == tmp_path / "input" / "photos"
    assert (seen["model"].label, seen["duplicate"], seen["k"], seen["outlier_z"], seen["copy"]) == (
        model, 0.97, 4, 2.5, True,
    )  # fmt: skip
    assert Path(folder) == tmp_path / "output" / "fastforks" / "cur_00001"
    assert json.loads(report) == {"images": 3, "groups": [[0, 1]], "outliers": [2], "output": folder}
    _, again = mod.Curate().run(copy_kept=False, **kw)
    assert Path(again).name == "cur_00002"  # never into an existing folder
    assert seen["copy"] is False


def test_anomaly_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Anomaly inspector: references fit once, threshold from the bank or the input, heat map and mask per photo."""
    mod = _locate(pack, monkeypatch, tmp_path)
    seen: dict[str, Any] = {}

    class Bank:
        model, shots, threshold = "dinov2-vits14", 2, 0.4

        def score(self, image: torch.Tensor) -> Any:
            heat = torch.zeros(image.shape[-2:])
            heat[:, :5] = 0.6
            return SimpleNamespace(heatmap=heat, score=0.6)

    def fit(refs: list[torch.Tensor], **kw: Any) -> Bank:
        seen.update(kw, refs=len(refs))
        return Bank()

    monkeypatch.setattr(mod.anomaly, "fit", fit)
    monkeypatch.setattr(
        mod.AnomalyInspector,
        "_load",
        classmethod(lambda _c, m, *_a: SimpleNamespace(label=m, device=torch.device("cpu"))),
    )
    model = mod.AnomalyInspector.INPUT_TYPES()["required"]["model"][1]["default"]
    kw = {"model": model, "backend": "auto", "dtype": "auto", "size": 56, "coreset": 0.5, "threshold": 0.0}
    heat, mask, preview, scores = mod.AnomalyInspector().run(
        references=torch.rand(2, 28, 28, 3), images=torch.rand(3, 28, 28, 3), **kw
    )
    assert (seen["refs"], seen["size"], seen["coreset"]) == (2, 56, 0.5)
    assert heat.shape == mask.shape == (3, 28, 28)
    assert preview.shape == (3, 28, 28, 3)
    assert bool(mask[0, 0, 0])
    assert not bool(mask[0, 0, 20])
    assert json.loads(scores)["threshold"] == 0.4
    assert json.loads(scores)["images"][0] == {"score": 0.6, "anomalous": True}
    kw["threshold"] = 0.7
    assert (
        json.loads(
            mod.AnomalyInspector().run(references=torch.rand(1, 28, 28, 3), images=torch.rand(1, 28, 28, 3), **kw)[3]
        )["images"][0]["anomalous"]
        is False
    )


def _effects(pack: Any, monkeypatch: pytest.MonkeyPatch, model: Any = None, loads: list[Any] | None = None) -> Any:  # noqa: F811
    """The effects module: every `load` returns `model` (else a stub with the label) and records its arguments."""
    mod = pack.nodes_effects if hasattr(pack, "nodes_effects") else pack.nodes.nodes_effects
    _bars(monkeypatch)

    def load(label: str, *args: Any) -> Any:
        if loads is not None:
            loads.append((label, *args))
        return model if model is not None else SimpleNamespace(label=label, device=torch.device("cpu"))

    for m in (mod, sys.modules[mod._Pipeline.__module__], sys.modules[mod._Tracking.__module__]):
        monkeypatch.setattr(m, "load", load)
    monkeypatch.setattr(mod, "each", lambda n, fn: [fn(i) for i in range(n)])
    return mod


class _DepthStub:
    """A depth model that returns fixed maps (no weights): the library effects run on them."""

    device = torch.device("cpu")

    def __init__(self, **maps: torch.Tensor) -> None:
        self.maps = maps

    def __call__(self, x: torch.Tensor) -> Any:  # noqa: ARG002 - the maps are fixed
        fields = dict.fromkeys(("depth", "inverse_depth", "points", "intrinsics", "confidence", "mask", "normals"))
        return DepthResult(**(fields | self.maps), extras={}, kind="metric", model="stub@1", backend="portable")


def test_effects_nodes_inputs(pack: Any) -> None:  # noqa: F811
    """The effect and removal nodes: per-pack defaults, no mlx backend, a tooltip on every input."""
    for key in ("Refocus", "Relight", "Parallax", "RemoveObjects"):
        node, com = pack.NODE_CLASS_MAPPINGS[f"Fastforks{key}"], pack.commercial.NODE_CLASS_MAPPINGS[f"Fastforks{key}"]
        spec = node.INPUT_TYPES()
        assert all("tooltip" in opts for part in spec.values() for _, opts in part.values()), key
        assert "mlx" not in spec["required"]["backend"][0]
        assert "no MLX path" in node.VALIDATE_INPUTS(backend="mlx")
        assert node.VALIDATE_INPUTS(**{n: spec["required"][n][1]["default"] for n in node.dropdowns()}) is True
        for name, helper in node.dropdowns().items():
            default = spec["required"][name][1]["default"]
            assert pack.nodes.model_id(default) == helper.DEFAULT
            safe = com.INPUT_TYPES()["required"][name][1]["default"]
            assert pack.nodes.commercial(pack.nodes.model_id(safe)), (key, name)
            assert pack.nodes.model_id(safe) == (helper.COMMERCIAL_DEFAULT or helper.DEFAULT)
            if not pack.nodes.commercial(helper.DEFAULT):
                assert "[non-commercial]" in default
                assert default not in com.INPUT_TYPES()["required"][name][0]
    ids = {
        k: {
            pack.nodes.model_id(e)
            for e in pack.NODE_CLASS_MAPPINGS[f"Fastforks{k}"].INPUT_TYPES()["required"]["model"][0]
        }
        for k in ("Refocus", "Relight", "Parallax")
    }
    assert "depth-anything-v2-s" in ids["Refocus"]
    assert "depth-anything-v2-s" not in ids["Parallax"] | ids["Relight"]  # relative depth: no 3D points, no normals
    assert "lotus-normal-g-v1-1" in ids["Relight"]  # normals only
    assert "lotus-normal-g-v1-1" not in ids["Parallax"]
    assert "pointdit-b-512" in ids["Relight"]  # affine-invariant points: normals yes, a camera move no
    assert "pointdit-b-512" not in ids["Parallax"]
    assert "unik3d-vitl" in ids["Parallax"]  # points without intrinsics: a fitted pinhole
    assert "unknown-model" in pack.NODE_CLASS_MAPPINGS["FastforksParallax"].VALIDATE_INPUTS(inpaint="unknown-model")


def test_refocus_and_relight_nodes(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Refocus: the focus text as pixel / nearness, the subject mask per image; Relight loads MoGe's normal head."""
    z = torch.linspace(1, 4, 12).expand(8, 12).clone()
    mod = _effects(pack, monkeypatch, _DepthStub(depth=z))
    image = torch.rand(2, 8, 12, 3)
    kw = {"model": "m", "backend": "auto", "dtype": "auto", "aperture": 0.0, "highlights": 0.0}
    out, near = mod.Refocus().run(image=image, focus="", **kw)
    torch.testing.assert_close(out, image, atol=1e-5, rtol=0)  # aperture 0: unchanged
    assert near.shape == (2, 8, 12)
    assert near[0, 0, 0] == 1 and near[0, 0, -1] == 0  # noqa: PT018 - near left, far right
    blurred, _ = mod.Refocus().run(image=image, focus="0,4", subject=torch.ones(8, 12), **(kw | {"aperture": 0.05}))
    torch.testing.assert_close(blurred, image, atol=1e-5, rtol=0)  # all subject: sharp
    with pytest.raises(ValueError, match="focus"):
        mod.Refocus().run(image=image, focus="near", **kw)

    loads: list[Any] = []
    normals = torch.tensor([0.0, 0.0, -1.0]).expand(8, 12, 3).clone()
    mod = _effects(pack, monkeypatch, _DepthStub(normals=normals), loads)
    light = {"light_x": 0.0, "light_y": 0.0, "light_z": -1.0, "strength": 1.0, "ambient": 0.0, "soft": 0.0}
    rkw = {"backend": "auto", "dtype": "auto", **light}
    lit, shading, nmap = mod.Relight().run(image=image, model="moge-2-vitb-normal", color="1, 1, 1", **rkw)
    assert loads == [("moge-2-vitb-normal", "auto", "auto", {"normals": True})]
    torch.testing.assert_close(lit, image, atol=1e-4, rtol=0)  # facing the light: Lambert 1
    torch.testing.assert_close(shading, torch.ones(2, 8, 12))
    torch.testing.assert_close(nmap[0, 0, 0], torch.tensor([0.5, 0.5, 1.0]))  # towards the camera: light blue
    loads.clear()
    mod.Relight().run(image=image[:1], model="lotus-normal-g-v1-1", color="(1, 0.5, 0.5)", **rkw)
    assert loads == [("lotus-normal-g-v1-1", "auto", "auto", {})]
    spec = mod.Relight.INPUT_TYPES()["required"]
    top = {k: spec[k][1]["max"] for k in ("strength", "ambient", "soft")}  # the sliders' ends are valid
    mod.Relight().run(image=image[:1], model="lotus-normal-g-v1-1", color="1, 1, 1", **(rkw | top))
    with pytest.raises(ValueError, match="color"):
        mod.Relight().run(image=image, model="m", color="white", **rkw)


def test_parallax_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Parallax: one photo, the clip as IMAGE (first frame = the photo), holes as MASK, cameras as JSON."""
    h, w, f = 16, 20, 20.0
    k = torch.tensor([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    loads: list[Any] = []
    mod = _effects(pack, monkeypatch, _DepthStub(depth=torch.full((h, w), 2.0), intrinsics=k), loads)
    image = torch.rand(1, h, w, 3)
    kw = {"model": "m", "inpaint": "lama", "backend": "auto", "dtype": "auto", "path": "dolly", "amount": 0.2}
    frames, holes, cameras = mod.Parallax().run(image=image, frames=4, fill="stretch", **kw)
    assert [c[0] for c in loads] == ["m"]  # stretch: no inpainting model
    assert frames.shape == (4, h, w, 3)
    assert (frames[0] - image[0]).abs().max() <= 0.5 / 255 + 1e-6
    assert holes.shape == (4, h, w)
    assert holes[0].sum() == 0
    assert (frames[2] - frames[0]).abs().max() > 0.1  # the camera moved
    cams = json.loads(cameras)
    assert cams["size"] == [w, h]
    assert np.allclose(cams["poses"][0], np.eye(4))
    assert np.allclose(cams["intrinsics"][0], k.numpy())
    with pytest.raises(ValueError, match="Image From Batch"):
        mod.Parallax().run(image=torch.rand(2, h, w, 3), frames=4, fill="stretch", **kw)


@pytest.mark.parametrize("as_numpy", [False, True])
def test_remove_objects_node(pack: Any, monkeypatch: pytest.MonkeyPatch, *, as_numpy: bool) -> None:  # noqa: F811
    """Remove video objects: exactly one prompt; per-frame masks need no SAM 2, a first-frame mask and text do."""
    loads: list[Any] = []
    mod = _effects(pack, monkeypatch, loads=loads)
    seen: dict[str, Any] = {}
    t, h, w = 3, 6, 8

    def remove(frames: torch.Tensor, masks: Any = None, **kw: Any) -> Any:
        seen.clear()
        seen.update(kw, frames=frames, masks=masks)
        mask = torch.zeros(t, h, w, dtype=torch.bool)
        mask[:, 1:3, 2:4] = True
        out = torch.full((t, 3, h, w), 255, dtype=torch.uint8)
        if as_numpy:
            return SimpleNamespace(
                frames=out.numpy(), mask=mask.numpy(), inpainted=(mask & False).numpy(), keyframes=()
            )
        return SimpleNamespace(frames=out, mask=mask, inpainted=mask & False, keyframes=())

    monkeypatch.setattr(mod, "remove_objects", remove)
    kw = {"flow": "f", "inpaint": "l", "segmenter": "s", "detector": "d", "backend": "auto", "dtype": "auto"}
    kw |= {"dilate": 4, "max_size": 0, "text": "", "box": "", "points": ""}
    frames = torch.rand(t, h, w, 3)
    soft = torch.zeros(t, h, w)
    soft[:, 2, 3] = 0.8
    out, mask, inpainted = mod.RemoveObjects().run(frames=frames, mask=soft, **kw)
    assert [c[0] for c in loads] == ["f", "l"]
    assert seen["frames"].shape == (t, 3, h, w)
    assert seen["masks"].dtype == torch.bool and seen["masks"].shape == (t, h, w)  # noqa: PT018
    assert seen["masks"].sum() == t
    assert seen["max_size"] is None and seen["dilate"] == 4  # noqa: PT018
    assert "segmenter" not in seen
    assert out.shape == (t, h, w, 3) and (out == 1).all()  # noqa: PT018
    assert mask.shape == inpainted.shape == (t, h, w)
    assert out.dtype == mask.dtype == inpainted.dtype == torch.float32
    assert mask.sum() == t * 4
    assert not inpainted.any()
    loads.clear()
    mod.RemoveObjects().run(frames=frames, mask=soft[:1], **kw)
    assert seen["masks"].shape == (h, w)  # a first-frame mask: SAM 2 tracks it
    assert seen["segmenter"].label == "s"
    loads.clear()
    mod.RemoveObjects().run(frames=frames, **(kw | {"text": " person, backpack "}))
    assert seen["text"] == "person, backpack"
    assert [c[0] for c in loads] == ["f", "l", "s", "d"]
    mod.RemoveObjects().run(frames=frames, **(kw | {"box": "1,2,5,6"}))
    assert seen["boxes"] == [[1.0, 2.0, 5.0, 6.0]]
    mod.RemoveObjects().run(frames=frames, **(kw | {"points": "3,4"}))
    assert seen["points"] == [[3.0, 4.0]]
    with pytest.raises(ValueError, match="exactly one"):
        mod.RemoveObjects().run(frames=frames, **kw)
    with pytest.raises(ValueError, match=r"exactly one .*given: text, boxes"):
        mod.RemoveObjects().run(frames=frames, **(kw | {"text": "dog", "box": "1,2,5,6"}))
    with pytest.raises(ValueError, match="2 masks for 3 frames"):
        mod.RemoveObjects().run(frames=frames, mask=soft[:2], **kw)
    with pytest.raises(ValueError, match="two frames"):
        mod.RemoveObjects().run(frames=frames[:1], mask=soft[:1], **kw)


def _scan(pack: Any, monkeypatch: pytest.MonkeyPatch, models: dict[str, Any]) -> Any:  # noqa: F811
    """The scan module: `load(label, ...)` returns `models[label]` and records the label."""
    mod = pack.nodes_scan if hasattr(pack, "nodes_scan") else pack.nodes.nodes_scan
    loads: list[str] = []

    def load(label: str, *_args: Any) -> Any:
        loads.append(label)
        return models[label]

    monkeypatch.setattr(sys.modules[mod._Pipeline.__module__], "load", load)
    monkeypatch.setattr(mod, "each", lambda n, fn: [fn(i) for i in range(n)])
    mod.loads = loads
    return mod


def test_scan_nodes_inputs(pack: Any) -> None:  # noqa: F811
    """Scan document / Scan codes: a tooltip on every input and output, commercial default models in both packs."""
    for key in ("ScanDocument", "ScanCodes", "ExtractTables"):
        node = pack.NODE_CLASS_MAPPINGS[f"Fastforks{key}"]
        assert key in pack.commercial.NODE_CLASS_MAPPINGS[f"Fastforks{key}"].__name__
        spec = node.INPUT_TYPES()
        assert all("tooltip" in opts for part in spec.values() for _, opts in part.values()), key
        assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)
    doc = pack.NODE_CLASS_MAPPINGS["FastforksScanDocument"]
    assert "mlx" not in doc.INPUT_TYPES()["required"]["backend"][0]
    mod = pack.nodes_scan if hasattr(pack, "nodes_scan") else pack.nodes.nodes_scan
    for mid in (doc.DEFAULT, mod.FINDER, mod.FLATTENER, mod.TURNER, mod.DENOISER):
        assert pack.nodes.commercial(mid), mid


def _read(texts: list[str]) -> Any:
    """An OCR model's call that reports one box per text, one row each."""

    def read(_x: torch.Tensor) -> Any:
        quads = [[[4, 4 + 20 * i], [40, 4 + 20 * i], [40, 16 + 20 * i], [4, 16 + 20 * i]] for i in range(len(texts))]
        return SimpleNamespace(
            boxes=torch.tensor(quads, dtype=torch.float32).reshape(-1, 4, 2),
            texts=texts,
            scores=torch.full((len(texts),), 0.9),
        )

    return read


class _Fn:
    device = torch.device("cpu")

    def __init__(self, fn: Any) -> None:
        self.fn = fn

    def __call__(self, x: Any) -> Any:
        return self.fn(x)


def test_scan_document_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Two photos: page found (the bright quad), turned 180 degrees, read; the pages resized to one batch; JSON."""
    h, w = 64, 80
    alpha = torch.zeros(h, w)
    alpha[8:56, 10:70] = 1
    finder = _Fn(lambda _x: SimpleNamespace(alpha=alpha))
    turned = SimpleNamespace(logits=torch.tensor([0.0, 0.0, 3.0, 0.0]), class_names=("0", "90", "180", "270"))
    turner = _Fn(lambda _x: turned)
    models = {"ppocrv5-mobile": _Fn(_read(["hello", "world"])), "birefnet-lite": finder, "pplcnet-doc-ori": turner}
    mod = _scan(pack, monkeypatch, models)
    image = torch.full((2, h, w, 3), 0.2)
    image[:, 8:56, 10:70] = 0.9
    kw = {"model": "ppocrv5-mobile", "backend": "auto", "dtype": "auto", "dewarp": False, "codes": False}
    page, text, js = mod.ScanDocument().run(image=image, find_page=True, fix_rotation=True, clean="binarize", **kw)
    assert mod.loads == ["ppocrv5-mobile", "birefnet-lite", "pplcnet-doc-ori"]
    assert page.shape[0] == 2 and page.shape[-1] == 3  # noqa: PT018
    assert abs(page.shape[1] - 48) <= 1 and abs(page.shape[2] - 60) <= 1  # noqa: PT018 - the page, not the photo
    assert set(page.unique().tolist()) <= {0.0, 1.0}  # binarised
    assert text == "hello\nworld\n\nhello\nworld"
    scans = json.loads(js)
    assert [s["page_found"] for s in scans] == [True, True]
    assert scans[0]["rotation"] == 180
    assert [ln["text"] for ln in scans[0]["lines"]] == ["hello", "world"]
    mod.loads.clear()
    _, _, js = mod.ScanDocument().run(image=image[:1], find_page=False, fix_rotation=False, clean="none", **kw)
    assert mod.loads == ["ppocrv5-mobile"]
    assert not json.loads(js)[0]["page_found"]


def test_scan_codes_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """A QR code and a blank image: outlines drawn on the first, JSON per image, the first value."""
    pytest.importorskip("tapirscan")
    cv2 = pytest.importorskip("cv2")
    mod = _scan(pack, monkeypatch, {})
    code = cv2.resize(cv2.QRCodeEncoder.create().encode("fastforks"), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    code = np.pad(code, 16, constant_values=255)
    image = torch.ones(2, *code.shape, 3)
    image[0] = torch.from_numpy(code).float().div(255)[..., None]
    preview, codes, first = mod.ScanCodes().run(image=image, formats="common", effort="medium", line_width=2)
    assert preview.shape == image.shape
    found = json.loads(codes)
    assert [[c["text"] for c in f] for f in found] == [["fastforks"], []]
    assert found[0][0]["format"] == "QRCode"
    assert first == "fastforks"
    green = (preview[0, ..., 1] > 0.9) & (preview[0, ..., 0] < 0.1)
    assert green.any()
    torch.testing.assert_close(preview[1], image[1])  # nothing found: unchanged


def _photo(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:  # noqa: F811
    """The photo-pipeline module with `load` returning the label and the output folder in `tmp_path`."""
    mod = pack.nodes_photo if hasattr(pack, "nodes_photo") else pack.nodes.nodes_photo
    monkeypatch.setattr(sys.modules[mod._Pipeline.__module__], "load", lambda label, *_a: SimpleNamespace(label=label))
    monkeypatch.setattr(sys.modules["folder_paths"], "get_output_directory", lambda: str(tmp_path), raising=False)
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    return mod


def test_photo_camera_json_real_camera(pack: Any) -> None:  # noqa: F811
    """`_camera` reads a real fastforks camera (found in the real server: no `.model`/`.coefficients`)."""
    from fastforks.stereo.geometry import PinholeOpenCV  # noqa: PLC0415 - next to its use

    mod = pack.nodes_photo if hasattr(pack, "nodes_photo") else pack.nodes.nodes_photo
    out = mod._camera(PinholeOpenCV(8, 6, 10.0, 11.0, 4.0, 3.0, k1=0.1, p2=0.2))
    assert out["model"] == "pinhole-opencv"
    assert out["coefficients"][:4] == [0.1, 0.0, 0.0, 0.2]
    assert len(out["coefficients"]) == 14


def test_photo_nodes_inputs(pack: Any) -> None:  # noqa: F811
    """Calibrate / Merge photos / Mosaic: in both packs, a tooltip on every input and output, commercial defaults."""
    for key in ("CalibrateBoard", "MergePhotos", "Mosaic"):
        node = pack.NODE_CLASS_MAPPINGS[f"Fastforks{key}"]
        assert key in pack.commercial.NODE_CLASS_MAPPINGS[f"Fastforks{key}"].__name__
        spec = node.INPUT_TYPES()
        assert all("tooltip" in opts for part in spec.values() for _, opts in part.values()), key
        assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)
        if key != "CalibrateBoard":
            assert pack.nodes.commercial(pack.nodes.model_id(spec["required"]["model"][1]["default"])), key
    assert "model" not in pack.NODE_CLASS_MAPPINGS["FastforksCalibrateBoard"].INPUT_TYPES()["required"]


def test_calibrate_board_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """One camera and a pair: board size and square in metres reach the solver, files land in the output folder."""
    mod = _photo(pack, monkeypatch, tmp_path)
    seen: dict[str, Any] = {}
    cam = SimpleNamespace(
        model_id="opencv",
        width=8,
        height=6,
        fx=5.0,
        fy=5.0,
        cx=4.0,
        cy=3.0,
        k1=0.1,
        k2=0.0,
        coefficient_names=("k1", "k2"),
    )
    corners = [np.array([[1.0, 1.0], [6.0, 1.0], [1.0, 4.0], [6.0, 4.0]]), None, np.zeros((4, 2))]

    def save(path: Path, fmt: str) -> Path:
        path.write_text(fmt)
        return path

    def board(photos: list[torch.Tensor], board: tuple[int, int], square: float, **kw: Any) -> Any:
        seen.update(kw, photos=photos, board=board, square=square)
        return SimpleNamespace(
            camera=cam, std={"fx": 0.1}, rms=0.2, used=torch.tensor([True, False, True]), corners=corners, save=save
        )

    def rig(sets: list[list[torch.Tensor]], board: tuple[int, int], square: float, **kw: Any) -> Any:
        seen["sets"] = sets
        return SimpleNamespace(
            cameras=[cam, cam],
            rms=0.3,
            camera_rms=torch.tensor([0.2, 0.25]),
            used=torch.ones(2, 3, dtype=torch.bool),
            rotations=torch.eye(3).expand(2, 3, 3),
            translations=torch.tensor([[0.0, 0, 0], [-0.1, 0, 0]], dtype=torch.float64),
            corners=[corners, corners],
            save=save,
        )

    from fastforks.calibration import Charuco  # noqa: PLC0415 - next to its use

    namespace = SimpleNamespace(calibrate_board=board, calibrate_rig=rig, Charuco=Charuco)
    monkeypatch.setattr(mod, "calibration", namespace)
    kw = {"columns": 2, "rows": 2, "square_mm": 30.0, "camera_model": "kb4"}
    preview, text = mod.CalibrateBoard().run(images=torch.rand(3, 6, 8, 3), save_as="ros", **kw)
    assert (seen["board"], seen["square"], seen["model"], len(seen["photos"])) == ((2, 2), 0.03, "kb4", 3)
    assert seen["device"] == torch.device("cpu")
    assert preview.shape == (3, 6, 8, 3)
    out = json.loads(text)
    assert (out["camera"]["fx"], out["used"], out["camera"]["std"]) == (5.0, [True, False, True], {"fx": 0.1})
    assert Path(out["file"]) == tmp_path / "fastforks_camera_ros.yaml"
    assert Path(out["file"]).read_text() == "ros"
    _, text = mod.CalibrateBoard().run(
        images=torch.rand(3, 6, 8, 3), images2=torch.rand(3, 6, 8, 3), save_as="kalibr", **kw
    )
    out = json.loads(text)
    assert len(seen["sets"]) == 2
    assert (len(out["cameras"]), out["translation_m"], Path(out["file"]).name) == (
        2,
        [-0.1, 0.0, 0.0],
        "fastforks_camchain_kalibr.yaml",
    )
    with pytest.raises(ValueError, match="needs at least 3 photos"):
        mod.CalibrateBoard().run(images=torch.rand(2, 6, 8, 3), save_as="none", **kw)
    corners[0][1] = np.nan  # ChArUco: corners not seen are NaN
    kw |= {"columns": 4, "rows": 3, "board": "charuco", "marker_mm": 20.0, "dictionary": "4x4_50"}
    preview, _ = mod.CalibrateBoard().run(images=torch.rand(3, 6, 8, 3), save_as="none", **kw)
    assert seen["board"] == Charuco((4, 3), 0.03, 0.02, "4x4_50")
    assert seen["square"] is None
    assert preview.shape == (3, 6, 8, 3)


def test_merge_photos_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Each merge calls its function with the matcher (none: no matcher); masks are [1, H, W]; NaN become null."""
    mod = _photo(pack, monkeypatch, tmp_path)
    calls: list[tuple[str, dict[str, Any]]] = []
    eye = torch.eye(3).expand(3, 3, 3).clone()
    eye[2] = float("nan")
    common = {"image": torch.rand(3, 6, 8), "reference": 0, "seconds": {"all": 0.1}}
    done = {"used": torch.tensor([True, True, False]), "homographies": eye, **common}

    def fake(name: str, **result: Any) -> Any:
        def run(photos: list[torch.Tensor], **kw: Any) -> Any:
            calls.append((name, kw | {"n": len(photos)}))
            return SimpleNamespace(**result)

        return run

    monkeypatch.setattr(
        mod,
        "restoration",
        SimpleNamespace(
            merge_exposures=fake(
                "exposures",
                ghosts=torch.zeros(3, 6, 8, dtype=torch.bool),
                exposures=torch.tensor([1.0, 2.0, float("nan")]),
                method="fusion",
                **done,
            ),
            focus_stack=fake("focus", confidence=torch.ones(6, 8), **done),
            clean_plate=fake("plate", uncertain=torch.zeros(6, 8, dtype=torch.bool), **done),
            merge_burst=fake(
                "burst", merged=torch.full((6, 8), 3.0), share=torch.ones(3), align="homography", **common
            ),
        ),
    )
    kw = {"images": torch.rand(3, 6, 8, 3), "model": "m", "backend": "auto", "dtype": "auto", "max_size": 0}
    for merge in mod.MERGES:
        image, mask, text = mod.MergePhotos().run(merge=merge, align="auto", **kw)
        assert image.shape == (1, 6, 8, 3)
        assert mask.shape == (1, 6, 8)
        info = json.loads(text)
        assert info["reference"] == 0
    names = [c[0] for c in calls]
    assert names == ["exposures", "exposures", "focus", "burst", "plate"]
    assert [c[1]["align"] for c in calls] == ["homography", "homography", "similarity", "homography", "homography"]
    assert all(c[1]["matcher"].label == "m" and c[1]["max_size"] is None for c in calls)
    assert calls[1][1]["method"] == "hdr"
    assert float(mask.max()) == 0.0  # clean plate: nothing uncertain
    _, mask, text = mod.MergePhotos().run(merge="burst", align="none", **kw)
    assert calls[-1][1]["align"] == "none"
    assert "matcher" not in calls[-1][1]
    assert float(mask.min()) == 1.0  # all 3 frames merged everywhere
    _, _, text = mod.MergePhotos().run(merge="exposure fusion", align="auto", **kw)
    info = json.loads(text)
    assert info["exposures"][2] is None
    assert info["homographies"][2][0] == [None, None, None]
    assert info["used"] == [True, True, False]
    with pytest.raises(ValueError, match="needs at least 3 photos"):
        mod.MergePhotos().run(merge="clean plate", align="auto", **(kw | {"images": torch.rand(2, 6, 8, 3)}))


def test_mosaic_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Mosaic passes the pairs, blend and matcher and returns the coverage mask."""
    mod = _photo(pack, monkeypatch, tmp_path)
    seen: dict[str, Any] = {}

    def mosaic(photos: list[torch.Tensor], **kw: Any) -> Any:
        seen.update(kw, n=len(photos))
        return SimpleNamespace(
            image=torch.rand(3, 7, 9),
            mask=torch.ones(7, 9, dtype=torch.bool),
            used=torch.tensor([True, True, True]),
            reference=1,
            error=0.4,
            gains=torch.ones(3),
            homographies=torch.eye(3).expand(3, 3, 3),
        )

    monkeypatch.setattr(mod, "mosaic", mosaic)
    kw = {"images": torch.rand(3, 6, 8, 3), "model": "m", "backend": "auto", "dtype": "auto", "max_size": 800}
    image, mask, text = mod.Mosaic().run(blend="feather", pairs="consecutive", **kw)
    assert (seen["pairs"], seen["blend"], seen["max_size"], seen["matcher"].label) == (
        [(0, 1), (1, 2)],
        "feather",
        800,
        "m",
    )
    assert (image.shape, mask.shape) == ((1, 7, 9, 3), (1, 7, 9))
    assert json.loads(text)["reference"] == 1
    mod.Mosaic().run(blend="multiband", pairs="all", **kw)
    assert seen["pairs"] is None


def test_photo_nodes_edge_cases(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Real merges without a model on odd sizes and RGBA batches; no board -> a clear error; cancel stops early."""
    mod = _photo(pack, monkeypatch, tmp_path)
    gen = torch.Generator().manual_seed(0)
    images = torch.rand(3, 37, 53, 4, generator=gen)  # odd size, alpha channel
    kw = {"images": images, "model": "m", "backend": "auto", "dtype": "auto", "max_size": 0}
    for merge in mod.MERGES:
        image, mask, text = mod.MergePhotos().run(merge=merge, align="none", **kw)
        assert (image.shape, mask.shape) == ((1, 37, 53, 3), (1, 37, 53)), merge
        assert torch.isfinite(image).all(), merge
        json.loads(text)
    with pytest.raises(Exception, match=r"(?i)board|corner"):
        mod.CalibrateBoard().run(
            images=torch.rand(3, 40, 60, 3, generator=gen),
            columns=4,
            rows=3,
            square_mm=20.0,
            camera_model="opencv",
            save_as="none",
        )

    def cancel() -> None:
        raise InterruptedError

    monkeypatch.setattr(sys.modules["comfy.model_management"], "throw_exception_if_processing_interrupted", cancel)
    monkeypatch.setattr(mod, "restoration", None)  # never reached
    with pytest.raises(InterruptedError):
        mod.MergePhotos().run(merge="burst", align="none", **kw)


def test_match_homography_and_pose(pack: Any) -> None:  # noqa: F811
    """Match's homography and pose outputs on matches of a known planar shift and camera."""
    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    gen = torch.Generator().manual_seed(0)
    p1 = torch.rand(60, 2, generator=gen) * 100
    p2 = p1 + torch.tensor([5.0, 3.0])
    frame = torch.zeros(3, 100, 120)
    h, no_pose = geo._planar(p1, p2, frame, 0.0)
    assert (h["ok"], h["inliers"], no_pose) == (True, 60, None)
    assert torch.allclose(
        torch.as_tensor(h["H"]).clone() @ torch.tensor([10.0, 10.0, 1.0]), torch.tensor([15.0, 13.0, 1.0]), atol=1e-2
    )
    _, pose = geo._planar(p1, p2, frame, 100.0)
    assert pose is not None and set(pose) >= {"R", "t", "ok"}  # noqa: PT018


def test_las_exports(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """RegisterClouds format las writes a LAS file; Multiview has las as an export."""
    pytest.importorskip("laspy")
    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    monkeypatch.setattr(
        sys.modules["comfy.model_management"], "get_torch_device", lambda: torch.device("cpu"), raising=False
    )
    (tmp_path / "in").mkdir()
    cloud = torch.rand(300, 3, generator=torch.Generator().manual_seed(0))
    fastforks.stereo.geometry.write_ply(tmp_path / "in" / "a.ply", cloud)
    _, path = geo.RegisterClouds().run(
        source_file="a.ply", target_file="a.ply", mode="icp", voxel=0.05, filename_prefix="reg/scan", format="las"
    )
    assert path.endswith(".las")
    assert Path(path).read_bytes()[:4] == b"LASF"
    assert "las" in geo.Multiview.EXPORTS


def test_track_objects_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Track objects: boxes drawn per frame, JSON rows with ids, class names and the held flag."""
    from fastforks.detection._video import FrameTracks  # noqa: PLC0415

    mod = _video(pack, monkeypatch)
    seen = {}
    empty = ObjectTracks(
        torch.zeros(0, dtype=torch.long), torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long)
    )
    one = ObjectTracks(torch.tensor([4]), torch.tensor([[1.0, 1, 4, 3]]), torch.tensor([0.9]), torch.tensor([0]))
    per_frame = [FrameTracks(one, empty), FrameTracks(empty, one)]

    def track(clip: Any, det: Any, **kw: Any) -> list[Any]:
        seen.update(kw, n=clip.shape[0], det=det.label)
        return per_frame

    monkeypatch.setattr(mod, "track_clip", track)
    monkeypatch.setattr(mod, "query", lambda _d, names: (names, None))
    kw = {"detector": "d", "backend": "auto", "dtype": "auto", "score_threshold": 0.3, "hold": 5, "line_width": 1}
    frames = torch.zeros(2, 6, 8, 3)
    preview, js = mod.TrackObjects().run(frames=frames, classes="person, dog", **kw)
    assert (seen["n"], seen["det"], seen["text"], seen["hold"]) == (2, "d", ["person", "dog"], 5)
    assert preview.shape == (2, 6, 8, 3)
    assert preview[0].sum() > 0  # the box is drawn
    rows = json.loads(js)
    assert [(r["id"], r["class_name"], r["held"]) for f in rows for r in f] == [
        (4, "person", False),
        (4, "person", True),
    ]
    with pytest.raises(ValueError, match="name the classes"):
        mod.TrackObjects().run(frames=frames, classes=" , ", **kw)


def test_retrieve_images_node(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Retrieve similar images: top_k of a batch (itself, or a gallery) and pairs, as JSON indices."""
    sfm_mod = pack.nodes_sfm if hasattr(pack, "nodes_sfm") else pack.nodes.nodes_sfm
    _bars(monkeypatch)

    class Describe:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor) -> Any:
            v = torch.tensor([float(x.mean() > 0.5), float(x.mean() <= 0.5)]) + 0.01 * x.mean()
            return SimpleNamespace(descriptor=v / v.norm())

    monkeypatch.setattr(sfm_mod, "load", lambda *_a, **_k: Describe())
    kw = {"model": "m", "backend": "auto", "dtype": "auto"}
    dark, light = torch.full((1, 4, 4, 3), 0.1), torch.full((1, 4, 4, 3), 0.9)
    batch = torch.cat([dark, light, dark * 1.1, light * 0.95])
    (js,) = sfm_mod.RetrieveImages().run(image=batch, mode="top_k", k=1, **kw)
    assert [r[0] for r in json.loads(js)["index"]] == [2, 3, 0, 1]
    (js,) = sfm_mod.RetrieveImages().run(image=dark, gallery=batch, mode="top_k", k=99, **kw)
    assert len(json.loads(js)["index"][0]) == 4  # k cut to the gallery
    (js,) = sfm_mod.RetrieveImages().run(image=batch, mode="pairs", k=1, **kw)
    assert [0, 2] in json.loads(js)["pairs"]
    with pytest.raises(ValueError, match="leave gallery"):
        sfm_mod.RetrieveImages().run(image=batch, gallery=batch, mode="pairs", k=1, **kw)
    assert "FastforksRetrieveImages" in pack.commercial.NODE_CLASS_MAPPINGS


def test_volume_interactive_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Click segmentation: points go to one session in order; the mask is written and previewed."""
    vol_mod = pack.nodes_volume if hasattr(pack, "nodes_volume") else pack.nodes.nodes_volume
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "ct.nii.gz").touch()
    vol = np.random.default_rng(0).uniform(-500, 500, (6, 8, 8)).astype(np.float32)
    monkeypatch.setattr(vol_mod.volume, "read_nifti", lambda p: (vol, SimpleNamespace(path=str(p))))
    written = {}
    monkeypatch.setattr(
        vol_mod.volume, "write_nifti", lambda p, m, meta: (written.update(mask=m, meta=meta), Path(p).write_text("nii"))
    )
    clicks: list[Any] = []

    class Session:
        def add_point(self, point: Any, *, positive: bool) -> Any:
            clicks.append((point, positive))
            mask = torch.zeros(6, 8, 8, dtype=torch.bool)
            mask[3, 2:5, 2:5] = True
            return SimpleNamespace(mask=mask)

    starts: list[Any] = []
    session = lambda _x, mask: (starts.append(mask), Session())[1]  # noqa: E731
    monkeypatch.setattr(vol_mod, "load", lambda *_a, **_k: SimpleNamespace(session=session))
    kw = {
        "model": "m",
        "backend": "auto",
        "dtype": "auto",
        "filename_prefix": "fastforks/mask",
        "preview_slice": "most_labelled",
    }
    path, shown = vol_mod.VolumeInteractive().run(
        volume_path="ct.nii.gz", points="3,3,3; 3,4,4", negative_points="0,0,0", **kw
    )
    assert clicks == [((3.0, 3.0, 3.0), True), ((3.0, 4.0, 4.0), True), ((0.0, 0.0, 0.0), False)]
    assert Path(path) == tmp_path / "out" / "fastforks" / "mask_00001.nii.gz"
    assert written["mask"].dtype == torch.uint8
    assert shown.shape == (1, 8, 8, 3)
    vol_mod.VolumeInteractive().run(volume_path="ct.nii.gz", points="3,3,3", start_mask_path="ct.nii.gz", **kw)
    assert starts[0] is None
    assert starts[1] is vol
    with pytest.raises(ValueError, match="at least one voxel"):
        vol_mod.VolumeInteractive().run(volume_path="ct.nii.gz", points="", **kw)
    with pytest.raises(ValueError, match="z,y,x"):
        vol_mod.VolumeInteractive().run(volume_path="ct.nii.gz", points="1,2", **kw)


def test_volume_features_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Volume features: the centre crop reaches the encoder, every level is written as safetensors, PCA slices shown."""
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file  # noqa: PLC0415

    vol_mod = pack.nodes_volume if hasattr(pack, "nodes_volume") else pack.nodes.nodes_volume
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path / "in"), raising=False)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "ct.nii.gz").touch()
    vol = np.random.default_rng(0).uniform(-500, 500, (12, 10, 8)).astype(np.float32)
    monkeypatch.setattr(vol_mod.volume, "read_nifti", lambda p: (vol, SimpleNamespace(path=str(p))))
    seen = []

    class Encoder:
        device = torch.device("cpu")

        def __call__(self, x: np.ndarray) -> Any:
            seen.append(x.shape)
            g = torch.Generator().manual_seed(0)
            maps = tuple(torch.randn(c, *(-(-n // s) for n in x.shape), generator=g) for c, s in ((4, 1), (6, 2)))
            return SimpleNamespace(features=maps, strides=(1, 2), model="nnfoundation-cnn@1")

    monkeypatch.setattr(vol_mod, "load", lambda *_a, **_k: Encoder())
    kw = {"model": "m", "backend": "auto", "dtype": "auto", "filename_prefix": "fastforks/features"}
    path, info, shown = vol_mod.VolumeFeatures().run(
        volume_path="ct.nii.gz", crop_size=8, preview_level=5, preview_slices=3, **kw
    )
    assert seen == [(8, 8, 8)]
    assert Path(path) == tmp_path / "out" / "fastforks" / "features_00001.safetensors"
    got = load_file(path)
    assert {k: tuple(v.shape) for k, v in got.items()} == {"features.0": (4, 8, 8, 8), "features.1": (6, 4, 4, 4)}
    assert json.loads(info)["levels"][1] == {"stride": 2, "shape": [6, 4, 4, 4]}
    assert shown.shape == (3, 8, 8, 3)  # the last level, clipped from 5; 3 slices of the input's H x W
    vol_mod.VolumeFeatures().run(volume_path="ct.nii.gz", crop_size=0, preview_level=0, preview_slices=1, **kw)
    assert seen[-1] == (12, 10, 8)


def test_gaussians_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Gaussian splats: the model's Gaussians are written as .ply in the output folder; a model without them fails."""
    scene = pack.nodes_scene if hasattr(pack, "nodes_scene") else pack.nodes.nodes_scene
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    _bars(monkeypatch)
    gaussians = SimpleNamespace(save=lambda p: Path(p).write_text("ply"))
    result = SimpleNamespace(gaussians=gaussians, depth=torch.rand(2, 4, 4))

    class Model:
        device = torch.device("cpu")

        def __call__(self, _views: Any, *, reference: int) -> Any:  # noqa: ARG002
            return result

    monkeypatch.setattr(scene, "load", lambda *_a, **_k: Model())
    kw = {"model": "m", "backend": "auto", "dtype": "auto", "filename_prefix": "fastforks/splat"}
    images = torch.rand(2, 4, 4, 3)
    path, depth, _ = scene.Gaussians().run(images=images, reference_view=1, **kw)
    assert Path(path) == tmp_path / "out" / "fastforks" / "splat_00001.ply"
    assert depth.shape == (2, 4, 4, 3)
    with pytest.raises(ValueError, match="reference_view"):
        scene.Gaussians().run(images=images, reference_view=2, **kw)
    result.gaussians = None
    with pytest.raises(ValueError, match="no Gaussians"):
        scene.Gaussians().run(images=images, reference_view=0, **kw)


def test_track_camera_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Track camera: frames and a depth folder in, a JSON trajectory out; one depth file per frame."""
    import numpy as np  # noqa: PLC0415

    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    node = pack.NODE_CLASS_MAPPINGS["FastforksTrackCamera"]
    assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)
    seen = {}

    def fake(_m: Any, frames: list[Any], depths: list[Any], k: torch.Tensor, **kw: Any) -> Any:
        seen.update(n=len(frames), d=depths[0], k=k, kw=kw)
        n = len(frames)
        return SimpleNamespace(
            poses=torch.eye(4).repeat(n, 1, 1),
            inliers=torch.zeros(n, dtype=torch.int64),
            keyframes=torch.zeros(n, dtype=torch.bool),
            lost=torch.zeros(n, dtype=torch.bool),
        )

    monkeypatch.setattr(geo.matching, "visual_odometry", fake)
    monkeypatch.setattr(geo, "load", lambda *_a, **_k: SimpleNamespace(device=torch.device("cpu")))
    (tmp_path / "depth").mkdir()
    for i in range(3):
        np.save(tmp_path / "depth" / f"{i:03d}.npy", np.full((4, 5), 2000, dtype=np.float32))
    base = {"model": "m", "backend": "auto", "dtype": "auto"}
    args = {
        "depth_folder": "depth",
        "unit": "mm",
        "fx": 500.0,
        "fy": 500.0,
        "cx": 2.0,
        "cy": 2.0,
        "threshold": 1.0,
        "max_depth": 5.0,
    }
    (text,) = geo.TrackCamera().run(images=torch.rand(3, 4, 5, 3), **args, **base)
    out = json.loads(text)
    assert len(out["poses"]) == 3
    assert seen["n"] == 3
    assert seen["k"][0, 0] == 500.0
    assert seen["kw"] == {"threshold": 1.0, "max_depth": 5.0}
    with pytest.raises(ValueError, match="one per frame"):
        geo.TrackCamera().run(images=torch.rand(2, 4, 5, 3), **args, **base)


def test_bundle_adjust_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """Bundle adjustment: a BAL file from the input folder in, JSON with the refined problem out."""
    geo = pack.nodes_geometry if hasattr(pack, "nodes_geometry") else pack.nodes.nodes_geometry
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_input_directory", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    node = pack.NODE_CLASS_MAPPINGS["FastforksBundleAdjust"]
    assert all("tooltip" in opts for _, opts in node.INPUT_TYPES()["required"].values())
    assert len(node.OUTPUT_TOOLTIPS) == len(node.RETURN_TYPES)
    seen = {}

    def fake(*a: Any, **kw: Any) -> Any:
        seen.update(n=len(a), kw=kw)
        return SimpleNamespace(cameras=a[0], points=a[1], rmse=0.5, initial_rmse=3.0, iterations=4, seconds=0.1)

    monkeypatch.setattr(geo.matching, "bundle_adjust", fake)
    cam = ["0", "0", "0", "0", "0", "5", "500", "0", "0"]
    (tmp_path / "p.txt").write_text("\n".join(["1 1 1", "0 0 1.0 2.0", *cam, "0", "0", "1"]) + "\n")
    (text,) = geo.BundleAdjust().run(bal_file="p.txt", refine_intrinsics=False, loss="l2", iterations=7)
    out = json.loads(text)
    assert out["rmse"] == 0.5
    assert len(out["cameras"]) == 1
    assert seen["n"] == 5
    assert seen["kw"] == {"refine_intrinsics": False, "loss": "l2", "iterations": 7}


def test_image_to_3d_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """ImageTo3D with a stub model: mask / RGBA cut-out, size in mm, glb y-up, listed models."""
    scene = pack.nodes_scene if hasattr(pack, "nodes_scene") else pack.nodes.nodes_scene
    fp = sys.modules["folder_paths"]
    monkeypatch.setattr(fp, "get_output_directory", lambda: str(tmp_path / "out"), raising=False)
    utils = SimpleNamespace(ProgressBar=lambda _n: SimpleNamespace(update=lambda _k: None))
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    cls = pack.NODE_CLASS_MAPPINGS["FastforksImageTo3D"]
    assert "triposr" in {pack.nodes.model_id(m) for m in cls.INPUT_TYPES()["required"]["model"][0]}
    assert "triposr" in pack.commercial.NODE_CLASS_MAPPINGS["FastforksImageTo3D"].ids()
    mesh = pack.nodes.fastforks.stereo.geometry.Mesh(
        torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 0, 2]]), torch.tensor([[0, 1, 2]]), None
    )
    seen: list[Any] = []

    class One:
        device = torch.device("cpu")

        def __call__(self, views: list[Any]) -> Any:
            seen.append(views[0])
            return SimpleNamespace(mesh=mesh)

    opts: list[Any] = []
    monkeypatch.setattr(scene, "load", lambda *a, **_k: (opts.append(a[-1]), One())[1])
    img = torch.zeros(1, 16, 16, 3)
    mask = torch.zeros(1, 16, 16)
    mask[:, 4:12, 4:12] = 1
    kw = {"model": "triposr", "backend": "auto", "dtype": "auto", "resolution": 64, "size": 40.0, "unit": "mm"}
    kw |= {"filename_prefix": "fastforks/object"}
    path, _ = scene.ImageTo3D().run(image=img, mask=mask, format="glb", **kw)
    assert opts == [{"resolution": 64}]
    assert seen[0].dtype.name == "uint8"
    assert seen[0].shape[0] == seen[0].shape[1]  # centred square
    assert Path(path).read_bytes()[:4] == b"glTF"
    p2, _ = scene.ImageTo3D().run(image=torch.cat([img, torch.ones(1, 16, 16, 1)], -1), format="obj", **kw)
    assert p2.endswith(".obj")
    assert "v 0 0 0.039999" in Path(p2).read_text()  # longest side 2 -> 0.04 m
    with pytest.raises(ValueError, match="one object"):
        scene.ImageTo3D().run(image=img.expand(2, -1, -1, -1), format="obj", **kw)
    with pytest.raises(ValueError, match="mask"):
        scene.ImageTo3D().run(image=img, mask=torch.ones(1, 8, 8), format="obj", **kw)


def test_vision_language(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Each image keeps its own parsed answer and the task parameters."""
    vision = pack.nodes_vision if hasattr(pack, "nodes_vision") else pack.nodes.nodes_vision
    monkeypatch.setattr(vision, "each", lambda n, fn: [fn(i) for i in range(n)])

    def caption(x: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        assert kwargs == {"prompt": "<CAPTION>", "num_beams": 3, "max_new_tokens": 96}
        return SimpleNamespace(parsed={"<CAPTION>": "light" if x.mean() > 0 else "dark"})

    monkeypatch.setattr(vision, "load", lambda *_: caption)
    img = torch.zeros(2, 16, 16, 3)
    img[1].fill_(1)
    text, parsed = vision.VisionLanguage().run(
        image=img,
        model="florence-2-base",
        backend="auto",
        dtype="auto",
        prompt="<CAPTION>",
        num_beams=3,
        max_new_tokens=96,
    )
    assert text == "dark\n\nlight"
    assert json.loads(parsed) == [{"<CAPTION>": "dark"}, {"<CAPTION>": "light"}]


@pytest.mark.parametrize("detect", [True, False])
def test_extract_tables_keeps_page_order_and_reuses_models(pack: Any, monkeypatch, detect):  # noqa: F811
    cls = pack.NODE_CLASS_MAPPINGS["FastforksExtractTables"]
    loads, calls = [], []
    mod = pack.nodes_scan if hasattr(pack, "nodes_scan") else pack.nodes.nodes_scan
    monkeypatch.setattr(mod, "each", lambda n, fn: [fn(i) for i in range(n)])

    def load(model, backend, dtype):
        loads.append((model, backend, dtype))
        return SimpleNamespace(device=torch.device("cpu"), name=model)

    def extract(page, *, detector, structure, reader, padding):
        assert (detector.name if detector else None) == ("tatr-detection" if detect else None)
        assert structure.name == "tatr-structure-v1.1"
        assert reader.name == "ppocrv5-mobile"
        assert padding == 12
        calls.append(page.shape)
        if len(calls) == 1:
            return []
        cell = fastforks.ocr.TableCell(0, 0, 1, 2, (0, 0, 7, 5), "cost, USD", header=True)
        return [fastforks.ocr.Table((0, 0, 7, 5), rotated=False, shape=(1, 2), cells=(cell,))]

    monkeypatch.setattr(cls, "_load", staticmethod(load))
    monkeypatch.setattr(fastforks.ocr, "extract_tables", extract)
    csv, html, data = cls().run(
        image=torch.rand(2, 5, 7, 3), model="ppocrv5-mobile", backend="auto", dtype="auto", detect=detect, padding=12
    )
    assert calls == [(3, 5, 7), (3, 5, 7)]
    assert len(loads) == 2 + int(detect)
    assert csv == '"cost, USD",'
    assert 'colspan="2"' in html
    empty, page = json.loads(data)
    assert empty == []
    assert page[0]["cells"][0]["box"] == [0, 0, 7, 5]


def test_pose_mesh_node(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    """PoseMesh with stub models: the face box of the landmark model or of `detections`, one file with everyone."""
    scene = pack.nodes_scene if hasattr(pack, "nodes_scene") else pack.nodes.nodes_scene
    monkeypatch.setattr(
        sys.modules["folder_paths"], "get_output_directory", lambda: str(tmp_path / "out"), raising=False
    )
    cls = pack.NODE_CLASS_MAPPINGS["FastforksPoseMesh"]
    listed = {pack.nodes.model_id(m) for m in cls.INPUT_TYPES()["required"]["model"][0]}
    assert {"gnm-head", "sam-3d-body-dinov3-h"} <= listed
    assert "gnm-landmarks-s" not in listed
    mesh = pack.nodes.fastforks.stereo.geometry.Mesh(
        torch.tensor([[0.0, 0, 1], [1, 0, 1], [0, 1, 1]]), torch.tensor([[0, 1, 2]]), None
    )
    seen: list[Any] = []

    class Model:
        device = torch.device("cpu")
        needs_boxes = True
        boxes_optional = False
        variant = SimpleNamespace(ref="gnm-head@1", output_info={"label_set": "gnm-729"})

        def __call__(self, _x: torch.Tensor, *, boxes: Any) -> Any:
            seen.append(boxes)
            return People(boxes)

    class People:
        def __init__(self, boxes: Any) -> None:
            self.n = len(boxes)

        def __len__(self) -> int:
            return self.n

        def render(self, x: torch.Tensor) -> torch.Tensor:
            return 1 - x

        def mesh(self, _person: int) -> Any:
            return mesh

    finder = SimpleNamespace(boxes=[[1.0, 1.0, 5.0, 5.0]])
    monkeypatch.setattr(scene, "load", lambda mid, *_a: Model() if mid == "gnm-head" else lambda _x: finder)
    monkeypatch.setattr(scene, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(2, 8, 8, 3)
    kw = {"image": img, "model": "gnm-head", "backend": "auto", "dtype": "auto", "filename_prefix": "p"}
    preview, path, _ = scene.PoseMesh().run(**kw, format="glb")
    torch.testing.assert_close(preview, 1 - img)
    assert seen == [finder.boxes] * 2
    assert Path(path).read_bytes()[:4] == b"glTF"
    found = json.dumps([[{"box": [0, 0, 4, 4]}, {"box": [4, 4, 8, 8]}]])
    path = scene.PoseMesh().run(**kw, format="obj", detections=found)[1]
    assert len(seen[-1]) == 2
    assert "f 4 5 6" in Path(path).read_text()  # the second person's vertices follow the first's
    assert scene.PoseMesh().run(**kw, format="obj", detections="[[]]")[1:] == ("", None)
