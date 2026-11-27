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
    """Depth files in every format and unit, and collision-free output names."""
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
    first = convert.unique_path(tmp_path / "out", "my scene:1", ".ply")
    first.touch()
    assert first.name == "my_scene_1_00001.ply"
    assert convert.unique_path(tmp_path / "out", "my scene:1", ".ply").name == "my_scene_1_00002.ply"


def test_paths_stay_in_comfyui_folders(pack: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """Paths are relative to the input, then the output folder; outside them only with the opt-in variable."""
    convert = pack.convert
    inp, out, other = tmp_path / "in", tmp_path / "out", tmp_path / "other"
    for d in (inp / "sub", out, other):
        d.mkdir(parents=True)
    for f in (inp / "sub" / "a.npy", out / "b.npy", other / "c.npy"):
        f.touch()
    roots = (inp, out)
    monkeypatch.delenv(convert.ALLOW_ABSOLUTE, raising=False)
    assert convert.resolve_path(' "sub\\a.npy" ', "f", folders=roots) == inp / "sub" / "a.npy"  # quotes, Windows "\"
    assert convert.resolve_path("b.npy", "f", folders=roots) == out / "b.npy"
    assert convert.resolve_path(str(inp / "sub" / "a.npy"), "f", folders=roots) == inp / "sub" / "a.npy"
    assert convert.resolve_path("sub", "f", kind="folder", folders=roots) == inp / "sub"
    for outside in (str(other / "c.npy"), "../other/c.npy", "C:\\data\\c.npy", "~/c.npy"):
        with pytest.raises(ValueError, match=f"depth_file: .* start ComfyUI with {convert.ALLOW_ABSOLUTE}=1"):
            convert.resolve_path(outside, "depth_file", folders=roots)
    with pytest.raises(ValueError, match="depth_file: empty; type the name of a file"):
        convert.resolve_path(' "" ', "depth_file", folders=roots)
    with pytest.raises(FileNotFoundError, match="f: 'sub' is a folder; a file is needed"):
        convert.resolve_path("sub", "f", folders=roots)
    with pytest.raises(FileNotFoundError, match=r"f: no file 'x\.npy' in"):
        convert.resolve_path("x.npy", "f", folders=roots)
    monkeypatch.setenv(convert.ALLOW_ABSOLUTE, "1")
    assert convert.resolve_path(str(other / "c.npy"), "f", folders=roots) == other / "c.npy"
    assert convert.resolve_path("../other/c.npy", "f", folders=roots) == other / "c.npy"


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
    shown, info = geo.Match().run(image1=a, image2=b, max_matches=100, max_lines=10, line_width=1, **base)
    assert shown.shape == (1, 20, 44, 3)  # side by side, as tall as the taller image
    got = json.loads(info)[0]
    assert got["inliers"] == [True, True, False]
    assert got["ok"] is True

    def too_few() -> Any:
        msg = "too few matches"
        raise pack.nodes.fastforks.FastforksError(msg)

    failing = SimpleNamespace(verify=too_few, matches=lambda: (pts1[:2], pts2[:2]))
    monkeypatch.setattr(Matcher, "__call__", lambda *_: failing)
    _, info = geo.Match().run(image1=a, image2=b, max_matches=100, max_lines=10, line_width=1, **base)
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
    depth, cams, path = geo.Multiview().run(export="ply", **kw)
    assert depth.shape == (2, 16, 16, 3)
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
    (out,) = nodes.Stereo().run(**kw, batch_size=4, calibration="rig.yaml", output="depth")
    assert seen == [{"rig": str(inp / "rig.yaml")}] * 2
    assert out.shape[0] == 2
    assert out[0, 1, 1, 0] > out[0, 2, 3, 0]  # nearer = whiter
    assert out[0, 0, 0, 0] == 0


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
        assert "pi3" not in listed  # no intrinsics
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
    depth, cams, path = scene.MultiviewMesh().run(format="glb", **kw)
    assert depth.shape == (2, 8, 8, 3)
    assert json.loads(cams)["views"] == [0, 3]
    assert Path(path) == tmp_path / "out" / "fastforks" / "mesh_00001.glb"
    assert Path(path).read_bytes()[:4] == b"glTF"
    assert (seen["voxel_size"], seen["min_agree"], seen["tolerance"], seen["min_weight"]) == (None, 1, 0.02, 2.0)
    assert scene.MultiviewMesh().run(format="stl", **kw)[2].endswith("mesh_00001.stl")
    with pytest.raises(ValueError, match="reference_view: 5"):
        scene.MultiviewMesh().run(format="ply", **{**kw, "reference_view": 5})

    frames = torch.rand(7, 8, 8, 3)

    def video_scene(model: Any, seq: Any, **kw: Any) -> Any:
        seen.update(model=model, seq=[seq[t] for t in range(len(seq))], **kw)
        return result(20)

    monkeypatch.setattr(scene.multiview, "video_scene", video_scene)
    vkw = {"step": 0.0, "max_gap": 30, "window": 8, "overlap": 4, "voxel_size": 0.5, **base}
    vkw |= {"filename_prefix": "fastforks/video"}
    depth, cams, scene_path, mesh_path = scene.VideoScene().run(frames=frames, export="colmap_scene", mesh="ply", **vkw)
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
    assert out[2:] == ("", "")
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
    path, stats, folder, shown = vol_mod.VolumePost().run(min_ml=0.0, meshes="none", **kw)
    assert (Path(path), folder, written) == (tmp_path / "in" / "labels.nii.gz", "", [])  # nothing cleaned
    assert json.loads(stats)["3"]["voxels"] == 65
    assert shown.shape == (1, 8, 8, 3)
    path, stats, folder, _ = vol_mod.VolumePost().run(
        min_ml=0.01, meshes="stl", label_names='{"3": "liver/left"}', **kw
    )
    assert Path(path) == tmp_path / "out" / "fastforks" / "labels_00001.nii.gz" == Path(written[0][0])
    got = json.loads(stats)["liver/left"]
    assert (got["voxels"], got["intensity"]) == (64, None)
    assert got["volume_ml"] == pytest.approx(0.128)
    assert [p.name for p in Path(folder).iterdir()] == ["liver_left.stl"]
