"""The ComfyUI node packs (integrations/comfyui, integrations/comfyui-commercial): conversions, lists, licences.

Runs without ComfyUI: `comfy.model_management` is a stub. Model runs are checked against direct API calls in a
real ComfyUI (see docs/plans/comfyui-windows-results.md).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import types
import warnings
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from PIL import Image

from fastforks.pose.faces import _TEMPLATES

PACK = Path(__file__).resolve().parents[1] / "integrations" / "comfyui"
COMMERCIAL_PACK = PACK.parent / "comfyui-commercial"


def _import(name: str, folder: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        name, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pack(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """The pack as a package (`comfyui_fastforks`), imported with a stub `comfy.model_management`.

    `pack.commercial` is fastforks-commercial (`comfyui_fastforks_commercial`), imported after it (it is not in a
    custom_nodes folder, so it registers its nodes next to the fastforks pack's).
    """
    calls: list[str] = []
    mm = types.ModuleType("comfy.model_management")
    mm.unload_all_models = lambda: calls.append("comfy")
    mm.soft_empty_cache = lambda: calls.append("empty")
    mm.free_memory = lambda *_, **__: []
    mm.get_free_memory = lambda *_, **__: float("inf")
    mm.throw_exception_if_processing_interrupted = lambda: None
    mm.intermediate_device = lambda: torch.device("cpu")
    comfy = types.ModuleType("comfy")
    comfy.model_management = mm
    fp = types.ModuleType("folder_paths")
    fp.models_dir = str(tmp_path_factory.mktemp("models"))
    fp.paths = {}
    fp.add_model_folder_path = lambda name, path: fp.paths.setdefault(name, []).append(path)
    fp.get_folder_paths = lambda name: fp.paths[name]
    names = ("comfy", "comfy.model_management", "folder_paths")
    saved = {k: sys.modules.get(k) for k in names}
    env = dict(os.environ)
    sys.modules |= {"comfy": comfy, "comfy.model_management": mm, "folder_paths": fp}
    try:
        module = _import("comfyui_fastforks", PACK)
        module.commercial = _import("comfyui_fastforks_commercial", COMMERCIAL_PACK)
        module.calls = calls
        module.mm = mm
        module.fp = fp
        yield module
    finally:
        os.environ.clear()
        os.environ.update(env)  # the pack points FASTFORKS_CACHE at ComfyUI's models folder
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        for k in [k for k in sys.modules if k.startswith(("comfyui_fastforks", "fastforks_comfyui"))]:
            del sys.modules[k]


def test_image_round_trip(pack: Any) -> None:
    """IMAGE [B, H, W, C] -> fastforks [3, H, W] -> IMAGE is exact; alpha is dropped, gray becomes RGB."""
    c = pack.convert
    img = torch.rand(2, 5, 7, 3)
    frames = [c.frame(img, i, torch.device("cpu")) for i in range(2)]
    assert frames[0].shape == (3, 5, 7)
    assert torch.equal(c.to_image(frames), img)
    assert torch.equal(c.to_image([frames[0] * 2 - 0.5]), (img[:1] * 2 - 0.5).clamp(0, 1))
    assert torch.equal(c.to_mask([torch.ones(5, 7, dtype=torch.bool)]), torch.ones(1, 5, 7))
    with pytest.raises(ValueError, match="differ in size"):
        c.to_image([frames[0], frames[0][:, :4]])
    with pytest.raises(ValueError, match="no images"):
        c.to_mask([])
    rgba = torch.rand(1, 5, 7, 4)
    assert torch.equal(c.frame(rgba, 0, torch.device("cpu")), rgba[0, ..., :3].permute(2, 0, 1))
    gray = torch.rand(1, 5, 7, 1)
    assert torch.equal(c.frame(gray, 0, torch.device("cpu"))[2], gray[0, ..., 0])


@pytest.mark.gpu
def test_per_image_maps_queue_without_a_host_sync(pack: Any) -> None:
    """The maps the nodes make per image only queue work on CUDA: a host sync would stall the next model call."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    c, cuda = pack.convert, torch.device("cuda")
    depth, normals = torch.rand(6, 7, device=cuda) + 0.5, torch.randn(6, 7, 3, device=cuda)
    flow, labels = torch.randn(2, 6, 7, device=cuda), torch.randint(0, 5, (6, 7), device=cuda)
    colours = c.palette(5).to(cuda)
    c.flow_image(flow)  # the colour wheel is uploaded once per device
    torch.cuda.synchronize()
    with warnings.catch_warnings():  # "a prototype feature"
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode("error")  # a host sync raises
    try:
        maps = [
            c.depth_image(depth, None),
            c.depth_image(None, 1 / depth),
            c.depth_image(None, 1 / depth, clip=0.05),  # the Stereo node's quantiles
            c.normals_image(normals),
            c.flow_image(flow),
            c.labels_image(labels, colours),
            c.class_presence(labels, 5),
        ]
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert all(m.device.type == "cuda" for m in maps)
    assert torch.equal(maps[2].cpu(), c.depth_image(None, 1 / depth.cpu(), clip=0.05))
    assert torch.equal(maps[3].cpu(), c.normals_image(normals.cpu()))
    assert torch.equal(maps[6][:5].cpu(), torch.bincount(labels.flatten().cpu(), minlength=5) > 0)


@pytest.mark.gpu
def test_large_uploads_go_through_pinned_chunks(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Above `_PIN_MAX` an upload is copied in pinned chunks (also ahead, and from float16); the values are exact."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    c, cuda = pack.convert, torch.device("cuda")
    monkeypatch.setattr(c, "_PIN_MAX", 256)
    monkeypatch.setattr(c, "_CHUNK", 100)  # not a multiple of 4 bytes: the chunks hold 25 floats
    image = torch.rand(4, 5, 7, 3)
    for x in (image, image.half(), image[1:3]):
        got = c.upload(x, cuda)
        assert got.dtype == torch.float32
        assert torch.equal(got.cpu(), x.float())
    got = [c.frames(image, i, i + 2, cuda) for i in (0, 2)]  # the second pair is uploaded ahead, in chunks
    c.drop_ahead()
    for i, g in zip((0, 2), got, strict=True):
        assert torch.equal(g.cpu(), image[i : i + 2].permute(0, 3, 1, 2))


@pytest.mark.gpu
def test_uploads_ahead_match_direct_uploads(pack: Any) -> None:
    """On CUDA the next slice is uploaded ahead; every read equals a direct copy, in any access order."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    c, cuda = pack.convert, torch.device("cuda")
    left, right, gray = torch.rand(5, 6, 7, 3), torch.rand(5, 6, 7, 4), torch.rand(5, 6, 7, 1)
    want = {id(left): left.cuda(), id(right): right[..., :3].cuda(), id(gray): gray.expand(-1, -1, -1, 3).cuda()}
    order = [(left, 0), (right, 0), (left, 1), (right, 1), (left, 3), (gray, 0), (gray, 1), (left, 4), (left, 2)]
    for img, i in order:  # in turn (stereo), skipping, going back
        got = c.frame(img, i, cuda)
        assert torch.equal(got, want[id(img)][i].permute(2, 0, 1)), (img.shape, i)
    assert len(c._AHEAD._held) <= c._Ahead._HELD
    for start in (0, 2, 4):  # batches: the next chunk of the same length is uploaded ahead
        assert torch.equal(
            c.frames(left, start, min(start + 2, 5), cuda), want[id(left)][start : start + 2].permute(0, 3, 1, 2)
        )
    c.drop_ahead()
    assert not c._AHEAD._held


def test_masks(pack: Any) -> None:
    """Masks: bool and float maps stack to MASK; RGBA carries the mask; one unbatched trimap serves every image."""
    c = pack.convert
    mask = c.to_mask([torch.ones(4, 6, dtype=torch.bool), torch.full((4, 6), 0.25)])
    assert mask.shape == (2, 4, 6)
    assert mask.dtype == torch.float32
    photo = torch.rand(2, 4, 6, 3)
    mask[1, 0] = 0
    rgba = c.cut_out(photo, mask, torch.device("cpu"))
    assert rgba.shape == (2, 4, 6, 4)
    assert torch.equal(rgba[..., 3], mask)
    torch.testing.assert_close(rgba[0, ..., :3], photo[0])  # opaque: the photo's colours
    assert torch.equal(rgba[1, 0, :, :3], photo[1, 0])  # fully transparent: unchanged
    assert not torch.allclose(rgba[1, 1:, :, :3], photo[1, 1:])  # half transparent: the background's share is out
    assert torch.equal(c.from_mask(mask, 5, torch.device("cpu")), mask[1])
    assert torch.equal(c.from_mask(mask[0], 1, torch.device("cpu")), mask[0])
    boxes = c.union_mask(None, torch.tensor([[1.0, 0.0, 3.0, 2.0]]), (4, 6))
    assert boxes.sum() == 4
    assert boxes[0:2, 1:3].all()
    assert c.union_mask(torch.zeros(0, 4, 6, dtype=torch.bool), torch.zeros(0, 4), (4, 6)).shape == (4, 6)


def test_depth_and_normals(pack: Any) -> None:
    """Depth: near is white, invalid is black, scaled per image; normals: facing the camera is (0.5, 0.5, 1)."""
    c = pack.convert
    depth = torch.tensor([[1.0, 2.0], [4.0, float("inf")]])
    img = c.depth_image(depth, None)
    assert img.shape == (3, 2, 2)
    assert img[0, 0, 0] == 1
    assert img[0, 1, 1] == 0
    inv = c.depth_image(None, torch.tensor([[0.0, 10.0]]))
    assert inv[:, 0, 1].tolist() == [1, 1, 1]
    assert not c.depth_image(None, torch.full((2, 3), float("nan"))).any()  # nothing valid: black
    noisy = torch.rand(5, 7) * 4 - 1
    noisy[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    valid = noisy[noisy.isfinite()]  # scaled by the min / max of the finite pixels (read without a host sync)
    want = torch.where(noisy.isfinite(), ((noisy - valid.min()) / (valid.max() - valid.min())).clamp(0, 1), 0)
    assert torch.equal(c.depth_image(None, noisy)[1], want)
    log = torch.tensor([[-0.9, -0.2], [0.5, 1.0]])  # log depth with an unknown shift: nearest (-0.9) is white
    for kind in ("affine_invariant", "affine_invariant_log"):
        shown = c.depth_image(log, None, kind=kind)[0]
        assert shown[0, 0] == 1
        assert shown[1, 1] == 0
        assert shown[0, 1] > shown[1, 0]
    facing = torch.tensor([0.0, 0.0, -1.0]).expand(2, 3, 3)
    assert torch.allclose(c.normals_image(facing)[:, 0, 0], torch.tensor([0.5, 0.5, 1.0]))
    up = torch.tensor([0.0, -1.0, 0.0]).expand(1, 1, 3)  # y down: -y is up -> green
    assert torch.allclose(c.normals_image(up)[:, 0, 0], torch.tensor([0.5, 1.0, 0.5]))


def test_depth_of_a_clip_is_scaled_as_a_whole(pack: Any) -> None:
    """Frame by frame (the clip can fill the GPU), but the same picture as `depth_image` of the whole clip."""
    c = pack.convert
    clip = torch.rand(4, 5, 7) * 9 - 1
    clip[2] = float("nan")  # a frame without a valid pixel
    for given, kind in (
        ({"depth": clip}, None),
        ({"depth": clip}, "affine_invariant"),
        ({"inverse_depth": clip}, None),
    ):
        d, inv = given.get("depth"), given.get("inverse_depth")
        out = c.depth_clip(d, inv, kind=kind)
        assert out.shape == (4, 5, 7, 3)
        assert torch.equal(out.permute(3, 0, 1, 2), c.depth_image(d, inv, kind=kind))
    with pytest.raises(ValueError, match="no depth"):
        c.depth_clip(None, None)


def test_stereo_scale_ignores_outliers(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stereo: a few huge disparities saturate instead of squashing the rest dark; Depth keeps min / max."""
    disp = torch.linspace(10.0, 20.0, 1000).reshape(20, 50)
    disp[0, :5] = 500.0  # 0.5 % mismatches
    plain = pack.convert.depth_image(None, disp)
    assert plain[0].median() < 0.05  # min / max: everything but the outliers is near black
    robust = pack.convert.depth_image(None, disp, clip=0.01)
    assert robust[0].median() == pytest.approx(0.5, abs=0.02)
    assert robust[0, 0, :5].tolist() == [1.0] * 5
    assert robust.min() == 0
    assert torch.equal(pack.convert.depth_image(None, disp, clip=0.0001), plain)  # under one pixel: min / max
    nodes = pack.nodes

    class Pair:
        device = torch.device("cpu")

        def __call__(self, left: torch.Tensor, right: torch.Tensor) -> types.SimpleNamespace:
            assert left.shape == right.shape == (3, 20, 50)
            return types.SimpleNamespace(disparity=disp)

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Pair())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])  # no comfy.utils progress bar
    img = torch.rand(1, 20, 50, 3)
    out, raw = nodes.Stereo().run(left=img, right=img, model="m", backend="auto", dtype="auto")
    assert torch.equal(out[0, ..., 0], robust[0])
    assert torch.equal(raw[0, ..., 2], disp.float())  # pixels, not scaled or clamped


def test_normals_node_turns_on_moges_normal_head(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """MoGe returns `normals=None` unless loaded with `normals=True`; the other normals models take no such option."""
    nodes = pack.nodes
    loaded: list[tuple[str, Any]] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, _image: torch.Tensor) -> types.SimpleNamespace:
            return types.SimpleNamespace(normals=torch.zeros(4, 5, 3))

    def fake_load(label: str, backend: str, dtype: str, options: Any = None) -> Model:
        loaded.append((label, options))
        return Model()

    monkeypatch.setattr(nodes, "load", fake_load)
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(1, 4, 5, 3)
    for mid in ("moge-2-vitb-normal", "lotus-normal-d-v1-1"):
        label = next(label for label in nodes.Normals.INPUT_TYPES()["required"]["model"][0] if mid in label)
        nodes.Normals().run(image=img, model=label, backend="auto", dtype="auto")
    assert [o for _, o in loaded] == [{"normals": True}, None]


def test_batch_size_gives_the_per_image_outputs(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """`batch_size` > 1 calls the model on chunks of the batch (last one shorter), outputs as one at a time."""
    nodes = pack.nodes
    shapes: list[tuple[int, ...]] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor) -> types.SimpleNamespace:
            shapes.append(tuple(x.shape))
            inv = 10 * x.sum(-3)  # [H, W] or [B, H, W]
            return types.SimpleNamespace(depth=None, inverse_depth=inv, kind="affine_invariant_inverse")

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(5, 4, 6, 3)
    runs = [nodes.Depth().run(image=img, model="m", backend="auto", dtype="auto", batch_size=b) for b in (1, 2, 5)]
    outs = [r[0] for r in runs]
    for _, raw in runs:  # the model's values, not scaled or clamped
        assert raw.dtype == torch.float32
        assert torch.allclose(raw, (10 * img.sum(-1))[..., None].expand(-1, -1, -1, 3))
    assert shapes == [(3, 4, 6)] * 5 + [(2, 3, 4, 6), (2, 3, 4, 6), (1, 3, 4, 6), (5, 3, 4, 6)]
    assert torch.equal(outs[0], outs[1])
    assert torch.equal(outs[0], outs[2])
    assert "batch_size" in nodes.Depth.INPUT_TYPES()["optional"]


def test_detect_batch_size_passes_the_call_options(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Detect with `batch_size` > 1: chunks of the batch with the node's threshold, outputs as one at a time."""
    nodes = pack.nodes
    calls: list[tuple[tuple[int, ...], float]] = []

    class Result:
        masks = None
        boxes = torch.tensor([[1.0, 1.0, 3.0, 2.0]])

        def to_list(self) -> list[dict[str, Any]]:
            return [{"box": [1.0, 1.0, 3.0, 2.0], "score": 0.9, "class_name": "cat"}]

    class Model:
        device = torch.device("cpu")
        open_vocabulary = False

        def __call__(self, x: torch.Tensor, *, score_threshold: float, text: Any) -> Any:
            calls.append((tuple(x.shape), score_threshold))
            assert text is None  # closed vocabulary
            return Result() if x.ndim == 3 else [Result() for _ in range(x.shape[0])]

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(3, 4, 6, 3)
    kw = {"image": img, "model": "m", "backend": "auto", "dtype": "auto", "score_threshold": 0.4, "classes": ""}
    outs = [nodes.Detect().run(**kw, batch_size=b) for b in (1, 2)]
    assert calls == [((3, 4, 6), 0.4)] * 3 + [((2, 3, 4, 6), 0.4), ((1, 3, 4, 6), 0.4)]
    assert torch.equal(outs[0][0], outs[1][0])
    assert outs[0][1] == outs[1][1]
    assert "batch_size" in nodes.Detect.INPUT_TYPES()["optional"]


def test_pose_batch_size_passes_each_images_boxes(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pose with `batch_size` > 1: chunks of the batch with one box list per image, outputs as one at a time."""
    nodes = pack.nodes
    calls: list[tuple[tuple[int, ...], Any]] = []

    class Result:
        keypoints = torch.tensor([[[1.0, 1.0], [2.0, 2.0]]])
        keypoint_scores = torch.tensor([[0.9, 0.8]])
        keypoint_names = ("a", "b")
        skeleton = ((0, 1),)

        def to_list(self) -> list[dict[str, Any]]:
            return [{"box": [0.0, 0.0, 6.0, 4.0], "score": 0.9, "keypoints": {}}]

    class Model:
        device = torch.device("cpu")
        needs_boxes = True
        variant = SimpleNamespace(output_info={"label_set": "coco_keypoints"})

        def __call__(self, x: torch.Tensor, *, boxes: Any) -> Any:
            calls.append((tuple(x.shape), boxes))
            return Result() if x.ndim == 3 else [Result() for _ in range(x.shape[0])]

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(3, 4, 6, 3)
    kw = {"image": img, "model": "m", "backend": "auto", "dtype": "auto", "keypoint_threshold": 0.3, "line_width": 1}
    outs = [nodes.Pose().run(**kw, batch_size=b) for b in (1, 2)]
    whole = [[0.0, 0.0, 6.0, 4.0]]
    assert calls == [((3, 4, 6), whole)] * 3 + [((2, 3, 4, 6), [whole, whole]), ((1, 3, 4, 6), [whole])]
    assert torch.equal(outs[0][0], outs[1][0])
    assert outs[0][1] == outs[1][1]
    assert "batch_size" in nodes.Pose.INPUT_TYPES()["optional"]


def test_pair_nodes_batch_size_matches_one_pair_at_a_time(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Interpolate and Flow with `batch_size` > 1: chunks of consecutive pairs per call, the same outputs as 1."""
    nodes = pack.nodes
    calls: list[tuple[int, ...]] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, a: torch.Tensor, b: torch.Tensor, timestep: float = 0.0) -> Any:
            calls.append(tuple(a.shape))
            return SimpleNamespace(frame=a * (1 - timestep) + b * timestep, flow=(b - a)[..., :2, :, :])

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    frames = torch.rand(4, 6, 3) * 0.9 + 0.02 * torch.arange(5.0).view(5, 1, 1, 1)  # one scene
    kw = {"frames": frames, "model": "m", "backend": "auto", "dtype": "auto"}
    one, three = (nodes.Interpolate().run(**kw, multiplier=3, batch_size=b)[0] for b in (1, 3))
    assert one.shape == (13, 4, 6, 3)
    assert torch.equal(one[::3], frames)  # the input frames themselves, between them the model's
    torch.testing.assert_close(one[1], frames[0] * 2 / 3 + frames[1] / 3)
    torch.testing.assert_close(three, one)
    assert calls[-4:] == [(3, 3, 4, 6), (3, 3, 4, 6), (1, 3, 4, 6), (1, 3, 4, 6)]  # 2 timesteps x 2 chunks
    calls.clear()
    one_f, three_f = (nodes.Flow().run(**kw, batch_size=b) for b in (1, 3))
    assert calls == [(3, 4, 6)] * 4 + [(3, 3, 4, 6), (1, 3, 4, 6)]
    torch.testing.assert_close(three_f[1], one_f[1])
    assert torch.equal(one_f[1][0], (frames[1] - frames[0])[..., :2])  # raw flow: pixels, not clamped
    torch.testing.assert_close(three_f[0], one_f[0])
    calls.clear()
    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: pytest.fail("a single frame needs no model"))
    (single,) = nodes.Interpolate().run(**(kw | {"frames": torch.rand(1, 4, 6, 4)}), multiplier=2)
    assert single.shape == (1, 4, 6, 3)
    assert "batch_size" in nodes.Interpolate.INPUT_TYPES()["optional"]
    assert "batch_size" in nodes.Flow.INPUT_TYPES()["optional"]


@pytest.mark.parametrize("batch_size", [1, 3])
def test_interpolate_reuses_each_pair(pack: Any, monkeypatch: pytest.MonkeyPatch, batch_size: int) -> None:
    nodes = pack.nodes
    calls = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, a: torch.Tensor, b: torch.Tensor, timestep: float) -> Any:
            return SimpleNamespace(frame=a.lerp(b, timestep))

        def interpolate_many(self, a: torch.Tensor, b: torch.Tensor, *, timesteps: tuple[float, ...]) -> list[Any]:
            calls.append(timesteps)
            return [self(a, b, t) for t in timesteps]

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    frames = torch.rand(4, 6, 3) * 0.9 + 0.02 * torch.arange(5.0).view(5, 1, 1, 1)  # one scene
    kw = {"frames": frames, "model": "m", "backend": "auto", "dtype": "auto", "batch_size": batch_size}
    node = nodes.Interpolate()
    out = node.run(**kw, multiplier=4)[0]
    assert calls == [(0.25, 0.5, 0.75)] * math.ceil(4 / batch_size)
    assert torch.equal(out[::4], frames)
    calls.clear()
    assert torch.equal(out, node.run(**kw, multiplier=4, reuse_features=False)[0])
    node.run(**kw, multiplier=2)
    assert not calls


def test_interpolate_repeats_the_frame_before_a_cut(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """No mixture of two scenes: only the pair at the seam is replaced, in a batch and one pair at a time."""
    nodes = pack.nodes

    class Model:
        device = torch.device("cpu")

        def __call__(self, a: torch.Tensor, b: torch.Tensor, timestep: float) -> Any:
            return SimpleNamespace(frame=a.lerp(b, timestep))

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    gen = torch.Generator().manual_seed(0)
    first, second = (torch.rand(48, 64, 3, generator=gen) * high for high in (1.0, 0.5))
    frames = torch.stack((first, first * 0.95, second, second * 0.95))
    kw = {"frames": frames, "model": "m", "backend": "auto", "dtype": "auto", "multiplier": 2}
    for batch_size in (1, 3):
        (out,) = nodes.Interpolate().run(**kw, batch_size=batch_size)
        torch.testing.assert_close(out[1], first * 0.975)
        assert torch.equal(out[3], frames[1])
        torch.testing.assert_close(out[5], second * 0.975)


def test_nodes_let_go_of_each_calls_results(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A clip needs the memory of one model call, not of all its results: they are copied out inside the loop."""
    nodes = pack.nodes
    made: list[weakref.ref[torch.Tensor]] = []
    alive: list[int] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, a: torch.Tensor, b: torch.Tensor | None = None, **_: Any) -> Any:
            alive.append(sum(ref() is not None for ref in made))
            frame = a + (0 if b is None else b)
            made.append(weakref.ref(frame))
            return SimpleNamespace(
                frame=frame, image=frame, inverse_depth=frame[0], depth=None, kind="", flow=frame[:2]
            )

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    x, kw = torch.rand(6, 4, 6, 3), {"model": "m", "backend": "auto", "dtype": "auto"}
    nodes.Interpolate().run(frames=x, **kw, multiplier=4, batch_size=1, reuse_features=False)
    nodes.Flow().run(frames=x, **kw, batch_size=1)
    nodes.Upscale().run(image=x, **kw, tile=0)
    nodes.Depth().run(image=x, **kw)
    assert len(alive) == 5 * 3 + 5 + 6 + 6
    assert max(alive) <= 1


@pytest.mark.gpu
@pytest.mark.parametrize("pin_max", [None, 5000, 1])  # whole maps, pieces of a few rows, row by row
def test_batch_of_cuda_maps(pack: Any, monkeypatch: pytest.MonkeyPatch, pin_max: int | None) -> None:
    """`Batch` fills its slots in order from the GPU (pinned copies in flight) as from the CPU."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    c = pack.convert
    if pin_max:
        monkeypatch.setattr(c, "_PIN_MAX", pin_max)
    maps = torch.rand(5, 3, 64, 48) * 3 - 1
    assert torch.equal(c.to_image(list(maps.cuda())), c.to_image(list(maps)))
    masks = maps[:, 0] > 0
    assert torch.equal(c.to_mask(list(masks.cuda())), masks.float())
    flows = c.Batch(5, clamp=False)
    for m in maps[:, :2].cuda():
        flows.add(m)
    assert torch.equal(flows.result(), maps[:, :2].permute(0, 2, 3, 1))


def test_remove_background_batch_size(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """RemoveBackground with `batch_size` > 1 batches the images; with a trimap it stays one image per call."""
    nodes = pack.nodes
    calls: list[tuple[int, ...]] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor, *, trimap: Any = None) -> Any:
            calls.append(tuple(x.shape))
            alpha = x[..., 0, :, :] if trimap is None else trimap
            return SimpleNamespace(alpha=alpha)

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.rand(3, 4, 6, 3)
    kw = {"image": img, "model": "m", "backend": "auto", "dtype": "auto"}
    one, two = (nodes.RemoveBackground().run(**kw, batch_size=b) for b in (1, 2))
    assert calls == [(3, 4, 6)] * 3 + [(2, 3, 4, 6), (1, 3, 4, 6)]
    torch.testing.assert_close(two[1], one[1])
    torch.testing.assert_close(two[0], one[0])
    calls.clear()
    nodes.RemoveBackground().run(**kw, trimap=torch.rand(3, 4, 6), batch_size=2)
    assert calls == [(3, 4, 6)] * 3
    assert "batch_size" in nodes.RemoveBackground.INPUT_TYPES()["optional"]


def test_stereo_batch_size(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stereo with `batch_size` > 1 matches `batch_size` pairs per call, each map as with one pair per call."""
    nodes = pack.nodes
    calls: list[tuple[int, ...]] = []

    class Model:
        device = torch.device("cpu")

        def __call__(self, left: torch.Tensor, right: torch.Tensor) -> Any:
            calls.append(tuple(left.shape))
            return SimpleNamespace(disparity=(left - right)[..., 0, :, :] * 10 + 20)

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    left, right = torch.rand(3, 4, 6, 3), torch.rand(3, 4, 6, 3)
    kw = {"left": left, "right": right, "model": "m", "backend": "auto", "dtype": "auto"}
    one, two = (torch.stack(nodes.Stereo().run(**kw, batch_size=b)) for b in (1, 2))
    assert calls == [(3, 4, 6)] * 3 + [(2, 3, 4, 6), (1, 3, 4, 6)]
    torch.testing.assert_close(two, one)


def test_errors_name_the_backend_input(pack: Any) -> None:
    """The library's `mode=` is the node's `backend` input: errors say so, keeping their type and other words."""
    import fastforks  # noqa: PLC0415

    nodes = pack.nodes
    err = fastforks.KernelUnavailableError("gru_conv", "no binary", model="psmnet")
    with pytest.raises(fastforks.KernelUnavailableError) as info, nodes.node_errors():
        raise err
    assert str(info.value) == (
        "psmnet (backend='kernels'): kernel library 'gru_conv' unavailable: no binary; use backend='auto' to fall"
        " back to portable"
    )
    assert info.value.library == "gru_conv"
    assert nodes.backend_words("padding_mode='zeros', mode='portable'") == "padding_mode='zeros', backend='portable'"
    assert nodes.backend_words("or device='mlx' (its Apple MLX port)") == "or backend='mlx' (its Apple MLX port)"
    msg = "mode='x'"
    with pytest.raises(ValueError, match=msg), nodes.node_errors():  # not a fastforks error: unchanged
        raise ValueError(msg)


def test_licence_errors_in_each_pack(pack: Any) -> None:
    """The library's messages stay whole; fastforks-commercial adds the fastforks pack, never the variable."""
    import fastforks  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks._core.errors import install_hint  # noqa: PLC0415

    nodes = pack.nodes
    card = fastforks.model_card("segformer-b2-clothes")
    variant = next(v for v in card.variants if v.ref == card.variant_ref)
    gate = registry._nc_weights_error(variant, card)
    library = str(gate)
    text = nodes.node_words(gate, library, commercial_only=True)
    assert text.startswith(library)
    added = text.removeprefix(library)
    assert added == f". In ComfyUI: this model {nodes.ONLY_FULL}."
    assert "comfy node install fastforks`" in added
    assert "FASTFORKS_NONCOMMERCIAL" not in added
    assert ".bat" not in added

    missing = fastforks.ModelNotFoundError(
        "stereo model 's2m2-s' is in the package fastforks-nc, which is not installed: "
        'pip install "fastforks-core[nc]" (or fastforks; check its licence first)'
    )
    text = nodes.node_words(missing, str(missing), commercial_only=True)
    assert text == f"{missing}. In ComfyUI: this model {nodes.ONLY_FULL}."
    full = nodes.node_words(missing, str(missing))  # the fastforks pack: install the missing package
    assert '`python_embeded\\python.exe -m pip install "fastforks-core[nc]"`' in full
    assert nodes.FULL_PACK + " pack" not in full

    dep = fastforks.MissingDependencyError(
        f"x needs timm, which is not installed: {install_hint('timm', upgrade=True)}"
    )
    for commercial_only in (False, True):
        text = nodes.node_words(dep, str(dep), commercial_only=commercial_only)
        assert '`python_embeded\\python.exe -m pip install -U "fastforks-core[timm]"`' in text
        assert "non-commercial" not in text  # a permissive extra: no licence words

    # with the `fastforks` metapackage installed the library names its extras; the nodes always name the core's
    old = fastforks.MissingDependencyError("x needs timm, which is not installed: pip install 'fastforks[timm]'")
    assert '`python_embeded\\python.exe -m pip install "fastforks-core[timm]"`' in nodes.node_words(old, str(old))

    only = fastforks.LicenceError("x: commercial use is 'no', and FASTFORKS_COMMERCIAL_ONLY=1 refuses models")
    assert nodes.node_words(only, str(only)) == str(only)  # the user's own commercial-only switch: nothing to add


def test_unlisted_models_say_why(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A saved id the node does not list: in fastforks-commercial one sentence naming the fastforks pack."""
    from fastforks._core import registry  # noqa: PLC0415

    nodes = pack.nodes
    monkeypatch.setattr(
        registry, "_known_models", lambda t: {"fake-nc-stereo": "fastforks-nc"} if t == "stereo" else {}
    )
    stereo, cstereo = nodes.Stereo, pack.commercial.NODE_CLASS_MAPPINGS["FastforksStereo"]
    entries = cstereo.INPUT_TYPES()["required"]["model"][0]
    assert cstereo.VALIDATE_INPUTS(entries[0]) is True
    assert cstereo.VALIDATE_INPUTS(None) is True  # linked: checked when it runs
    assert cstereo.VALIDATE_INPUTS(entries[0] + " [non-commercial]") is True  # saved under another licence tag
    for mid in ("s2m2-l", "s2m2-l [non-commercial]", "fake-nc-stereo"):  # installed and not cleared; not installed
        why = cstereo.VALIDATE_INPUTS(mid)
        assert why == f"'{nodes.model_id(mid)}' {nodes.ONLY_FULL}.", mid
        assert why.count(". ") == 0  # one sentence
    assert "only in the fastforks pack" in nodes.ONLY_FULL
    assert "comfy node install fastforks`" in nodes.ONLY_FULL
    assert stereo.VALIDATE_INPUTS("s2m2-l [non-commercial]") is True  # the fastforks pack lists it
    why = str(stereo.VALIDATE_INPUTS("fake-nc-stereo"))  # published, not installed: install the package
    assert why.startswith("stereo model 'fake-nc-stereo' is in the package fastforks-nc, which is not installed")
    assert "python_embeded" in why
    assert "did you mean" in str(cstereo.VALIDATE_INPUTS("raft-stereo-middlebur"))
    other_task = str(cstereo.VALIDATE_INPUTS("depth-anything-v2-s"))  # a model of another node: say which one
    assert (
        other_task
        == "'depth-anything-v2-s' is not a model of Stereo disparity: it is listed by Depth and Refocus photo"
    )
    assert "no node of this pack runs it" in str(cstereo.VALIDATE_INPUTS("patchmatchnet"))
    unknown = str(cstereo.VALIDATE_INPUTS("raft-stereo-nothing"))  # only this node's ids are suggested
    assert unknown.startswith("unknown model 'raft-stereo-nothing' for Stereo disparity; did you mean raft-stereo")
    assert "tasks:" not in unknown
    assert nodes.Warp.VALIDATE_INPUTS() is True

    tip = cstereo.INPUT_TYPES()["required"]["model"][1]["tooltip"]
    n = len([m for m in stereo.ids() if not nodes.commercial(m)]) + 1
    assert f"{n} more stereo models (e.g." in tip
    assert "are only in the fastforks pack" in tip
    full_tip = stereo.INPUT_TYPES()["required"]["model"][1]["tooltip"]
    assert nodes.NC_NOTICE in full_tip
    assert "Not installed: 1 more stereo models" in full_tip
    assert "FASTFORKS_NONCOMMERCIAL" not in tip + full_tip

    line = nodes.licence_state(commercial_only=True)
    assert line.startswith("fastforks: fastforks-commercial lists only models cleared for commercial use")
    assert "other models are only in the fastforks pack" in line
    line = nodes.licence_state()
    assert "installing this pack is the opt-in" in line
    assert "your responsibility" in line
    assert "1 models with non-commercial or GPL code (e.g. fake-nc-stereo) are not installed" in line
    assert "FASTFORKS_NONCOMMERCIAL" not in line


def test_commercial_pack_never_runs_nc_models(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """fastforks-commercial refuses an nc id before any download (a linked input skips validation); the fastforks
    pack's run allows non-commercial weights, and only while it runs."""
    import fastforks  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    nodes = pack.nodes
    monkeypatch.delenv(registry.NONCOMMERCIAL_ENV, raising=False)
    monkeypatch.setattr(pack.mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    monkeypatch.setattr(pack.mm, "free_memory", lambda *_: pytest.fail("got as far as freeing memory"), raising=False)
    monkeypatch.setattr(fastforks, "load", lambda *_a, **_k: pytest.fail("loaded"))
    seen: list[tuple[bool, bool]] = []

    def run(self: Any, **inputs: Any) -> tuple[Any, ...]:
        seen.append((registry.noncommercial_enabled(), nodes._COMMERCIAL_RUN.get()))
        if inputs.get("load"):
            nodes.load(inputs["load"], "auto", "auto")
        return (inputs,)

    monkeypatch.setattr(nodes.SemanticSegment, "run", run)
    full = pack.NODE_CLASS_MAPPINGS["FastforksSemanticSegment"]
    commercial = pack.commercial.NODE_CLASS_MAPPINGS["FastforksSemanticSegment"]
    assert full.FUNCTION == commercial.FUNCTION == "execute"
    with pytest.raises(fastforks.LicenceError) as info:
        commercial().execute(load="segformer-b2-clothes [non-commercial]")
    assert str(info.value) == f"segformer-b2-clothes {nodes.ONLY_FULL}."
    assert full().execute(model="m") == ({"model": "m"},)
    assert seen == [(False, True), (True, False)]
    assert not registry.noncommercial_enabled()  # only during the run; the environment is untouched
    assert not nodes._COMMERCIAL_RUN.get()
    assert registry.NONCOMMERCIAL_ENV not in os.environ


def test_example_workflows_match_the_nodes(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each Fastforks node in the example workflows exists, has one value per widget, a listed model and its links."""
    monkeypatch.setattr(pack.nodes, "upscale_files", list)
    prims = {"STRING", "INT", "FLOAT", "BOOLEAN", "COMBO"}
    files = sorted((PACK / "example_workflows").glob("*.json"))
    assert len(files) >= 14
    for f in files:
        for n in json.loads(f.read_text(encoding="utf-8"))["nodes"]:
            if not n["type"].startswith("Fastforks"):
                continue
            spec = pack.NODE_CLASS_MAPPINGS[n["type"]].INPUT_TYPES()
            ins = {**spec["required"], **spec.get("optional", {})}
            forced = {k for k, t in ins.items() if len(t) > 1 and t[1].get("forceInput")}
            widgets = [k for k, t in ins.items() if k not in forced and (isinstance(t[0], list) or t[0] in prims)]
            assert len(n["widgets_values"]) == len(widgets), (f.name, n["type"])
            values = dict(zip(widgets, n["widgets_values"], strict=True))
            if "model" in values:
                assert values["model"] in ins["model"][0], (f.name, values["model"])
            linked = {i["name"] for i in n["inputs"] if "widget" not in i}  # widget inputs: converted widgets
            assert linked <= set(ins) - set(widgets), (f.name, n["type"])
            assert {i["widget"]["name"] for i in n["inputs"] if "widget" in i} <= set(widgets), (f.name, n["type"])


def test_example_workflows_are_laid_out_cleanly() -> None:
    """No two nodes or groups overlap, every node is in exactly one group, and each workflow has one note."""
    sys.path.insert(0, str(PACK / "example_workflows"))
    try:
        import make_workflows  # noqa: PLC0415  # ty: ignore[unresolved-import] - the generator holds the checker
    finally:
        sys.path.pop(0)
    for f in sorted((PACK / "example_workflows").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        assert make_workflows.overlaps(data) == [], f.name
        assert any(n["type"] == "MarkdownNote" for n in data["nodes"]), f.name
        assert data["groups"], f.name


def test_commercial_example_workflows_list_only_commercial_models(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The publish step copies every example workflow but the ones it removes into fastforks-commercial: their models
    are all in that pack's dropdowns unless the publish step removes the workflow."""
    monkeypatch.setattr(pack.nodes, "upscale_files", list)
    readme = (PACK.parent / "comfyui-commercial" / "README.md").read_text(encoding="utf-8")
    removed = {f"{x}json" for x in re.findall(r"rm example_workflows/(\S+?\.)\* ", readme + " ")}
    removed |= {f"{x}json" for x in re.findall(r"example_workflows/([\w-]+?\.)\*", readme)}
    overrides = sorted((PACK / "example_workflows_commercial").glob("*.json"))
    assert "cp ../comfyui/example_workflows_commercial/*.json" in readme
    assert len(overrides) == 3
    rejected = set()
    names = {f.name for f in overrides}
    files = [f for f in sorted((PACK / "example_workflows").glob("*.json")) if f.name not in names]
    for f in [*files, *overrides]:
        for n in json.loads(f.read_text(encoding="utf-8"))["nodes"]:
            if not n["type"].startswith("Fastforks"):
                continue
            node = pack.commercial.NODE_CLASS_MAPPINGS.get(n["type"])
            ins = node.INPUT_TYPES() if node else {}
            model = ins.get("required", {}).get("model")
            if node is None:
                rejected.add(f.name)
            elif model:  # the model's position among the widgets (the converted-to-input ones are not widgets)
                widgets = [
                    k
                    for k, t in {**ins["required"], **ins.get("optional", {})}.items()
                    if not (len(t) > 1 and t[1].get("forceInput"))
                    and (isinstance(t[0], list) or t[0] in {"STRING", "INT", "FLOAT", "BOOLEAN", "COMBO"})
                ]
                if n["widgets_values"][widgets.index("model")] not in model[0]:
                    rejected.add(f.name)
    assert removed == {
        "background-02_video_matte.json",
        "geometry-3d-09_track_retrieve.json",
        "segmentation-05_clothes_mask.json",
        "video-04_clean_plate.json",
    }
    assert rejected <= removed, rejected


def test_pack_split(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fastforks pack lists every model (nc ones tagged), fastforks-commercial commercial ones; same classes."""
    nodes = pack.nodes
    monkeypatch.setattr(nodes, "upscale_files", list)
    full, commercial = pack.NODE_CLASS_MAPPINGS, pack.commercial.NODE_CLASS_MAPPINGS
    assert set(commercial) == set(full) - {
        "FastforksGaussians",
        "FastforksParse",
        "FastforksVideoMatte",
        "FastforksVerifyFaces",
        "FastforksVolumeInteractive",
    }  # only non-commercial models
    assert all(k.startswith("Fastforks") for k in full)
    assert set(pack.NODE_DISPLAY_NAME_MAPPINGS) == set(full)
    assert set(pack.commercial.NODE_DISPLAY_NAME_MAPPINGS) == set(commercial)
    for key, name in pack.commercial.NODE_DISPLAY_NAME_MAPPINGS.items():
        assert name.endswith((" (fastforks, commercial)", ", fastforks, commercial)")), name
        assert name != pack.NODE_DISPLAY_NAME_MAPPINGS[key]
    assert all(v.COMMERCIAL_ONLY for v in commercial.values())
    assert not any(v.COMMERCIAL_ONLY for v in full.values())
    assert pack.commercial.nodes is nodes  # one implementation

    def entries(node: type) -> list[str]:
        model = node.INPUT_TYPES()["required"].get("model")
        return model[0] if model else []

    def ids(node: type) -> list[str]:
        return [nodes.model_id(e) for e in entries(node)]

    for name, node in commercial.items():
        if node.TASK:
            assert ids(node), name
            assert all(nodes.commercial(m) for m in ids(node)), name
            assert not any(e.endswith("]") for e in entries(node)), name
            assert set(ids(node)) <= set(ids(full[name])), name
    for name, node in full.items():
        for e in entries(node):
            assert e.endswith(("[non-commercial]", "[licence unclear]")) != nodes.commercial(nodes.model_id(e)), e
        if any(e.endswith("]") for e in entries(node)):
            assert nodes.NC_NOTICE in node.DESCRIPTION, name
    assert nodes.NC_NOTICE not in commercial["FastforksStereo"].DESCRIPTION
    assert {"s2m2-l", "foundationstereo-vit-s"} <= set(ids(full["FastforksStereo"]))
    assert not {"s2m2-l", "foundationstereo-vit-s"} & set(ids(commercial["FastforksStereo"]))
    assert ids(full["FastforksParse"]) == ["segformer-b2-clothes", "segformer-b5-face-parsing"]
    assert full["FastforksFaceRestore"].INPUT_TYPES()["required"]["model"][1]["default"].startswith("codeformer")
    assert ids(commercial["FastforksFaceRestore"]) == ["gfpgan-v1.4"]
    monkeypatch.setattr(nodes, "upscale_files", lambda: ["file: x.pth"])  # your own files: both packs
    assert "file: x.pth" in ids(full["FastforksUpscale"])
    assert "file: x.pth" in ids(commercial["FastforksUpscale"])


def test_commercial_pack_steps_aside(pack: Any, tmp_path: Path) -> None:
    """With the fastforks pack next to it in custom_nodes, fastforks-commercial registers nothing; else it finds the
    implementation (imported, bundled or the clone's integrations/comfyui) or says what is missing."""
    find, impl = pack.commercial.full_pack, pack.commercial.implementation
    assert find(COMMERCIAL_PACK) is None  # integrations/ is not custom_nodes, though integrations/comfyui is there
    custom = tmp_path / "custom_nodes"
    here, other, ours, off = (custom / n for n in ("fastforks-commercial", "a-pack", "renamed", "z.disabled"))
    for d in (here, other, ours, off):
        d.mkdir(parents=True)
        (d / "nodes.py").write_text("")
    (other / "pyproject.toml").write_text('[project]\nname = "a-pack"\n')
    full_meta = (PACK / "pyproject.toml").read_text(encoding="utf-8")
    (off / "pyproject.toml").write_text(full_meta, encoding="utf-8")
    assert find(here) is None  # a disabled fastforks pack does not count
    (ours / "pyproject.toml").write_text(full_meta, encoding="utf-8")
    assert find(here) == ours
    # ComfyUI that skips the full pack (--disable-all-custom-nodes without it in --whitelist-custom-nodes) does not
    # load it, so fastforks-commercial must not step aside for it
    fake = types.SimpleNamespace(args=types.SimpleNamespace(disable_all_custom_nodes=True, whitelist_custom_nodes=[]))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "comfy", types.ModuleType("comfy"))
        mp.setitem(sys.modules, "comfy.cli_args", fake)
        assert find(here) is None
        fake.args.whitelist_custom_nodes = ["fastforks-commercial"]
        assert find(here) is None
        fake.args.whitelist_custom_nodes = ["renamed"]
        assert find(here) == ours
        fake.args.disable_all_custom_nodes = False
        fake.args.whitelist_custom_nodes = []
        assert find(here) == ours
    assert impl(here) is pack.nodes  # already imported: the one copy
    saved = sys.modules.pop("fastforks_comfyui")
    try:
        with pytest.raises(ImportError, match="has no nodes"):
            impl(tmp_path / "elsewhere" / "fastforks-commercial")
        assert "fastforks_comfyui" not in sys.modules
    finally:
        sys.modules["fastforks_comfyui"] = saved


def test_pack_metadata() -> None:
    """Both packs: registry metadata, their own requirements, no env-var or .bat instructions; the licence notice."""
    import tomllib  # noqa: PLC0415

    import build_dists  # noqa: PLC0415 - tools/

    meta = {d.name: tomllib.loads((d / "pyproject.toml").read_text(encoding="utf-8")) for d in (PACK, COMMERCIAL_PACK)}
    assert {d: m["project"]["name"] for d, m in meta.items()} == {
        "comfyui": "fastforks",
        "comfyui-commercial": "fastforks-commercial",
    }
    for d, m in meta.items():
        comfy = m["tool"]["comfy"]
        assert {"PublisherId", "DisplayName"} <= set(comfy), d
        assert comfy["DisplayName"].startswith("fastforks \N{EN DASH} fast vision models"), d
        assert m["project"]["license"] == {"file": "LICENSE"}, d  # Apache-2.0, a copy of the repository's LICENSE
        requirements = (PACK.parent / d / "requirements.txt").read_text(encoding="utf-8").splitlines()
        assert requirements == m["project"]["dependencies"], d
        assert m["project"]["description"].startswith("Fast vision nodes: "), d
        assert len(m["project"]["description"].encode()) <= 1000, d  # the registry refuses longer ones
    project = tomllib.loads((PACK.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    core, (mlx,) = project["version"], project["optional-dependencies"]["mlx"]
    assert "sys_platform == 'darwin'" in mlx  # Apple silicon only: the line installs nothing elsewhere
    # the packs call API of this version (`registry.allow_noncommercial`, `device="mlx"`): no older core satisfies;
    # MLX (the `mlx` backends, and what `auto` picks on a Mac) as fastforks-core's `mlx` extra asks for it
    deps = meta["comfyui"]["project"]["dependencies"]
    assert [deps[0], deps[-1]] == [f"fastforks-core[nc,timm,tokenizers,torchvision]>={core}", mlx]
    # the SfM node (pycolmap: wheels for Windows / Linux x86_64 and macOS arm64 only), the Volume node (nibabel) and
    # Scan codes (tapirscan)
    extra = deps[1:-1]
    assert [e.split(">=")[0] for e in extra] == ["pycolmap", "nibabel", "tapirscan"]
    assert all(sys_platform in extra[0] for sys_platform in ("win32", "linux", "darwin")), extra[0]
    assert meta["comfyui-commercial"]["project"]["dependencies"] == [
        f"fastforks-core[timm,tokenizers,torchvision]>={core}",
        *extra,
        mlx,
    ]
    # also not through fastforks-nc: no onnxruntime (the CPU package overwrites the onnxruntime-gpu of other packs) and
    # no transformers (an upgrade breaks the packs that run with an older one)
    extras = dict(project["optional-dependencies"])
    dists = tomllib.loads((PACK.parents[1] / "dists.toml").read_text(encoding="utf-8"))
    extras["nc"] = build_dists.library_requirements(dists["fastforks-nc"], extras)
    for m in meta.values():
        picked = m["project"]["dependencies"][0].split("[")[1].split("]")[0].split(",")
        assert not [r for e in picked for r in extras[e] if r.startswith(("onnx", "transformers"))]
    assert {m["project"]["version"] for m in meta.values()} == {core}
    assert meta["comfyui-commercial"]["tool"]["comfy"]["DisplayName"].endswith("(commercial use)")
    assert meta["comfyui-commercial"]["tool"]["comfy"]["includes"] == ["fastforks_comfyui", "example_workflows"]
    assert "your responsibility" in meta["comfyui"]["project"]["description"]
    assert "[non-commercial]" in meta["comfyui"]["project"]["description"]
    assert len({m["project"]["urls"]["Repository"] for m in meta.values()}) == 2  # the registry: one node per URL
    docs = Path(__file__).resolve().parents[1] / "docs" / "comfyui.md"
    for path in [docs, *PACK.glob("*.*"), *COMMERCIAL_PACK.glob("*.*")]:
        text = path.read_text(encoding="utf-8")
        assert "FASTFORKS_NONCOMMERCIAL=1" not in text, path
        assert "run_nvidia_gpu.bat" not in text, path


def test_readme_model_lists_match_the_registry(pack: Any) -> None:
    """Each pack's README lists its nodes and the models of their dropdowns (tools/gen_comfyui_readme.py)."""
    nodes = pack.nodes
    if nodes.not_installed():
        pytest.skip("the README lists are written with every model family installed")
    for commercial_only, folder in ((False, PACK), (True, COMMERCIAL_PACK)):
        text = (folder / "README.md").read_text(encoding="utf-8")
        block = text[text.index(nodes.README_START) : text.index(nodes.README_END) + len(nodes.README_END)]
        assert block == nodes.readme_models(commercial_only=commercial_only), (
            f"{folder / 'README.md'} is out of date: run tools/gen_comfyui_readme.py"
        )
    full = nodes.readme_models()
    commercial = nodes.readme_models(commercial_only=True)
    assert "`s2m2-l [non-commercial]`" in full
    assert "s2m2-l" not in commercial
    assert "[non-commercial]" not in commercial
    assert "Parse clothes / face" in full
    assert "Parse clothes / face" not in commercial
    for text in (full, commercial):  # only the model-free nodes say so; SfM lists both of its dropdowns
        assert [line for line in text.splitlines() if "no model" in line] == [
            "- **Warp by flow**: no model (it applies a flow field)",
            "- **Register point clouds**: no model (it matches geometric features and refines with ICP)",
            "- **Hand-eye calibration**: no model (it solves the transform from the poses)",
            "- **Bundle adjustment**: no model (it solves the problem with Levenberg-Marquardt)",
            "- **Volume post-processing**: no model (it cleans, measures and meshes a label file)",
            "- **Scan codes**: no model (it decodes barcodes and 2D codes with tapirscan)",
            "- **Calibrate camera from a chessboard**: no model (it finds the board corners and solves the camera)",
            "- **Filter blurry photos**: no model (it scores the photos with the variance of the Laplacian)",
            (
                "- **Prepare Gaussian splatting dataset**: no model "
                "(it undistorts the photos and writes the COLMAP and nerfstudio files)"
            ),
        ]
        assert "- **Structure from motion**, `matcher`:" in text
        assert "- **Structure from motion**, `retrieval`:" in text


def test_outputs_are_named_and_defaults_are_listed(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every output socket has a name (and a tooltip if any has one); each pack's default model is one it lists."""
    monkeypatch.setattr(pack.fp, "get_filename_list", lambda _: [], raising=False)  # Upscale's model files
    for commercial_only in (False, True):
        for key, node in pack.nodes.mappings(commercial_only=commercial_only)[0].items():
            assert len(node.RETURN_NAMES) == len(node.RETURN_TYPES), key
            assert len(getattr(node, "OUTPUT_TOOLTIPS", node.RETURN_TYPES)) == len(node.RETURN_TYPES), key
            inputs = node.INPUT_TYPES()["required"]
            for name, dropdown in node.dropdowns().items():
                want = (
                    dropdown.COMMERCIAL_DEFAULT if commercial_only and dropdown.COMMERCIAL_DEFAULT else dropdown.DEFAULT
                )
                assert want in dropdown.ids(), f"{key}.{name}: default {want} is not listed (set COMMERCIAL_DEFAULT)"
                if inputs[name][1]["default"] == inputs[name][0][0] == "none":  # an optional model, off by default
                    continue
                assert pack.nodes.model_id(inputs[name][1]["default"]) == want, (key, name)


def test_every_model_needs_only_what_the_packs_install(pack: Any) -> None:
    """Every entry of every dropdown runs right after the install."""
    names = {n for _, node, _ in pack.nodes._NODES for d in node.dropdowns().values() for n in d.ids()}
    known = pack.nodes.fastforks.list_models()
    needs = {name: set(pack.nodes.fastforks.model_card(name).extras) for name in names.intersection(known)}
    assert len(needs) > 100
    assert set().union(*needs.values()) <= {"nc", "timm", "tokenizers", "torchvision"}


def test_a_model_without_its_library_says_how_to_install_it(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A library that is missing or too old: the check before the run and the tooltip name the command."""
    from fastforks._core import registry  # noqa: PLC0415

    nodes = pack.nodes
    vision = sys.modules[pack.nodes.__package__ + ".nodes_vision"].VisionLanguage
    old = "tokenizers>=0.21, found 0.19.1"
    monkeypatch.setattr(registry, "_problem", lambda lib: old if lib == "tokenizers" else None)
    command = '`python_embeded\\python.exe -m pip install -U "fastforks-core[tokenizers]"`'
    why = str(vision.VALIDATE_INPUTS("florence-2-base"))
    assert why.startswith(f"florence-2-base needs {old}: ")
    assert command in why
    assert nodes.Detect.VALIDATE_INPUTS(nodes.Detect.DEFAULT) is True
    tip = nodes._model_input.__wrapped__(vision)[1]["tooltip"]
    assert "florence-2-base" in tip.split("Not runnable yet: ")[1]
    assert command in tip
    assert "Not runnable yet" not in nodes._model_input.__wrapped__(nodes.Depth)[1]["tooltip"]


def test_an_unused_detector_needs_no_library(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The detector of "Remove objects" runs only for a text prompt."""
    remove = pack.NODE_CLASS_MAPPINGS["FastforksRemoveObjects"]
    monkeypatch.setattr(pack.nodes, "library_error", lambda _: "why")
    assert remove.VALIDATE_INPUTS(detector="grounding-dino-tiny", text="person") == "why"
    assert remove.VALIDATE_INPUTS(detector="grounding-dino-tiny", text=" ") is True


def test_tagged_and_plain_values_validate(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A saved value validates in every dropdown with its licence tag, without it, or with another tag."""
    monkeypatch.setattr(pack.fp, "get_filename_list", lambda _: [], raising=False)
    nodes = pack.nodes
    monkeypatch.setattr(nodes, "library_error", lambda _: "")  # also without transformers installed
    for commercial_only in (False, True):
        for key, node in nodes.mappings(commercial_only=commercial_only)[0].items():
            for name, dropdown in node.dropdowns().items():
                entries = nodes.labels(dropdown.ids())
                e = next((x for x in entries if x.endswith("]")), entries[0])
                plain = nodes.model_id(e)
                for value in (e, plain, plain + " [licence unclear]", plain + " [non-commercial]"):
                    assert node.VALIDATE_INPUTS(**{name: value}) is True, (key, name, value)
                assert node.VALIDATE_INPUTS(**{name: "no-such-model"}) is not True, (key, name)


def test_docs_name_every_node(pack: Any) -> None:
    """docs/comfyui.md has a row per node under its display name; the commercial README names the nodes it lacks."""
    nodes = pack.nodes
    docs = (PACK.parents[1] / "docs" / "comfyui.md").read_text(encoding="utf-8")
    for _, _, title in nodes._NODES:
        assert f"\n| {nodes.plain_title(title)} |" in docs, title
    if nodes.not_installed():
        return
    readme = (COMMERCIAL_PACK / "README.md").read_text(encoding="utf-8")
    lacking = readme[readme.index("a node with no such model") :].split("is not in this pack")[0]
    titles, commercial = nodes.mappings()[1], nodes.mappings(commercial_only=True)[1]
    for key in set(titles) - set(commercial):
        name = titles[key].split(" (")[0]
        assert name in lacking, f"{name}: not named as missing in {COMMERCIAL_PACK / 'README.md'}"


def test_prompt_parsing(pack: Any) -> None:
    """Points, boxes and detection JSON as typed into STRING widgets."""
    c = pack.convert
    assert c.points("") == []
    assert c.points("10, 20; 30,40") == [[10.0, 20.0], [30.0, 40.0]]
    assert c.points("[[1, 2]]") == [[1.0, 2.0]]
    assert c.box(" 1,2,3,4 ") == [1.0, 2.0, 3.0, 4.0]
    assert c.box("") is None
    with pytest.raises(ValueError, match="points"):
        c.points("1,2,3")
    with pytest.raises(ValueError, match="box"):
        c.box("1,2,3")
    dets = json.dumps([[{"box": [0, 0, 5, 5], "class_name": "dog"}, {"box": [1, 1, 2, 2], "class_name": "person"}]])
    assert c.subject_boxes(dets, 3, "coco-keypoints-17") == [[1.0, 1.0, 2.0, 2.0]]
    assert c.subject_boxes(dets, 0, "ap10k-17") == [[0.0, 0.0, 5.0, 5.0]]  # the animal, not the person
    assert c.subject_boxes(dets, 0, "lapa-106") == [[0.0, 0.0, 5.0, 5.0], [1.0, 1.0, 2.0, 2.0]]  # face boxes: all
    cars = json.dumps([[{"box": [0, 0, 5, 5], "class_name": "car"}]])
    assert c.subject_boxes(cars, 0, "ap10k-17") == [[0.0, 0.0, 5.0, 5.0]]  # no animal: every box
    assert c.subject_boxes("", 0, "halpe-26") is None
    from fastforks.pose._api import SKELETONS  # noqa: PLC0415 - only this check needs the pose task

    assert set(c.SUBJECTS) <= set(SKELETONS)  # every named label set exists
    assert json.loads(c.to_json([{"a": torch.tensor([1.5])}])) == [{"a": [1.5]}]


def test_draw_pose(pack: Any) -> None:
    """Limbs above the threshold are drawn in colour, low-score keypoints are not drawn."""
    kp = torch.tensor([[[2.0, 2.0], [12.0, 2.0], [7.0, 12.0]]])
    out = pack.convert.draw_pose(
        kp, torch.tensor([[1.0, 1.0, 0.0]]), [(0, 1), (1, 2)], (16, 16), threshold=0.5, width=1
    )
    assert out.shape == (3, 16, 16)
    assert out[0, 2, 7] == 1  # limb 0 is red
    assert out[:, 12, 7].sum() == 0  # keypoint 2 scores 0


@pytest.mark.parametrize("label_set", ["coco-keypoints-17", "coco-wholebody-133", "halpe-26", "ap10k-17"])
def test_pose_style(pack: Any, monkeypatch: pytest.MonkeyPatch, label_set: str) -> None:
    """`openpose` (the default) is controlnet_aux's picture for models with the COCO body, `skeleton` ours; animals
    get ours either way. The keypoints JSON does not depend on it."""
    from fastforks._core import labels  # noqa: PLC0415
    from fastforks.compat import controlnet_aux  # noqa: PLC0415
    from fastforks.pose import PoseResult  # noqa: PLC0415

    nodes, names = pack.nodes, labels.label_set(label_set)
    k = len(names)
    r = PoseResult(
        boxes=torch.tensor([[0.0, 0.0, 160.0, 120.0]]),
        scores=torch.ones(1),
        keypoints=torch.rand(1, k, 2, generator=torch.manual_seed(0)) * torch.tensor([160.0, 120.0]),
        keypoint_scores=torch.linspace(1.0, 0.0, k)[None],
        keypoint_names=names,
        skeleton=((5, 6), (5, 7), (0, 16)),
        model="m",
        backend=None,
    )

    class Model:
        device = torch.device("cpu")
        needs_boxes = False

        def __call__(self, _x: torch.Tensor, *, boxes: Any) -> Any:
            assert boxes is None
            return r

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    kw = {"image": torch.rand(1, 120, 160, 3), "model": "m", "backend": "auto", "dtype": "auto"}
    kw |= {"keypoint_threshold": 0.3, "line_width": 2}
    (default, keypoints), (skeleton, same) = nodes.Pose().run(**kw), nodes.Pose().run(**kw, style="skeleton")
    assert keypoints == same
    ours = pack.convert.draw_pose(r.keypoints, r.keypoint_scores, r.skeleton, (120, 160), threshold=0.3, width=2)
    assert torch.equal(skeleton[0], ours.permute(1, 2, 0))
    if label_set == "ap10k-17":
        assert torch.equal(default, skeleton)
        return
    whole = k == 133
    xy, c = r.keypoints.numpy(), r.keypoint_scores.numpy()
    want = controlnet_aux._draw_pose(xy, c, (120, 160), body=True, hands=whole, face=whole, thr=0.3)
    assert torch.equal((default[0] * 255).round().byte(), torch.from_numpy(want.copy()))
    assert not torch.equal(default, skeleton)
    over = nodes.Pose().run(**kw, style="overlay")[0]
    drawn = skeleton.amax(-1) > 0
    assert torch.equal(over[drawn], skeleton[drawn])
    torch.testing.assert_close(over[~drawn], kw["image"][~drawn], atol=1 / 255, rtol=0)
    for node in (nodes.Pose, pack.NODE_CLASS_MAPPINGS["FastforksTrackPoses"]):
        optional = node.INPUT_TYPES()["optional"]
        assert list(optional)[-1] == "style"  # last: the widget values of saved workflows keep their places
        assert optional["style"][1]["default"] == "openpose"


def test_labels_and_unload_hook(pack: Any) -> None:
    """Non-commercial ids carry a tag the node strips; ComfyUI's unload also empties our cache, wrapped once."""
    nodes = pack.nodes
    nc = next(iter(pack.nodes.fastforks.list_models(commercial="no")))
    label = nodes.labels([nc])[0]
    assert label == nc + " [non-commercial]"
    assert nodes.model_id(label) == nc
    assert nodes.labels(["depth-anything-v2-s"]) == ["depth-anything-v2-s"]
    nodes.install_unload_hook()  # second install is a no-op
    nodes._cache["x"] = types.SimpleNamespace(release_graphs=lambda: pack.calls.append("graphs"))
    pack.calls.clear()
    pack.mm.unload_all_models()
    assert pack.calls == ["comfy", "graphs", "empty"]
    assert not nodes._cache
    assert set(pack.NODE_CLASS_MAPPINGS) == set(pack.NODE_DISPLAY_NAME_MAPPINGS)


def test_comfyui_making_room_frees_our_models(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """ComfyUI's free_memory, short after unloading its own models: our CUDA graphs go first, then our models (least
    recently used first), only on that device and only until enough is free."""
    nodes, mm = pack.nodes, pack.mm
    cuda, other = torch.device("cuda", 0), torch.device("cuda", 1)

    class Held:
        def __init__(self, device: torch.device, weights: int, graphs: int) -> None:
            self.device, self.weights, self.graphs = device, weights, graphs

        def release_graphs(self) -> None:
            self.graphs = 0

    monkeypatch.setattr(nodes, "_cache", nodes.OrderedDict())
    nodes._cache[("old",)] = Held(cuda, 3, 2)
    nodes._cache[("new",)] = Held(cuda, 3, 2)
    nodes._cache[("elsewhere",)] = Held(other, 3, 2)
    total = 20
    live = [weakref.ref(m) for m in nodes._cache.values()]

    def used(dev: torch.device, *, graphs: bool) -> int:
        return sum(m.weights + graphs * m.graphs for ref in live if (m := ref()) is not None and m.device == dev)

    # as ComfyUI: a graph's pool is PyTorch's cached memory, counted as free; the device itself does not have it
    monkeypatch.setattr(mm, "get_free_memory", lambda dev, **_: total - used(dev, graphs=False))
    monkeypatch.setattr(nodes, "_device_free", lambda dev: total - used(dev, graphs=True))
    monkeypatch.setattr(mm, "free_memory", lambda *_, **__: ["comfy"])
    nodes.install_unload_hook()  # wraps the stub just set

    assert mm.free_memory(9, cuda) == ["comfy"]  # 10 free on the device: nothing to do
    assert all(m.graphs == 2 for m in nodes._cache.values())
    mm.free_memory(13, cuda)  # ComfyUI sees 14 free, the device has 10: the graphs go, both models stay
    assert list(nodes._cache) == [("old",), ("new",), ("elsewhere",)]
    assert [m.graphs for m in nodes._cache.values()] == [0, 0, 2]  # the other device's graphs stay
    mm.free_memory(17, cuda)  # one model (3) more is enough: the least recently used goes
    assert list(nodes._cache) == [("new",), ("elsewhere",)]
    mm.free_memory(100, cuda)  # never enough: every model on that device goes, the other device's stays
    assert list(nodes._cache) == [("elsewhere",)]


def test_comfyui_unloads_all_models_after_graph_release_error(pack: Any) -> None:
    def fail() -> None:
        msg = "graph release failed"
        raise RuntimeError(msg)

    nodes = pack.nodes
    nodes._cache["first"] = SimpleNamespace(release_graphs=fail)
    nodes._cache["second"] = SimpleNamespace(release_graphs=lambda: pack.calls.append("graphs"))
    pack.calls.clear()
    nodes.unload_all()
    assert pack.calls == ["graphs", "empty"]
    assert not nodes._cache


def test_making_room_on_mps_frees_mlx_models(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """An MLX model's memory is the Apple GPU's: making room on MPS unloads it, whatever its `device`, and hands
    MLX's buffer cache back; `cuda` and `cuda:0` are one device."""
    nodes, mm = pack.nodes, pack.mm
    cleared: list[str] = []
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(clear_cache=lambda: cleared.append("mlx")))

    class Held:
        def __init__(self, device: str, backend: str) -> None:
            self.device, self.backend = torch.device(device), SimpleNamespace(device=backend)

        def release_graphs(self) -> None:
            pass

    routed, explicit, torch_mps = Held("mps", "mlx"), Held("cpu", "mlx"), Held("mps", "mps")
    on_cpu, on_cuda = Held("cpu", "cpu"), Held("cuda:0", "cuda")
    mps = torch.device("mps")
    assert [nodes._held_on(m, mps) for m in (routed, explicit, torch_mps, on_cpu, on_cuda)] == [True] * 3 + [False] * 2
    assert not nodes._held_on(explicit, torch.device("cpu"))
    assert nodes._held_on(on_cuda, torch.device("cuda"))
    assert not nodes._held_on(on_cuda, torch.device("cuda", 1))

    monkeypatch.setattr(nodes, "_cache", nodes.OrderedDict())
    nodes._cache |= {("routed",): routed, ("explicit",): explicit, ("cpu",): on_cpu}
    monkeypatch.setattr(mm, "get_free_memory", lambda *_, **__: 0)
    monkeypatch.setattr(nodes, "_device_free", lambda _dev: 0)
    monkeypatch.setattr(mm, "free_memory", lambda *_, **__: [])
    nodes.install_unload_hook()
    mm.free_memory(1e30, mps)
    assert list(nodes._cache) == [("cpu",)]
    assert cleared == ["mlx", "mlx"]
    nodes.unload_all()
    assert cleared == ["mlx"] * 3
    monkeypatch.delitem(sys.modules, "mlx.core")
    nodes.unload_all()  # without MLX loaded there is nothing to clear, and the pack does not import it
    assert "mlx.core" not in sys.modules


def test_load_keeps_models_while_memory_lasts(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A workflow cycling several nodes reloads none of them; only memory (or `_MAX_CACHED`) drops the oldest."""
    nodes, mm = pack.nodes, pack.mm
    loads: list[str] = []
    asked: list[float] = []
    cleared: list[str] = []
    released: list[str] = []

    def fake_load(mid: str, **kw: Any) -> Any:
        loads.append(mid)
        return types.SimpleNamespace(
            device=kw["device"], backend="portable", release_graphs=lambda: released.append(mid)
        )

    monkeypatch.setattr(nodes, "_cache", nodes.OrderedDict())
    monkeypatch.setitem(sys.modules, "mlx.core", SimpleNamespace(clear_cache=lambda: cleared.append("mlx")))
    monkeypatch.setattr(nodes.fastforks, "load", fake_load)
    monkeypatch.setattr(nodes, "_weights_bytes", lambda *_: 2**20)
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device("cpu"), raising=False)
    monkeypatch.setattr(mm, "free_memory", lambda need, *_, **__: asked.append(need) or [])
    ids = ["depth-anything-v2-s", "birefnet-lite", "sam2.1-hiera-small", "rife-4.26", "realesr-general-x4v3"]
    for _ in range(3):
        for mid in ids:
            nodes.load(mid, "auto", "auto")
    assert loads == ids  # each loaded once
    room = 3 * 2**29  # for the activations, also when the model is cached
    assert asked == [int(1.2 * 2**20) + room] * len(ids) + [room] * (2 * len(ids))
    assert not cleared
    assert not released
    monkeypatch.setattr(nodes, "_MAX_CACHED", 2)
    nodes.load("rtdetrv2-r18", "auto", "auto")
    assert [k[0] for k in nodes._cache] == ["realesr-general-x4v3", "rtdetrv2-r18"]  # oldest dropped first
    assert released == ids[:-1]
    assert cleared == ["mlx"] * (len(ids) - 1)


def test_edges_take_a_resolution_and_the_mlsd_thresholds(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    nodes, seen = pack.nodes, []

    def fake_load(mid: str, _backend: str, _dtype: str, options: Any = None) -> Any:
        seen.append((mid, options))
        return lambda _x: types.SimpleNamespace(edges=torch.zeros(8, 8))

    monkeypatch.setattr(nodes, "load", fake_load)
    monkeypatch.setattr(nodes, "each_result", lambda image, m, _n, fn: [fn(m(x), None) for x in image])
    kw = {"image": torch.zeros(1, 8, 8, 3), "backend": "auto", "dtype": "auto"}
    nodes.Edges().run(model="lineart", **kw)
    nodes.Edges().run(model="lineart", resolution=1024, **kw)
    nodes.Edges().run(model="mlsd", resolution=8, mlsd_length=20.0, **kw)
    assert seen == [
        ("lineart", {}),
        ("lineart", {"short_side": 1024}),
        ("mlsd", {"short_side": 64, "thr_v": 0.1, "thr_d": 20.0}),
    ]


def test_backend_dropdown_is_the_same_four_entries_everywhere(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """`auto` / `portable` / `kernels` / `mlx` on every platform; `mlx` is `device="mlx"`, old entries still load."""
    nodes, mm = pack.nodes, pack.mm
    assert nodes.BACKENDS == ["auto", "portable", "kernels", "mlx"]
    depth = nodes.Depth
    assert depth.INPUT_TYPES()["required"]["backend"][0] == nodes.BACKENDS
    for entry in (*nodes.BACKENDS, "mlx portable", None):  # "mlx portable": a workflow saved by an earlier version
        assert depth.VALIDATE_INPUTS(backend=entry) is True, entry
    assert depth.VALIDATE_INPUTS(backend="tensorrt") == (
        "backend must be one of auto, portable, kernels, mlx, got 'tensorrt'"
    )
    tips = depth.INPUT_TYPES()["required"]
    assert "mlx portable" not in tips["backend"][1]["tooltip"]
    assert "On a Mac, backend auto and mlx take the fastest validated one" in tips["dtype"][1]["tooltip"]

    asked: list[dict[str, Any]] = []

    def fake_load(_mid: str, **kw: Any) -> Any:
        asked.append(kw)
        return types.SimpleNamespace(device=kw["device"], backend="portable", release_graphs=lambda: None)

    mps = torch.device("mps")
    monkeypatch.setattr(nodes, "_cache", nodes.OrderedDict())
    monkeypatch.setattr(nodes.fastforks, "load", fake_load)
    monkeypatch.setattr(nodes, "_weights_bytes", lambda *_: 2**20)
    monkeypatch.setattr(mm, "get_torch_device", lambda: mps, raising=False)
    monkeypatch.setattr(mm, "free_memory", lambda *_, **__: [], raising=False)
    for entry in ("auto", "portable", "kernels", "mlx", "mlx portable"):
        nodes.load("depth-anything-v2-s", entry, "auto")
    assert asked == [
        {"mode": "auto", "device": mps, "dtype": None},
        {"mode": "portable", "device": mps, "dtype": None},
        {"mode": "kernels", "device": mps, "dtype": None},  # strict: the library never runs MLX for it
        {"mode": "auto", "device": "mlx", "dtype": None},
    ]  # "mlx portable" is the cached "mlx" model


@pytest.mark.parametrize(
    ("device", "mlx_has_kernels", "runs_on"),
    [("mps", True, "mlx"), ("mps", False, None), ("cuda", True, None), ("cpu", True, None)],
)
def test_kernels_backend_reaches_the_mlx_kernels_only_on_a_mac(
    pack: Any,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    mlx_has_kernels: bool,  # noqa: FBT001
    runs_on: str | None,
) -> None:
    """A `kernels` workflow saved on Linux or Windows runs on a Mac; every other device keeps the library's answer."""
    nodes, mm = pack.nodes, pack.mm
    asked: list[dict[str, Any]] = []

    def fake_load(_mid: str, **kw: Any) -> Any:
        asked.append(kw)
        if kw["device"] != "mlx":
            msg = "no kernels here"
            raise nodes.fastforks.BackendUnavailableError(msg)
        if not mlx_has_kernels:
            msg = "no MLX kernels"
            raise nodes.fastforks.BackendUnavailableError(msg)
        return types.SimpleNamespace(device="mlx", backend="kernels", release_graphs=lambda: None)

    monkeypatch.setattr(nodes, "_cache", nodes.OrderedDict())
    monkeypatch.setattr(nodes.fastforks, "load", fake_load)
    monkeypatch.setattr(nodes, "_weights_bytes", lambda *_: 2**20)
    monkeypatch.setattr(mm, "get_torch_device", lambda: torch.device(device), raising=False)
    monkeypatch.setattr(mm, "free_memory", lambda *_, **__: [], raising=False)
    if runs_on:
        assert nodes.load("depth-anything-v2-s", "kernels", "auto").device == runs_on
    else:
        with pytest.raises(Exception, match="no kernels here"):  # the first, actionable error, not the retry's
            nodes.load("depth-anything-v2-s", "kernels", "auto")
    assert [(k["mode"], str(k["device"])) for k in asked] == [("kernels", device)] + (
        [("kernels", "mlx")] if device == "mps" else []
    )
    if runs_on:  # a node whose dropdown has no `mlx` (the PyTorch pipelines) never gets the MLX model, cached or not

        class Pipeline:
            @classmethod
            def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
                return {"required": {"backend": (["auto", "portable", "kernels"], {})}}

        token = nodes._RUNNING.set(Pipeline)
        try:
            with pytest.raises(Exception, match="no kernels here"):
                nodes.load("depth-anything-v2-s", "kernels", "auto")
        finally:
            nodes._RUNNING.reset(token)


def test_cache_setup(pack: Any, tmp_path: Path) -> None:
    """Downloads go to models/fastforks; the normal cache and extra model folders are read in place."""
    first, extra, normal = tmp_path / "first", tmp_path / "extra", tmp_path / "normal"
    for d in (extra, normal):
        d.mkdir()
    pack.fp.paths["fastforks"] = [str(first), str(extra), str(tmp_path / "missing")]
    again = str(tmp_path / "extra" / ".." / "normal")  # the same folder spelled another way is read once
    environ = {
        "FASTFORKS_CACHE": str(normal),
        "FASTFORKS_READ_CACHES": os.pathsep.join([again, str(first)]),
        "FASTFORKS_WEIGHTS_PATH": str(normal),
    }
    assert pack.nodes.setup_cache(environ, platform="linux") == str(first)
    assert environ["FASTFORKS_CACHE"] == str(first)
    ours = str(Path(pack.fp.models_dir) / "fastforks")  # there once the pack kept its model inputs: read as well
    assert [d for d in environ["FASTFORKS_READ_CACHES"].split(os.pathsep) if d != ours] == [str(extra), str(normal)]
    assert pack.fp.paths["fastforks"][-1] == ours
    # weights put into the folders by hand are found, after the user's own search path
    assert environ["FASTFORKS_WEIGHTS_PATH"].split(os.pathsep) == [str(normal), *pack.fp.paths["fastforks"]]
    assert "FASTFORKS_MLX_PLAN_CACHE" not in environ  # macOS only


def test_cache_setup_reads_other_nodes_checkpoints(pack: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream checkpoints in models/upscale_models, facerestore_models and facedetection (registered, or the default
    folder before a face-restore pack registers it) are on the weights search path, after the fastforks folders."""
    up = tmp_path / "up"
    monkeypatch.setitem(pack.fp.paths, "fastforks", [str(tmp_path / "ff")])
    monkeypatch.setitem(pack.fp.paths, "upscale_models", [str(up)])
    monkeypatch.delitem(pack.fp.paths, "facerestore_models", raising=False)
    monkeypatch.delitem(pack.fp.paths, "facedetection", raising=False)
    monkeypatch.setattr(pack.fp, "models_dir", str(tmp_path / "models"))
    environ: dict[str, str] = {}
    pack.nodes.setup_cache(environ, platform="linux")
    assert environ["FASTFORKS_WEIGHTS_PATH"].split(os.pathsep) == [*pack.fp.paths["fastforks"], str(up)]
    for name in ("facerestore_models", "facedetection"):
        (tmp_path / "models" / name).mkdir(parents=True)
    environ = {}
    pack.nodes.setup_cache(environ, platform="linux")
    faces = [str(tmp_path / "models" / name) for name in ("facerestore_models", "facedetection")]
    assert environ["FASTFORKS_WEIGHTS_PATH"].split(os.pathsep)[-3:] == [str(up), *faces]


def test_mlx_plans_kept_on_macos(pack: Any, tmp_path: Path) -> None:
    """On macOS the MLX first-run plans go under models/fastforks unless the user set the variable (even to "")."""
    pack.fp.paths["fastforks"] = [str(tmp_path)]
    environ: dict[str, str] = {}
    pack.nodes.setup_cache(environ, platform="darwin")
    assert environ["FASTFORKS_MLX_PLAN_CACHE"] == str(tmp_path / "mlx-plans")
    off = {"FASTFORKS_MLX_PLAN_CACHE": ""}
    pack.nodes.setup_cache(off, platform="darwin")
    assert off["FASTFORKS_MLX_PLAN_CACHE"] == ""
    environ = {}
    pack.nodes.setup_cache(environ, platform="linux")
    assert "FASTFORKS_MLX_PLAN_CACHE" not in environ


def test_semantic_maps(pack: Any) -> None:
    """Class colours (VOC colormap), class names to ids, label map to colours."""
    c = pack.convert
    pal = c.palette(4)
    assert pal[0].tolist() == [0, 0, 0]
    assert (pal[1] * 255).round().tolist() == [128, 0, 0]
    assert (pal[2] * 255).round().tolist() == [0, 128, 0]
    assert c.class_ids(" Sky, wall", ("wall", "sky")) == [1, 0]
    assert c.class_ids("", ("wall",)) == []
    with pytest.raises(ValueError, match="unknown classes"):
        c.class_ids("cat", ("wall",))
    img = c.labels_image(torch.tensor([[0, 2]]), pal)
    assert img.shape == (3, 1, 2)
    assert img[:, 0, 1].tolist() == pal[2].tolist()
    seen = torch.stack(
        [c.class_presence(torch.tensor([[2, 0], [2, 2]]), 3), c.class_presence(torch.ones(2, 2, dtype=torch.long), 3)]
    )
    assert c.present_names(seen, ("wall", "sky", "tree")) == ["wall, tree", "sky"]
    with pytest.raises(ValueError, match="outside its 3 classes"):
        c.present_names(c.class_presence(torch.tensor([[1, 3]]), 3)[None], ("wall", "sky", "tree"))


def test_flow_image_and_warp(pack: Any) -> None:
    """No motion is white, the fastest rightward motion red; warping by a shift of +1 px reads the next column."""
    c = pack.convert
    flow = torch.zeros(2, 2, 3)
    flow[0, 0, 0] = 4.0
    img = c.flow_image(flow)
    assert img.shape == (3, 2, 3)
    assert img[:, 1, 1].tolist() == [1, 1, 1]
    assert img[0, 0, 0] == 1
    assert img[1, 0, 0] == pytest.approx(0, abs=1e-6)  # atan2 on Apple arm64 lands 1 ulp off the wheel stop
    assert c.flow_image(torch.full((2, 1, 1), float("nan"))).tolist() == [[[1.0]], [[1.0]], [[1.0]]]
    image = torch.arange(6.0).reshape(1, 2, 3, 1)
    shift = torch.zeros(1, 2, 3, 2)
    shift[..., 0] = 1
    out = c.warp(image, shift)
    assert out[0, :, :2, 0].tolist() == [[1, 2], [4, 5]]
    assert out[0, :, 2, 0].abs().max() < 0.6  # half outside: blended with the black border


def test_tracks(pack: Any) -> None:
    """Grid queries at cell centres; visible points are drawn in their colour, hidden ones are not."""
    c = pack.convert
    assert c.grid_points(2, (4, 8)) == [[2.0, 1.0], [6.0, 1.0], [2.0, 3.0], [6.0, 3.0]]
    tracks = torch.tensor([[[2.0, 2.0], [12.0, 12.0]], [[4.0, 2.0], [12.0, 12.0]]])
    visible = torch.tensor([[True, True], [True, False]])
    out = c.draw_tracks(torch.zeros(3, 16, 16), tracks, visible, 1, trail=4, width=1)
    assert out.shape == (3, 16, 16)
    assert out[:, 2, 4].tolist() == [1, 0, 0]  # point 0, red
    assert out[:, 12, 12].sum() == 0  # point 1 hidden in frame 1


def test_upscale_files(pack: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """models/upscale_models lists only files fastforks runs; the node output equals `restoration.load(path)`."""
    from fastforks import restoration  # noqa: PLC0415
    from fastforks.restoration.models.span.net import SPAN  # noqa: PLC0415

    torch.manual_seed(0)
    torch.save(SPAN(3, 3, feature_channels=8, upscale=2).state_dict(), tmp_path / "2x-span.pth")
    torch.save({"body.0.weight": torch.zeros(8, 3, 3, 3)}, tmp_path / "compact.pth")  # SRVGG-like: not runnable
    fp, mm, nodes = pack.fp, pack.mm, pack.nodes
    monkeypatch.setattr(fp, "get_filename_list", lambda _: sorted(p.name for p in tmp_path.iterdir()), raising=False)
    monkeypatch.setattr(fp, "get_full_path", lambda _, name: str(tmp_path / name), raising=False)
    monkeypatch.setattr(fp, "get_full_path_or_raise", lambda _, name: str(tmp_path / name), raising=False)
    utils = types.ModuleType("comfy.utils")
    utils.ProgressBar = lambda _: types.SimpleNamespace(update=lambda _: None)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    for name, value in {
        "get_torch_device": lambda: torch.device("cpu"), "intermediate_device": lambda: torch.device("cpu"),
        "free_memory": lambda *_: None, "throw_exception_if_processing_interrupted": lambda: None,
        "InterruptProcessingException": type("Interrupt", (Exception,), {}),
    }.items():  # fmt: skip
        monkeypatch.setattr(mm, name, value, raising=False)

    assert nodes.upscale_files() == ["file: 2x-span.pth"]
    assert nodes.model_id("file: 2x-span.pth") == "file: 2x-span.pth"
    inputs = nodes.Upscale.INPUT_TYPES()["required"]
    assert "file: 2x-span.pth" in inputs["model"][0]
    assert "realesrgan-x4plus" in inputs["model"][0]

    image = torch.rand(2, 16, 24, 3)
    (out,) = nodes.Upscale().run(image=image, model="file: 2x-span.pth", backend="portable", dtype="float32", tile=0)
    m = restoration.load(tmp_path / "2x-span.pth", mode="portable", device="cpu", dtype="float32")
    assert out.shape == (2, 32, 48, 3)
    for i in range(2):
        want = m(image[i].permute(2, 0, 1)).image.float().permute(1, 2, 0).clamp(0, 1)
        torch.testing.assert_close(out[i], want, rtol=0, atol=0)
    nodes._cache.clear()


def test_node_model_lists(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each node lists the ids of its families (cards only, nothing loads)."""
    nodes = pack.nodes
    monkeypatch.setattr(nodes, "upscale_files", list)

    def ids(node: type) -> set[str]:
        return {nodes.model_id(e) for e in node.INPUT_TYPES()["required"]["model"][0]}

    assert {"hat-x4", "hat-s-x4", "real-hat-gan-x4", "dat-x4", "dat-2-x4", "dat-light-x4"} <= ids(nodes.Upscale)
    assert not {"codeformer", "gfpgan-v1.4", "big-lama"} & ids(nodes.Upscale)  # aligned faces; inpainting (mask)
    assert ids(nodes.FaceRestore) == {"codeformer", "gfpgan-v1.4"}  # CodeFormer: not in fastforks-commercial
    assert "big-lama" in ids(nodes.Inpaint)
    assert not {"realesrgan-x4plus", "codeformer"} & ids(nodes.Inpaint)  # no mask
    # inputs the nodes do not have: a depth prompt, a first-frame mask (video matting), a reference (in-context)
    assert not {"prompt-depth-anything-s", "lingbot-depth", "omni-dc"} & ids(nodes.Depth)
    assert "matanyone" not in ids(nodes.RemoveBackground)
    assert ids(nodes.VideoMatte) == {"matanyone"}  # not in fastforks-commercial
    assert "vitmatte-s" in ids(nodes.RemoveBackground)  # trimap: an optional input of the node
    assert "insid3-vitl16" not in ids(nodes.Segment)
    assert ids(nodes.SegmentLike) == {"insid3-vitl16"}
    assert {"sam2.1-hiera-small", "clipseg", "sam3"} <= ids(nodes.Segment)  # points / boxes; text
    tagger = {"wd-vit-tagger-v3", "wd-convnext-tagger-v3", "wd-vit-large-tagger-v3", "wd-eva02-large-tagger-v3"}
    assert ids(nodes.Tag) == tagger
    assert ids(nodes.NsfwCheck) == {"falconsai-nsfw-vit", "freepik-nsfw-eva02-base"}
    assert ids(nodes.Parse) == {"segformer-b2-clothes", "segformer-b5-face-parsing"}  # not in fastforks-commercial
    assert "segnext-mscan-t-ade20k" in ids(nodes.SemanticSegment)
    assert "segformer-b2-clothes" in ids(nodes.SemanticSegment)
    clips = ids(nodes.VideoDepth)
    assert clips == {"video-depth-anything-s", "video-depth-anything-metric-s"}
    assert not clips & ids(nodes.Depth)  # video models run as a clip in Video depth, not frame by frame
    assert "depth-anything-v2-s" in ids(nodes.Depth)


def test_video_depth_scales_the_clip(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """One min / max for the whole clip (per-frame scaling would flicker); the model runs the frames as one video."""
    nodes = pack.nodes
    seen: list[tuple[int, ...]] = []

    class Clip:
        device = torch.device("cpu")

        def video(self, frames: torch.Tensor) -> types.SimpleNamespace:
            seen.append(tuple(frames.shape))
            inv = torch.stack([torch.full((4, 6), 1.0), torch.full((4, 6), 2.0), torch.full((4, 6), 3.0)])
            return types.SimpleNamespace(depth=None, inverse_depth=inv, kind="affine_invariant_inverse")

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Clip())
    out, raw = nodes.VideoDepth().run(frames=torch.rand(3, 4, 6, 3), model="m", backend="auto", dtype="auto")
    assert seen == [(3, 3, 4, 6)]
    assert [raw[t].mean().item() for t in range(3)] == [1.0, 2.0, 3.0]
    assert out.shape == (3, 4, 6, 3)
    assert [out[t].mean().item() for t in range(3)] == pytest.approx([0.0, 0.5, 1.0])


def test_inpaint_passes_each_image_its_mask(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Image i gets mask i as `[H, W]` on the model's device; one mask applies to every image."""
    nodes = pack.nodes
    seen: list[tuple[tuple[int, ...], float]] = []

    class Lama:
        device = torch.device("cpu")

        def __call__(self, image: torch.Tensor, *, mask: torch.Tensor) -> types.SimpleNamespace:
            seen.append((tuple(mask.shape), mask.sum().item()))
            return types.SimpleNamespace(image=image * (1 - mask))

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Lama())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])  # no comfy.utils progress bar
    image, mask = torch.rand(2, 4, 6, 3), torch.zeros(2, 4, 6)
    mask[0, :2], mask[1, :, :3] = 1, 1
    (out,) = nodes.Inpaint().run(image=image, mask=mask, model="m", backend="auto", dtype="auto")
    assert seen == [((4, 6), 12.0), ((4, 6), 12.0)]
    torch.testing.assert_close(out, image * (1 - mask[..., None]), rtol=0, atol=0)
    seen.clear()
    nodes.Inpaint().run(image=image, mask=mask[:1], model="m", backend="auto", dtype="auto")
    assert seen == [((4, 6), 12.0), ((4, 6), 12.0)]


def test_video_matte_reads_frames_one_at_a_time(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model gets frame 0's mask and reads `[3, H, W]` host frames one by one; RGBA = frames + alpha."""
    nodes = pack.nodes
    seen: list[Any] = []
    utils = types.SimpleNamespace(
        ProgressBar=lambda _n: types.SimpleNamespace(update=lambda k: seen.append(("bar", k)))
    )
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)

    class Matte:
        device = torch.device("cpu")

        def video(self, frames: Any, *, mask: torch.Tensor) -> types.SimpleNamespace:
            seen.append(("mask", tuple(mask.shape), mask.sum().item()))
            got = [frames[t] for t in range(len(frames))]
            seen.append(("frame", tuple(got[0].shape)))
            return types.SimpleNamespace(alpha=torch.stack([f.mean(0) for f in got]))

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Matte())
    frames, mask = torch.rand(3, 4, 6, 3), torch.zeros(2, 4, 6)
    mask[0, :2], mask[1] = 1, 1
    rgba, alpha = nodes.VideoMatte().run(frames=frames, mask=mask, model="m", backend="auto", dtype="auto")
    assert seen[0] == ("mask", (4, 6), 12.0)  # the first mask of a batch
    assert ("frame", (3, 4, 6)) in seen
    assert seen.count(("bar", 1)) == 3
    torch.testing.assert_close(alpha, frames.mean(-1), rtol=0, atol=0)
    assert rgba.shape == (3, 4, 6, 4)
    assert torch.equal(rgba[..., 3], alpha)


def test_segment_like_embeds_the_references_once(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The references are embedded once (a `[S, 3, H, W]` batch) and passed with `[S, H, W]` masks to every image."""
    nodes = pack.nodes
    calls: list[Any] = []

    class InContext:
        device = torch.device("cpu")

        def get_image_embeddings(self, x: torch.Tensor) -> str:
            calls.append(("embed", tuple(x.shape)))
            return "refs"

        def __call__(self, image: torch.Tensor, *, reference_images: str, reference_masks: torch.Tensor) -> Any:
            calls.append(("call", tuple(image.shape), reference_images, tuple(reference_masks.shape)))
            return types.SimpleNamespace(masks=image[0] > 0.5)

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: InContext())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])  # no comfy.utils progress bar
    image = torch.rand(3, 4, 6, 3)
    kw = {"model": "m", "backend": "auto", "dtype": "auto"}
    (out,) = nodes.SegmentLike().run(
        image=image, reference_image=torch.rand(2, 5, 7, 3), reference_mask=torch.ones(2, 5, 7), **kw
    )
    assert calls == [("embed", (2, 3, 5, 7))] + [("call", (3, 4, 6), "refs", (2, 5, 7))] * 3
    torch.testing.assert_close(out, (image[..., 0] > 0.5).float(), rtol=0, atol=0)
    calls.clear()  # one mask for a batch of references: every reference uses it
    nodes.SegmentLike().run(
        image=image[:1], reference_image=torch.rand(2, 5, 7, 3), reference_mask=torch.ones(5, 7), **kw
    )
    assert calls[1][3] == (2, 5, 7)


def test_wd_tags(pack: Any) -> None:
    """Ratings never; general and character tags each by their threshold, most likely first."""
    names = ("general", "sensitive", "questionable", "explicit", *[f"g{i}" for i in range(4, 8110)], "char_a", "char_b")
    probs = torch.zeros(len(names))
    probs[0], probs[4], probs[5], probs[8110], probs[8111] = 0.99, 0.4, 0.9, 0.8, 0.5
    assert pack.nodes.wd_tags(probs, names, 0.35, 0.75) == "g5, char_a, g4"
    assert pack.nodes.wd_tags(probs, names, 0.95, 0.95) == ""


def test_every_node_matches_the_library(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every node: a non-empty model list of cards whose required inputs it passes, `run` arguments = inputs, a name."""
    import inspect  # noqa: PLC0415

    import fastforks  # noqa: PLC0415

    nodes = pack.nodes
    monkeypatch.setattr(nodes, "upscale_files", list)
    for name, node in [*pack.NODE_CLASS_MAPPINGS.items(), *pack.commercial.NODE_CLASS_MAPPINGS.items()]:
        spec = node.INPUT_TYPES()
        assert name in pack.NODE_DISPLAY_NAME_MAPPINGS
        assert set(inspect.signature(node.run).parameters) - {"self"} == set(spec["required"]) | set(
            spec.get("optional", {})
        ), name
        if "model" in spec["required"]:
            labels = spec["required"]["model"][0]
            assert labels, f"{name}: no models listed"
            for label in labels:
                mid = nodes.model_id(label)
                fastforks.model_card(mid)
                assert node.runs(mid), f"{name} lists {mid}, which needs inputs the node does not pass"


def test_prompt_errors_name_the_input(pack: Any) -> None:
    """A mistyped points / box / detections value says which input is wrong and how to write it."""
    c = pack.convert
    for bad in ("abc", "1,x", "[[1, 2], [3]]", "[1, 2]", "[[1, 2],", '{"x": 1}', "nan,1", "1,inf"):
        with pytest.raises(ValueError, match=r"positive_points: write points as 'x,y; x,y'") as info:
            c.points(bad, "positive_points")
        assert "could not convert" not in str(info.value)
    assert c.points("1,2;") == [[1.0, 2.0]]  # a trailing separator is fine
    for bad in ("a,b,c,d", "1,2,3", "1,2,3,4,5", "[1,2,3,x]", "1,2,3,nan"):
        with pytest.raises(ValueError, match=r"box: write a box as 'x0,y0,x1,y1'"):
            c.box(bad)
    wrong = ("not json", "{}", "[]", "[[5]]", '[[{"class_name": "dog"}]]', '[["box"]]', '[[{"box": ["a", 1, 2, 3]}]]')
    for bad in wrong:
        with pytest.raises(ValueError, match="detections: connect the 'detections' output of a Detect node"):
            c.subject_boxes(bad, 0, "halpe-26")


def test_class_names_are_matched_helpfully(pack: Any) -> None:
    """Unknown class names: close matches, else the first few classes of the model (not all 150 of ADE20K)."""
    c = pack.convert
    names = [f"class{i}" for i in range(150)] + ["person", "dog"]
    with pytest.raises(ValueError, match=r"classes: unknown classes \['persn'\] .*did you mean person\?") as info:
        c.class_ids("Dog, persn", names)
    assert "class100" not in str(info.value)
    with pytest.raises(ValueError, match=r"e\.g\. class0, class1") as info:
        c.class_ids("zzzz", names)
    assert "class20" not in str(info.value)
    assert c.class_ids("DOG, person", names) == [151, 150]


def test_detect_classes(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty classes: the card's label set (open vocabulary); a closed model filters, ignoring case."""
    nodes = pack.nodes
    seen: list[Any] = []

    class Result:
        masks = None
        boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]])
        names = ("cat", "dog")

        def __getitem__(self, keep: torch.Tensor) -> Result:
            out = Result()
            out.boxes = self.boxes[keep]
            out.names = tuple(n for n, k in zip(self.names, keep.tolist(), strict=True) if k)
            return out

        def to_list(self) -> list[dict[str, Any]]:
            return [{"box": b, "class_name": n} for b, n in zip(self.boxes.tolist(), self.names, strict=True)]

    class Model:
        device = torch.device("cpu")
        class_names = ("cat", "dog")

        def __init__(self, *, open_vocabulary: bool) -> None:
            self.open_vocabulary = open_vocabulary

        def __call__(self, _x: torch.Tensor, **kwargs: Any) -> Result:
            seen.append(kwargs["text"])
            return Result()

    img = torch.rand(1, 6, 6, 3)

    def run(model: Model, classes: str) -> tuple[torch.Tensor, str]:
        monkeypatch.setattr(nodes, "load", lambda *_a, **_k: model)
        monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
        return nodes.Detect().run(
            image=img, model="m", backend="auto", dtype="auto", score_threshold=0.3, classes=classes
        )

    run(Model(open_vocabulary=True), "")
    run(Model(open_vocabulary=True), "face, hand")
    assert seen == [None, ["face", "hand"]]  # not [] (the library rejects an empty list)
    _, dets = run(Model(open_vocabulary=False), "DOG")
    assert [d["class_name"] for d in json.loads(dets)[0]] == ["dog"]
    with pytest.raises(ValueError, match=r"classes: unknown classes \['unicorn'\] .*e\.g\. cat, dog"):
        run(Model(open_vocabulary=False), "unicorn")


def test_segment_prompt_kinds(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Points or a box sent to a text-only model (CLIPSeg) are refused in the node's words."""
    nodes = pack.nodes
    kinds = {"clipseg": {"text"}, "sam2": {"points", "boxes"}}

    class Model:
        device = torch.device("cpu")

        def __init__(self, prompts: set[str]) -> None:
            self.prompts = prompts

    base: dict[str, Any] = {
        "image": torch.rand(1, 6, 6, 3), "backend": "auto", "dtype": "auto", "text": "",
        "positive_points": "", "negative_points": "", "box": "",
    }  # fmt: skip
    cases = (
        ("clipseg", {"positive_points": "1,1"}, "clipseg does not take points prompts (it takes text): clear"),
        ("clipseg", {"box": "0,0,4,4"}, "clipseg does not take box prompts (it takes text): clear box and write"),
        ("sam2", {"text": "a cat"}, "sam2 takes points / boxes, not text"),
        ("sam2", {}, "give positive_points, negative_points, box or"),
    )  # fmt: skip
    for mid, given, want in cases:
        monkeypatch.setattr(nodes, "load", lambda *_a, mid=mid, **_k: Model(kinds[mid]))
        with pytest.raises(ValueError, match=re.escape(want)):
            nodes.Segment().run(model=mid, **{**base, **given})
    with pytest.raises(ValueError, match="positive_points: write points as"):
        nodes.Segment().run(model="sam2", **{**base, "positive_points": "abc"})
    video = {"frames": base["image"], "model": "sam2", "backend": "auto", "dtype": "auto", "samurai": False}
    with pytest.raises(ValueError, match="negative_points: write points as"):
        nodes.VideoSegment().run(**video, positive_points="", negative_points="x", box="")


def test_video_segment_reads_frames_one_at_a_time(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model gets one `[3, H, W]` frame per read (not the clip on the GPU), with a progress step and a cancel check
    per frame."""
    nodes = pack.nodes
    steps: list[int] = []
    utils = types.SimpleNamespace(ProgressBar=lambda _n: types.SimpleNamespace(update=steps.append))
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    interrupt = type("Interrupt", (Exception,), {})
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "InterruptProcessingException", interrupt, raising=False)
    seen: list[tuple[int, ...]] = []

    class Model:
        device = torch.device("cpu")
        prompts = frozenset({"points", "boxes"})

        def video(self, frames: Any, **_kw: Any) -> Any:
            seen.extend(tuple(frames[t].shape) for t in range(len(frames)))  # stops at a cancel, as the prefetch
            return types.SimpleNamespace(masks=torch.zeros(len(frames), 4, 6, dtype=torch.bool))

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    run = {"model": "sam2", "backend": "auto", "dtype": "auto", "samurai": False, "negative_points": "", "box": ""}
    (out,) = nodes.VideoSegment().run(frames=torch.rand(5, 4, 6, 4), positive_points="1,1", **run)
    assert seen == [(3, 4, 6)] * 5
    assert steps == [1] * 5
    assert out.shape == (5, 4, 6)

    reads = iter(range(10))

    def cancel_on_third() -> None:
        if next(reads) == 2:
            raise interrupt

    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", cancel_on_third)
    seen.clear()
    with pytest.raises(interrupt):
        nodes.VideoSegment().run(frames=torch.rand(5, 4, 6, 3), positive_points="1,1", **run)
    assert len(seen) == 2


def test_video_segment_lists_the_models_that_track(pack: Any) -> None:
    """The node's list is every installed model whose runner has `video`; SAMURAI is SAM 2's alone."""
    nodes = pack.nodes
    import fastforks  # noqa: PLC0415 - after the pack
    from fastforks._core import registry  # noqa: PLC0415

    tracks = {
        c.family
        for c in map(fastforks.model_card, fastforks.list_models(task="promptable_segmentation"))
        if registry.import_model(c).RUNNERS["portable"].video
    }
    assert tracks == nodes._VIDEO_SEGMENT
    run = {"frames": torch.rand(2, 4, 6, 3), "backend": "auto", "dtype": "auto", "negative_points": "", "box": ""}
    with pytest.raises(ValueError, match="samurai works with the SAM 2 models"):
        nodes.VideoSegment().run(model="edgetam", positive_points="1,1", samurai=True, **run)


def test_segment_keeps_the_best_scored_candidate(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """One ambiguous point: the candidate mask with the highest predicted IoU, per image."""
    nodes = pack.nodes
    masks = torch.zeros(3, 4, 5, dtype=torch.bool)
    masks[1, :2] = True
    masks[2, 3] = True

    class Model:
        device = torch.device("cpu")
        prompts = frozenset({"points", "boxes"})

        def __call__(self, _x: torch.Tensor, **kwargs: Any) -> Any:
            assert kwargs["multimask_output"] is True
            return types.SimpleNamespace(masks=masks, iou_scores=torch.tensor([0.2, 0.9, 0.5]))

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])  # no comfy.utils progress bar
    (out,) = nodes.Segment().run(
        image=torch.rand(2, 4, 5, 3), model="sam2", backend="auto", dtype="auto", text="",
        positive_points="1,1", negative_points="", box="",
    )  # fmt: skip
    assert out.shape == (2, 4, 5)
    assert torch.equal(out, masks[1].float().expand(2, 4, 5))


def test_segment_box_exemplar_concept_result(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A box sent to a concept model (SAM 3) returns every matching instance: the node outputs their union."""
    nodes = pack.nodes

    class Concept:  # the fields of a ConceptSegmentationResult; no `iou_scores`
        masks = torch.zeros(2, 6, 6, dtype=torch.bool)
        boxes = torch.zeros(2, 4)

    Concept.masks[0, :2, :2] = True
    Concept.masks[1, 4:, 4:] = True

    class Model:
        device = torch.device("cpu")
        prompts = frozenset({"text", "boxes"})

        def __call__(self, _x: torch.Tensor, **kw: Any) -> Concept:
            assert "input_boxes" in kw
            return Concept()

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])  # no comfy.utils progress bar
    monkeypatch.setattr(nodes, "_out_device", lambda: torch.device("cpu"))
    (mask,) = nodes.Segment().run(
        image=torch.rand(1, 6, 6, 3), model="sam3", backend="auto", dtype="auto", text="",
        positive_points="", negative_points="", box="0,0,3,3",
    )  # fmt: skip
    assert mask.shape == (1, 6, 6)
    assert mask.sum() == 8


def test_stereo_size_mismatch(pack: Any) -> None:
    """A left / right pair of two sizes (or batches) says which, in pixels and counts."""
    stereo = pack.nodes.Stereo()
    kw: dict[str, Any] = {"model": "m", "backend": "auto", "dtype": "auto"}
    with pytest.raises(ValueError, match=r"left is 8x6 but right is 4x6 pixels: a rectified pair has one size"):
        stereo.run(left=torch.rand(1, 6, 8, 3), right=torch.rand(1, 6, 4, 3), **kw)
    with pytest.raises(ValueError, match="left has 2 images but right has 1"):
        stereo.run(left=torch.rand(2, 6, 8, 3), right=torch.rand(1, 6, 8, 3), **kw)


def test_memory_errors_become_out_of_memory(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """MPS / MLX allocation failures are plain RuntimeErrors: say what to do, as ComfyUI's OOM handling expects."""
    nodes = pack.nodes
    messages = ("Invalid buffer size: 21.00 GiB", "[metal::malloc] Attempting to allocate 9 GB", "MPS out of memory")
    for text in messages:
        out = nodes.memory_error(RuntimeError(text))
        assert isinstance(out, torch.OutOfMemoryError)
        assert "smaller batch_size" in str(out)
        assert text in str(out)
    assert nodes.memory_error(RuntimeError("shape mismatch")) is None
    assert nodes.memory_error(torch.OutOfMemoryError("CUDA out of memory")) is None
    mps = nodes.memory_error(torch.OutOfMemoryError("MPS backend out of memory (MPS allocated: 17 GB)"))
    assert mps is not None
    assert "try backend=mlx" in str(mps)
    assert "backend=mlx" not in str(nodes.memory_error(RuntimeError("[metal::malloc] 9 GB")))
    assert "backend=mlx" not in str(nodes.memory_error(RuntimeError("Insufficient Memory"), "mlx"))
    assert "backend=mlx" not in str(nodes.memory_error(RuntimeError("Insufficient Memory"), "mlx portable"))  # old

    def fail(message: str) -> Any:
        def raiser(*_a: Any, **_k: Any) -> None:
            raise RuntimeError(message)

        return raiser

    inputs: dict[str, Any] = {"image": torch.rand(1, 4, 4, 3), "model": "m", "backend": "auto", "dtype": "auto"}
    monkeypatch.setattr(nodes, "load", fail("Invalid buffer size: 99.00 GiB"))
    with pytest.raises(torch.OutOfMemoryError, match="use smaller images") as info:
        nodes.Depth().execute(**inputs, batch_size=1)
    assert isinstance(info.value.__cause__, RuntimeError)
    monkeypatch.setattr(nodes, "load", fail("other"))
    with pytest.raises(RuntimeError, match=r"^other$"):
        nodes.Depth().execute(**inputs, batch_size=1)


def test_weights_errors_say_what_to_do_in_comfyui(pack: Any) -> None:
    """Offline and gated-repo errors keep the library's text and add what to do in ComfyUI."""
    import fastforks  # noqa: PLC0415

    nodes = pack.nodes
    offline = fastforks.WeightsDownloadError(
        "m@1: w.safetensors not found, and offline mode (FASTFORKS_OFFLINE / HF_HUB_OFFLINE) forbids downloads."
    )
    with pytest.raises(fastforks.WeightsDownloadError) as info, nodes.node_errors():
        raise offline
    assert "models/fastforks" in str(info.value)
    assert "unset FASTFORKS_OFFLINE / HF_HUB_OFFLINE and restart ComfyUI" in str(info.value)
    assert str(info.value).startswith("m@1: w.safetensors not found")
    gated = fastforks.WeightsDownloadError("sam3@1: x is in the gated or private Hugging Face repo a/b (HTTP 403).")
    with (
        pytest.raises(fastforks.WeightsDownloadError, match=r"hf auth login` with ComfyUI's Python.*HF_TOKEN"),
        nodes.node_errors(),
    ):
        raise gated


def test_classify_names_its_output(pack: Any) -> None:
    """The text output is called `classes`, not STRING."""
    assert pack.nodes.Classify.RETURN_NAMES == ("classes",)


def test_model_tooltip_mentions_downloads_and_gating(pack: Any) -> None:
    """The model widget says weights download on first use and that some models are gated."""
    tip = pack.nodes.Segment.INPUT_TYPES()["required"]["model"][1]["tooltip"]
    assert "downloads the weights" in tip
    assert "gated on Hugging Face" in tip


def test_describe_backend(pack: Any) -> None:
    describe = pack.nodes.describe_backend
    b = SimpleNamespace(mode="kernels", device="mlx", dtype="float16", kernels=("dpt_mlx@e240761ea20e:mlx",))
    assert describe(b) == "mlx, float16, kernels dpt_mlx"
    # an MLX port without kernels reports `portable` (also when `auto` on MPS took it): no "MLX graph" stand-in
    assert (
        describe(SimpleNamespace(mode="portable", device="mlx", dtype="float16", kernels=()))
        == "mlx, float16, portable"
    )
    assert (
        describe(SimpleNamespace(mode="portable", device="mps", dtype="float32", kernels=()))
        == "mps, float32, portable"
    )


def test_model_inputs_are_kept_across_starts(pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    nodes = pack.nodes
    first = nodes._Inputs(str(tmp_path))
    inputs = first.of("sam2.1-hiera-small")
    assert inputs["image"] == "required"
    first.save()
    saved = json.loads((tmp_path / nodes._Inputs.NAME).read_text(encoding="utf-8"))
    assert saved == {"stamp": nodes._source_stamp(), "inputs": {"sam2.1-hiera-small": inputs}}

    def no_contract(mid: str) -> Any:
        raise AssertionError(mid)

    monkeypatch.setattr(nodes.fastforks, "model_card", no_contract)
    assert nodes._Inputs(str(tmp_path)).of("sam2.1-hiera-small") == inputs  # read from the file, not worked out
    monkeypatch.setattr(nodes, "_source_stamp", lambda: "changed sources")
    with pytest.raises(AssertionError, match=r"sam2\.1-hiera-small"):  # a stale file is not used
        nodes._Inputs(str(tmp_path)).of("sam2.1-hiera-small")


@pytest.mark.parametrize(
    "record", [[], {"stamp": "test", "inputs": None}, {"stamp": "test", "inputs": {"sam2.1-hiera-small": []}}]
)
def test_invalid_model_input_cache_is_rebuilt(
    pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, record: object
) -> None:
    nodes = pack.nodes
    monkeypatch.setattr(nodes, "_source_stamp", lambda: "test")
    path = tmp_path / nodes._Inputs.NAME
    path.write_text(json.dumps(record), encoding="utf-8")
    inputs = nodes._Inputs(str(tmp_path))
    spec = inputs.of("sam2.1-hiera-small")
    assert spec["image"] == "required"
    inputs.save()
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "stamp": "test",
        "inputs": {"sam2.1-hiera-small": spec},
    }


def test_face_restore_detects_aligns_and_pastes_back(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whole images: each detected face is restored as a 512 x 512 crop; `auto` keeps 512 x 512 images as crops."""
    nodes = pack.nodes
    crops: list[tuple[int, ...]] = []
    template = torch.tensor(_TEMPLATES["ffhq"][1])
    found = (template - 256) * 0.2 + torch.tensor([90.0, 70.0])

    class Detector:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor) -> types.SimpleNamespace:
            s = x.shape[-1] / 200  # the node scales a small image up for detection
            if not len(found):
                return types.SimpleNamespace(keypoints=torch.zeros(0, 5, 2))
            return types.SimpleNamespace(keypoints=torch.stack([found * s, found[:1].expand(5, 2) * s]))

    class Restorer:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor) -> types.SimpleNamespace:
            crops.append(tuple(x.shape))
            return types.SimpleNamespace(image=torch.ones_like(x))

    models = {nodes.FACE_DETECTOR: Detector()}
    options: list[Any] = []

    def fake_load(mid: str, _backend: str, _dtype: str, opts: Any = None) -> Any:
        options.append((mid, opts))
        return models.get(mid, Restorer())

    monkeypatch.setattr(nodes, "load", fake_load)
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    img = torch.zeros(2, 150, 200, 3)
    (out,) = nodes.FaceRestore().run(image=img, model="codeformer", backend="auto", dtype="auto")
    assert crops == [(3, 512, 512)] * 2  # one face per image: the second detection has no eye distance
    assert out.shape == img.shape
    assert out[:, 70, 90].min() > 0.9  # the restored (white) face is pasted at the landmarks
    assert out[:, 5, 5].max() < 0.01  # the rest of the image is unchanged
    crops.clear()
    nodes.FaceRestore().run(image=torch.zeros(1, 512, 512, 3), model="codeformer", backend="auto", dtype="auto")
    assert crops == [(3, 512, 512)]  # auto: a 512 x 512 image is an aligned crop, restored whole
    options.clear()
    one = torch.zeros(1, 512, 512, 3)
    nodes.FaceRestore().run(image=one, model="codeformer", backend="auto", dtype="auto", fidelity=0.8)
    nodes.FaceRestore().run(image=one, model="gfpgan-v1.4", backend="auto", dtype="auto", fidelity=0.8)
    assert options == [("codeformer", {"fidelity": 0.8}), ("gfpgan-v1.4", None)]  # GFPGAN has no fidelity
    assert "faces" in nodes.FaceRestore.INPUT_TYPES()["optional"]
    crops.clear()
    nodes.FaceRestore().run(image=img[:1], model="codeformer", backend="auto", dtype="auto", faces="aligned crops")
    assert crops == [(3, 150, 200)]  # the v0.3.0 entry still means aligned_crops: the whole image, no detection
    for faces in ("paste_back", "aligned crops", "detect and paste back"):  # new and v0.3.0 values validate
        assert nodes.FaceRestore.VALIDATE_INPUTS(faces=faces) is True
    assert "faces must be one of" in nodes.FaceRestore.VALIDATE_INPUTS(faces="sideways")
    found = found[:0]  # no face: the image comes back unchanged
    gray = torch.rand(1, 150, 200, 1)
    (out,) = nodes.FaceRestore().run(image=gray, model="codeformer", backend="auto", dtype="auto")
    assert out.shape == (1, 150, 200, 3)
    torch.testing.assert_close(out, gray.expand(-1, -1, -1, 3))


@pytest.mark.parametrize("pack_dir", [PACK, COMMERCIAL_PACK], ids=lambda p: p.name)
def test_pack_ships_the_repository_licence(pack_dir: Path) -> None:
    """Each pack folder is published on its own (`comfy node publish`), so it carries a copy of the LICENSE."""
    assert (pack_dir / "LICENSE").read_bytes() == (PACK.parents[1] / "LICENSE").read_bytes()
    assert 'license = { file = "LICENSE" }' in (pack_dir / "pyproject.toml").read_text(encoding="utf-8")


def test_classifier_nodes_read_results_after_the_loop(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Classify, Tag and NsfwCheck give the same text with `batch_size` 1 and 2 (results read after the loop)."""
    nodes = pack.nodes
    names = ("normal", "nsfw", "cat")

    class Result(SimpleNamespace):
        def top(self, k: int) -> Any:
            p, i = self.probs.topk(k, dim=-1)
            pairs = zip(i.reshape(-1, k).tolist(), p.reshape(-1, k).tolist(), strict=True)
            rows = [[(names[c], v) for c, v in zip(ci, pi, strict=True)] for ci, pi in pairs]
            return rows if self.probs.ndim > 1 else rows[0]

    class Model:
        device = torch.device("cpu")
        class_names = names

        def __call__(self, x: torch.Tensor) -> Any:
            mean = x.mean(dim=(-3, -2, -1), keepdim=False)
            return Result(probs=torch.stack([1 - mean, mean, mean / 2], dim=-1))

    monkeypatch.setattr(nodes, "load", lambda *_a, **_k: Model())
    monkeypatch.setattr(nodes, "each", lambda n, fn: [fn(i) for i in range(n)])
    monkeypatch.setattr(nodes, "_WD_GENERAL", 1)
    monkeypatch.setattr(nodes, "_WD_CHARACTERS", 2)
    image = torch.stack([torch.full((2, 2, 3), v) for v in (0.2, 0.9, 0.6)])
    kw = {"image": image, "model": "m", "backend": "auto", "dtype": "auto"}
    for b in (1, 2):
        assert nodes.Classify().run(**kw, top_k=1, batch_size=b) == ("normal: 0.8000\n\nnsfw: 0.9000\n\nnsfw: 0.6000",)
        tags = nodes.Tag().run(**kw, general_threshold=0.5, character_threshold=0.4, batch_size=b)
        assert tags == ("\nnsfw, cat\nnsfw",)
        label, score = nodes.NsfwCheck().run(**kw, batch_size=b)
        assert label == "normal\nnsfw\nnsfw"
        assert score == pytest.approx(0.9)


def test_downloads_show_a_progress_bar_and_stop_on_cancel(
    pack: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A file a node downloads gets a ComfyUI progress bar in MB, ending full; a cancel stops the download and caches
    nothing."""
    import hashlib  # noqa: PLC0415 - this test only

    from fastforks._core import files  # noqa: PLC0415 - the pack's own import

    for var in ("FASTFORKS_OFFLINE", "HF_HUB_OFFLINE"):  # the test serves its own file: allow the (stubbed) download
        monkeypatch.delenv(var, raising=False)
    nodes = pack.nodes
    bars: list[Any] = []

    class Bar:
        def __init__(self, total: int) -> None:
            self.total, self.values = total, []
            bars.append(self)

        def update_absolute(self, value: int) -> None:
            self.values.append(value)

    utils = types.SimpleNamespace(ProgressBar=Bar)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    monkeypatch.setattr(sys.modules["comfy"], "utils", utils, raising=False)
    monkeypatch.setattr(files, "_CHUNK", 1 << 20)
    monkeypatch.setattr(files, "_PROGRESS_REPORT_S", 0.0)
    payload = b"w" * (3 << 20)
    src = tmp_path / "w.bin"
    src.write_bytes(payload)
    spec = files.FileSpec("w.bin", hashlib.sha256(payload).hexdigest(), len(payload), src.as_uri())
    with nodes.download_bars():
        files.locate(spec, group="fam", env_var="FF_TEST_PATH")
    assert [(b.total, b.values) for b in bars] == [(3, [1, 2, 3, 3])]

    interrupt = type("Interrupt", (Exception,), {})
    mm = sys.modules["comfy.model_management"]
    monkeypatch.setattr(mm, "throw_exception_if_processing_interrupted", lambda: (_ for _ in ()).throw(interrupt()))
    other = payload + b"!"
    src.write_bytes(other)
    spec = files.FileSpec("w.bin", hashlib.sha256(other).hexdigest(), len(other), src.as_uri())
    with pytest.raises(interrupt), nodes.download_bars():
        files.locate(spec, group="fam", env_var="FF_TEST_PATH")
    assert not files.blob_path(spec.sha256).exists()


# The models no node lists, each with the reason (all others must be in some dropdown).
NOT_IN_A_NODE = {
    **dict.fromkeys(
        (
            "depthsplat-small-dl3dv",
            "depthsplat-small-re10k",
            "mvsplat-re10k",
            "resplat-base-re10k",
            "resplat-small-dl3dv",
        ),
        "feed-forward splatting: needs known cameras and a depth range, the scene nodes take only images",
    ),
    **dict.fromkeys(
        ("mvsanywhere", "patchmatchnet"),
        "multi-view stereo: needs known cameras and a depth range, the scene nodes take only images",
    ),
}


def test_every_model_is_in_a_node_dropdown_or_excluded(pack: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every `list_models()` name is selectable in a node of the full pack, or listed in NOT_IN_A_NODE with a reason."""
    monkeypatch.setattr(pack.nodes, "upscale_files", list)
    listed: set[str] = set()
    for key, node in pack.NODE_CLASS_MAPPINGS.items():
        if key.startswith("Fastforks"):
            for part in node.INPUT_TYPES().values():
                for spec in part.values():
                    if isinstance(spec[0], list):
                        listed |= {pack.nodes.model_id(v) for v in spec[0] if isinstance(v, str)}
    names = set(pack.nodes.fastforks.list_models())
    assert sorted(names - listed - NOT_IN_A_NODE.keys()) == []
    assert sorted(NOT_IN_A_NODE.keys() & listed) == []  # stale entries
    assert sorted(NOT_IN_A_NODE.keys() - names) == []


def test_every_example_workflow_has_a_thumbnail() -> None:
    """ComfyUI's template browser shows `<name>.jpg` next to `<name>.json`: 512 px wide, under 60 KB."""

    for f in sorted((PACK / "example_workflows").glob("*.json")):
        jpg = f.with_suffix(".jpg")
        assert jpg.exists(), f"{jpg.name} is missing: run tools/comfyui_run_workflows.py run --thumbs"
        assert jpg.stat().st_size < 60_000, jpg.name
        with Image.open(jpg) as im:
            assert im.size[0] == 512, jpg.name


def _workflow_runner() -> Any:
    spec = importlib.util.spec_from_file_location("comfyui_run", PACK.parents[1] / "tools/comfyui_run_workflows.py")
    assert spec is not None
    assert spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_a_workflow_with_a_refused_output_is_not_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """ComfyUI runs the valid outputs of a prompt and only names the invalid node in the `/prompt` answer."""
    tool = _workflow_runner()
    bad = {"message": "Value 12.0 bigger than max of 10.0", "details": "sigma"}
    errors: dict[str, Any] = {"4": {"class_type": "ImageBlur", "errors": [bad]}}
    monkeypatch.setattr(tool, "_get", lambda _url: {"p": {"status": {"status_str": "success"}, "outputs": {}}})
    monkeypatch.setattr(tool, "_post", lambda _url, _data: {"prompt_id": "p", "node_errors": errors})
    row = tool.run_one(8188, {}, 5)
    assert row["status"] == "partial"
    assert "ImageBlur (4)" in row["error"]
    errors.clear()
    assert tool.run_one(8188, {}, 5)["status"] == "ok"


def test_staging_refuses_a_folder_with_links(tmp_path: Path) -> None:
    """`stage` writes its inputs by name: through a link it would overwrite the linked file (a dataset, once)."""
    tool = _workflow_runner()
    (data := tmp_path / "ct.nii.gz").write_text("mine", encoding="utf-8")
    (folder := tmp_path / "input").mkdir()
    (folder / "ct.nii.gz").symlink_to(data)
    with pytest.raises(SystemExit, match="contains links"):
        tool.stage(folder, tmp_path)
    assert data.read_text(encoding="utf-8") == "mine"
