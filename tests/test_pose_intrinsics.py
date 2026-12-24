"""The `intrinsics=` camera of the 3D pose models (SAM 3D Body, GEM-X, NLF): checks, plumbing and the camera arithmetic.

Weight-free except the `model` tests, which run the real models with a known camera.
"""

from __future__ import annotations

import contextlib
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks import InputError
from fastforks._core.arrays import HOST
from fastforks.pose import _api
from fastforks.pose.models.gemx import host as gemx_host
from fastforks.pose.models.gemx import model as gemx_model
from fastforks.pose.models.nlf import host as nlf_host
from fastforks.pose.models.nlf import model as nlf_model
from fastforks.pose.models.sam3dbody import body, pipeline
from fastforks.pose.models.sam3dbody import host as sam_host
from fastforks.pose.models.sam3dbody import model as sam_model

K = ((700.0, 3.0, 300.0), (0.0, 650.0, 200.0), (0.0, 0.0, 1.0))  # fx != fy, skew, off-centre


def _model(*, takes: bool = True, device: object = None) -> SimpleNamespace:
    return SimpleNamespace(
        _runner=SimpleNamespace(takes_intrinsics=takes),
        _device=torch.device("cpu") if device is None else device,
        variant=SimpleNamespace(ref="m@1"),
    )


def _cams(k: object, n: int, **kw: object) -> torch.Tensor | np.ndarray | None:
    return _api.PoseModel._intrinsics(_model(**kw), k, n)


def test_intrinsics_shapes():
    assert _cams(None, 2) is None
    one = _cams(K, 2)
    assert one.shape == (2, 3, 3)
    assert one.dtype == torch.float32
    assert torch.equal(one[1], torch.tensor(K))
    each = np.stack((np.array(K, np.float32), np.array(K, np.float32) * [[2], [2], [1]]))
    assert torch.equal(_cams(each, 2), torch.from_numpy(each))
    host = _cams(torch.tensor(K), 3, device=HOST)
    assert isinstance(host, np.ndarray)
    assert host.shape == (3, 3, 3)
    assert host.flags.writeable


def test_intrinsics_are_copied():
    given = torch.tensor(K)
    got = _cams(given, 1)
    given[0, 0] = 1.0
    assert got[0, 0, 0] == K[0][0]


@pytest.mark.parametrize(
    ("k", "n", "match"),
    [
        (np.eye(4), 1, "shape"),
        (np.stack([np.eye(3)] * 3), 2, "expected 1 or 2"),
        (((0.0, 0.0, 1.0), (0.0, 5.0, 1.0), (0.0, 0.0, 1.0)), 1, "intrinsics"),
        (((5.0, 0.0, 1.0), (0.0, -5.0, 1.0), (0.0, 0.0, 1.0)), 1, "intrinsics"),
        (((5.0, 0.0, 1.0), (0.0, 5.0, 1.0), (0.0, 1.0, 1.0)), 1, "intrinsics"),
        (((np.nan, 0.0, 1.0), (0.0, 5.0, 1.0), (0.0, 0.0, 1.0)), 1, "intrinsics"),
        ("camera", 1, "intrinsics"),
    ],
)
@pytest.mark.parametrize("device", [None, HOST], ids=["torch", "host"])
def test_invalid_intrinsics_raise(k, n, match, device):
    with pytest.raises(InputError, match=match):
        _cams(k, n, device=device)


def test_a_model_without_a_camera_input_refuses_intrinsics():
    with pytest.raises(InputError, match="does not use camera intrinsics"):
        _cams(K, 1, takes=False)


def test_raw_passes_intrinsics_only_when_given():
    seen = []
    model = SimpleNamespace(
        _runner=lambda *_, **kw: seen.append(kw) or {}, _session=lambda **_: contextlib.nullcontext()
    )
    boxes = torch.tensor([[1.0, 2.0, 5.0, 6.0]])
    _api.PoseModel._raw(model, torch.zeros(1, 3, 8, 8), boxes)
    k = torch.tensor(K)
    _api.PoseModel._raw(model, torch.zeros(1, 3, 8, 8), boxes, intrinsics=k)
    assert seen[0] == {}
    assert seen[1]["intrinsics"] is k


def test_which_runners_take_intrinsics():
    for runners in (sam_model.RUNNERS, gemx_model.RUNNERS, nlf_model.RUNNERS):
        assert all(r.takes_intrinsics for r in runners.values())


@pytest.mark.mlx
def test_the_mlx_runners_take_intrinsics():
    pytest.importorskip("mlx.core")
    from fastforks.pose.models.gemx import mlx as gemx_mlx  # noqa: PLC0415 - needs MLX
    from fastforks.pose.models.nlf import mlx as nlf_mlx  # noqa: PLC0415
    from fastforks.pose.models.sam3dbody import mlx as sam_mlx  # noqa: PLC0415

    runners = (*sam_mlx.RUNNERS.values(), *gemx_mlx.RUNNERS.values(), *nlf_mlx.RUNNERS.values())
    assert all(r.takes_intrinsics for r in runners)


def _points(n: int = 40) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    xy = torch.rand(2, n, 2, generator=g) * 2 - 1
    return torch.cat((xy, torch.rand(2, n, 1, generator=g) * 5 + 2), -1)


def test_sam3dbody_default_pixels_are_unchanged():
    points, width, height = _points(), 640, 427
    focal = float(np.hypot(height, width))
    k = torch.tensor(((focal, 0.0, width / 2), (0.0, focal, height / 2), (0.0, 0.0, 1.0)))
    before = points[..., :2] * focal + points[..., 2:] * points.new_tensor((width / 2, height / 2))
    assert torch.equal(pipeline.pixels(points, k), before / points[..., 2:])
    assert torch.equal(pipeline.mirrored_camera(k, width), k)  # the default camera is its own mirror image


def test_sam3dbody_pixels_follow_the_camera():
    points, k = _points(), torch.tensor(K)
    want = points @ k.T
    torch.testing.assert_close(pipeline.pixels(points, k), want[..., :2] / want[..., 2:], rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(sam_host.pixels(points.numpy(), k.numpy()), pipeline.pixels(points, k), rtol=1e-6)


def test_sam3dbody_mirrored_camera_sees_the_mirrored_scene():
    points, k, width = _points(), torch.tensor(K), 640
    flipped = pipeline.mirrored_camera(k, width)
    mirror = points * points.new_tensor((-1.0, 1.0, 1.0))  # x -> -x in the camera: the mirrored image
    got = pipeline.pixels(mirror, flipped)
    want = pipeline.pixels(points, k)
    torch.testing.assert_close(got[..., 0], width - want[..., 0], rtol=0, atol=1e-3)
    torch.testing.assert_close(got[..., 1], want[..., 1], rtol=0, atol=0)
    np.testing.assert_array_equal(sam_host.mirrored_camera(k.numpy(), width), flipped.numpy())


def test_sam3dbody_projection_uses_the_camera():
    """`body.project` (and the NumPy one): depth from fx, translation from the principal point, pixels through K."""
    g = torch.Generator().manual_seed(1)
    keypoints = torch.rand(2, 5, 3, generator=g) - 0.5
    camera = torch.tensor(((-0.8, 0.1, -0.05), (-1.1, -0.2, 0.3)))
    centre, size = torch.tensor(((310.0, 180.0), (120.0, 260.0))), torch.tensor((300.0, 150.0))
    affine = torch.eye(3)[:2].expand(2, 2, 3)

    def run(k: torch.Tensor) -> dict[str, torch.Tensor]:
        return body.project(keypoints, camera, k.expand(2, 3, 3), centre, size, affine, factor=1.0, crop=512)

    k = torch.tensor(K)
    out = run(k)
    assert torch.equal(out["focal"], k[0, 0].expand(2))
    twice = run(k * torch.tensor(((2.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))))
    torch.testing.assert_close(twice["translation"][:, 2], 2 * out["translation"][:, 2])
    torch.testing.assert_close(twice["translation"][:, :2], out["translation"][:, :2])
    points = keypoints + out["translation"][:, None]
    want = points @ k.T
    torch.testing.assert_close(out["keypoints_2d"], want[..., :2] / want[..., 2:], rtol=1e-5, atol=1e-3)
    torch.testing.assert_close(pipeline.pixels(points, k), out["keypoints_2d"], rtol=1e-5, atol=1e-3)
    n = {name: v.numpy() for name, v in out.items()}
    got = sam_host.project(
        keypoints.numpy(),
        camera.numpy(),
        np.broadcast_to(k.numpy(), (2, 3, 3)),
        centre.numpy(),
        size.numpy(),
        affine.numpy(),
        factor=1.0,
        crop=512,
    )
    for name, v in n.items():
        np.testing.assert_allclose(got[name], v, rtol=1e-5, atol=1e-4, err_msg=name)


def test_gemx_cameras():
    default = gemx_host.cameras(640, 480, 2)
    want = np.array(((640.0, 0.0, 320.0), (0.0, 640.0, 240.0), (0.0, 0.0, 1.0)), np.float32)
    np.testing.assert_array_equal(default, [want, want])
    given = gemx_host.cameras(640, 480, 3, np.array(K, np.float32))
    np.testing.assert_array_equal(given, np.broadcast_to(np.array(K, np.float32), (3, 3, 3)))
    given[0, 0, 0] = 1  # its own memory
    assert given[1, 0, 0] == K[0][0]


def test_gemx_people_follow_the_camera():
    squares = np.array([[310.5, 200.25, 420.0], [-12.0, 700.0, 33.5]], np.float32)
    camera = np.array([[0.9, 0.1, -0.2], [0.25, -1.5, 0.75]], np.float32)
    k = gemx_host.cameras(640, 480, 2, np.array(K, np.float32))
    wide = k * np.array(((2.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)), np.float32)
    t, t2 = gemx_host.translation(camera, squares, k), gemx_host.translation(camera, squares, wide)
    np.testing.assert_allclose(t2[:, 2], 2 * t[:, 2], rtol=1e-6)
    np.testing.assert_array_equal(t2[:, :2], t[:, :2])
    np.testing.assert_allclose(gemx_host.cliff_features(squares, wide), gemx_host.cliff_features(squares, k) / 2)
    joints = np.random.default_rng(0).uniform(-0.5, 0.5, (2, gemx_host.JOINTS, 3)).astype(np.float32)
    seen = gemx_host.people(joints, t, k)
    np.testing.assert_array_equal(seen["focal"], [K[0][0]] * 2)
    want = (joints + t[:, None]) @ np.array(K, np.float32).T
    np.testing.assert_allclose(seen["keypoints"], want[..., :2] / want[..., 2:], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("camera", [None, K], ids=["default", "given"])
def test_nlf_places_people_in_the_camera(camera):
    """What a perfect network would read from the crops of known people puts them back where they are."""
    k = nlf_host.default_intrinsics(640, 480) if camera is None else np.array(camera, np.float32)
    people = np.array(((-0.8, 0.1, 4.0), (0.6, -0.2, 7.0)))
    joints = people[:, None] + np.random.default_rng(0).uniform(-0.6, 0.6, (2, nlf_host.POINTS, 3))
    seen = joints @ k.T
    seen = seen[..., :2] / seen[..., 2:]
    boxes = np.concatenate((seen.min(1) - 20, seen.max(1) + 20), 1)
    crops = nlf_host.crop_cameras(boxes, k, 640, 480)
    turned = joints @ np.swapaxes(crops.rotations, 1, 2)
    pixels = turned @ np.swapaxes(crops.intrinsics, 1, 2)
    pixels = (pixels[..., :2] / pixels[..., 2:]).astype(np.float32)
    relative = (turned - turned.mean(1, keepdims=True)).astype(np.float32)
    got = nlf_host.people(pixels, relative, np.full((2, nlf_host.POINTS), 0.01, np.float32), crops, k)
    np.testing.assert_allclose(got["translation"], joints[:, 0], rtol=0, atol=0.03)
    np.testing.assert_allclose(got["keypoints_3d"], joints - joints[:, :1], rtol=0, atol=0.03)
    np.testing.assert_allclose(got["keypoints"], seen, rtol=0, atol=0.5)
    np.testing.assert_array_equal(got["focal"], [k[0, 0]] * 2)


IMAGE = np.random.default_rng(0).integers(0, 256, (240, 320, 3), np.uint8)
BOX = np.array([[60.0, 20.0, 230.0, 235.0]], np.float32)
REFS = ["sam-3d-body-dinov3-h@1", "gem-x-body@1", "nlf-l@1"]


def _default(ref: str, f: float) -> tuple[tuple[float, ...], ...]:
    """The camera a model assumes: the principal point is half the image size, for NLF the middle pixel's centre."""
    h, w = IMAGE.shape[:2]
    half = 0.5 if ref.startswith("nlf") else 0.0
    return ((f, 0.0, w / 2 - half), (0.0, f, h / 2 - half), (0.0, 0.0, 1.0))


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("ref", REFS)
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_models_place_people_in_the_given_camera(ref, mode):
    """The default camera given explicitly changes nothing; another camera: focal = fx, keypoints = K p / z."""
    from fastforks import pose  # noqa: PLC0415

    m = pose.load(ref, mode=mode, device="cuda")
    h, w = IMAGE.shape[:2]
    default = m(IMAGE, boxes=BOX)
    f = float(default.focal[0])
    same = m(IMAGE, boxes=BOX, intrinsics=_default(ref, f))
    again = m(IMAGE, boxes=BOX)  # sam-3d-body portable is not bit-reproducible on CUDA (reruns differ ~1e-7 relative)
    exact = all(torch.equal(getattr(again, n), getattr(default, n)) for n in ("keypoints", "keypoints_3d"))
    tol = {"rtol": 0, "atol": 0} if exact else {"rtol": 1e-5, "atol": 1e-4}
    for name in ("keypoints", "keypoints_3d", "translation", "focal"):
        torch.testing.assert_close(getattr(same, name), getattr(default, name), msg=name, **tol)
    k = torch.tensor(((1.5 * f, 0.0, w / 2 + 20), (0.0, 1.4 * f, h / 2 - 10), (0.0, 0.0, 1.0)), device="cuda")
    got = m(IMAGE, boxes=BOX, intrinsics=k)
    torch.testing.assert_close(got.focal, k[0, 0].expand(1))
    points = (got.keypoints_3d + got.translation[:, None]) @ k.T
    torch.testing.assert_close(got.keypoints, points[..., :2] / points[..., 2:], rtol=1e-4, atol=0.05)
    assert not torch.allclose(got.keypoints, default.keypoints)


def _lens(f: float) -> np.ndarray:
    """The CUDA test's other camera: wider in x than y, principal point moved."""
    h, w = IMAGE.shape[:2]
    return np.array(((1.5 * f, 0.0, w / 2 + 20), (0.0, 1.4 * f, h / 2 - 10), (0.0, 0.0, 1.0)), np.float32)


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.slow
@pytest.mark.parametrize("ref", REFS)
def test_mlx_models_place_people_in_the_given_camera(ref):
    """As the CUDA test, on MLX with NumPy arrays: the default camera changes nothing, another one moves people."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    from fastforks import pose  # noqa: PLC0415

    m = pose.load(ref, device="mlx", dtype="float16")
    names = ("keypoints", "keypoints_3d", "translation", "focal")

    def run(**kw: object) -> dict[str, np.ndarray]:
        out = m(IMAGE, boxes=BOX, outputs="numpy", **kw)  # ty: ignore[unknown-argument] - added by the call wrapper
        return {n: np.asarray(getattr(out, n)) for n in names}

    default = run()
    f = float(default["focal"][0])
    same = run(intrinsics=_default(ref, f))
    again = run()  # the vertices of GEM-X vary by 1 ulp between runs (atomic scatter-add), the checked outputs do not
    exact = all(np.array_equal(again[n], default[n]) for n in names)
    tol = {"rtol": 0, "atol": 0} if exact else {"rtol": 1e-5, "atol": 1e-4}
    for name in names:
        np.testing.assert_allclose(same[name], default[name], err_msg=name, **tol)
    k = _lens(f)
    got = run(intrinsics=k)
    np.testing.assert_array_equal(got["focal"], k[0, 0][None])
    points = (got["keypoints_3d"] + got["translation"][:, None]) @ k.T
    np.testing.assert_allclose(got["keypoints"], points[..., :2] / points[..., 2:], rtol=1e-4, atol=0.05)
    assert not np.allclose(got["keypoints"], default["keypoints"])


# the child: intrinsics as a list, a tuple and an array with NumPy outputs, in a process that cannot import torch
TORCH_FREE_CHILD = """
import numpy as np
import fastforks
from fastforks import pose
IMAGE = np.random.default_rng(0).integers(0, 256, (240, 320, 3), np.uint8)
BOX = np.array([[60.0, 20.0, 230.0, 235.0]], np.float32)
m = pose.load(sys.argv[1], device="mlx", dtype="float16")
k = [[400.0, 0.0, 170.0], [0.0, 380.0, 110.0], [0.0, 0.0, 1.0]]
for given in (k, tuple(map(tuple, k)), np.array(k, np.float32)):
    r = m(IMAGE, boxes=BOX, intrinsics=given, outputs="numpy")
    assert isinstance(r.keypoints, np.ndarray) and float(r.focal[0]) == 400.0, r.focal
done()
"""


@pytest.mark.model
@pytest.mark.mlx
@pytest.mark.slow
@pytest.mark.parametrize("ref", REFS)
def test_mlx_intrinsics_without_torch(ref):
    """Camera intrinsics as a list, a tuple or a NumPy array import no torch (a warm MLX conversion cache)."""
    if importlib.util.find_spec("mlx") is None:
        pytest.skip("no mlx")
    from fastforks import pose  # noqa: PLC0415
    from test_torch_free import _blocked, _ok  # noqa: PLC0415

    pose.load(ref, device="mlx", dtype="float16")  # warms the conversion cache
    _ok(_blocked("import sys\n" + TORCH_FREE_CHILD, ref))
