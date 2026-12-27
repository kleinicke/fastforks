"""Can the stored goldens catch a wrong model at all, and do their outputs mean what the API says? (NumPy on the stored
files: no weights, no GPU.)"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from fastforks.multiview import unproject
from synth import scene
from test_golden import GOLDEN, SCORE, TASK, golden, gpu_errors, outputs, primary, tolerance

if TYPE_CHECKING:
    from collections.abc import Iterator

# A model that returns one constant everywhere passes test_gpu for these refs: the right answer is almost constant (a
# texture shifted by 8 px, a flat wall), or the limits are wider than the whole map. This set may only get smaller: a
# ref leaves it with a golden of an input with real structure (stored as `input` / `input2`) or with tighter limits.
CONSTANT_PASSES = {
    "bridgedepth-rvc-pretrain@1",
    "bridgedepth-sf@1",
    "c-foundationstereo-s@1",
    "da3-giant-1.1@1",
    "da3nested-giant-large-1.1@1",
    "defom-stereo-vitl-sceneflow@1",
    "depth-pro@1",
    "eomt-l-dinov2-ade20k@1",
    "eomt-l-dinov3-ade20k@1",
    "fast-foundationstereo@1",
    "foundationstereo-vit-l@1",
    "foundationstereo-vit-s@1",
    "great-igev-middlebury@1",
    "hitnet-eth3d@1",
    "igev-plusplus-eth3d@1",
    "igev-plusplus-middlebury@1",
    "igev-stereo-eth3d@1",
    "igev-stereo-kitti15@1",
    "igev-stereo-middlebury@1",
    "las2-h@1",
    "mask2former-swinl-ade20k@1",
    "mlsd@1",
    "mocha-v2-sceneflow@1",
    "moge-2-vitb-normal@1",
    "moge-2-vitl-normal@1",
    "moge-2-vits-normal@1",
    "moge-3-vitl@1",
    "monster-mix-all@1",
    "nmrf-sceneflow@1",
    "oneformer-swinl-ade20k@1",
    "raft-stereo-sceneflow@1",
    "rt-monster-plusplus-mix-all@1",
    "s2m2-l@1",
    "s2m2-s@1",
    "selective-igev-eth3d-finetune@1",
    "selective-igev-eth3d-train@1",
    "selective-igev-middlebury-finetune@1",
    "selective-igev-middlebury-train@1",
    "selective-igev-sceneflow@1",
    "siglip2-l16-256-text@1",
    "unik3d-vitl@1",
}

PLACES = 64  # fewer values than this per channel are no map


def constants(ref: str, v: np.ndarray) -> Iterator[np.ndarray]:
    """0 everywhere, the median everywhere, and the median of every channel (one flow vector, colour or token)."""
    v = np.where(np.isfinite(v), v, np.nan)
    yield np.zeros_like(v)
    yield np.full_like(v, np.nanmedian(v))
    last = v.shape[-1] <= 4 or TASK[ref] == "features"  # the channel axis; a map [H, W] has none
    places = tuple(range(v.ndim - 1)) if last else tuple(range(1, v.ndim))
    if v.ndim > 2 - last and np.prod([v.shape[i] for i in places]) >= PLACES:
        yield np.broadcast_to(np.nanmedian(v, axis=places, keepdims=True), v.shape)


def constant_passes(ref: str, want: dict[str, np.ndarray]) -> bool:
    """Is one of the `constants` within the GPU limits of the main output, in either mode?"""
    key = primary(ref, want)
    want = {k: v for k, v in want.items() if k in {key, SCORE.get(TASK[ref])}}
    for c in constants(ref, want[key]):
        got = {k: torch.from_numpy(np.array(c if k == key else v)) for k, v in want.items()}
        for mode in ("portable", "kernels"):
            mean, p99, bound_mean, bound_p99 = gpu_errors(ref, mode, want, got)["rows"][key]
            if mean < bound_mean and p99 < bound_p99:
                return True
    return False


@pytest.mark.parametrize("ref", sorted(GOLDEN))
def test_golden_can_fail(ref):
    """Every stored output has a GPU bound, and a constant is outside the main one."""
    want = outputs(ref, golden(ref))
    others = {"scores"} if "pairs" in want else set(want) - {primary(ref, want)}
    for mode in ("portable", "kernels"):
        bounded = {k for k, *_ in tolerance(ref, mode).get("gpu_extra", [])}  # ty: ignore[not-iterable] - rows, not a number
        assert others <= bounded, f"no `gpu_extra` row for {sorted(others - bounded)}"
    if "pairs" in want or want[primary(ref, want)].size < PLACES:
        return
    if ref in CONSTANT_PASSES:
        assert constant_passes(ref, want), f"{ref} is fixed: remove it from CONSTANT_PASSES"
    else:
        assert not constant_passes(ref, want), "a model that returns one constant everywhere passes this golden"


def _to_camera(points: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    """World points `[V, N, 3]` in the frame of their own view's camera."""
    return (points - c2w[:, None, :3, 3]) @ c2w[:, :3, :3]


def _project(points: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Pixels `[V, N, 2]` of camera-frame points."""
    uv = points @ k.transpose(0, 2, 1)
    return uv[..., :2] / uv[..., 2:]


def _depth_at(depth: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The depth `[V, H, W]` at the nearest pixels of `[V, N, 2]`, NaN outside the picture."""
    v, h, w = depth.shape
    x, y = (np.round(np.nan_to_num(uv[..., i], nan=-9, posinf=-9, neginf=-9)).astype(int) for i in (0, 1))
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return np.where(inside, depth[np.arange(v)[:, None], y.clip(0, h - 1), x.clip(0, w - 1)], np.nan)


def _apart(a: np.ndarray, b: np.ndarray, unit: np.ndarray) -> float:
    """The mean distance of `a` and `b` over `unit`, where all three are finite."""
    d = np.abs(a - b) if a.ndim == unit.ndim else np.linalg.norm(a - b, axis=-1)
    d = d / np.abs(unit)
    return float(d[np.isfinite(d)].mean())


def geometry(ref: str, want: dict[str, np.ndarray]) -> dict[str, float]:  # noqa: C901 - one check per kind
    """How far the outputs of a golden are from each other, by check: distances over the depth, else px or radians."""
    want, out = {k: v.astype(np.float64) for k, v in want.items()}, {}
    if "vfov" in want:  # (height of the stored photo; pixel centres at integers)
        h = want["input"].shape[0]
        out["vfov"] = abs(2 * np.arctan(h / 2 / want["intrinsics"][1, 1]) - want["vfov"])
    if "gravity" in want:  # its sign is not checked: the output points up, the docs promise the gravity direction
        r, p = want["roll"], want["pitch"]
        up = np.array([-np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), np.sin(p)])
        out["gravity"] = min(np.abs(want["gravity"] - up).max(), np.abs(want["gravity"] + up).max())
    if "translation" in want and "keypoints_3d" in want:
        h, w = want["input"].shape[:2]
        k = np.array([[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]] for f in want["focal"]])
        uv = _project(want["keypoints_3d"] + want["translation"][:, None], k)
        out["keypoints px"] = float(np.linalg.norm(uv - want["keypoints"], axis=-1).mean())
    if TASK[ref] == "depth" and "points" in want:
        z = np.where(want.get("mask", np.ones_like(want["depth"])) > 0, want["depth"], np.nan)
        out["points z"] = _apart(want["points"][..., 2], z, z)
        if "intrinsics" in want:
            out["points"] = _apart(want["points"], unproject(z[None], want["intrinsics"][None])[0], z)
    if TASK[ref] != "multiview" or "depth" not in want:
        return out
    z, n = want["depth"], len(want["depth"])
    if "cam_to_world" in want:
        c2w = want["cam_to_world"]
        if "world_points" in want:
            own = _to_camera(want["world_points"].reshape(n, -1, 3), c2w)
            out["points z"] = _apart(own[..., 2], z.reshape(n, -1), z.reshape(n, -1))
        if "intrinsics" in want:
            points = unproject(z, want["intrinsics"], c2w)
            if "world_points" in want:
                out["points"] = _apart(want["world_points"], points, z)
            for i in range(1, n):  # the first view's surface, seen from the others
                seen = _to_camera(points[0].reshape(1, -1, 3), c2w[i][None])
                there = _depth_at(z[i][None], _project(seen, want["intrinsics"][i][None]))
                out["view"] = max(out.get("view", 0.0), _apart(seen[..., 2], there, there))
    elif "gaussians.means" in want:  # given cameras: those of the scene; the Gaussians come view by view
        s = scene()
        own = _to_camera(want["gaussians.means"].reshape(n, -1, 3), s["cam_to_world"].astype(np.float64))
        there = _depth_at(z, _project(own, s["intrinsics"].astype(np.float64)))
        out["gaussians z"] = _apart(own[..., 2], there, there)
    return out


# Limits of `geometry`; "view": a surface seen from another camera, on 120 x 160 pixels with the nearest neighbour.
# Wrong meanings are far outside: the length of the ray instead of z is 0.064 to 0.069, an inverted pose 0.04 or more.
LIMITS = {
    "vfov": 1e-5,
    "gravity": 1e-5,
    "keypoints px": 1.0,  # the image centre is W / 2 or (W - 1) / 2
    "points z": 1e-5,
    "points": 1e-5,
    "view": 0.03,
    "gaussians z": 0.01,
}
# points and cameras from separate heads, or a pinhole camera fitted to free rays
OWN_LIMITS = {
    "anysplat@1": {"points": 2e-3},
    "mapanything-apache@1": {"points": 0.02},
    "pi3@1": {"points": 0.0035},
    "pi3x@1": {"points": 0.013},
    "vggt-1b@1": {"points z": 0.026, "points": 0.045},
}


@pytest.mark.parametrize("ref", sorted(r for r in GOLDEN if TASK[r] in {"depth", "multiview", "calibration", "pose"}))
def test_outputs_agree(ref):
    """Depth, intrinsics, poses, points and keypoints of a golden describe the same scene, where it stores them."""
    limits = LIMITS | OWN_LIMITS.get(ref, {})
    bad = {k: v for k, v in geometry(ref, golden(ref)).items() if not v <= limits[k]}
    assert not bad, f"apart: {bad}"
