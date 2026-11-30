"""Visual localisation: the pose of a new photo in a COLMAP model (retrieval, matching, 2D-3D matches, P3P RANSAC).

```python
from fastforks import matching

loc = matching.Localizer("scene/sparse/0")  # finds scene/images; precomputes the reference descriptors once
pose = loc("new_photo.jpg")  # or matching.localize("new_photo.jpg", "scene/sparse/0") for a single photo
pose.ok, pose.R, pose.t, pose.center  # x_cam = R X + t in the model's world frame; center = camera position
pose.num_inliers, pose.references  # inlier 2D-3D matches, the reference images used
```

The query is matched with its `k` most similar registered images (`retrieval`); every match whose reference end lies
within `radius` px of a triangulated keypoint of that image becomes a 2D-3D match; `estimate_absolute_pose` (P3P
RANSAC) solves the pose. Intrinsics: given `K`, else the model's camera of a reference with the query's aspect ratio
(its distortion is removed from the query points), else a centred pinhole camera with a focal length of 1.2 x the
long side; without `K` the focal length is then searched (0.46 to 2.2 x, refined to 0.5 %): the one with the lowest
robust reprojection error (MSAC) wins, so a centre crop or zoom needs no `K` (an off-centre crop moves the principal
point and still needs `K`). With retrieval, a query turned by 90 or 180 degrees is matched turned back (the quarter turn
whose retrieval descriptor is most similar to a reference, if its pose has more inliers than the unturned one).
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import _exif_on, image_info, orient_points, read_images, to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.matching.colmap import ColmapModel, read_colmap_model
from fastforks.matching.sfm import DEFAULT_MATCHER

if TYPE_CHECKING:
    import os

    import torch

    from fastforks._core.cards import Dtype
    from fastforks._core.image import ImageLike
    from fastforks._core.model import Model
    from fastforks.matching._api import MatchingModel
    from fastforks.stereo.geometry.cameras import Camera
else:
    torch = lazy("torch")
__all__ = ["Localization", "Localizer", "localize"]

MIN_OBSERVATIONS = 20  # reference images with fewer triangulated keypoints are not used
MIN_POSE_INLIERS = 12  # fewer inlier 2D-3D matches and the pose is not trusted (`ok` false)
GUESS_FOCAL = 1.2  # focal length of a camera without intrinsics, times the long side (hloc / COLMAP's default)
FOCAL_SCALES = 2 ** (np.arange(-9, 9) / 8)  # without K: tried on the start focal (0.46 to 2.2 x, 9 % steps)
_FOCAL_HALVINGS = 4  # then around the best in steps of 4.4, 2.2, 1.1 and 0.55 %
_MODEL_FOCAL_MARGIN = 0.05  # the model camera's focal is kept within this MSAC cost of the best (real: <= 2 %)
_ASPECT_TOL = 0.01
_CHUNK = 1024


@dataclass(frozen=True, repr=False)
class Localization:
    """Pose of a query photo in a COLMAP model.

    Attributes:
        ok: A pose with at least `MIN_POSE_INLIERS` (12) inlier 2D-3D matches was found.
        R: `[3, 3]` float64 world-to-camera rotation (`x_cam = R X + t`, OpenCV axes); identity if not `ok`.
        t: `[3]` float64 translation in the model's units.
        K: `[3, 3]` float64 pinhole intrinsics of the query used for the pose (pixels of the query image).
        intrinsics: Where `K` came from: `"given"`, `"model camera <id>"` (a reference camera of the query's aspect
            ratio, the query points undistorted with it, its focal length scaled by the search) or `"guess"` (square
            pixels, centred, the focal length of the search). The search keeps the focal length with the lowest
            MSAC cost (`FOCAL_SCALES` times the start, then refined).
        num_inliers: Inlier 2D-3D matches.
        points2d: `[N, 2]` float64 query pixels of the 2D-3D matches (as given, before any undistortion).
        points3d: `[N, 3]` float64 their world points.
        inliers: `[N]` bool, within `threshold` px of the final pose.
        references: Names of the reference images matched, most similar first.
        reference_scores: Their retrieval similarity (cosine; 1.0 without retrieval).
        reference_matches: 2D-3D matches each reference gave.
        seconds: Time per stage (`retrieval`, `matching`, `pose`).
    """

    ok: bool
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    intrinsics: str
    num_inliers: int
    points2d: np.ndarray
    points3d: np.ndarray
    inliers: np.ndarray
    references: list[str]
    reference_scores: list[float]
    reference_matches: list[int]
    seconds: dict[str, float] = field(default_factory=dict)

    __repr__ = short_repr

    @property
    def cam_to_world(self) -> np.ndarray:
        """`[4, 4]` float64 camera-to-world transform (the inverse of `[R | t]`)."""
        x = np.eye(4)
        x[:3, :3] = self.R.T
        x[:3, 3] = -self.R.T @ self.t
        return x

    @property
    def center(self) -> np.ndarray:
        """`[3]` float64 camera position in the world frame."""
        return -self.R.T @ self.t

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready summary: pose, intrinsics, inlier count and the references (no per-match arrays)."""
        return {
            "ok": self.ok,
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "center": self.center.tolist(),
            "K": self.K.tolist(),
            "intrinsics": self.intrinsics,
            "num_matches": len(self.points2d),
            "num_inliers": self.num_inliers,
            "references": [
                {"name": n, "score": round(s, 4), "matches": m}
                for n, s, m in zip(self.references, self.reference_scores, self.reference_matches, strict=True)
            ],
            "seconds": {k: round(v, 3) for k, v in self.seconds.items()},
        }


@dataclass(frozen=True)
class _Reference:
    name: str
    path: Path
    camera_id: int
    keypoints: torch.Tensor  # [M, 2] float32 triangulated keypoints in pixels of the file
    point_ids: np.ndarray  # [M] int64


class Localizer:
    """Localise photos in one COLMAP model: loads the models and describes the reference images once.

    Args:
        model: The COLMAP model folder (as `read_colmap_model`) or a `ColmapModel`.
        images: The folder the model's image names are relative to; default `images/` next to the model folder or
            up to three folders above it (`scene/images` for `scene/sparse/0`). Downscaled copies (`images_4/`)
            work: keypoints are scaled by the file size.
        matcher: A matching model id (sparse or dense) or a loaded `MatchingModel`.
        retrieval: A retrieval model id or loaded model that picks the references; `None` matches every reference.
        mode: Backend of the models and of the RANSAC.
        device: Of the models (default as `load`).
        dtype: Compute dtype of the matcher.

    Raises:
        InputError: No model there, no image folder found, or no registered image with triangulated points.
    """

    def __init__(  # noqa: D107, PLR0913 - documented on the class; the models and their options
        self,
        model: str | os.PathLike[str] | ColmapModel,
        images: str | os.PathLike[str] | None = None,
        *,
        matcher: str | MatchingModel = DEFAULT_MATCHER,
        retrieval: str | Model | None = "megaloc",
        mode: Literal["auto", "portable", "kernels"] = "auto",
        device: str | torch.device | None = None,
        dtype: Dtype | torch.dtype | None = None,
    ) -> None:
        from fastforks import matching  # noqa: PLC0415 - the task modules import this one lazily
        from fastforks import retrieval as retrieval_task  # noqa: PLC0415

        self.model = model if isinstance(model, ColmapModel) else read_colmap_model(model)  # ty: ignore[invalid-argument-type]
        self.mode = mode
        folder = _image_folder(self.model, images)
        self.references = _references(self.model, folder)
        self.matcher = (
            matching.load(matcher, mode=mode, device=device, dtype=dtype) if isinstance(matcher, str) else matcher
        )
        self.retrieval = (
            retrieval_task.load(retrieval, mode=mode, device=device) if isinstance(retrieval, str) else retrieval
        )
        self.descriptors = None
        if self.retrieval is not None:
            ref_paths = [r.path for r in self.references]
            self.descriptors = torch.stack([self.retrieval(im).descriptor for im in read_images(ref_paths)])

    def __call__(  # noqa: PLR0913 - the options of the stages
        self,
        query: ImageLike,
        *,
        K: np.ndarray | torch.Tensor | None = None,  # noqa: N803 - the usual name of the intrinsics
        k: int = 10,
        threshold: float = 8.0,
        radius: float = 3.0,
        matches: int = 2000,
    ) -> Localization:
        """Localise one photo.

        Args:
            query: The photo (any `ImageLike`, one image).
            K: `[3, 3]` pinhole intrinsics of the query in its pixels; default the model camera of the same aspect
                ratio, else a centred camera, with the focal length of the most inliers. Pass it for an off-centre
                crop or when the photo is known to be calibrated.
            k: Reference images matched (the most similar ones).
            threshold: Inlier threshold of the RANSAC, in query pixels (reprojection error).
            radius: A match counts as 2D-3D when its reference end is within this many pixels (of the reference
                file) of a triangulated keypoint.
            matches: Dense matchers: matches sampled per reference pair.

        Returns:
            The `Localization` (`ok` false when too few inliers; the pose is then not to be used).

        Raises:
            InputError: A batch instead of one photo, `k` or `threshold` out of range, a bad `K`.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            msg = f"k must be a positive integer (reference images to match), got {k!r}"
            raise InputError(msg)
        if not threshold > 0 or not radius > 0:
            msg = f"threshold and radius must be positive pixels, got {threshold!r} and {radius!r}"
            raise InputError(msg)
        image = to_rgb_batch(query, torch.device("cpu"))
        if image.shape[0] != 1:
            msg = f"localise one photo at a time, got a batch of {image.shape[0]}"
            raise InputError(msg)
        image = image[0]
        h, w = image.shape[-2:]
        seconds = {"retrieval": 0.0, "matching": 0.0, "pose": 0.0}
        t0 = time.perf_counter()
        candidates = self._retrieve(image, min(k, len(self.references)))
        seconds["retrieval"] = time.perf_counter() - t0
        best = None
        for turns, refs, scores in candidates:  # the query as given, and turned back if retrieval says so
            t0 = time.perf_counter()
            view = torch.rot90(image, turns, (-2, -1)).contiguous() if turns else image
            p2_all, ids_all, counts = [], [], []
            results = self.matcher.match_pairs(
                [view, *(self.references[i].path for i in refs)], [(0, j + 1) for j in range(len(refs))]
            )
            for i, result in zip(refs, results, strict=True):
                pq, pr = result.matches() if self.matcher.sparse else result.matches(matches)  # ty: ignore[too-many-positional-arguments]
                p2, ids = _lookup(pq, pr, self.references[i], radius)
                p2_all.append(_unturn(p2, turns, (h, w)))
                ids_all.append(ids)
                counts.append(len(ids))
            seconds["matching"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            p2d, ids = _dedupe(np.concatenate(p2_all), np.concatenate(ids_all))
            p3d, _ = self.model.xyz(ids)
            kq, source, camera = _intrinsics(K, self.model, [self.references[i] for i in refs], (h, w))
            if source == "given":
                out = _solve(p2d, p3d, [kq], [camera], threshold, self.mode)[0]
            else:  # no intrinsics: the focal length with the most inliers
                kq, out = _focal_search(p2d, p3d, kq, camera, threshold, self.mode)
            seconds["pose"] += time.perf_counter() - t0
            names = [self.references[i].name for i in refs]
            pose = Localization(*out[:3], kq, source, int(out[3].sum()), p2d, p3d, out[3], names, scores, counts)
            if best is None or pose.num_inliers > best.num_inliers:
                best = pose
        assert best is not None  # noqa: S101 - one candidate at least
        return dataclasses.replace(best, seconds=seconds)

    def _retrieve(self, image: torch.Tensor, k: int) -> list[tuple[int, list[int], list[float]]]:
        """`(quarter turns, reference rows, scores)` to match.

        The query as given, then the turn (np.rot90 sense) that makes it most similar to a reference if that is not 0.
        """
        if self.descriptors is None or self.retrieval is None:
            return [(0, list(range(len(self.references))), [1.0] * len(self.references))]
        from fastforks import retrieval as retrieval_task  # noqa: PLC0415

        turns = (0, 2, 1, 3)  # two batches of one size each
        views = [torch.stack([torch.rot90(image, n, (-2, -1)) for n in pair]) for pair in (turns[:2], turns[2:])]
        d = torch.cat([self.retrieval(v).descriptor for v in views])
        s, j = retrieval_task.top_k(d.to(self.descriptors.device), self.descriptors, k)
        best = int(s[:, 0].argmax())
        rows = [0] if best == 0 else [0, best]
        return [(turns[r], [int(x) for x in j[r]], [float(x) for x in s[r]]) for r in rows]


def localize(
    query: ImageLike,
    model: str | os.PathLike[str] | ColmapModel,
    images: str | os.PathLike[str] | None = None,
    **options: Any,  # noqa: ANN401 - those of `Localizer` and its call
) -> Localization:
    """Pose of one photo in a COLMAP model: `Localizer(model, images, ...)(query, ...)` (see `Localizer`).

    ```python
    pose = matching.localize("new_photo.jpg", "scene/sparse/0")
    pose.ok, pose.center, pose.num_inliers
    ```

    For several photos keep a `Localizer`: it loads the models and describes the references once.

    Args:
        query: The photo.
        model: The COLMAP model folder or a `ColmapModel`.
        images: The image folder of the model (default found next to it).
        **options: `matcher`, `retrieval`, `mode`, `device`, `dtype` (of `Localizer`) and `K`, `k`, `threshold`,
            `radius`, `matches` (of its call).

    Returns:
        The `Localization`.

    Raises:
        InputError: As `Localizer` and its call; an unknown option.
    """
    init = {n: options.pop(n) for n in ("matcher", "retrieval", "mode", "device", "dtype") if n in options}
    unknown = set(options) - {"K", "k", "threshold", "radius", "matches"}
    if unknown:
        msg = f"unknown options {sorted(unknown)}; localize takes those of Localizer and Localizer.__call__"
        raise InputError(msg)
    return Localizer(model, images, **init)(query, **options)


def _image_folder(model: ColmapModel, images: str | os.PathLike[str] | None) -> Path:
    first = next(iter(model.images.values()), None)
    if first is None:
        msg = f"{model.path}: the model has no registered images"
        raise InputError(msg)
    if images is not None:
        folder = Path(images)
        if not (folder / first.name).is_file():
            msg = f"{folder}: has no {first.name} (an image of the model); pass the folder its names are relative to"
            raise InputError(msg)
        return folder
    for parent in [model.path, *list(model.path.parents)[:3]]:
        folder = parent / "images"
        if (folder / first.name).is_file():
            return folder
    msg = f"{model.path}: no images/ folder with {first.name} next to the model or above it; pass images="
    raise InputError(msg)


def _references(model: ColmapModel, folder: Path) -> list[_Reference]:
    out = []
    for image in sorted(model.images.values(), key=lambda im: im.name):
        seen = image.point3d_ids >= 0
        if seen.sum() < MIN_OBSERVATIONS or not (path := folder / image.name).is_file():
            continue
        cam = model.cameras[image.camera_id]
        (fw, fh), orientation = image_info(path)  # COLMAP's camera and keypoints are in the stored pixels
        sx, sy = cam.width / fw, cam.height / fh
        if abs(sx / sy - 1) > _ASPECT_TOL:
            msg = f"{path}: {fw}x{fh} px is not the camera's {cam.width}x{cam.height} px nor a resized copy of it"
            raise InputError(msg)
        p = image.points2d[seen]
        stored = (p + 0.5) / np.array([sx, sy]) - 0.5
        if _exif_on():  # the matcher reads the upright photo
            stored = orient_points(stored, (fw, fh), orientation)
        keypoints = torch.from_numpy(stored).float()
        out.append(_Reference(image.name, path, image.camera_id, keypoints, image.point3d_ids[seen]))
    if not out:
        msg = f"{model.path}: no registered image with {MIN_OBSERVATIONS}+ triangulated points found in {folder}"
        raise InputError(msg)
    return out


def _lookup(pq: torch.Tensor, pr: torch.Tensor, ref: _Reference, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """2D-3D matches: query points whose reference end lies within `radius` px of a triangulated keypoint."""
    if len(pq) == 0:
        return np.zeros((0, 2)), np.zeros(0, np.int64)
    kp = ref.keypoints.to(pr.device)
    best_d, best_i = [], []
    for i in range(0, len(pr), _CHUNK):
        d, j = torch.cdist(pr[i : i + _CHUNK].float(), kp).min(1)
        best_d.append(d)
        best_i.append(j)
    d, j = torch.cat(best_d), torch.cat(best_i)
    keep = (d <= radius).cpu().numpy()
    return pq.cpu().double().numpy()[keep], ref.point_ids[j.cpu().numpy()[keep]]


def _dedupe(p2d: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One match per (query pixel, 3D point): the references that see a point give it again."""
    if not len(ids):
        return p2d.reshape(0, 2), ids
    key = np.concatenate([np.round(p2d).astype(np.int64), ids[:, None]], 1)
    _, first = np.unique(key, axis=0, return_index=True)
    first.sort()
    return p2d[first], ids[first]


def _intrinsics(
    k: np.ndarray | torch.Tensor | None, model: ColmapModel, refs: list[_Reference], size: tuple[int, int]
) -> tuple[np.ndarray, str, Camera | None]:
    h, w = size
    if k is not None:
        kq = np.asarray(k.detach().cpu() if isinstance(k, torch.Tensor) else k, dtype=np.float64)
        if kq.shape != (3, 3) or not np.isfinite(kq).all() or kq[0, 0] <= 0 or kq[1, 1] <= 0:
            msg = f"K must be finite [3, 3] pinhole intrinsics with positive focal lengths, got shape {kq.shape}"
            raise InputError(msg)
        return kq, "given", None
    for cid in dict.fromkeys(r.camera_id for r in refs):
        cam = model.cameras[cid]
        if abs((cam.width / cam.height) / (w / h) - 1) <= _ASPECT_TOL:
            cam = cam.resized((h, w))
            kq = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], dtype=np.float64)
            return kq, f"model camera {cid}", cam
    f = GUESS_FOCAL * max(h, w)
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]]), "guess", None


def _unturn(p2d: np.ndarray, turns: int, size: tuple[int, int]) -> np.ndarray:
    """Pixels of the query turned by `turns` quarter turns (np.rot90 sense) as pixels of the query `size` (h, w)."""
    h, w = size
    x, y = p2d[:, 0], p2d[:, 1]
    back = {0: (x, y), 1: (w - 1 - y, x), 2: (w - 1 - x, h - 1 - y), 3: (y, h - 1 - x)}[turns % 4]
    return np.stack(back, 1).reshape(-1, 2)


def _focal_search(  # noqa: PLR0913, PLR0917 - the matches, the start camera and the RANSAC options
    p2d: np.ndarray, p3d: np.ndarray, k: np.ndarray, camera: Camera | None, threshold: float, mode: str
) -> tuple[np.ndarray, tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]]:
    """The focal length of the lowest MSAC cost (`_solve`).

    `FOCAL_SCALES` times the start (ties: the one nearest it), then steps around the best halved `_FOCAL_HALVINGS`
    times. Exact for a centre crop or zoom: the principal point and the distortion (in normalised coordinates) stay.
    A model camera's own focal is kept unless its cost is more than `_MODEL_FOCAL_MARGIN` above the best (noise moved
    the minimum by up to 1.6 % on photos of the model camera; a zoom of 1.2 costs 59 % or more).
    """
    tried: dict[float, tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]] = {}

    def trial(scales: list[float]) -> None:
        ks = [k * np.array([s, s, 1.0]) for s in scales]  # the columns of fx and fy (and the skew)
        cams = [
            None if camera is None else dataclasses.replace(camera, fx=camera.fx * s, fy=camera.fy * s)  # ty: ignore[invalid-argument-type]
            for s in scales
        ]
        tried.update(zip(scales, _solve(p2d, p3d, ks, cams, threshold, mode), strict=True))

    trial([float(s) for s in FOCAL_SCALES])
    best = min(tried, key=lambda s: (tried[s][4], abs(np.log(s))))
    step = float(FOCAL_SCALES[1] / FOCAL_SCALES[0])
    for _ in range(_FOCAL_HALVINGS):
        step **= 0.5
        new = [best / step, best * step]
        trial(new)
        best = min([best, *new], key=lambda s: tried[s][4])  # the first of equals: no drift on ties
    if camera is not None and tried[1.0][4] <= (1 + _MODEL_FOCAL_MARGIN) * tried[best][4]:
        best = 1.0  # a calibrated model camera wins unless clearly worse (the cost is flat within ~2 %)
    return k * np.array([best, best, 1.0]), tried[best]


def _solve(  # noqa: PLR0913, PLR0917 - the matches, the cameras and the RANSAC options
    p2d: np.ndarray,
    p3d: np.ndarray,
    ks: list[np.ndarray],
    cameras: list[Camera | None],
    threshold: float,
    mode: str,
) -> list[tuple[bool, np.ndarray, np.ndarray, np.ndarray, float]]:
    """P3P RANSAC on the (undistorted) points, one batch for all the cameras `ks` / `cameras`.

    Returns `(ok, R, t, inliers, cost)` per camera; cost = the MSAC cost (squared reprojection errors capped at
    `threshold`², summed; that of all the matches when not `ok`). The 3D points are centred first (the RANSAC runs
    in float32).
    """
    from fastforks.matching.absolute_pose import MIN_MATCHES, estimate_absolute_pose  # noqa: PLC0415

    cap = threshold**2
    fail = (False, np.eye(3), np.zeros(3), np.zeros(len(p2d), bool), cap * len(p2d))
    if len(p2d) < MIN_MATCHES:
        return [fail] * len(ks)
    points, use = [], []
    for k, camera in zip(ks, cameras, strict=True):
        p = p2d
        if camera is not None and type(camera).__name__ != "Pinhole":
            rays, valid = camera.unproject(p2d)
            rays = np.where(valid[:, None], rays, np.nan)
            p = rays[:, :2] / rays[:, 2:3] * np.array([k[0, 0], k[1, 1]]) + k[:2, 2]
        u = np.isfinite(p).all(1)
        points.append(np.where(u[:, None], p, 0))
        use.append(u)
    use_all = np.stack(use)
    if not use_all.any():
        return [fail] * len(ks)
    c = np.median(p3d[use_all.any(0)], 0)
    device = "cuda" if torch.cuda.is_available() and mode != "portable" else "cpu"
    pose = estimate_absolute_pose(
        torch.from_numpy(np.stack(points)).float().to(device),
        torch.from_numpy(np.broadcast_to(p3d - c, (len(ks), *p3d.shape)).copy()).float().to(device),
        torch.from_numpy(np.stack(ks)).float().to(device),
        threshold=threshold,
        mask=torch.from_numpy(use_all).to(device),
        mode=mode,  # ty: ignore[invalid-argument-type]
    )
    out = []
    for i in range(len(ks)):
        inliers = pose.inliers[i].cpu().numpy()
        r, t = pose.R[i].double().cpu().numpy(), pose.t[i].double().cpu().numpy()
        if not (bool(pose.ok[i]) and use[i].sum() >= MIN_MATCHES and int(inliers.sum()) >= MIN_POSE_INLIERS):
            out.append((*fail[:3], inliers, fail[4]))
            continue
        x = (p3d - c) @ r.T + t
        with np.errstate(divide="ignore", invalid="ignore"):
            e2 = (((x[:, :2] / x[:, 2:]) * np.diag(ks[i])[:2] + ks[i][:2, 2] - points[i]) ** 2).sum(1)
        e2 = np.where(use[i] & (x[:, 2] > 0) & np.isfinite(e2), np.minimum(e2, cap), cap)
        out.append((True, r, t - r @ c, inliers, float(e2.sum())))
    return out
