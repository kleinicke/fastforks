"""Multi-view depth API: `list_models`, `model_card`, `load`, `unproject` and `MultiViewModel` / `MultiViewResult`."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np

from fastforks._core import arrays, cameras
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import CardError, InputError
from fastforks._core.image import (
    ImageLike,
    _as_tensor,
    _decoded,
    _rgb8_photos,
    to_rgb_batch,
    to_rgb_batches,
    to_rgb_stack,
)
from fastforks._core.io import MAP_SUFFIXES, check_suffix, write_map
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.outputs import MapOutputs, _array, _is_out
from fastforks._core.save import CLOUD_SUFFIXES
from fastforks._core.small_linalg import linalg
from fastforks._core.tasks import spec
from fastforks._core.tasks.multiview import MultiViewKind
from fastforks._core.upload import device_tensor, to_device
from fastforks.multiview._gaussians import Gaussians, pop_gaussians
from fastforks.multiview._mlx import matmul32
from fastforks.multiview._runner import Runner
from fastforks.multiview._scene import SceneFormat, save_scene
from fastforks.stereo.geometry.mesh import Mesh

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

    import torch

    from fastforks._core.compat import Self
    from fastforks.multiview._mixed import Canvas
else:
    torch = lazy("torch")


__all__ = [
    "Backend",
    "MultiViewKind",
    "MultiViewModel",
    "MultiViewResult",
    "bench_inputs",
    "list_models",
    "load",
    "model_card",
    "unproject",
]

TASK = "multiview"
_STANDARD = spec(TASK).standard
_BATCH_DIMS = 4
_CAMERAS = ("intrinsics", "cam_to_world", "depth_range")
ArrayLike: TypeAlias = "torch.Tensor | np.ndarray | Sequence[Any]"
Images: TypeAlias = "Sequence[ImageLike] | np.ndarray | torch.Tensor"


@dataclass(frozen=True)
class MultiViewResult(MapOutputs):
    """Output of a multi-view depth model for one scene; maps are on the model's device, aligned with the inputs.

    Every map has a leading `V`: one entry per predicted view, the input view `views[i]` (all `N` views for models
    that predict every view, the reference view(s) for calibrated MVS). Outputs the model does not produce (and
    cameras that were not passed in) are `None`. Cameras: `intrinsics` are OpenCV pixel matrices of the input images,
    `cam_to_world` camera-to-world matrices with OpenCV axes (x right, y down, z forward); estimated cameras are in
    the frame of the reference view (or of the given `cam_to_world`).

    Attributes:
        depth: Depth along each view's optical axis (z), `[V, H, W]` float32 (units: see `kind`).
        world_points: 3D points `[V, H, W, 3]` float32 in the world frame (the frame of `cam_to_world`: the reference
            view's camera for estimated cameras, OpenCV axes x right, y down, z forward), same units as `depth`. Unlike
            `depth.DepthResult.points` (camera frame of the one view).
        confidence: Per-pixel confidence `[V, H, W]` float32 (higher is better; range model-specific).
        mask: Valid pixels `[V, H, W]` bool (e.g. not sky).
        intrinsics: Pinhole matrices `[V, 3, 3]` float32 in pixels of the input: estimated or passed in.
        cam_to_world: Camera-to-world matrices `[V, 4, 4]` float32 (float64 if passed in as float64, on the CPU for
            MPS): estimated or passed in.
        extras: Further model outputs by name (e.g. sky probability, depth range used), leading dim `V`.
        views: Input view index of each of the `V` entries.
        kind: `"metric"` (absolute units: metres for models that estimate the cameras, the units of the given
            `cam_to_world` for calibrated MVS) or `"scale_invariant"` (one unknown scale shared by every view, depth
            and translation alike).
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
        gaussians: Feed-forward splatting models (card output `"gaussians"`): the scene as 3D Gaussians in the world
            frame of `cam_to_world` (`gaussians.save("scene.ply")`); otherwise `None`.
        mesh: Image-to-3D models (card output `"mesh"`): the object as a coloured triangle mesh in the model's object
            frame (`mesh.save("object.glb")`, see the model page); otherwise `None`.
    """

    depth: torch.Tensor | None
    world_points: torch.Tensor | None
    confidence: torch.Tensor | None
    mask: torch.Tensor | None
    intrinsics: torch.Tensor | None
    cam_to_world: torch.Tensor | None
    extras: Mapping[str, torch.Tensor]
    views: tuple[int, ...]
    kind: MultiViewKind
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)
    gaussians: Gaussians | None = None
    mesh: Mesh | None = None

    _save_fields = ("depth",)
    _save_suffixes = MAP_SUFFIXES + CLOUD_SUFFIXES

    def save(  # noqa: PLR0913
        self,
        path: str | Path,
        key: str | None = None,
        bits: int | None = None,
        *,
        view: int | None = None,
        max_depth: float | None = None,
        axes: str = "opencv",
    ) -> None:
        """Write one `[H, W]` map of one view, as `MapOutputs.save`, or the point cloud; the suffix selects the format.

        `.ply` / `.las` / `.laz` write the finite `world_points` inside `mask` (the valid pixels), coloured by the input
        images: the merged cloud of all views in the world frame, or only view `view` (`key` and `bits` are for maps);
        a result without `world_points` (calibrated MVS, e.g. PatchmatchNet) writes `unproject(depth, intrinsics,
        cam_to_world)`;
        `max_depth=` drops the points whose `depth` is larger.

        Args:
            path: Output file.
            key: Output to write: a field name or an `extras` name (default: `depth`).
            bits: Mantissa bits kept in a TIFF, 1..23, or `None` (lossless).
            view: Input view index to write (one of `views`); needed for a map when the result holds more than one
                view; a cloud of several views is merged without it.
            max_depth: Point clouds only: drop points whose `depth` is larger than this (`None`: keep all).
            axes: Point clouds only: `"opencv"` (default: x right, y down, z forward), `"opengl"` / `"blender"` (RUB),
                `"ros"` (FLU), `"pytorch3d"` (LUF) or a 3-letter code (one of R/L, U/D, F/B each).

        Raises:
            InputError: Several views and no `view=` for a map, a view the result does not hold (or a bool), a cloud
                without `world_points` (and without depth + intrinsics + cam_to_world) or with `key` / `bits`, or as
                `MapOutputs.save`.
            OptionsError: Unknown `axes`.
        """
        cloud = check_suffix(path, self._save_suffixes, type(self).__name__) in CLOUD_SUFFIXES
        if isinstance(view, bool):
            msg = f"view must be a view index (one of {self.views}), got {view!r}"
            raise InputError(msg)
        if view is None and len(self.views) > 1 and not cloud:
            msg = f"the result holds {len(self.views)} views {self.views}: pass view= (one of them) to save one view"
            raise InputError(msg)
        if view is not None and view not in self.views:
            msg = f"view={view!r} is not in this result (views: {self.views})"
            raise InputError(msg)
        if cloud:
            i = slice(None) if view is None else slice(self.views.index(view), self.views.index(view) + 1)
            self._save_cloud(path, i, key, bits, max_depth, axes)
        elif max_depth is not None:
            msg = "max_depth= is for point clouds (.ply / .las / .laz); a map keeps every pixel"
            raise InputError(msg)
        elif view is None:
            super().save(path, key, bits)
        else:
            tensors = self._tensors()
            t = tensors.get(key or "depth")
            if t is None or not _is_out(t):
                msg = f"no output {key or 'depth'!r} to save (available: {sorted(tensors)})"
                raise InputError(msg)
            i = self.views.index(view)
            t = _array(t[i])
            if sizes := self.__dict__.get("_sizes"):  # photos of different sizes: the photo's part
                t = t[: sizes[i][0], : sizes[i][1]]
            write_map(os.fspath(path), t, bits, self._description(key or "depth"))

    def _save_cloud(  # noqa: PLR0913, PLR0917
        self, path: str | Path, i: slice, key: str | None, bits: int | None, max_depth: float | None, axes: str
    ) -> None:
        """Write the finite `world_points[i]` inside `mask[i]` (the valid pixels), coloured by the images."""
        if key is not None or bits is not None:
            msg = "a point cloud writes world_points: key= and bits= are for maps (.tif / .npy / .pfm)"
            raise InputError(msg)
        from fastforks.stereo.geometry.ply import check_max_depth, write_cloud  # noqa: PLC0415 - as `fastforks.save`

        check_max_depth(max_depth)
        points, units = self._cloud_points(i)
        if max_depth is not None:
            if self.depth is None:
                msg = "max_depth= needs the result's depth"
                raise InputError(msg)
            points = _drop(points, self.depth[i] > max_depth)
        image = self.__dict__.get("_image")
        colors = None if image is None else np.moveaxis(_array(image[i]), -3, -1)
        write_cloud(os.fspath(path), points, colors, axes=axes, frame="world", units=units)

    def _cloud_points(self, i: slice) -> tuple[torch.Tensor, str]:
        """`world_points[i]` (or the unprojected depth) with NaN outside `mask`, and their units."""
        units = "metres" if self.kind == "metric" else "arbitrary (not metric)"
        if self.world_points is not None:
            points = self.world_points[i]
        elif self.depth is not None and self.intrinsics is not None and self.cam_to_world is not None:
            points = unproject(self.depth[i], self.intrinsics[i], self.cam_to_world[i])  # e.g. PatchmatchNet
            units = "units of the input cam_to_world"  # calibrated: the scale is the user's, not metres
        else:
            msg = (
                f"{self.model} returned no world_points and no depth with intrinsics and cam_to_world to write as a"
                " point cloud: save a map (.tif / .npy / .pfm)"
            )
            raise InputError(msg)
        if self.mask is not None:
            points = _drop(points, ~self.mask[i])
        return points, units

    def save_scene(
        self,
        folder: str | Path,
        format: SceneFormat,  # noqa: A002 - as `read_calib`
        *,
        image_names: Sequence[str | os.PathLike[str]] | None = None,
        max_points: int | None = 100_000,
    ) -> None:
        """Write the views as a scene for 3D Gaussian splatting / NeRF training or COLMAP MVS.

        `"colmap"`: a text model `sparse/0/{cameras,images,points3D}.txt` (PINHOLE cameras, one per distinct
        intrinsics; world-to-camera poses; points without tracks), the images in `images/` (gsplat, COLMAP, `ns-train
        ... colmap`). `"nerfstudio"`: `transforms.json` (per-frame PINHOLE intrinsics, camera-to-world with OpenGL
        camera axes) and its `ply_file_path` `sparse_pc.ply` (splatfacto's initial points). Both store pixel
        centres at +0.5 (`cx = K[0, 2] + 0.5`) and use the result's world frame for poses and points; both formats
        can share one folder. Only the `views` the result holds are written.

        Args:
            folder: Output folder (created; existing files of the same names are replaced).
            format: `"colmap"` or `"nerfstudio"` (the `read_calib` names of these formats).
            image_names: One image path per view, relative to `folder` (e.g. the original files,
                `images/IMG_0001.JPG`; COLMAP stores them relative to `images/`): referenced, not written. `None`
                writes the input images as lossless `images/frame_00001.png` ... (numbered by input view).
            max_points: Points kept of the finite `world_points` inside `mask` (or the depth unprojected with
                `intrinsics` and `cam_to_world`), coloured by the images, drawn at random with a fixed seed;
                `None` keeps all.

        Raises:
            InputError: No `intrinsics` or `cam_to_world`, no input images and no `image_names`, `image_names` not one
                relative path per view, `max_points` not a positive int, or no points (as `save` of a cloud).
            OptionsError: Unknown `format`.
        """
        save_scene(self, folder, format, image_names, max_points)

    def _moved(self, move: Callable[[Any], Any]) -> Self:
        new = super()._moved(move)
        if sizes := self.__dict__.get("_sizes"):  # not a field: the size of each photo, if they differ
            object.__setattr__(new, "_sizes", sizes)
        return new

    @property
    def extrinsics(self) -> torch.Tensor | None:
        """World-to-camera matrices `[V, 3, 4]` (`[R | t]`, the VGGT / COLMAP convention), from `cam_to_world`."""
        c2w = self.cam_to_world
        if c2w is None:
            return None
        if isinstance(c2w, np.ndarray):
            rt = c2w[:, :3, :3].transpose(0, 2, 1)
            product = matmul32 if c2w.dtype == np.float32 else np.matmul  # float32: summed as torch sums it
            return np.concatenate([rt, product(-rt, c2w[:, :3, 3:])], axis=2)  # ty: ignore[invalid-return-type]
        rt = c2w[:, :3, :3].transpose(1, 2)  # rigid: inverse rotation = transpose
        return torch.cat([rt, -rt @ c2w[:, :3, 3:]], dim=2)


def unproject(depth: torch.Tensor, intrinsics: torch.Tensor, cam_to_world: torch.Tensor | None = None) -> torch.Tensor:
    """World points `[V, H, W, 3]` of depth maps `[V, H, W]` (camera-frame points if `cam_to_world` is `None`).

    NumPy depth maps give NumPy points (without PyTorch).

    Args:
        depth: z-depth per view.
        intrinsics: `[V, 3, 3]` (or `[3, 3]`) OpenCV pixel matrices (pixel centres at integer coordinates).
        cam_to_world: `[V, 4, 4]` camera-to-world matrices, or `None`.
    """
    if isinstance(depth, np.ndarray):
        return _unproject_host(depth, intrinsics, cam_to_world)  # ty: ignore[invalid-return-type] - NumPy in and out
    v, h, w = depth.shape
    k = intrinsics.to(depth).expand(v, 3, 3)
    pts = _camera_points(depth, k)
    if cam_to_world is not None:
        c2w = cam_to_world if cam_to_world.dtype == torch.float64 else cam_to_world.to(depth)  # float64: UTM-sized
        # to the CPU before float64 (MPS has no float64)
        pts = pts.to(c2w.device).to(c2w.dtype)
        pts = pts @ c2w[:, :3, :3].transpose(1, 2)
        shift = c2w[:, None, :3, 3]
        pts = pts.add_(shift) if pts.dtype == shift.dtype else pts + shift
    return pts.reshape(v, h, w, 3)


def _camera_points(depth: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Scale rays in their own buffer and release the pixel grid before applying the pose."""
    v, h, w = depth.shape
    pix = depth.new_empty((h, w, 3))
    pix[..., 0] = torch.arange(w, device=depth.device, dtype=depth.dtype)
    pix[..., 1] = torch.arange(h, device=depth.device, dtype=depth.dtype)[:, None]
    pix[..., 2] = 1
    pts = pix.reshape(1, -1, 3) @ linalg.inv(k).transpose(1, 2)
    # An autocast matmul may have narrowed the rays. Preserve dtype promotion in that case.
    z = depth.reshape(v, -1, 1)
    del pix
    return pts.mul_(z) if pts.dtype == z.dtype else pts * z


def _unproject_host(depth: np.ndarray, intrinsics: Any, cam_to_world: Any) -> np.ndarray:  # noqa: ANN401 - arrays
    """`unproject` in NumPy, in the same dtypes (float64 `cam_to_world`: float64 points)."""
    v, h, w = depth.shape
    k = np.broadcast_to(arrays.to_numpy(intrinsics).astype(depth.dtype, copy=False), (v, 3, 3))
    inv = _inverse_k(k)
    if not (inv[:, 0, 1].any() or inv[:, 1, 0].any() or inv[:, 2, :2].any() or (inv[:, 2, 2] != 1).any()):
        # Without skew, ray x depends only on the column and y only on the row.
        # Sample the diagonal with the same three-term dot products as the full grid.
        axis = np.arange(max(h, w), dtype=depth.dtype)
        rays = np.stack((axis, axis, np.ones_like(axis)), axis=-1) @ inv.transpose(0, 2, 1)
        pts = np.empty((v, h, w, 3), dtype=depth.dtype)
        np.multiply(depth, rays[:, None, :w, 0], out=pts[..., 0])
        np.multiply(depth, rays[:, :h, None, 1], out=pts[..., 1])
        pts[..., 2] = depth
        pts = pts.reshape(v, -1, 3)
    else:
        pix = np.empty((h, w, 3), dtype=depth.dtype)
        pix[..., 0] = np.arange(w, dtype=depth.dtype)
        pix[..., 1] = np.arange(h, dtype=depth.dtype)[:, None]
        pix[..., 2] = 1
        pts = pix.reshape(1, -1, 3) @ inv.transpose(0, 2, 1)
        del pix
        pts *= depth.reshape(v, -1, 1)
    if cam_to_world is not None:
        c2w = arrays.to_numpy(cam_to_world)
        c2w = c2w if c2w.dtype == np.float64 else c2w.astype(depth.dtype, copy=False)
        pts = pts.astype(c2w.dtype, copy=False)
        pts = pts @ c2w[:, :3, :3].transpose(0, 2, 1)
        pts += c2w[:, None, :3, 3]
    return pts.reshape(v, h, w, 3)


def _inverse_k(k: np.ndarray) -> np.ndarray:
    """Inverse of pixel matrices `[V, 3, 3]`, rounded as `torch.linalg.inv` rounds an upper-triangular one."""
    if k[:, 1, 0].any() or k[:, 2, :2].any() or (k[:, 2, 2] != 1).any() or not (k[:, 0, 0] * k[:, 1, 1]).all():
        return np.linalg.inv(k)
    out = np.zeros_like(k)
    rx, ry = 1 / k[:, 0, 0], 1 / k[:, 1, 1]  # LAPACK multiplies by the pivot's reciprocal; a division differs
    cy = -k[:, 1, 2] * ry
    out[:, 0, 0], out[:, 1, 1], out[:, 2, 2], out[:, 1, 2] = rx, ry, 1, cy
    out[:, 0, 1] = -(k[:, 0, 1] * ry) * rx
    out[:, 0, 2] = (-k[:, 0, 2] - k[:, 0, 1] * cy) * rx
    return out


def _drop(points: Any, where: Any) -> Any:  # noqa: ANN401 - tensors or arrays
    """`points` `[..., 3]` with NaN where `where` `[...]` is true (tensors, or NumPy arrays)."""
    if isinstance(points, np.ndarray):
        return np.where(arrays.to_numpy(where)[..., None], points.dtype.type(np.nan), points)
    return points.masked_fill(where[..., None].to(points.device), float("nan"))  # float64: CPU points


def _check_views(shapes: list[tuple[int, ...]]) -> None:
    if any(shape[0] != 1 or shape != shapes[0] for shape in shapes):
        msg = f"the views of a scene must be single images of one size, got {shapes}"
        raise InputError(msg)


class MultiViewModel(core.Model):
    """A loaded multi-view depth model. Call it with the views of one scene (and the cameras the model uses).

    Has the attributes of `fastforks.Model`.
    """

    _runner: Runner

    def __call__(  # noqa: PLR0913 - independent scene priors
        self,
        images: Images,
        *,
        intrinsics: ArrayLike | None = None,
        cam_to_world: ArrayLike | None = None,
        reference: int | Sequence[int] = 0,
        depth_range: tuple[float, float] | None = None,
        depths: ArrayLike | None = None,
    ) -> MultiViewResult:
        """Estimate depth (and whatever else the model produces) for the views of one scene.

        Args:
            images: The `N` views, all the same size: a sequence of images (path, PIL, numpy HWC, torch CHW), or one
                `[N, H, W, 3]` numpy / `[N, 3, H, W]` torch batch. VGGT, VGGT-Omega, Pi3, Pi3X, LoopMap and
                MapAnything also take a sequence of photos of different sizes or with some taken upright (without
                `intrinsics` and `depths`): the maps have the largest height and width, photo `i` at their top left,
                and `mask` is false outside it.
            intrinsics: `[3, 3]` (shared) or `[N, 3, 3]` OpenCV pixel matrices of the views.
            cam_to_world: `[N, 4, 4]` camera-to-world matrices, OpenCV camera axes, any world frame and unit.
            reference: Calibrated MVS (reference-only models): the view(s) to predict, each from all other views.
                Models that predict every view: the view whose camera frame is the world frame of estimated cameras.
            depths: Optional per-view z-depth priors `[N,H,W]` for Pi3X. Zero marks missing depth.
            depth_range: `(near, far)` depth search range in the units of `cam_to_world`, for models that use one.

        Returns:
            The result; `result.views` lists the input view of each entry.

        Raises:
            InputError: Unsupported images, sizes or view count; cameras or a depth range of the wrong shape, passed
                to a model that does not use them, or missing for one that needs them; a bad reference.
        """
        r = self._runner
        canvas = self._mixed(images) if r.mixed_sizes and intrinsics is None and depths is None else None
        x = self._images(images) if canvas is None else canvas.centred()
        n = x.shape[0]
        if n < r.min_views or (r.max_views is not None and n > r.max_views):
            most = "" if r.max_views is None else f" and at most {r.max_views}"
            msg = f"{self.variant.ref} takes at least {r.min_views}{most} views, got {n}"
            raise InputError(msg)
        k = self._camera("intrinsics", r.intrinsics, intrinsics, n, (3, 3), size=(x.shape[-2], x.shape[-1]))
        c2w = self._camera("cam_to_world", r.cam_to_world, cam_to_world, n, (4, 4))
        run_c2w, origin = self._from_first_camera(c2w)
        rng = self._depth_range(depth_range)
        if rng is None and r.range_from_baselines:
            _check_baselines(_host_array(cast("ArrayLike", cam_to_world)))
        refs = self._references(reference, n)
        with self._session():
            # per-scene work (e.g. the features of every view) once for several references; for one, a plain call
            if depths is None:
                predict = (r.scene if len(refs) > 1 else partial(Runner.scene, r))(x, k, run_c2w, rng)
            else:
                predict = self._conditioned_scene(x, k, run_c2w, depths)
            outs = []
            gaussians = mesh = None
            for ref in refs:
                order = None if ref == 0 else _order(ref, n, x)
                maps = predict(order)
                gaussians, mesh = self._gaussians(maps, origin), self._mesh(maps)
                if order is None:  # input order: no gather
                    outs.append(maps)
                    continue
                if r.per_view:
                    maps = {name: _restore(v, order) for name, v in maps.items()}
                outs.append(maps)
        maps = outs[0] if len(outs) == 1 else {name: arrays.cat([o[name] for o in outs]) for name in outs[0]}
        views = tuple(range(n)) if r.per_view else refs
        out = self._check(maps, len(views), (x.shape[-2], x.shape[-1]), () if mesh is None else ("mesh",))
        if canvas is not None:
            out, x = canvas.restore(out), canvas.corner()
        idx: Any = np.asarray(views) if isinstance(x, np.ndarray) else device_tensor(views, device=x.device)
        for name, given in (("intrinsics", k), ("cam_to_world", c2w)):
            if given is not None and name not in out:
                out[name] = given[idx] if isinstance(given, np.ndarray) else given[idx.to(given.device)]
        images_for_output = x if views == tuple(range(n)) else x[idx]
        sizes = None if canvas is None else canvas.sizes
        return self._result(out, views, images_for_output, gaussians=gaussians, mesh=mesh, sizes=sizes)

    def reconstruct_groups(
        self, images: Images, groups: Sequence[Sequence[int]], *, cache_mb: float = 512.0
    ) -> Iterator[MultiViewResult]:
        """Reconstruct overlapping groups of still images, reusing independent image features where possible.

        Each result is one ordinary RGB reconstruction in group order, with view numbers local to the group.
        Its first view sets its camera frame. Groups need no temporal order. Camera and depth priors are omitted.
        Keep the images unchanged while iterating. The encoder can read ahead by up to one group width.

        Args:
            images: Single images or an image batch as in `model(images)`, all of one size.
            groups: Ordered groups of indices into `images`. Consecutive groups of the same length can share work.
            cache_mb: MiB for retained patch features between groups. The current call and outputs use additional
                memory. Zero disables reuse. Resident VGGT and VGGT-Omega CUDA kernels support
                reuse, as does LoopMap without chunking or offload. Other runners process each group independently.
        """
        from fastforks.multiview._groups import reconstruct  # noqa: PLC0415 - load the cache only on demand

        return reconstruct(self, images, groups, cache_mb)

    def _predict_views(
        self, predict: Callable[[torch.Tensor], dict[str, torch.Tensor]], images: Images
    ) -> MultiViewResult:
        """Build an unconditioned scene with the runner's selected output heads."""
        x = self._images(images)
        with self._session():
            maps = predict(x)
        views = tuple(range(len(x)))
        out = self._check(maps, len(x), (x.shape[-2], x.shape[-1]))
        return self._result(out, views, x)

    def _result(  # noqa: PLR0913
        self,
        out: dict[str, torch.Tensor],
        views: tuple[int, ...],
        images: torch.Tensor,
        *,
        gaussians: Gaussians | None = None,
        mesh: Mesh | None = None,
        sizes: Sequence[tuple[int, int]] | None = None,
    ) -> MultiViewResult:
        result = MultiViewResult(
            **{name: out.pop(name, None) for name in _STANDARD if name not in {"gaussians", "mesh"}},
            extras=out,
            views=views,
            kind=self.variant.output_info["kind"],
            model=self.variant.ref,
            backend=self.backend,
            options=self.options,
            gaussians=gaussians,
            mesh=mesh,
        )
        object.__setattr__(result, "_image", images)  # not a field: save colours
        if sizes:
            object.__setattr__(result, "_sizes", sizes)  # (height, width) of each photo, if they differ
        return result

    def example_inputs(
        self, height: int | None = None, width: int | None = None, *, batch: int = 1
    ) -> tuple[torch.Tensor, ...]:
        """Example inputs of `module()` (as the exports trace them): views and the cameras the model requires.

        `batch` is the number of views of the one scene (raised to the model's minimum, 2 for calibrated MVS): shifted
        copies of the synthetic image `[views, 3, height, width]`, then `intrinsics` `[views, 3, 3]`, `cam_to_world`
        `[views, 4, 4]` (a sideways rig) and `depth_range` `[2]` where the model requires them (optional ones are left
        out; the required ones are a prefix of `module()`'s arguments).
        """
        from fastforks._core.export import resolve_size  # noqa: PLC0415

        height, width = resolve_size(self, height, width)
        r = self._runner
        rig = _rig(height, width, max(batch, r.min_views), input_device(self))
        need = [getattr(r, name) == "required" for name in _CAMERAS]
        if need != sorted(need, reverse=True):
            msg = f"{self.variant.ref}: required inputs {_CAMERAS} are not a prefix of module()'s arguments"
            raise NotImplementedError(msg)
        return (rig["images"], *(rig[name] for name, req in zip(_CAMERAS, need, strict=True) if req))

    @property
    def _photos8(self) -> bool:
        """Whether the runner resizes 8-bit photos itself (a compiled one is warm for float32 images)."""
        r = self._runner
        return r.uint8_input and self._device.type in {"cpu", "cuda"} and not hasattr(r, "_ff_eager")

    def _mixed(self, images: Images) -> Canvas | None:
        """The canvas of a sequence of photos of several sizes; `None`: one size, or not a sequence (`_images`)."""
        text = isinstance(images, (str, bytes, bytearray))
        if self._device is arrays.HOST or text or not isinstance(images, Sequence):
            return None
        views = [_as_tensor(v) for v in _decoded(images)]
        if len({v.shape[-2:] for v in views}) <= 1 or any(len(v) != 1 for v in views):
            return None
        from fastforks.multiview._mixed import Canvas  # noqa: PLC0415 - needs torch

        for v in views:
            self._check_size(v)
        if self._photos8 and all(v.dtype == torch.uint8 for v in views):
            return Canvas([to_rgb_batch(v, self._device, keep_uint8=True) for v in views])
        return Canvas(to_rgb_batches(views, self._device))

    def _images(self, images: Images) -> torch.Tensor:
        """The views `[N, 3, H, W]` in `[0, 1]`; 8-bit photos stay uint8 for a runner that resizes them itself."""
        photos = self._photos8
        if isinstance(images, np.ndarray) or arrays.is_tensor(images):
            if images.ndim != _BATCH_DIMS:
                msg = f"a scene is a sequence of images or a [N, H, W, 3] / [N, 3, H, W] batch, got {images.ndim} dims"
                raise InputError(msg)
            x = to_rgb_batch(images, self._device, keep_uint8=photos)
        elif isinstance(images, (str, os.PathLike, bytes, bytearray)) or not isinstance(images, Sequence):
            msg = f"a scene is a sequence of images or one batch, got {type(images).__name__}"
            raise InputError(msg)
        else:
            if not images:
                msg = "a scene needs at least one image"
                raise InputError(msg)
            views = _decoded(images)
            if photos and _rgb8_photos(views):
                x = torch.empty((len(views), 3, *views[0].shape[:2]), dtype=torch.uint8, device=self._device)
                for out, view in zip(x.split(1), views, strict=True):
                    out.copy_(_as_tensor(view).to(self._device, non_blocking=self._device.type == "cuda"))
            else:
                x = to_rgb_stack(views, self._device, _check_views)
        self._check_size(x)
        return x

    def _conditioned_scene(
        self, x: torch.Tensor, k: torch.Tensor | None, poses: torch.Tensor | None, depths: ArrayLike
    ) -> Callable[[torch.Tensor | None], dict[str, torch.Tensor]]:
        """Validate depth priors once, then reorder them with the views for each reference."""
        conditioned = getattr(self._runner, "with_depth", None)
        if conditioned is None:
            msg = f"{self.variant.ref} does not accept depth priors"
            raise InputError(msg)
        try:
            priors = torch.as_tensor(depths, dtype=torch.float32, device=x.device)
        except (RuntimeError, ValueError, TypeError) as e:
            msg = f"invalid depth priors: {e}"
            raise InputError(msg) from e
        if priors.shape != (len(x), *x.shape[-2:]) or not (torch.isfinite(priors) & (priors >= 0)).all():
            msg = "depths must contain finite nonnegative [N,H,W] z-depths at the input resolution"
            raise InputError(msg)

        def predict(order: torch.Tensor | None) -> dict[str, torch.Tensor]:
            if order is None:
                return conditioned(x, k, poses, priors)
            return conditioned(
                x[order], None if k is None else k[order], None if poses is None else poses[order], priors[order]
            )

        return predict

    def _camera(  # noqa: PLR0913 - the camera input, its contract and the image size
        self,
        name: str,
        use: str,
        value: ArrayLike | None,
        n: int,
        shape: tuple[int, int],
        *,
        size: tuple[int, int] | None = None,
    ) -> torch.Tensor | None:
        if value is None:
            if use == "required":
                msg = f"{self.variant.ref} needs {name} ([N, {shape[0]}, {shape[1]}])"
                raise InputError(msg)
            return None
        if use == "unused":
            msg = f"{self.variant.ref} does not use {name}; call it without them"
            raise InputError(msg)
        if self._device is arrays.HOST:  # an array runner (MLX): NumPy throughout, no torch
            return cast("torch.Tensor", _host_camera(name, value, n, shape, size))
        try:  # where the input lives (numpy / lists: checked on the CPU, no GPU sync)
            t = torch.as_tensor(value)
            # float64 poses stay float64 (large world offsets); the models form relative poses before any float32 cast
            t = t.to(torch.float64 if name == "cam_to_world" and t.dtype == torch.float64 else torch.float32)
        except (TypeError, ValueError, RuntimeError) as e:
            msg = f"{name} must be a [N, {shape[0]}, {shape[1]}] array: {e}"
            raise InputError(msg) from e
        if tuple(t.shape[-2:]) != shape or t.ndim not in {2, 3} or (t.ndim == 2 and name != "intrinsics"):  # noqa: PLR2004
            msg = f"{name} must be a [N, {shape[0]}, {shape[1]}] array, got shape {tuple(t.shape)}"
            raise InputError(msg)
        t = t.reshape(-1, *shape)
        if t.shape[0] == 1 and name == "intrinsics":
            t = t.expand(n, *shape)
        if t.shape[0] != n:
            msg = f"{name}: expected {n} matrices, got shape {tuple(t.shape)}"
            raise InputError(msg)
        _check_camera(t, name, size)
        if t.dtype == torch.float64 and self._device.type == "mps":  # no float64 on MPS: kept on the CPU
            return t.cpu().contiguous()
        return to_device(t, self._device).contiguous()  # a pageable upload would sync the host

    def _from_first_camera(self, c2w: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Float64 poses relative to the first camera, and its position; other poses as they are and `None`.

        A runner's float32 then keeps the precision of large world offsets.
        """
        if c2w is None or not str(c2w.dtype).endswith("float64"):
            return c2w, None
        origin = c2w[0, :3, 3]
        near = c2w.copy() if isinstance(c2w, np.ndarray) else c2w.clone()
        near[:, :3, 3] -= origin
        if arrays.is_tensor(near) and near.device.type != self._device.type:  # MPS has no float64 (kept on the CPU)
            near = near.to(self._device, torch.float32)
        return near, origin

    def _depth_range(self, value: tuple[float, float] | None) -> torch.Tensor | None:
        use = self._runner.depth_range
        if value is None:
            if use == "required":
                msg = f"{self.variant.ref} needs depth_range=(near, far)"
                raise InputError(msg)
            return None
        if use == "unused":
            msg = f"{self.variant.ref} does not use a depth range; call it without one"
            raise InputError(msg)
        if self._device is arrays.HOST:
            return cast("torch.Tensor", _host_depth_range(value))
        try:
            t = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
        except (TypeError, ValueError, RuntimeError) as e:
            msg = f"depth_range must be (near, far): {e}"
            raise InputError(msg) from e
        if t.numel() != 2 or not torch.isfinite(t).all() or not 0 < t[0] < t[1]:  # noqa: PLR2004
            msg = f"depth_range must be finite (near, far) with 0 < near < far, got {value}"
            raise InputError(msg)
        return to_device(t, self._device)

    def _references(self, reference: int | Sequence[int], n: int) -> tuple[int, ...]:
        if isinstance(reference, (int, np.integer)) and not isinstance(reference, bool):
            refs = (int(reference),)
        elif self._runner.per_view:
            msg = f"{self.variant.ref} predicts every view: reference must be one int (the world-frame view)"
            raise InputError(msg)
        elif isinstance(reference, Sequence) and reference and all(isinstance(i, (int, np.integer)) for i in reference):
            refs = tuple(int(i) for i in reference)
        else:
            msg = f"reference must be an int or a non-empty sequence of ints, got {reference!r}"
            raise InputError(msg)
        if not all(0 <= i < n for i in refs) or len(set(refs)) != len(refs):
            msg = f"reference views {refs} must be distinct indices in [0, {n})"
            raise InputError(msg)
        return refs

    def _gaussians(self, maps: dict[str, torch.Tensor], origin: torch.Tensor | None) -> Gaussians | None:
        """Pop the runner's `gaussians/*` entries into `Gaussians` (models that predict every view: one reference).

        `origin`: what was subtracted from the camera positions (float64), added to the centres again.
        """
        g = pop_gaussians(maps)
        if g is None:
            return None
        if "gaussians" not in self.variant.outputs:
            msg = f"{self.variant.ref}: runner returned gaussians; card outputs are {list(self.variant.outputs)}"
            raise CardError(msg)
        g = replace(g, antialiased=self._runner.antialiased)
        if origin is None:
            return g
        if isinstance(g.means, np.ndarray):
            return replace(g, means=(g.means + _host_array(origin)).astype(np.float32))
        wide = g.means if g.means.device.type == "mps" else g.means.double()
        return replace(g, means=(wide + origin.to(wide)).float())

    def _mesh(self, maps: dict[str, torch.Tensor]) -> Mesh | None:
        """Pop the runner's `mesh/*` entries (vertices, faces, colours) into a `Mesh`."""
        if "mesh/vertices" not in maps:
            return None
        if "mesh" not in self.variant.outputs:
            msg = f"{self.variant.ref}: runner returned a mesh; card outputs are {list(self.variant.outputs)}"
            raise CardError(msg)
        return Mesh(maps.pop("mesh/vertices"), maps.pop("mesh/faces"), maps.pop("mesh/colors", None))

    def _check(
        self, maps: Mapping[str, torch.Tensor], v: int, hw: tuple[int, int], produced: tuple[str, ...] = ()
    ) -> dict[str, torch.Tensor]:
        """The runner's maps checked (names, shapes with leading dim `v`, bool masks), cast to the result dtypes.

        `produced`: card outputs popped from the maps before (the mesh).
        """
        h, w = hw
        fixed = {
            "depth": (v, h, w),
            "confidence": (v, h, w),
            "mask": (v, h, w),
            "world_points": (v, h, w, 3),
            "intrinsics": (v, 3, 3),
            "cam_to_world": (v, 4, 4),
        }
        shapes = {name: fixed.get(name, (v, *t.shape[1:])) for name, t in maps.items()}
        return self._check_outputs(maps, shapes, produced=produced)


def _order(ref: int, n: int, x: Any) -> Any:  # noqa: ANN401 - tensor or array
    """The view indices with `ref` first, where the views `x` live."""
    order = [ref, *(i for i in range(n) if i != ref)]
    return np.asarray(order) if isinstance(x, np.ndarray) else torch.tensor(order, device=x.device)


def _restore(v: Any, order: Any) -> Any:  # noqa: ANN401 - tensors or arrays
    """Per-view maps of the views in `order`, back in the input order."""
    if isinstance(order, np.ndarray):
        return v[np.argsort(order)]
    return v[torch.argsort(order).to(v.device)]


def _rig(h: int, w: int, n: int, device: torch.device) -> dict[str, torch.Tensor]:
    """`n` shifted copies of the synthetic image, cameras of a sideways rig (0.05 units apart), depth range 1-10."""
    image = synthetic_image(h, w, device)
    k = torch.tensor([[0.9 * w, 0, (w - 1) / 2], [0, 0.9 * w, (h - 1) / 2], [0, 0, 1]], device=device)
    c2w = torch.eye(4, device=device).repeat(n, 1, 1)
    c2w[:, 0, 3] = 0.05 * torch.arange(n, device=device)
    return {
        "images": torch.cat([torch.roll(image, 4 * i, dims=-1) for i in range(n)]),
        "intrinsics": k.expand(n, 3, 3).contiguous(),
        "cam_to_world": c2w,
        "depth_range": torch.tensor([1.0, 10.0], device=device),
    }


def bench_inputs(model: MultiViewModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: `size.views` shifted copies of the synthetic image, plus what the model requires.

    The view count is clamped to the runner's `min_views` / `max_views` (e.g. one view for image-to-3D). Cameras of a
    sideways rig (0.05 units apart) and a depth range of 1-10, passed only where the runner requires them.
    """
    runner = model._runner  # noqa: SLF001 - the task's own runner contract
    views = max(runner.min_views, size.views if runner.max_views is None else min(size.views, runner.max_views))
    rig = _rig(size.height, size.width, views, input_device(model))
    given: dict[str, Any] = {name: rig[name] for name in _CAMERAS if getattr(runner, name) == "required"}
    if "depth_range" in given:
        given["depth_range"] = tuple(given["depth_range"].tolist())
    return (rig["images"],), given


list_models, model_card, load = task_api(TASK, MultiViewModel)


def _check_camera(t: torch.Tensor, name: str, size: tuple[int, int] | None) -> None:
    """`cameras.valid`, and for intrinsics with an image `size` the principal point, on a host copy of `t`.

    One copy of a few matrices instead of ~20 tiny kernels and a host sync on the device.
    """
    host = t if t.device.type == "cpu" else t.cpu()
    if not bool(cameras.valid(host, name)):
        msg = f"{name}: {cameras.problem(host, name)}"
        raise InputError(msg)
    if size is not None:
        _check_principal_point(host, *size)


def _check_baselines(cam_to_world: np.ndarray) -> None:
    """Refuse cameras that all stand in one place."""
    places = cam_to_world[:, :3, 3].astype(np.float64)
    if np.abs(places - places[0]).max() <= 1e-9 * np.abs(places).max():
        msg = "all cameras stand in the same place, so their images show no depth: give other views, or depth_range"
        raise InputError(msg)


def _host_array(value: ArrayLike) -> np.ndarray:
    """A camera input as a NumPy array of numbers (tensors copied to the host; torch is not imported)."""
    a = arrays.to_numpy(value) if arrays.is_tensor(value) else np.asarray(value)
    if a.dtype.kind not in "biuf":
        msg = f"not numbers: dtype {a.dtype}"
        raise TypeError(msg)
    return a


def _is_double(value: object) -> bool:
    """Whether `torch.as_tensor(value)` would be float64: float64 arrays / tensors (or a list of them), not floats."""
    if isinstance(value, (list, tuple)):
        return bool(value) and _is_double(value[0])
    return str(getattr(value, "dtype", "")).endswith("float64")


def _host_camera(
    name: str, value: ArrayLike, n: int, shape: tuple[int, int], size: tuple[int, int] | None
) -> np.ndarray:
    """`MultiViewModel._camera` of a given matrix input for an array runner: the checked `[n, *shape]` NumPy array."""
    try:
        a = _host_array(value)
        # float64 poses stay float64 (large world offsets), as the torch path keeps them
        with np.errstate(over="ignore"):  # beyond float32: inf, refused below
            a = a.astype(np.float64 if name == "cam_to_world" and _is_double(value) else np.float32, copy=False)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"{name} must be a [N, {shape[0]}, {shape[1]}] array: {e}"
        raise InputError(msg) from e
    if tuple(a.shape[-2:]) != shape or a.ndim not in {2, 3} or (a.ndim == 2 and name != "intrinsics"):  # noqa: PLR2004
        msg = f"{name} must be a [N, {shape[0]}, {shape[1]}] array, got shape {tuple(a.shape)}"
        raise InputError(msg)
    a = a.reshape(-1, *shape)
    if a.shape[0] == 1 and name == "intrinsics":
        a = np.broadcast_to(a, (n, *shape))
    if a.shape[0] != n:
        msg = f"{name}: expected {n} matrices, got shape {tuple(a.shape)}"
        raise InputError(msg)
    if problem := cameras.host_problem(a, name):
        msg = f"{name}: {problem}"
        raise InputError(msg)
    if size is not None:
        _check_principal_point(a, *size)
    return np.ascontiguousarray(a)


def _host_depth_range(value: ArrayLike) -> np.ndarray:
    """`MultiViewModel._depth_range` of a given range for an array runner: float32 `[near, far]`."""
    try:
        a = _host_array(value).astype(np.float32).reshape(-1)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"depth_range must be (near, far): {e}"
        raise InputError(msg) from e
    if a.size != 2 or not np.isfinite(a).all() or not 0 < a[0] < a[1]:  # noqa: PLR2004
        msg = f"depth_range must be finite (near, far) with 0 < near < far, got {value}"
        raise InputError(msg)
    return a


def _check_principal_point(k: torch.Tensor | np.ndarray, h: int, w: int) -> None:
    """Normalised or identity matrices (principal point near the corner) are not pixel intrinsics: refuse them.

    Garbage geometry gave NaN points and a device-side assert in a kernel (the CUDA context is dead afterwards).
    """
    cx, cy = k[:, 0, 2], k[:, 1, 2]
    if bool(((cx < 0.1 * w) | (cx > 0.9 * w) | (cy < 0.1 * h) | (cy > 0.9 * h)).any()):
        msg = (
            f"intrinsics: the principal point (K[0, 2], K[1, 2]) must lie inside the image (here {w} x {h} px), "
            "not near a corner: intrinsics are OpenCV pixel matrices, "
            "e.g. [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], not normalised ones or the identity"
        )
        raise InputError(msg)
