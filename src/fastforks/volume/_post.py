"""Label volumes after segmentation: connected components, island removal, per-label statistics and meshes.

CPU component labelling uses NumPy. Other operations run in PyTorch on the labels' device. Inputs are a
`VolumeResult` (voxel size and grid from the call) or a `[D, H, W]` label array with `spacing=` or `meta=`.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.io import atomic_write
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.stereo.geometry.mesh import MESH_SUFFIXES, Mesh, marching_cubes
from fastforks.volume._api import VolumeResult
from fastforks.volume._nifti import VolumeMeta, index_to_world
from fastforks.volume._resample import fill_holes as _fill_holes
from fastforks.volume._runs import components as _cpu_components

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    import torch
else:
    torch = lazy("torch")
__all__ = ["LabelStats", "clean", "connected_components", "meshes", "statistics"]

Connectivity = Literal[6, 18, 26]
_BORDER = 3  # voxels: a label this close to the scan's border counts as cut off (as TotalSegmentator's statistics)
_Labels: TypeAlias = "VolumeResult | np.ndarray | torch.Tensor"


@dataclass(frozen=True)
class LabelStats:
    """Size, position and intensity of one label.

    Attributes:
        label: The label value.
        voxels: Number of voxels.
        volume_ml: Volume in millilitres (`voxels` times the voxel volume; 1 ml = 1000 mm^3).
        bbox: `((d0, d1), (h0, h1), (w0, w1))` voxel index ranges (end exclusive), `None` if empty.
        centroid: Centre of mass in mm: scanner RAS coordinates with `meta`, else `index * spacing`; `None` if empty.
        intensity: Mean image value (e.g. HU) inside the label, `None` without an image or if empty.
        intensity_std: Standard deviation of the image values inside the label, `None` like `intensity`.
        cut: The label reaches the border of the scan, so the organ probably continues outside and `volume_ml` is only
            the visible part (TotalSegmentator's own `--statistics` writes 0 for these).
    """

    __repr__ = short_repr

    label: int
    voxels: int
    volume_ml: float
    bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None
    centroid: tuple[float, float, float] | None
    intensity: float | None = None
    intensity_std: float | None = None
    cut: bool = False


def connected_components(mask: np.ndarray | torch.Tensor, connectivity: Connectivity = 26) -> torch.Tensor:
    """Label the connected parts of a 3D mask (as `scipy.ndimage.label`), largest first.

    Args:
        mask: `[D, H, W]` bool (numpy or torch; the result is on its device).
        connectivity: Neighbours that connect: 6 (faces), 18 (faces and edges) or 26 (also corners).

    Returns:
        `[D, H, W]` int32: 0 outside the mask, `1..n` per part in order of decreasing size (ties: first voxel first);
        `torch.bincount(parts.flatten())[1:]` are the sizes.

    Raises:
        InputError: Not a 3D bool mask, or another connectivity.
    """
    m = _as_tensor(mask)
    if m.ndim != 3 or m.dtype != torch.bool:  # noqa: PLR2004
        msg = f"mask must be a [D, H, W] bool array, got {m.dtype} {tuple(m.shape)}"
        raise InputError(msg)
    _check_connectivity(connectivity)
    return _components(m, connectivity)


def clean(  # noqa: PLR0913
    labels: _Labels,
    *,
    min_ml: float | None = None,
    largest: bool = False,
    fill_holes: bool = False,
    connectivity: Connectivity = 26,
    spacing: Sequence[float] | None = None,
) -> _Labels:
    """Remove the small islands of every label (they become background) and optionally fill its holes.

    Args:
        labels: A `VolumeResult`, or `[D, H, W]` integer labels (0 is background).
        min_ml: Drop the parts of a label smaller than this many ml (needs the voxel size).
        largest: Keep only the largest part of each label.
        fill_holes: Background enclosed by a label (6-connected, as `scipy.ndimage.binary_fill_holes`) joins it.
        connectivity: 6, 18 or 26 (see `connected_components`).
        spacing: Voxel size in mm along `D`, `H`, `W` for `min_ml` with a plain array (a `VolumeResult` has it).

    Returns:
        The same kind as `labels` (a `VolumeResult` with the new labels, or a tensor on the labels' device).

    Raises:
        InputError: No `min_ml`, `largest` or `fill_holes`; `min_ml` without a voxel size; labels that are not
            `[D, H, W]` integers.
    """
    lab, sp, _ = _source(labels, spacing, None)
    _check_connectivity(connectivity)
    if min_ml is None and not largest and not fill_holes:
        msg = "clean needs min_ml=, largest=True or fill_holes=True"
        raise InputError(msg)
    min_voxels = 0
    if min_ml is not None:
        if sp is None:
            msg = "min_ml needs a voxel size: a VolumeResult, or spacing=(d, h, w) in mm"
            raise InputError(msg)
        if not math.isfinite(min_ml) or min_ml < 0:
            msg = f"min_ml must be a finite number >= 0, got {min_ml!r}"
            raise InputError(msg)
        min_voxels = math.ceil(min_ml * 1000 / math.prod(sp))
    out = lab.clone()
    for value, box in _boxes(lab).items():
        crop = out[box]
        own = crop == value
        if min_voxels or largest:
            parts = _components(own, connectivity)
            sizes = torch.bincount(parts.reshape(-1).long())
            keep = sizes >= min_voxels
            keep[0] = False
            if largest:
                keep[2:] = False
            gone = own & ~keep[parts.long()]
            crop[gone] = 0
            own &= ~gone
        if fill_holes and bool(own.any()):
            crop[_fill_holes(own) & (crop == 0)] = value
    if isinstance(labels, VolumeResult):
        return dataclasses.replace(labels, labels=out)
    return out


def statistics(
    labels: _Labels,
    image: np.ndarray | torch.Tensor | None = None,
    *,
    spacing: Sequence[float] | None = None,
    meta: VolumeMeta | None = None,
    path: str | os.PathLike[str] | None = None,
) -> dict[str, LabelStats]:
    """Volume, bounding box, centroid and mean intensity of every label.

    Args:
        labels: A `VolumeResult`, or `[D, H, W]` integer labels with `spacing=` or `meta=`.
        image: Optional `[D, H, W]` image on the same grid (the CT in HU) for the intensities.
        spacing: Voxel size in mm along `D`, `H`, `W` (plain arrays; `meta` gives it too).
        meta: The `VolumeMeta` of `read_nifti` / `read_dicom`: centroids in scanner RAS mm.
        path: Optional `.json` file in TotalSegmentator's `--statistics` layout: `{name: {"volume": mm^3,
            "intensity": mean}}` plus the other fields, every class listed.

    Returns:
        `{class name: LabelStats}` for every class of a `VolumeResult` (empty ones with `voxels=0`), or for every
        label present in a plain array (named by its value).

    Raises:
        InputError: No voxel size, or an image / labels of the wrong shape.
    """
    lab, sp, meta = _source(labels, spacing, meta)
    if sp is None:
        msg = "statistics needs the voxel size: a VolumeResult, or spacing= / meta="
        raise InputError(msg)
    voxel_ml = math.prod(sp) / 1000
    if lab.device.type == "mps":  # no float64 there
        lab = lab.cpu()
    values = None
    if image is not None:
        values = _as_tensor(image).to(lab.device, torch.float64)
        if values.shape != lab.shape:
            msg = f"image {tuple(values.shape)} is not on the labels' grid {tuple(lab.shape)}"
            raise InputError(msg)
    names = _names(labels, lab)
    to_world = _to_world(sp, meta)
    out = {}
    boxes = _boxes(lab)
    for value, name in names.items():
        box = boxes.get(value)
        if box is None:
            out[name] = LabelStats(value, 0, 0.0, None, None)
            continue
        own = lab[box] == value
        idx = torch.nonzero(own).to(torch.float64) + torch.tensor([b.start for b in box], dtype=torch.float64,
                                                                   device=own.device)  # fmt: skip
        centre = to_world(idx.mean(0, keepdim=True).cpu().numpy())[0]
        mean = std = None
        if values is not None:
            inside = values[box][own]
            mean, std = float(inside.mean()), float(inside.std(correction=0))
        bbox = tuple((b.start, b.stop) for b in box)
        cut = any(a < _BORDER or b > n - _BORDER for (a, b), n in zip(bbox, lab.shape, strict=True))
        xyz = tuple(float(c) for c in centre)
        out[name] = LabelStats(value, len(idx), len(idx) * voxel_ml, bbox, xyz, mean, std, cut)  # ty: ignore[invalid-argument-type]
    if path is not None:
        table = {name: {"volume": s.volume_ml * 1000, "intensity": s.intensity or 0.0} | dataclasses.asdict(s)
                 for name, s in out.items()}  # fmt: skip
        text = json.dumps(table, indent=2)

        def write(tmp: Path) -> None:
            tmp.write_text(text, encoding="utf-8")

        atomic_write(path, write)
    return out


def meshes(  # noqa: PLR0913
    labels: _Labels,
    folder: str | os.PathLike[str] | None = None,
    *,
    classes: Sequence[str] | None = None,
    smooth: int = 10,
    suffix: str = ".stl",
    spacing: Sequence[float] | None = None,
    meta: VolumeMeta | None = None,
) -> dict[str, Mesh]:
    """A closed surface per label (marching cubes + Taubin smoothing), in mm, optionally written as files.

    With `meta` (a `VolumeResult` of a `read_nifti` / `read_dicom` volume has it) the vertices are scanner RAS
    coordinates, so the meshes overlay the image in viewers that use RAS; 3D Slicer saves models in LPS:
    `mesh.vertices * torch.tensor([-1, -1, 1])` converts (no face flip needed). Without `meta`: `index * spacing`.

    Args:
        labels: A `VolumeResult`, or `[D, H, W]` integer labels with `spacing=` or `meta=`.
        folder: Optional output folder: one `<class name><suffix>` per mesh.
        classes: Class names to mesh (default: every label present).
        smooth: Taubin smoothing iterations (0: the raw voxel surface).
        suffix: File format of `folder`: `.stl`, `.ply`, `.obj` or `.glb`.
        spacing: Voxel size in mm along `D`, `H`, `W` (plain arrays).
        meta: The `VolumeMeta` of `read_nifti` / `read_dicom` (scanner coordinates).

    Returns:
        `{class name: Mesh}` on the labels' device.

    Raises:
        InputError: No voxel size, an unknown class name or suffix.
    """
    lab, sp, meta = _source(labels, spacing, meta)
    if sp is None:
        msg = "meshes needs the voxel size: a VolumeResult, or spacing= / meta="
        raise InputError(msg)
    if suffix not in MESH_SUFFIXES:
        msg = f"suffix must be one of {', '.join(MESH_SUFFIXES)}, got {suffix!r}"
        raise InputError(msg)
    names = _names(labels, lab)
    boxes = _boxes(lab)
    wanted = {v: n for v, n in names.items() if v in boxes}
    if classes is not None:
        by_name = {n: v for v, n in names.items()}
        unknown = [c for c in classes if c not in by_name]
        if unknown:
            msg = f"unknown classes {unknown}; known: {', '.join(list(by_name)[:8])}, ..."
            raise InputError(msg)
        wanted = {by_name[c]: c for c in classes if by_name[c] in boxes}
    a = _affine(sp, meta)
    mirrored = bool(np.linalg.det(a[:3, :3]) < 0)
    affine = torch.tensor(a, dtype=torch.float32, device=lab.device)
    out = {}
    for value, name in wanted.items():
        box = boxes[value]  # nothing of the label outside: pad with one voxel of background
        field = torch.nn.functional.pad((lab[box] == value).float(), (1, 1, 1, 1, 1, 1))
        raw = marching_cubes(field, 0.5, origin=[b.start - 1 for b in box])
        mesh = Mesh(raw.vertices @ affine[:3, :3].T + affine[:3, 3], raw.faces.flip(1) if mirrored else raw.faces)
        out[name] = mesh.smooth(smooth) if smooth else mesh
    if folder is not None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        for name, mesh in out.items():
            mesh.save(Path(folder) / f"{name}{suffix}")
    return out


def _as_tensor(x: np.ndarray | torch.Tensor) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(x))


def _check_connectivity(connectivity: int) -> None:
    if connectivity not in (6, 18, 26):
        msg = f"connectivity must be 6, 18 or 26, got {connectivity!r}"
        raise InputError(msg)


def _source(
    labels: _Labels, spacing: Sequence[float] | None, meta: VolumeMeta | None
) -> tuple[torch.Tensor, tuple[float, float, float] | None, VolumeMeta | None]:
    """The label tensor, voxel size and file grid of a `VolumeResult` or of an array with `spacing=` / `meta=`."""
    if isinstance(labels, VolumeResult):
        if spacing is not None or meta is not None:
            msg = "a VolumeResult has its voxel size and grid; spacing= and meta= are for plain label arrays"
            raise InputError(msg)
        lab, meta, sp = labels.labels, labels.meta, labels.spacing
    else:
        lab = _as_tensor(labels)
        if spacing is not None and meta is not None:
            msg = "give spacing= or meta=, not both"
            raise InputError(msg)
        sp = meta.spacing if meta is not None else spacing
    if lab.ndim != 3 or lab.dtype.is_floating_point or lab.dtype in (torch.bool, torch.complex64, torch.complex128):  # noqa: PLR2004
        msg = f"labels must be a [D, H, W] integer array, got {lab.dtype} {tuple(lab.shape)}"
        raise InputError(msg)
    if meta is not None and tuple(meta.shape) != tuple(lab.shape):
        msg = f"labels {tuple(lab.shape)} are not on the grid of meta {tuple(meta.shape)}"
        raise InputError(msg)
    if sp is not None:
        sp = tuple(float(s) for s in sp)
        if len(sp) != 3 or not all(math.isfinite(s) and s > 0 for s in sp):  # noqa: PLR2004
            msg = f"spacing must be three positive voxel sizes in mm (D, H, W), got {spacing!r}"
            raise InputError(msg)
    return lab, sp, meta


def _names(labels: _Labels, lab: torch.Tensor) -> dict[int, str]:
    if isinstance(labels, VolumeResult):
        return {int(k): str(v) for k, v in sorted(labels.class_names.items()) if int(k) != 0}
    return {int(v): str(int(v)) for v in torch.unique(lab).tolist() if int(v) != 0}


def _boxes(lab: torch.Tensor) -> dict[int, tuple[slice, slice, slice]]:
    """Bounding box (index slices) of every non-zero label, from one pass over the volume."""
    flat = lab.reshape(-1).long()
    present = torch.unique(flat)
    present = present[present != 0]
    if not len(present):
        return {}
    lo, hi = [], []
    n = int(present.max()) + 1
    for axis, size in enumerate(lab.shape):
        shape = [1, 1, 1]
        shape[axis] = size
        coord = torch.arange(size, device=lab.device).reshape(shape).expand(lab.shape).reshape(-1)
        lo.append(torch.full((n,), size, device=lab.device).scatter_reduce(0, flat, coord, "amin"))
        hi.append(torch.full((n,), -1, device=lab.device).scatter_reduce(0, flat, coord, "amax"))
    lo_c, hi_c = torch.stack(lo, 1).tolist(), torch.stack(hi, 1).tolist()
    return {int(v): tuple(slice(a, b + 1) for a, b in zip(lo_c[v], hi_c[v], strict=True)) for v in present.tolist()}  # ty: ignore[invalid-return-type]


def _affine(sp: tuple[float, float, float], meta: VolumeMeta | None) -> np.ndarray:
    """4 x 4 array index `(d, h, w)` -> mm: scanner RAS with `meta`, else `index * spacing`."""
    return index_to_world(meta) if meta is not None else np.diag([*sp, 1.0])


def _to_world(sp: tuple[float, float, float], meta: VolumeMeta | None):  # noqa: ANN202
    a = _affine(sp, meta)
    return lambda idx: idx @ a[:3, :3].T + a[:3, 3]


def _line_min(x: torch.Tensor, axis: int) -> torch.Tensor:
    """Minimum over each voxel and its two neighbours along one axis."""
    out = x.clone()
    n = x.shape[axis]
    if n > 1:
        a = out.narrow(axis, 1, n - 1)
        a.copy_(torch.minimum(a, x.narrow(axis, 0, n - 1)))
        b = out.narrow(axis, 0, n - 1)
        b.copy_(torch.minimum(b, x.narrow(axis, 1, n - 1)))
    return out


def _neighbour_min(x: torch.Tensor, connectivity: int) -> torch.Tensor:
    if connectivity == 26:  # noqa: PLR2004 - the 3 x 3 x 3 box is separable
        return _line_min(_line_min(_line_min(x, 0), 1), 2)
    if connectivity == 18:  # noqa: PLR2004 - offsets with a zero: the union of the three 3 x 3 planes
        a = _line_min(x, 0)
        return torch.minimum(torch.minimum(_line_min(a, 1), _line_min(a, 2)), _line_min(_line_min(x, 1), 2))
    return torch.minimum(torch.minimum(_line_min(x, 0), _line_min(x, 1)), _line_min(x, 2))


def _components(mask: torch.Tensor, connectivity: int) -> torch.Tensor:
    """Link runs on CPU. On accelerators propagate minimum indices with pointer jumping."""
    n = mask.numel()
    if not n or not bool(mask.any()):
        return torch.zeros(mask.shape, dtype=torch.int32, device=mask.device)
    if mask.device.type == "cpu":
        return torch.from_numpy(_cpu_components(mask.numpy(), connectivity))
    outside = torch.tensor(n, device=mask.device)
    lab = torch.where(mask, torch.arange(n, device=mask.device).reshape(mask.shape), outside)
    while True:
        new = torch.where(mask, _neighbour_min(lab, connectivity), outside)
        while True:  # follow each voxel's label to that voxel's label: labels halve their distance to the root
            ext = torch.cat([new.reshape(-1), outside[None]])
            jumped = ext[new]
            if torch.equal(jumped, new):
                break
            new = jumped
        if torch.equal(new, lab):
            break
        lab = new
    roots, inverse, counts = torch.unique(lab[mask], return_inverse=True, return_counts=True)
    order = torch.argsort(counts * (n + 1) - roots, descending=True)  # larger first, then lower first voxel
    rank = torch.empty_like(order)
    rank[order] = torch.arange(1, len(order) + 1, device=mask.device)
    out = torch.zeros(mask.shape, dtype=torch.int32, device=mask.device)
    out[mask] = rank[inverse].to(torch.int32)
    return out
