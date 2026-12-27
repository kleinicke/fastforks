"""NIfTI input and output (`nibabel`, the `nifti` extra): volumes in the axis order the models use, affine kept."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError, MissingDependencyError, install_hint
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    import torch

__all__ = ["VolumeMeta", "read_dicom", "read_nifti", "write_nifti"]

_SAME_DIRECTION = 1e-3  # fixed: of the direction cosines, which files round
_SLICE_GAP = 1.5  # fixed: a missing slice doubles the distance; positions are often rounded to 0.1 mm


@dataclass(frozen=True)
class VolumeMeta:
    """Where a volume of `read_nifti` / `read_dicom` came from; `write_nifti` writes labels back onto that image's grid.

    Attributes:
        spacing: Voxel size in mm along the array's `D`, `H`, `W` axes.
        affine: The image's voxel-to-world affine (4 x 4, RAS mm).
        header: The NIfTI header (built from the series for DICOM).
        shape: The array's `(D, H, W)`.
    """

    __repr__ = short_repr

    spacing: tuple[float, float, float]
    affine: np.ndarray
    header: Any
    shape: tuple[int, int, int]


def _nib() -> Any:  # noqa: ANN401 - the nibabel module
    try:
        import nibabel  # noqa: PLC0415 - optional
    except ImportError as e:
        msg = f"reading and writing NIfTI files needs nibabel: {install_hint('nifti')}"
        raise MissingDependencyError(msg) from e
    return nibabel


def read_nifti(path: str | os.PathLike[str]) -> tuple[np.ndarray, VolumeMeta]:
    """A NIfTI volume as float32 `[D, H, W]` (`[C, D, H, W]` for 4D files) and its `VolumeMeta`.

    The array is the RAS-canonical image (`nibabel.as_closest_canonical`) with the axes reversed, the `(z, y, x)` order
    nnU-Net and TotalSegmentator give their networks; `meta.spacing` follows it. Intensities are scaled by the header
    (`get_fdata`).
    """
    nib = _nib()
    name = os.fspath(path)
    if os.path.isdir(name) or name.lower().endswith((".dcm", ".dicom")):  # noqa: PTH112
        msg = f"{name}: read_nifti reads NIfTI files (.nii, .nii.gz); for a DICOM series folder use read_dicom(folder)"
        raise InputError(msg)
    try:
        img = nib.load(name)
    except nib.filebasedimages.ImageFileError as e:
        msg = f"{name}: not a readable NIfTI file ({e}); expected .nii or .nii.gz"
        raise InputError(msg) from e
    return _canonical(img, name)


def _canonical(img: Any, name: str) -> tuple[np.ndarray, VolumeMeta]:  # noqa: ANN401 - a nibabel image
    nib = _nib()
    can = nib.as_closest_canonical(img)
    data = np.asarray(can.get_fdata(dtype=np.float32))
    if data.ndim == 4:  # noqa: PLR2004 - [x, y, z, c]
        data = data.transpose(3, 2, 1, 0)
    elif data.ndim == 3:  # noqa: PLR2004
        data = data.transpose(2, 1, 0)
    else:
        msg = f"{name}: a {data.ndim}D image; volumes are 3D (or 4D with channels)"
        raise InputError(msg)
    zooms = can.header.get_zooms()[:3]
    spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
    shape = tuple(int(s) for s in data.shape[-3:])
    return np.ascontiguousarray(data), VolumeMeta(spacing, img.affine, img.header, shape)  # ty: ignore[invalid-argument-type]


def read_dicom(path: str | os.PathLike[str]) -> tuple[np.ndarray, VolumeMeta]:
    """A DICOM series (folder of slice files) as float32 `[D, H, W]` and its `VolumeMeta`, like `read_nifti`.

    Same convention as `read_nifti`: RAS-canonical axes `(z, y, x)`, so a DICOM CT needs no flipping. Slices are sorted
    by their position along the slice normal (`ImagePositionPatient`, not file names), pixel values are scaled to
    Hounsfield units (`RescaleSlope` / `RescaleIntercept`), spacing and affine come from the tags. Non-DICOM files in
    the folder are skipped; `write_nifti` writes labels back onto the series' grid. A tilted gantry (head CTs) keeps its
    shear in the affine, with a warning: positions in mm are right, but the voxels are not resampled to right angles.

    Raises:
        InputError: no slices, a damaged file, mixed slice sizes or orientations, duplicate slice positions (several
            series in one folder), or a missing slice.
    """
    nib = _nib()
    root = os.fspath(path)
    ds = _dicom_slices(root)
    iop = np.array([d.ImageOrientationPatient for d in ds], dtype=np.float64)
    if np.abs(iop - iop[0]).max() > _SAME_DIRECTION:
        msg = f"{root}: slices differ in orientation (a localizer in the folder?); give a folder with one series"
        raise InputError(msg)
    row_dir, col_dir = iop[0, :3], iop[0, 3:]  # direction of increasing column index / of increasing row index
    normal = np.cross(row_dir, col_dir)
    origins = np.array([d.ImagePositionPatient for d in ds], dtype=np.float64)
    order = np.argsort(origins @ normal, kind="stable")
    ds, origins = [ds[i] for i in order], origins[order]
    if len({d.pixel_array.shape for d in ds}) != 1:
        msg = f"{root}: slices differ in size (several series in one folder?); give a folder with one series"
        raise InputError(msg)
    arr = np.stack(
        [
            d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
            + float(getattr(d, "RescaleIntercept", 0))
            for d in ds
        ]
    ).astype(np.float32)
    dr, dc = (float(v) for v in ds[0].PixelSpacing)  # row spacing (between rows), column spacing
    if len(ds) > 1:
        dz, step = _slice_step(root, origins, normal, min(dr, dc))
    else:
        dz = float(getattr(ds[0], "SliceThickness", 1.0))
        step = normal * dz
    lps = np.eye(4)
    lps[:3, 0], lps[:3, 1], lps[:3, 2], lps[:3, 3] = row_dir * dc, col_dir * dr, step, origins[0]
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ lps  # DICOM is LPS, NIfTI is RAS
    img = nib.Nifti1Image(np.ascontiguousarray(arr.transpose(2, 1, 0)), affine)  # [x=col, y=row, z=slice]
    img.header.set_zooms((dc, dr, dz))
    vol, meta = _canonical(img, root)
    zooms = np.empty(3)  # nibabel takes the column lengths of a sheared affine: too long between the slices
    zooms[nib.orientations.io_orientation(affine)[:, 0].astype(int)] = dc, dr, dz
    return vol, replace(meta, spacing=tuple(float(z) for z in zooms[::-1]))


def _dicom_slices(root: str) -> list[Any]:
    """The image slices of a folder (or one file), unsorted."""
    try:
        import pydicom  # noqa: PLC0415 - optional
    except ImportError as e:
        msg = f"reading DICOM needs pydicom: {install_hint('dicom')}"
        raise MissingDependencyError(msg) from e
    files = sorted(str(f) for f in Path(root).iterdir() if f.is_file()) if os.path.isdir(root) else [root]  # noqa: PTH112
    ds = []
    for f in files:
        try:
            d = pydicom.dcmread(f, force=False)
        except pydicom.errors.InvalidDicomError:  # a readme, ...
            continue
        except Exception as e:
            msg = f"{f}: unreadable DICOM file ({e or type(e).__name__})"
            raise InputError(msg) from e
        if hasattr(d, "PixelData") and hasattr(d, "ImagePositionPatient"):  # not DICOMDIR
            ds.append(d)
    if not ds:
        msg = f"{root}: no DICOM image slices (with PixelData and ImagePositionPatient) found; give the series folder"
        raise InputError(msg)
    return ds


def _slice_step(root: str, origins: np.ndarray, normal: np.ndarray, pixel: float) -> tuple[float, np.ndarray]:
    """The distance of the slice planes in mm and the vector from one slice's first pixel to the next one's."""
    pos = origins @ normal
    steps = np.diff(pos)
    if steps.min() < 1e-3:  # noqa: PLR2004
        msg = f"{root}: two slices share one position (several series in one folder?); give a folder with one series"
        raise InputError(msg)
    usual = float(np.sort(steps)[(len(steps) - 1) // 2])  # the lower median: of two gaps, the smaller one
    if steps.max() > _SLICE_GAP * usual:
        i = int(np.argmax(steps))
        msg = (
            f"{root}: {steps[i]:.2f} mm between the slices at {pos[i]:.2f} and {pos[i + 1]:.2f} mm, usually "
            f"{usual:.2f} mm: a slice is missing. Volumes need evenly spaced slices"
        )
        raise InputError(msg)
    dz = float(steps.mean())
    step = (origins[-1] - origins[0]) / len(steps)
    shift = float(np.linalg.norm(step - normal * dz))
    if shift * len(steps) > pixel:  # more than a pixel from the first to the last slice
        logging.getLogger("fastforks.volume").warning(
            "%s: each slice is shifted by %.2f mm (tilted gantry): coordinates in mm take it into account, but the "
            "volume itself is sheared, which can cost accuracy", root, shift,
        )  # fmt: skip
        return dz, step
    return dz, normal * dz


def index_to_world(meta: VolumeMeta) -> np.ndarray:
    """4 x 4 affine from an array index `(d, h, w)` of `read_nifti` / `read_dicom` to scanner RAS mm."""
    orn = _nib().orientations
    ornt = orn.io_orientation(meta.affine)  # file axis -> canonical axis and flip
    canon_shape = meta.shape[::-1]  # canonical (x, y, z) = (w, h, d)
    file_shape = [canon_shape[int(a)] for a in ornt[:, 0]]
    canonical = meta.affine @ orn.inv_ornt_aff(ornt, file_shape)
    swap = np.eye(4)[[2, 1, 0, 3]]  # (d, h, w) -> (x, y, z) voxel
    return canonical @ swap


def write_nifti(path: str | os.PathLike[str], labels: np.ndarray | torch.Tensor, meta: VolumeMeta) -> None:
    """Write labels `[D, H, W]` of a `read_nifti` volume as a NIfTI file on that file's grid (affine and header kept).

    Raises:
        InputError: `labels` is not on the grid of `meta`.
    """
    nib = _nib()
    arr = labels.detach().cpu().numpy() if hasattr(labels, "detach") else np.asarray(labels)  # ty: ignore[call-non-callable]
    if tuple(arr.shape) != meta.shape:
        msg = f"labels have shape {tuple(arr.shape)}, the volume of meta has {meta.shape}"
        raise InputError(msg)
    orn = nib.orientations
    back = orn.ornt_transform(orn.axcodes2ornt("RAS"), orn.io_orientation(meta.affine))
    data = orn.apply_orientation(arr.transpose(2, 1, 0), back)
    dtype = np.uint8 if arr.max(initial=0) <= 255 and arr.min(initial=0) >= 0 else np.int16  # noqa: PLR2004
    header = meta.header.copy()
    header.set_data_dtype(dtype)
    out = nib.Nifti1Image(np.ascontiguousarray(data.astype(dtype)), meta.affine, header)
    out.header.set_slope_inter(1, 0)
    nib.save(out, os.fspath(path))
