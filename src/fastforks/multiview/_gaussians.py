"""3D Gaussians predicted by feed-forward splatting models (`MultiViewResult.gaussians`): PLY export and rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import after_import, lazy

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping, Sequence

    import torch

    ArrayLike = torch.Tensor | np.ndarray | Sequence[Any]
else:
    torch = lazy("torch")


__all__ = ["FIELDS", "PREFIX", "Gaussians", "pop_gaussians"]

PREFIX = "gaussians/"
"""Runner output keys `gaussians/<field>` (leading dim `G`, not `V`) are collected into a `Gaussians`."""
MAX_PLY_SH = 16  # the 3DGS PLY holds SH up to degree 3 (`f_rest` 45 values; INRIA's loader asserts that count)
FIELDS = ("means", "scales", "rotations", "harmonics", "opacities")


@dataclass(frozen=True)
class Gaussians:
    """A 3D Gaussian splatting scene: `G` Gaussians in the result's world frame (OpenCV axes), on the model's device.

    The attributes are tensors, or NumPy arrays where the result holds NumPy outputs.

    Attributes:
        means: Centres `[G, 3]` float32, in the units of the result's `depth` / `cam_to_world`. Float32 is coarse far
            from the origin (0.5 m at UTM northings): subtract an offset from `cam_to_world` first.
        scales: Standard deviations along the principal axes `[G, 3]` float32 (positive, not log).
        rotations: Unit quaternions `[G, 4]` float32, `(w, x, y, z)` (the 3DGS / gsplat order).
        harmonics: Spherical-harmonics colour coefficients `[G, 3, K]` float32 (`K = (degree + 1) ** 2`, RGB first,
            the 3DGS convention: colour = `0.5 + SH(direction)`).
        opacities: Opacities `[G]` float32 in `[0, 1]` (not logit).
        antialiased: How `render` draws small Gaussians: as the model was trained. False: with the 3DGS paper's 0.3 px^2
            blur, as viewers do; True (ReSplat): with 0.1 px^2 and opacities lowered to match.
    """

    means: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor
    harmonics: torch.Tensor
    opacities: torch.Tensor
    antialiased: bool = False
    # Converted with the result, from NumPy arrays too (`NumpyOutputs`). Unannotated: not in `__dataclass_fields__`.
    _holds_outputs = True

    def __len__(self) -> int:
        """Number of Gaussians `G`."""
        return self.means.shape[0]

    @property
    def sh_degree(self) -> int:
        """Spherical-harmonics degree of `harmonics`."""
        return round(self.harmonics.shape[-1] ** 0.5) - 1

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write a binary little-endian `.ply` in the standard 3DGS layout (3DGS viewers, gsplat, SuperSplat).

        Per vertex: `x y z nx ny nz` (normals 0), `f_dc_0..2`, `f_rest_*` (channel-major: all coefficients of red,
        then green, then blue), `opacity` as a logit, `scale_0..2` as logs, `rot_0..3` as `w x y z`. The axes are those
        of the scene (OpenCV: x right, y down, z forward, the COLMAP / 3DGS training convention); viewers that expect
        y up show the scene upside down until it is flipped there. Harmonics above degree 3 are dropped (the 3DGS
        format and its loaders stop at 45 `f_rest` values; AnySplat's degree 4 is scaled by 4e-4 and below).
        The format has no place for `antialiased`: viewers draw such a scene (ReSplat) 2 to 3 dB worse than `render`.

        Raises:
            InputError: The suffix is not `.ply`.
        """
        p = Path(path)
        if p.suffix.lower() != ".ply":
            msg = f"Gaussians are written as .ply, got {p.name!r}"
            raise InputError(msg)
        cols, rest = self._columns()
        names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        names += [f"f_rest_{i}" for i in range(rest.shape[1])]
        names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        data = np.concatenate(cols, 1).astype("<f4")
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(self)}"]
        header += [f"property float {n}" for n in names] + ["end_header", ""]
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            f.write("\n".join(header).encode("ascii"))
            f.write(np.ascontiguousarray(data).tobytes())

    def render(self, cam_to_world: ArrayLike, intrinsics: ArrayLike, height: int, width: int) -> torch.Tensor:
        """Images of the scene from given cameras: RGB in `[0, 1]` on black, on the Gaussians' device.

        The rasterisation of the 3DGS paper (`antialiased`: gsplat's mode of that name), in the `gsraster` kernels on
        NVIDIA GPUs and in plain PyTorch elsewhere (much slower). Harmonics above degree 3 are dropped. Nothing closer
        than 0.01 units is drawn.

        Args:
            cam_to_world: Camera-to-world matrix `[4, 4]`, or `[V, 4, 4]` for several views (e.g. the result's).
            intrinsics: `[3, 3]` pixel matrix of the image to draw (one for all views), or `[V, 3, 3]`.
            height: Image height in pixels.
            width: Image width in pixels.

        Returns:
            `[3, height, width]` float32, or `[V, 3, height, width]` for `[V, 4, 4]` cameras (an array if the
            Gaussians are arrays).

        Raises:
            InputError: Invalid cameras or image size.
        """
        from ._render import draw  # noqa: PLC0415 - imports torch

        return draw(self, cam_to_world, intrinsics, height, width)

    def _columns(self) -> tuple[list[np.ndarray], np.ndarray]:
        """The PLY's vertex columns in file order (host arrays) and the `f_rest` block among them."""
        if isinstance(self.means, np.ndarray):
            eps = np.finfo(np.float32).eps
            sh = np.asarray(self.harmonics, np.float32)[..., :MAX_PLY_SH]
            op = np.clip(np.asarray(self.opacities, np.float32), eps, 1 - eps)
            rest = sh[..., 1:].reshape(len(self), -1)
            logit = np.log(op / (1 - op))[:, None]
            log_scales = np.log(np.maximum(np.asarray(self.scales, np.float32), np.float32(1e-30)))
            zeros = np.zeros((len(self), 3), np.float32)
            means, rotations = np.asarray(self.means), np.asarray(self.rotations)
            return [means, zeros, sh[..., 0], rest, logit, log_scales, rotations], rest
        sh = self.harmonics.detach().float().cpu()[..., :MAX_PLY_SH]
        rest = sh[..., 1:].flatten(1)
        eps = torch.finfo(torch.float32).eps
        op = self.opacities.detach().float().cpu().clamp(eps, 1 - eps)
        cols = [
            self.means.detach().float().cpu(),
            torch.zeros(len(self), 3),
            sh[..., 0],
            rest,
            torch.logit(op)[:, None],
            self.scales.detach().float().cpu().clamp_min(1e-30).log(),
            self.rotations.detach().float().cpu(),
        ]
        return [c.numpy() for c in cols], rest.numpy()


def pop_gaussians(maps: dict[str, torch.Tensor]) -> Gaussians | None:
    """Remove the `gaussians/<field>` entries from a runner's output and build `Gaussians` (`None` if there are none).

    Raises:
        RuntimeError: Some but not all fields, or inconsistent shapes (a runner bug).
    """
    got: Mapping[str, torch.Tensor] = {k[len(PREFIX) :]: maps.pop(k) for k in [k for k in maps if k.startswith(PREFIX)]}
    if not got:
        return None
    g = got["means"].shape[0] if "means" in got else -1
    shapes = {"means": (g, 3), "scales": (g, 3), "rotations": (g, 4), "opacities": (g,)}
    if set(got) != set(FIELDS) or any(tuple(got[k].shape) != s for k, s in shapes.items()):
        found = {k: tuple(v.shape) for k, v in got.items()}
        msg = f"runner gaussians: expected {FIELDS} with leading dim G, got {found}"
        raise RuntimeError(msg)
    h = got["harmonics"]
    if h.ndim != 3 or h.shape[:2] != (g, 3):  # noqa: PLR2004 - [G, 3, K]
        msg = f"runner gaussians: harmonics must be [G, 3, K], got {tuple(h.shape)}"
        raise RuntimeError(msg)
    return Gaussians(**{k: arrays.float32(got[k]) for k in FIELDS})


after_import(
    "torch", lambda: torch.serialization.add_safe_globals([Gaussians])
)  # `torch.load(..., weights_only=True)` of a saved result
