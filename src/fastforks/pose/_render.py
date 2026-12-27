"""Draws the meshes of pose results over their photo: a z-buffer in torch, shaded as Google's GNM viewer does."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy
from fastforks._core.outputs import NumpyOutputs

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F
else:  # the MLX runners name a `MeshLook` without PyTorch
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

COLOR = (50 / 255, 156 / 255, 237 / 255)  # Google's blue
_LIGHT = (-1.0, 1.0, 1.0)  # the way the light goes, with the camera's axes: from the upper right behind the camera
_WRAP = 0.8  # how far the light reaches around the head (0: none beyond 90 degrees)
_NEAR = 1e-3  # metres; triangles that reach behind the camera are left out
_SAMPLES = 2  # per pixel and axis
_FRAGMENTS = 2**23  # pixels tested at once (memory)


@dataclass(frozen=True)
class MeshLook(NumpyOutputs):
    """How a mesh is drawn where a plain blue surface is not enough.

    Attributes:
        faces: `[F, 3]` the triangles drawn.
        colors: `[V, 3]` RGB in 0..1 per vertex.
        lines: `[F, 3]` half the width in metres of the line along the edge opposite each corner (0: none).
    """

    faces: torch.Tensor
    colors: torch.Tensor
    lines: torch.Tensor


def _visible(corners: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The pixels `[N]` (row by row) that triangles cover and the front triangle of each.

    Args:
        corners: `[F, 3, 3]` x, y in pixels (integer centres) and 1 / depth.
        height: Image height.
        width: Image width.
    """
    x, y, near = corners.unbind(-1)
    x0, x1 = x.amin(1).ceil().clamp(0, width), x.amax(1).floor().clamp(-1, width - 1)
    y0, y1 = y.amin(1).ceil().clamp(0, height), y.amax(1).floor().clamp(-1, height - 1)
    columns, rows = (x1 - x0 + 1).clamp(min=0).long(), (y1 - y0 + 1).clamp(min=0).long()
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    count = torch.where(area == 0, 0, columns * rows)
    front = near.new_zeros(height * width)
    owner = torch.full((height * width,), -1, device=x.device)
    group = (count.cumsum(0) - 1).clamp(min=0) // _FRAGMENTS
    for g in range(int(group[-1]) + 1 if len(group) else 0):
        ids = ((group == g) & (count > 0)).nonzero()[:, 0]
        of = torch.repeat_interleave(ids, count[ids])
        starts = count[ids].cumsum(0) - count[ids]
        at = torch.arange(len(of), device=x.device) - torch.repeat_interleave(starts, count[ids])
        px, py = x0[of] + at % columns[of], y0[of] + at // columns[of]
        weights = _weights(corners[of, :, :2], px, py)
        inside = (weights >= 0).all(1)
        of, weights = of[inside], weights[inside]
        pixel = (py[inside] * width + px[inside]).long()
        value = (weights * near[of]).sum(1)
        front.scatter_reduce_(0, pixel, value, "amax")
        won = value == front[pixel]
        owner[pixel[won]] = of[won]
    pixels = (owner >= 0).nonzero()[:, 0]
    return pixels, owner[pixels]


def _weights(corners: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """Barycentric weights `[N, 3]` of pixels in triangles `[N, 3, 2]`."""
    a, b, c = ((corners - torch.stack((px, py), -1)[:, None]).double()).unbind(1)

    def cross(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    parts = torch.stack((cross(b, c), cross(c, a), cross(a, b)), 1)
    return (parts / parts.sum(1, keepdim=True)).float()


def _normals(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Smooth vertex normals `[V, 3]` pointing out of the mesh (weighted by triangle area)."""
    a, b, c = vertices[faces].unbind(1)
    flat = torch.linalg.cross(b - a, c - a)
    outside = (a * flat).sum() - (vertices.mean(0) * flat).sum()  # six times the volume
    total = torch.zeros_like(vertices).index_add_(0, faces.flatten(), flat.repeat_interleave(3, 0))
    return F.normalize(total * outside.sign(), dim=1, eps=1e-20)


def draw(
    image: torch.Tensor,
    vertices: torch.Tensor,
    faces: torch.Tensor,
    camera: torch.Tensor,
    look: MeshLook | None,
) -> torch.Tensor:
    """The meshes over a photo, `[3, H, W]` RGB in 0..1.

    Args:
        image: `[3, H, W]` RGB in 0..1.
        vertices: `[P, V, 3]` in the camera's frame, metres.
        faces: `[F, 3]` the mesh's triangles.
        camera: `[3, 3]` pixel matrix.
        look: Colours and lines, or `None` for a plain surface.
    """
    if image.device.type == "mps":  # no float64 there (`_weights`)
        host = (t.cpu() for t in (image, vertices, faces, camera))
        return draw(*host, None if look is None else look.to("cpu")).to(image.device)
    height, width = (_SAMPLES * n for n in image.shape[-2:])
    people, count = vertices.shape[:2]
    drawn = faces if look is None else look.faces
    normals = torch.cat([_normals(v, faces) for v in vertices])
    points = vertices.flatten(0, 1)
    offsets = torch.arange(people, device=points.device)[:, None, None] * count
    triangles = (drawn + offsets).flatten(0, 1)
    depth = points[:, 2:]
    pixels = (points @ camera.T)[:, :2] / depth
    pixels = (pixels + 0.5) * _SAMPLES - 0.5
    corners = torch.cat((pixels, 1 / depth), 1)[triangles]
    towards = ((normals * points).sum(1)[triangles] < 0).any(1)  # a corner faces the camera
    kept = (towards & (depth[triangles][..., 0] > _NEAR).all(1)).nonzero()[:, 0]
    corners = corners[kept]
    at, owner = _visible(corners, height, width)
    of = kept[owner]
    corners, where = corners[owner], triangles[of]
    weights = _weights(corners[..., :2], (at % width).float(), torch.div(at, width, rounding_mode="floor").float())
    lens = weights * corners[..., 2]
    zoom = lens.sum(1, keepdim=True)  # 1 / depth
    lens = (lens / zoom)[..., None]
    normal = F.normalize((normals[where] * lens).sum(1), dim=1)
    light = F.normalize(points.new_tensor(_LIGHT), dim=0)
    shade = ((-(normal @ light) + _WRAP) / (1 + _WRAP)).clamp(0, 1)[:, None]
    if look is None:
        color = points.new_tensor(COLOR) * shade
    else:
        color = (look.colors.repeat(people, 1)[where] * lens).sum(1) * shade
        # how much of the pixel a line covers: the pixel's distance to each edge against the line's half width there
        x, y = corners[..., :2].unbind(-1)
        edges = torch.hypot(x.roll(-1, 1) - x.roll(1, 1), y.roll(-1, 1) - y.roll(1, 1)).clamp(min=1e-6)
        area = ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])).abs()
        away = weights * area[:, None] / edges
        half = look.lines[of % len(drawn)] * zoom * camera[0, 0] * _SAMPLES
        covered = (torch.minimum(away + 0.5, half) - torch.maximum(away - 0.5, -half)).clamp(0, 1).amax(1)
        color = color * (1 - covered)[:, None]
    fine = image.repeat_interleave(_SAMPLES, 1).repeat_interleave(_SAMPLES, 2).flatten(1)
    fine[:, at] = color.clamp(0, 1).T.to(fine.dtype)
    return F.avg_pool2d(fine.unflatten(1, (height, width))[None], _SAMPLES)[0]
