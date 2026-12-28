"""Photo effects from monocular depth: `refocus` (depth of field), `relight` (a new light) and `parallax` (3D clip).

- `refocus`: the image is split into depth layers by their blur radius (circle of confusion, from the nearness to the
  focus plane), each layer is blurred with a disc in linear light and the layers are composited from far to near
  (premultiplied, normalised by the coverage, so the background does not darken at the subject's edge). A matting
  alpha keeps the subject sharp with a soft edge; bright pixels can be boosted into bokeh discs.
- `relight`: Lambert shading of the surface normals (a model's, or from the 3D points) by a directional light, with
  an ambient term and optional wrap-around ("soft") shading, multiplied onto the image in linear light. No shadows.
- `parallax`: the 3D points (MoGe-2) are splatted into cameras along a path (orbit, dolly, dolly zoom, or given
  poses) with a z-buffer; disocclusions are filled by stretching the background (`fill="stretch"`) or by LaMa.

Plain PyTorch on the device of the depth model (CUDA, CPU, MPS); `refocus` and `relight` take batches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from fastforks._core.errors import InputError
from fastforks._core.image import is_batch, to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.small_linalg import linalg
from fastforks.depth._api import DepthResult
from fastforks.shared.percentile import percentiles

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np
    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.depth._api import DepthModel
    from fastforks.matting._api import MattingModel
    from fastforks.restoration._api import RestorationModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["ParallaxClip", "Refocused", "Relit", "parallax", "refocus", "relight"]

Mode = Literal["auto", "portable", "kernels"]
Path3D = Literal["orbit", "dolly", "dolly_zoom"]

REFOCUS_MODEL = "depth-anything-v2-s"  # Apache-2.0; relative inverse depth is all the blur needs
NORMAL_MODEL = "moge-2-vitb-normal"  # non-commercial weights for normals and metric geometry
_LAYERS = 24  # most depth layers of `refocus`
_LUMA = (0.2126, 0.7152, 0.0722)
_SPLAT_TOL = 0.02  # relative depth within which splats of one pixel are averaged (the same surface)
_BATCH = 8  # parallax frames per render / inpaint call
_RINGS = 8  # stretch rings of one pixel before the coarse-to-fine fill


@dataclass(frozen=True)
class Refocused:
    """Result of `refocus`, on the device of the depth model; shapes for one image (a batch adds a leading `B`).

    Attributes:
        image: `[3, H, W]` float32 RGB in `[0, 1]`, the refocused photo.
        radius: `[H, W]` float32, the blur radius of each pixel in pixels (the circle of confusion): positive in
            front of the focus plane, negative behind it.
        nearness: `[H, W]` float32 in `[0, 1]`, the normalised inverse depth the blur follows (0: the farthest, 1:
            the nearest; 1st and 99th percentile of the image).
        focus: `[]` (`[B]`) float32, the nearness of the focus plane.
        alpha: `[H, W]` float32 subject alpha that was kept sharp, or None.
    """

    image: torch.Tensor
    radius: torch.Tensor
    nearness: torch.Tensor
    focus: torch.Tensor
    alpha: torch.Tensor | None

    __repr__ = short_repr


@dataclass(frozen=True)
class Relit:
    """Result of `relight`, on the device of the normal model; shapes for one image (a batch adds a leading `B`).

    Attributes:
        image: `[3, H, W]` float32 RGB in `[0, 1]`, the relit photo.
        shading: `[H, W]` float32, the new shading `ambient + (1 - ambient) * lambert` (1 where no normal is known).
        normals: `[H, W, 3]` float32 unit normals in the camera frame (x right, y down, z forward), facing the
            camera; 0 where unknown.
    """

    image: torch.Tensor
    shading: torch.Tensor
    normals: torch.Tensor

    __repr__ = short_repr


@dataclass(frozen=True)
class ParallaxClip:
    """Result of `parallax`: the frames of the camera move, on the CPU (it grows with the clip length).

    Attributes:
        frames: `[N, 3, H, W]` uint8 RGB at the input size.
        holes: `[N, H, W]` bool, pixels no input pixel reached (disocclusions, borders), filled by `fill`.
        poses: `[N, 4, 4]` float32 world-to-camera transforms (OpenCV axes; world = the input camera, so a pose maps
            input-camera points into the new camera).
        intrinsics: `[N, 3, 3]` float32 pinhole matrices of the frames (they change only for `"dolly_zoom"`).
    """

    frames: torch.Tensor
    holes: torch.Tensor
    poses: torch.Tensor
    intrinsics: torch.Tensor

    __repr__ = short_repr


def refocus(  # noqa: PLR0913 - the photo and the lens options
    image: ImageLike,
    *,
    focus: tuple[float, float] | float | None = None,
    aperture: float = 0.02,
    highlights: float = 0.0,
    subject: str | MattingModel | torch.Tensor | np.ndarray | None = None,
    depth: str | DepthModel | DepthResult = REFOCUS_MODEL,
    mode: Mode = "auto",
    device: str | torch.device | None = None,
) -> Refocused:
    """Change the depth of field of a photo: blur by depth around a focus plane, as a wide-aperture lens would.

    ```python
    out = depth.refocus("portrait.jpg", focus=(420, 310), aperture=0.03)  # focus on pixel (x, y)
    out = depth.refocus("portrait.jpg", subject="birefnet-lite", highlights=3)  # sharp subject, bright bokeh discs
    out.image  # [3, H, W] float32 in [0, 1]
    ```

    Args:
        image: Photo (path, PIL, numpy HWC, torch CHW) or a batch (`[B, H, W, 3]` / `[B, 3, H, W]`).
        focus: Pixel `(x, y)` to focus on (the median nearness around it), a nearness in `[0, 1]` (0: the farthest
            part of the image, 1: the nearest), or None: the subject (if given), else the image centre.
        aperture: Blur radius per unit of nearness away from the focus plane, as a share of the image diagonal
            (0.02: a 1920 x 1080 photo focused on its nearest point blurs its farthest by 44 px). 0: no blur.
        highlights: Gain for bright pixels that are out of focus (0: none; 2 to 5: bright bokeh discs).
        subject: Matting model id (`"birefnet-lite"`, MIT) or loaded `MattingModel`, or an alpha `[H, W]` /
            `[B, H, W]` in `[0, 1]`: this subject stays sharp with a soft edge; None: none.
        depth: Depth model id, a loaded `DepthModel` or the `DepthResult` of this image (any kind; the blur grows
            with inverse depth, so relative depth without a known shift, such as Marigold's, blurs by its order
            only). The default Depth Anything V2 small is Apache-2.0.
        mode: Backend of models loaded from ids.
        device: Device of models loaded from ids (default: the best available); the blur runs there.

    Returns:
        The `Refocused` photo.

    Raises:
        InputError: A negative or non-finite `aperture` / `highlights`, a `focus` outside the image or `[0, 1]`, a
            depth result or alpha of another size, or a depth result without depth.
    """
    if not (math.isfinite(aperture) and aperture >= 0 and math.isfinite(highlights) and highlights >= 0):
        msg = f"aperture and highlights must be finite numbers >= 0, got {aperture} and {highlights}"
        raise InputError(msg)
    x, res, single = _depth_input(image, depth, mode, device)
    b, _, h, w = x.shape
    near = _nearness(res, b, h, w, x.device)
    alpha = None if subject is None else _alpha(subject, x, mode)
    nf = _focus(focus, near, alpha)
    coc = aperture * math.hypot(h, w) * (near - nf[:, None, None])
    lin = _linear(x)
    if highlights:
        luma = torch.einsum("bchw,c->bhw", lin, torch.tensor(_LUMA, device=x.device))
        boost = ((luma - 0.6) / 0.4).clamp(0, 1) ** 2 * (coc.abs() / 4).clamp(max=1)
        lin = lin * (1 + highlights * boost)[:, None]
    out = _srgb(_layered_blur(lin, coc, alpha))
    if single:
        return Refocused(out[0], coc[0], near[0], nf[0], None if alpha is None else alpha[0])
    return Refocused(out, coc, near, nf, alpha)


def relight(  # noqa: PLR0913 - the photo and the light
    image: ImageLike,
    light: Sequence[float] = (-1.0, -1.0, -1.0),
    *,
    strength: float = 0.8,
    ambient: float = 0.3,
    soft: float = 0.0,
    color: Sequence[float] = (1.0, 1.0, 1.0),
    normals: str | DepthModel | DepthResult = NORMAL_MODEL,
    mode: Mode = "auto",
    device: str | torch.device | None = None,
) -> Relit:
    """Light a photo from a new direction: Lambert shading of the surface normals, multiplied in linear light.

    ```python
    out = depth.relight("room.jpg", light=(1, -1, -0.5))  # from the top right, slightly from the front
    out.image, out.shading  # [3, H, W] in [0, 1], [H, W]
    ```

    The photo keeps its own shading (it is not removed first); `strength` mixes the new shading in. Shadows are not
    cast.

    Args:
        image: Photo (path, PIL, numpy HWC, torch CHW) or a batch.
        light: Direction from the scene towards the light in camera axes (x right, y down, z away from the camera):
            `(0, 0, -1)` is a light at the camera, `(-1, -1, -1)` one at the top left in front. Any length but 0.
        strength: Share of the new shading in `[0, 1]` (0: the photo unchanged, 1: only the new light).
        ambient: Light that reaches every surface, in `[0, 1]` (the shading of surfaces facing away).
        soft: Wrap-around shading in `[0, 1]` (0: Lambert, 1: the light reaches round to the terminator's back).
        color: Light colour, linear RGB multipliers (`(1, 0.85, 0.7)`: warm; above 1 brightens).
        normals: Depth model id with normals or points (default MoGe-2, non-commercial weights),
            a loaded `DepthModel` (MoGe loaded with `normals=True` gives its normal head, else the normals
            come from the points) or the `DepthResult` of this image (normals, points, or depth with intrinsics).
        mode: Backend of a model loaded from an id.
        device: Device of a model loaded from an id (default: the best available).

    Returns:
        The `Relit` photo.

    Raises:
        InputError: A zero `light`, `strength` / `ambient` / `soft` outside `[0, 1]`, a `color` that is not three
            numbers >= 0, a depth result of another size or without normals, points or depth with intrinsics.
    """
    vec = torch.tensor([float(v) for v in light], dtype=torch.float32)
    rgb = torch.tensor([float(v) for v in color], dtype=torch.float32)
    if vec.shape != (3,) or not torch.isfinite(vec).all() or float(vec.norm()) == 0:
        msg = f"light must be a direction (x, y, z) other than (0, 0, 0), got {tuple(light)}"
        raise InputError(msg)
    if rgb.shape != (3,) or not torch.isfinite(rgb).all() or bool((rgb < 0).any()):
        msg = f"color must be three linear RGB numbers >= 0, got {tuple(color)}"
        raise InputError(msg)
    if not all(0 <= v <= 1 for v in (strength, ambient, soft)):
        msg = f"strength, ambient and soft must be in [0, 1], got {strength}, {ambient} and {soft}"
        raise InputError(msg)
    x, res, single = _depth_input(image, normals, mode, device, normals=True)
    b, _, h, w = x.shape
    n = _normals(res, b, h, w, x.device)
    known = n.norm(dim=-1) > 0.5  # noqa: PLR2004
    lam = ((n @ (vec / vec.norm()).to(x.device) + soft) / (1 + soft)).clamp(min=0)
    shading = torch.where(known, ambient + (1 - ambient) * lam, 1.0)
    gain = 1 - strength + strength * shading[:, None] * rgb.to(x.device)[None, :, None, None]
    out = _srgb(_linear(x) * torch.where(known[:, None], gain, 1.0))
    maps = (out, shading, n)
    return Relit(*(m[0] for m in maps)) if single else Relit(*maps)


def parallax(  # noqa: PLR0913 - the photo, the path and the fill
    image: ImageLike,
    path: Path3D | torch.Tensor | np.ndarray = "orbit",
    *,
    frames: int = 60,
    amount: float = 0.05,
    fill: Literal["stretch", "inpaint"] = "stretch",
    inpaint: str | RestorationModel = "big-lama",
    depth: str | DepthModel | DepthResult = NORMAL_MODEL,
    mode: Mode = "auto",
    device: str | torch.device | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ParallaxClip:
    """A 3D camera move from one photo ("2.5D parallax"): the photo's 3D points rendered along a camera path.

    ```python
    clip = depth.parallax("street.jpg", "orbit", frames=90, amount=0.04)
    clip.frames  # [90, 3, H, W] uint8, starts and ends at the photo (a seamless loop)
    clip = depth.parallax("street.jpg", "dolly_zoom", amount=0.3, fill="inpaint")  # LaMa fills the gaps
    ```

    Args:
        image: One photo (path, PIL, numpy HWC, torch CHW).
        path: `"orbit"` (the camera circles in the image plane, looking at the scene's median depth), `"dolly"`
            (forward and back), `"dolly_zoom"` (back and forth while the focal length keeps the median depth's size:
            the background grows), or `[N, 4, 4]` world-to-camera poses (world = the input camera, OpenCV axes).
        frames: Number of frames of a named path (it loops: the last frame leads back to the first).
        amount: Camera travel of a named path, as a share of the scene's median depth (0.03 to 0.1; dolly zoom: up
            to 0.5).
        fill: How pixels no input pixel reaches are filled: `"stretch"` (the farther neighbouring surface is
            stretched over them; fast, stable over time) or `"inpaint"` (LaMa per frame; it may flicker).
        inpaint: Inpainting model id or a loaded `RestorationModel` for `fill="inpaint"` (default `big-lama`,
            Apache-2.0).
        depth: Depth model id with 3D points (default MoGe-2, non-commercial weights), a loaded `DepthModel` or the
            `DepthResult` of this photo (points, or depth with intrinsics). Pixels without a valid point (the sky
            MoGe masks) move as a plane behind the whole scene.
        mode: Backend of models loaded from ids.
        device: Device of models loaded from ids (default: the best available); the frames are rendered there.
        progress: Called as `progress(done, total)` after each batch of rendered frames; an exception raised in it
            stops the render.

    Returns:
        The `ParallaxClip` (on the CPU: frames and holes take 4 bytes per pixel and frame, 8 MB per 1080p frame).

    Raises:
        InputError: A batch, an unknown path, poses that are not `[N, 4, 4]`, `frames < 2`, a non-positive `amount`,
            an unknown `fill`, or a depth result of another size or without 3D points (relative depth such as
            Depth Anything V2 has none: use a MoGe-2 model).
    """
    if is_batch(image):
        msg = "parallax takes one image; call it once per image"
        raise InputError(msg)
    if fill not in ("stretch", "inpaint"):
        msg = f"fill must be 'stretch' or 'inpaint', got {fill!r}"
        raise InputError(msg)
    x, res, _ = _depth_input(image, depth, mode, device)
    _, _, h, w = x.shape
    pts, k = (m[0] for m in _points(res, 1, h, w, x.device))
    valid = torch.isfinite(pts).all(-1) & (pts[..., 2] > 0)
    if res.mask is not None:
        valid &= _batch_map(res.mask, (1, h, w), x.device)[0].bool()
    if not bool(valid.any()):
        msg = "parallax: the depth result has no valid 3D point"
        raise InputError(msg)
    poses, ks = _path(path, frames, amount, float(pts[..., 2][valid].median()), k)
    v, u = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    ray = torch.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], torch.ones_like(k[0, 0].expand(h, w))), -1)
    pts = torch.where(valid[..., None], pts, ray * 2 * float(pts[..., 2][valid].max()))  # sky: a plane behind all
    model = None
    if fill == "inpaint":
        from fastforks import restoration  # noqa: PLC0415 - the task module, only for this fill

        model = restoration.load(inpaint, mode=mode, device=x.device) if isinstance(inpaint, str) else inpaint
    out, holes = [], []
    p, c = pts.reshape(-1, 3), x[0].permute(1, 2, 0).reshape(-1, 3)
    for i in range(0, len(poses), _BATCH):
        views = [
            _splat(p, c, poses[j].to(x.device), ks[j].to(x.device), (h, w))
            for j in range(i, i + _BATCH)
            if j < len(poses)
        ]
        img, z, hole = (torch.stack(v) for v in zip(*views, strict=True))
        filled = _stretch(img, z, hole) if model is None else _inpaint(model, img, hole)
        out.append((filled * 255).round().byte().cpu())
        holes.append(hole.cpu())
        if progress is not None:
            progress(min(i + _BATCH, len(poses)), len(poses))
    return ParallaxClip(torch.cat(out), torch.cat(holes), poses, ks)


# --- inputs ---


def _depth_input(
    image: ImageLike,
    depth: str | DepthModel | DepthResult,
    mode: Mode,
    device: str | torch.device | None,
    *,
    normals: bool = False,
) -> tuple[torch.Tensor, DepthResult, bool]:
    """The image `[B, 3, H, W]` on the depth device, the depth result of it and whether the image was single.

    `normals`: a model id with a normal head (MoGe's option `normals`) is loaded with it.
    """
    if isinstance(depth, DepthResult):
        maps = [m for m in (depth.depth, depth.inverse_depth, depth.points, depth.normals) if m is not None]
        dev = torch.device(device) if device is not None else maps[0].device if maps else torch.device("cpu")
        return to_rgb_batch(image, dev), depth, not is_batch(image)
    from fastforks.depth._api import load, model_card  # noqa: PLC0415 - the task loader

    if isinstance(depth, str):
        opts: dict[str, Any] = {"normals": True} if normals and "normals" in model_card(depth).options else {}
        model = load(depth, mode=mode, device=device, **opts)
    else:
        model = depth
    x = to_rgb_batch(image, model.device)
    return x, model(x), not is_batch(image)


def _batch_map(m: torch.Tensor, bhw: tuple[int, int, int], device: torch.device, *, channels: int = 0) -> torch.Tensor:
    """A result map `[H, W(, C)]` / `[B, H, W(, C)]` as `[B, H, W(, C)]` float32 on `device`."""
    b, h, w = bhw
    m = m.to(device=device, dtype=torch.float32)
    m = m[None] if m.dim() == 2 + bool(channels) else m
    if m.shape[1:3] != (h, w) or m.shape[0] not in (1, b):
        msg = f"the depth result has maps of {tuple(m.shape)}, the image is {b} x {h} x {w}; pass the result of it"
        raise InputError(msg)
    return m.expand(b, *m.shape[1:])


def _nearness(res: DepthResult, b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Inverse depth normalised per image to its 1st..99th percentile, `[B, H, W]` in `[0, 1]` (unknown: 0).

    Depth with an unknown shift (affine, log) has no inverse: its negative keeps the order.
    """
    if res.inverse_depth is not None:
        inv = _batch_map(res.inverse_depth, (b, h, w), device)
    elif res.depth is not None or res.points is not None:
        z = (
            _batch_map(res.depth, (b, h, w), device)
            if res.depth is not None
            else _batch_map(res.points, (b, h, w), device, channels=3)[..., 2]  # ty: ignore[invalid-argument-type]
        )
        inv = -z if res.kind in ("affine_invariant", "affine_invariant_log") else 1 / z.clamp(min=1e-6)
    else:
        msg = "the depth result has no depth, inverse depth or points"
        raise InputError(msg)
    ok = torch.isfinite(inv)
    if res.mask is not None:
        ok &= _batch_map(res.mask, (b, h, w), device).bool()
    out = torch.zeros_like(inv)
    for i in range(b):
        v = inv[i][ok[i]]
        if v.numel() == 0:
            continue
        v = v[:: max(1, v.numel() // 1_000_000)]  # quantile has a size limit
        lo, hi = percentiles(v, torch.tensor([0.01, 0.99], device=device))
        out[i] = ((inv[i] - lo) / (hi - lo).clamp(min=1e-12)).clamp(0, 1)
    return torch.where(ok, out, 0.0)


def _alpha(subject: str | MattingModel | torch.Tensor | np.ndarray, x: torch.Tensor, mode: Mode) -> torch.Tensor:
    b, _, h, w = x.shape
    if isinstance(subject, str) or hasattr(subject, "variant"):
        from fastforks import matting  # noqa: PLC0415 - the task module, only with a matting subject

        model = matting.load(subject, mode=mode, device=x.device) if isinstance(subject, str) else subject
        a = cast("MattingModel", model)(x).alpha
    else:
        a = torch.as_tensor(subject)
    if a.dim() not in (2, 3) or a.shape[-2:] != (h, w):
        msg = f"subject alpha must be [H, W] or [B, H, W] at the image size {h} x {w}, got {tuple(a.shape)}"
        raise InputError(msg)
    a = a.to(device=x.device, dtype=torch.float32)
    return _batch_map(a / 255 if a.max() > 1 else a, (b, h, w), x.device).clamp(0, 1)


def _focus(focus: tuple[float, float] | float | None, near: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
    """Nearness of the focus plane per image, `[B]`."""
    b, h, w = near.shape
    if isinstance(focus, (int, float)):
        if not 0 <= focus <= 1:
            msg = f"focus as a number is a nearness in [0, 1] (0: farthest, 1: nearest), got {focus}"
            raise InputError(msg)
        return torch.full((b,), float(focus), device=near.device)
    if focus is not None:
        fx, fy = (float(v) for v in focus)
        if not (0 <= fx <= w - 1 and 0 <= fy <= h - 1):
            msg = f"focus pixel {(fx, fy)} is outside the image of {w} x {h} px"
            raise InputError(msg)
        r = max(2, round(0.01 * max(h, w)))
        x0, y0 = round(fx), round(fy)
        window = near[:, max(0, y0 - r) : y0 + r + 1, max(0, x0 - r) : x0 + r + 1]
        return window.reshape(b, -1).median(1).values
    out = near[:, h // 2 - h // 20 : h // 2 + h // 20 + 1, w // 2 - w // 20 : w // 2 + w // 20 + 1]
    out = out.reshape(b, -1).median(1).values
    if alpha is not None:
        for i in range(b):
            v = near[i][alpha[i] > 0.5]  # noqa: PLR2004
            if v.numel():
                out[i] = v.median()
    return out


def _normals(res: DepthResult, b: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Unit normals `[B, H, W, 3]` facing the camera (0 where unknown)."""
    pts = None
    if res.points is not None:  # normals need no intrinsics; a scale and 3-D shift does not turn them
        pts = _batch_map(res.points, (b, h, w), device, channels=3)
    elif res.depth is not None and res.intrinsics is not None:
        pts = _points(res, b, h, w, device)[0]
    if res.normals is not None:
        n = _batch_map(res.normals, (b, h, w), device, channels=3)
    elif pts is not None:
        n = torch.linalg.cross(_diff(pts, 2), _diff(pts, 1))
    else:
        msg = "relight needs normals, points or depth with intrinsics; use a MoGe-2 model (e.g. moge-2-vitb-normal)"
        raise InputError(msg)
    n = torch.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0)
    n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    shifted = res.points is not None and res.kind == "affine_invariant"  # an unknown shift moves the camera centre
    view = -pts if pts is not None and not shifted else torch.tensor([0.0, 0.0, -1.0], device=device).expand_as(n)
    n = torch.where((n * torch.nan_to_num(view)).sum(-1, keepdim=True) < 0, -n, n)  # face the camera
    if res.mask is not None:
        n = n * _batch_map(res.mask, (b, h, w), device)[..., None]
    return n


def _diff(p: torch.Tensor, dim: int) -> torch.Tensor:
    """Central differences of `[B, H, W, 3]` along H (`dim=1`) or W (`dim=2`), one-sided at the borders."""
    n = p.shape[dim]
    hi = torch.cat((p.narrow(dim, 1, n - 1), p.narrow(dim, n - 1, 1)), dim)
    lo = torch.cat((p.narrow(dim, 0, 1), p.narrow(dim, 0, n - 1)), dim)
    return hi - lo


def _points(res: DepthResult, b: int, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Camera-frame points `[B, H, W, 3]` and intrinsics `[B, 3, 3]`."""
    k = None if res.intrinsics is None else res.intrinsics.to(device=device, dtype=torch.float32)
    if k is not None:
        k = k.expand(b, 3, 3)
    if res.points is not None and res.kind != "affine_invariant":
        pts = _batch_map(res.points, (b, h, w), device, channels=3)
        return pts, (k if k is not None else _fit_pinhole(pts))
    if res.depth is not None and k is not None:
        z = _batch_map(res.depth, (b, h, w), device)
        v, u = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        x = (u - k[:, 0, 2, None, None]) / k[:, 0, 0, None, None] * z
        y = (v - k[:, 1, 2, None, None]) / k[:, 1, 1, None, None] * z
        return torch.stack((x, y, z), -1), k
    why = "its points have an unknown 3-D shift" if res.points is not None else f"{res.kind} depth has no intrinsics"
    msg = (
        f"{res.model}: 3D points need camera-frame points or depth with intrinsics ({why}); use a MoGe-2 model "
        "(e.g. moge-2-vitb-normal)"
    )
    raise InputError(msg)


def _fit_pinhole(pts: torch.Tensor) -> torch.Tensor:
    """Pinhole intrinsics `[B, 3, 3]` that best project camera-frame points `[B, H, W, 3]` onto their pixels.

    Least squares of `u = fx X / Z + cx` and `v = fy Y / Z + cy`, for models that give points but no intrinsics.
    """
    b, h, w, _ = pts.shape
    v, u = torch.meshgrid(
        torch.arange(h, device=pts.device, dtype=torch.float32),
        torch.arange(w, device=pts.device, dtype=torch.float32),
        indexing="ij",
    )
    k = torch.eye(3, device=pts.device).repeat(b, 1, 1)
    for i in range(b):
        p = pts[i].reshape(-1, 3)
        ok = torch.isfinite(p).all(1) & (p[:, 2] > 1e-6)  # noqa: PLR2004
        if int(ok.sum()) < 16:  # noqa: PLR2004
            msg = "3D points: fewer than 16 points in front of the camera; the depth model found no geometry"
            raise InputError(msg)
        for axis, pix in ((0, u), (1, v)):
            a = torch.stack((p[ok, axis] / p[ok, 2], torch.ones_like(p[ok, 2])), 1)
            f, c = linalg.lstsq(a, pix.reshape(-1)[ok][:, None]).solution[:, 0]
            k[i, axis, axis], k[i, axis, 2] = f, c
    return k


# --- refocus ---


def _linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp(min=0) + 0.055) / 1.055) ** 2.4)  # noqa: PLR2004


def _srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)  # noqa: PLR2004


def _layered_blur(lin: torch.Tensor, coc: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
    """Disc blur per depth layer, composited far to near over the coverage (premultiplied)."""
    lo, hi = float(coc.min()), float(coc.max())
    if max(abs(lo), abs(hi)) < 0.5:  # noqa: PLR2004 - all in focus
        return lin
    step = max(hi - lo, 1.0) / max(min(_LAYERS, math.ceil(hi - lo) + 1) - 1, 1)
    k0 = math.floor(lo / step)  # layer centres k * step: one is 0, so the focus plane stays sharp
    pos = coc / step - k0
    keep = 1 - alpha if alpha is not None else None
    pad = math.ceil(max(abs(lo), abs(hi))) + 1
    acc = torch.zeros(lin.shape[0], 4, *lin.shape[2:], device=lin.device)
    sharp = None if alpha is None else torch.cat((lin * alpha[:, None], alpha[:, None]), 1)  # the subject layer
    for i in range(math.ceil(hi / step) - k0 + 1):
        centre = (k0 + i) * step
        if sharp is not None and centre > 0:
            acc, sharp = _over(sharp, acc), None
        weight = (1 - (pos - i).abs()).clamp(min=0)
        if keep is not None:
            weight = weight * keep
        if not bool(weight.any()):
            continue
        layer = torch.cat((lin * weight[:, None], weight[:, None]), 1)
        acc = _over(_disc_blur(layer, abs(centre), pad), acc)
    if sharp is not None:
        acc = _over(sharp, acc)
    cover = acc[:, 3:]
    return torch.where(cover > 1e-4, acc[:, :3] / cover.clamp(min=1e-4), lin)  # noqa: PLR2004


def _over(layer: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
    return layer + (1 - layer[:, 3:]) * acc


def _disc_blur(x: torch.Tensor, radius: float, pad: int) -> torch.Tensor:
    """Convolve `[B, C, H, W]` with an antialiased disc of `radius` pixels (FFT; zeros outside the image)."""
    if radius < 0.5:  # noqa: PLR2004
        return x
    h, w = x.shape[-2:]
    hp, wp = h + 2 * pad, w + 2 * pad
    yy = torch.arange(hp, device=x.device)
    xx = torch.arange(wp, device=x.device)
    d = torch.hypot(torch.minimum(yy, hp - yy)[:, None].float(), torch.minimum(xx, wp - xx)[None].float())
    k = (radius + 0.5 - d).clamp(0, 1)
    spectrum = torch.fft.rfft2(tf.pad(x, (pad, pad, pad, pad))) * torch.fft.rfft2(k / k.sum())
    return torch.fft.irfft2(spectrum, s=(hp, wp))[..., pad : pad + h, pad : pad + w]


# --- parallax ---


def _path(
    path: Path3D | torch.Tensor | np.ndarray, frames: int, amount: float, median: float, k: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """World-to-camera poses `[N, 4, 4]` and intrinsics `[N, 3, 3]` (CPU float32)."""
    k = k.detach().float().cpu()
    if not isinstance(path, str):
        poses = torch.as_tensor(path, dtype=torch.float32)
        if poses.dim() != 3 or poses.shape[1:] != (4, 4) or len(poses) == 0:  # noqa: PLR2004
            msg = f"path poses must be [N, 4, 4] world-to-camera matrices, got {tuple(poses.shape)}"
            raise InputError(msg)
        return poses, k.expand(len(poses), 3, 3).clone()
    if path not in ("orbit", "dolly", "dolly_zoom"):
        msg = f"path must be 'orbit', 'dolly', 'dolly_zoom' or [N, 4, 4] poses, got {path!r}"
        raise InputError(msg)
    if frames < 2 or not (math.isfinite(amount) and amount > 0):  # noqa: PLR2004
        msg = f"frames must be >= 2 and amount > 0, got {frames} and {amount}"
        raise InputError(msg)
    r = amount * median
    theta = torch.arange(frames, dtype=torch.float32) * (2 * math.pi / frames)
    wave = (1 - torch.cos(theta)) / 2  # 0 -> 1 -> 0
    zero = torch.zeros(frames)
    ks = k.expand(frames, 3, 3).clone()
    if path == "orbit":
        centres = torch.stack((r * torch.sin(theta), -r * wave, zero), -1)
    elif path == "dolly":
        centres = torch.stack((zero, zero, r * wave), -1)
    else:
        centres = torch.stack((zero, zero, -r * wave), -1)
        ks[:, :2, :2] *= ((median + r * wave) / median)[:, None, None]
    poses = torch.eye(4).repeat(frames, 1, 1)
    pivot = torch.tensor([0.0, 0.0, median])
    for i, c in enumerate(centres):
        fwd = pivot - c if path == "orbit" else torch.tensor([0.0, 0.0, 1.0])
        fwd = fwd / fwd.norm()
        right = torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), fwd)
        right = right / right.norm()
        rot = torch.stack((right, torch.linalg.cross(fwd, right), fwd))  # rows: camera axes in the world
        poses[i, :3, :3], poses[i, :3, 3] = rot, -rot @ c
    return poses, ks


def _splat(
    p: torch.Tensor, c: torch.Tensor, pose: torch.Tensor, k: torch.Tensor, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward splat of points `[P, 3]` with colours `[P, 3]` (bilinear footprint, z-buffer).

    Returns the image `[3, H, W]`, the depth `[H, W]` (inf in holes) and the holes `[H, W]` bool.
    """
    h, w = size
    q = p @ pose[:3, :3].T + pose[:3, 3]
    z = q[:, 2]
    front = z > 1e-6  # noqa: PLR2004
    q, z, c = q[front], z[front], c[front]
    u = k[0, 0] * q[:, 0] / z + k[0, 2]
    v = k[1, 1] * q[:, 1] / z + k[1, 2]
    u0, v0 = u.floor(), v.floor()
    idx, wts, zs, cs = [], [], [], []
    for du in (0, 1):
        for dv in (0, 1):
            x, y = u0 + du, v0 + dv
            wt = (1 - (u - x).abs()) * (1 - (v - y).abs())
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (wt > 1e-4)  # noqa: PLR2004
            idx.append((y * w + x)[inside].long())
            wts.append(wt[inside])
            zs.append(z[inside])
            cs.append(c[inside])
    idx, wt, zz, cc = torch.cat(idx), torch.cat(wts), torch.cat(zs), torch.cat(cs)
    zbuf = torch.full((h * w,), torch.inf, device=p.device).scatter_reduce(0, idx, zz, "amin")
    near = zz <= zbuf[idx] * (1 + _SPLAT_TOL)
    idx, wt, cc = idx[near], wt[near], cc[near]
    total = torch.zeros(h * w, device=p.device).index_add_(0, idx, wt)
    colour = torch.zeros(h * w, 3, device=p.device).index_add_(0, idx, cc * wt[:, None])
    hole = total < 1e-3  # noqa: PLR2004
    img = torch.where(hole[:, None], 0.0, (colour / total.clamp(min=1e-3)[:, None]).clamp(0, 1))  # rounding
    return img.T.reshape(3, h, w), torch.where(hole, torch.inf, zbuf).reshape(h, w), hole.reshape(h, w)


def _stretch(img: torch.Tensor, z: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """Fill holes ring by ring from the farthest known neighbour (the background a disocclusion reveals).

    After `_RINGS` rings the rest (wide gaps, the border a camera move uncovers) is filled coarse to fine the same way.
    """
    img, z, todo = img.clone(), torch.where(hole, -torch.inf, z), hole.clone()
    h, w = hole.shape[-2:]
    for _ in range(_RINGS):
        if not bool(todo.any()):
            break
        zp = tf.pad(z, (1, 1, 1, 1), value=-torch.inf)
        ip = tf.pad(img, (1, 1, 1, 1))
        best_z, best_c = torch.full_like(z, -torch.inf), torch.zeros_like(img)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                nz = zp[:, dy : dy + h, dx : dx + w]
                better = nz > best_z
                best_z = torch.where(better, nz, best_z)
                best_c = torch.where(better[:, None], ip[:, :, dy : dy + h, dx : dx + w], best_c)
        new = todo & torch.isfinite(best_z)
        img = torch.where(new[:, None], best_c, img)
        z = torch.where(new, best_z, z)
        todo &= ~new
    return _coarse_fill(img, z) if bool(todo.any()) else img


def _coarse_fill(img: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Fill the pixels without depth (-inf) from the farthest known pixel of ever larger blocks."""
    h, w = z.shape[-2:]
    if h == 1 and w == 1:
        return img
    zc, idx = tf.max_pool2d(z[:, None], 2, ceil_mode=True, return_indices=True)
    ic = (
        img.flatten(2)
        .gather(2, idx.flatten(1)[:, None].expand(-1, img.shape[1], -1))
        .view(*img.shape[:2], *zc.shape[-2:])
    )
    zc = zc[:, 0]
    if not bool(torch.isfinite(zc).all()):
        ic = _coarse_fill(ic, zc)
    up = tf.interpolate(ic, scale_factor=2, mode="nearest")[..., :h, :w]
    return torch.where(torch.isfinite(z)[:, None], img, up)


def _inpaint(model: RestorationModel, img: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """LaMa on the holes; known pixels stay exactly as rendered."""
    if not bool(hole.any()):
        return img
    out = model(img, mask=hole[:, None].float()).image.to(img)
    return torch.where(hole[:, None], out.clamp(0, 1), img)
