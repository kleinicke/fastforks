"""`object_view`: one object photo with a foreground alpha -> the centred, grey-backed input of image-to-3D models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import _INT_MAX, _as_tensor
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch

    from fastforks._core.image import ImageLike
else:
    torch = lazy("torch")


def _scale(t: torch.Tensor) -> float:
    """The integer maximum of an integer image dtype (`_INT_MAX` is keyed by dtype name), 1 for floats."""
    return _INT_MAX.get(str(t.dtype).removeprefix("torch."), 1.0)


def object_view(image: ImageLike, alpha: np.ndarray | torch.Tensor | None = None, *, ratio: float = 0.85) -> np.ndarray:
    """The object cut out by its alpha, centred in a square it fills to `ratio`, on 50 % grey (TripoSR's `run.py`).

    Upstream's preparation exactly (`resize_foreground` + the grey composite): the bounding box of `alpha > 0` (as
    upstream, without its last row / column) padded to a square, padded again to `size / ratio`, then
    `rgb * a + 0.5 * (1 - a)`, truncated to uint8. Image-to-3D models (e.g. `triposr`) expect this input; a plain
    photo without a foreground alpha is used as it is.

    Args:
        image: One RGBA image (path, PIL, numpy HWC, torch CHW; the alpha channel is the foreground), or RGB with
            `alpha`.
        alpha: Foreground `[H, W]` (bool, uint8 or floats in `[0, 1]`, e.g. a matting model's alpha); overrides the
            image's alpha channel.
        ratio: Fraction of the square side the object's larger extent fills, in `(0, 1]`.

    Returns:
        The view `[S, S, 3]` uint8 (pass it to the model: `model([view])`).

    Raises:
        InputError: No alpha (an RGB image without `alpha=`), an alpha of another size, an empty foreground, a batch or
            a `ratio` outside `(0, 1]`.
    """
    if not 0 < ratio <= 1:
        msg = f"ratio must be in (0, 1], got {ratio}"
        raise InputError(msg)
    t = _as_tensor(image)
    if t.shape[0] != 1 or t.shape[1] not in {3, 4}:
        msg = f"object_view takes one RGB / RGBA image, got shape {tuple(t.shape)}"
        raise InputError(msg)
    x = t[0].detach().cpu().permute(1, 2, 0).float() / _scale(t)
    a = x[..., 3] if alpha is None and x.shape[-1] == 4 else None  # noqa: PLR2004
    if alpha is not None:
        m = torch.as_tensor(np.asarray(alpha) if not isinstance(alpha, torch.Tensor) else alpha).detach().cpu()
        a = m.float() / _scale(m)
    if a is None:
        msg = "object_view needs a foreground: an RGBA image or alpha= (e.g. a matting model's alpha)"
        raise InputError(msg)
    if tuple(a.shape) != tuple(x.shape[:2]):
        msg = f"alpha must be [H, W] = {tuple(x.shape[:2])} like the image, got {tuple(a.shape)}"
        raise InputError(msg)
    rgba = (torch.cat([x[..., :3], a[..., None]], dim=-1).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    ys, xs = np.nonzero(rgba[..., 3])
    if not len(ys):
        msg = "object_view: the alpha has no foreground pixel"
        raise InputError(msg)
    fg = rgba[ys.min() : ys.max(), xs.min() : xs.max()]  # upstream's crop (excludes the last row / column)
    size = max(fg.shape[:2])
    out = int(size / ratio)
    h0, w0 = (size - fg.shape[0]) // 2 + (out - size) // 2, (size - fg.shape[1]) // 2 + (out - size) // 2
    canvas = np.zeros((out, out, 4), np.uint8)
    canvas[h0 : h0 + fg.shape[0], w0 : w0 + fg.shape[1]] = fg
    f = canvas.astype(np.float32) / 255.0
    f = f[..., :3] * f[..., 3:4] + (1 - f[..., 3:4]) * 0.5
    return (f * 255.0).astype(np.uint8)
