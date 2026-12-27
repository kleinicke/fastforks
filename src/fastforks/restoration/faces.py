"""Face restoration in whole photos: detect, align to the FFHQ crop, restore, paste back.

The steps of facexlib's `FaceRestoreHelper` (the GFPGAN / CodeFormer inference scripts, `upscale_factor=1`,
`face_size=512`) in PyTorch on the model's device, without OpenCV. The restored crop is warped back and blended through
facexlib's soft mask: the warped crop, eroded by a margin of a tenth of the face's size and blurred by as much.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, overload

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks.pose.faces import crop, invert, landmarks, warp
from fastforks.restoration._api import RestorationModel, RestorationResult, load

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.pose._api import PoseModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["restore_faces"]

Mode = Literal["auto", "portable", "kernels"]
FAMILIES = frozenset({"codeformer", "gfpgan"})  # they take aligned 512 x 512 faces only


@overload
def restore_faces(
    image: ImageLike,
    model: str | RestorationModel = ...,
    *,
    detector: str | PoseModel = ...,
    mode: Mode = ...,
    device: str | torch.device | None = ...,
) -> RestorationResult: ...
@overload
def restore_faces(
    image: list[ImageLike],
    model: str | RestorationModel = ...,
    *,
    detector: str | PoseModel = ...,
    mode: Mode = ...,
    device: str | torch.device | None = ...,
) -> list[RestorationResult]: ...
def restore_faces(
    image: ImageLike | list[ImageLike],
    model: str | RestorationModel = "gfpgan-v1.4",
    *,
    detector: str | PoseModel = "retinaface-resnet50",
    mode: Mode = "auto",
    device: str | torch.device | None = None,
) -> RestorationResult | list[RestorationResult]:
    """Restore every face of a photo; the rest of the photo stays as it is.

    ```python
    restoration.restore_faces("old_photo.jpg").save("restored.png")  # GFPGAN v1.4 (Apache-2.0)
    model = restoration.load("codeformer", fidelity=0.7)  # non-commercial weights; 1 = closest to the input
    results = restoration.restore_faces(["a.jpg", "b.jpg"], model)  # a list: one result per photo
    ```

    The size does not change. To enlarge a photo, upscale it first (`restoration.load("realesrgan-x4plus")`).

    Args:
        image: One photo (path, PIL, numpy HWC or torch CHW) or a list of photos.
        model: Face restoration model id (`gfpgan-v1.4`, `codeformer`) or a loaded one.
        detector: Face detector id (`retinaface-resnet50`, `yunet-n`) or a loaded face `PoseModel`.
        mode: Backend of the models loaded from ids.
        device: Device of the models loaded from ids (default: the best available).

    Returns:
        The `RestorationResult`: `image` `[3, H, W]` in `[0, 1]`, equal to the input if no face is found.

    Raises:
        InputError: `model` is not a face model, or `image` is a batch.
    """
    from fastforks import pose  # noqa: PLC0415 - loaded with the first call

    net = load(model, mode=mode, device=device) if isinstance(model, str) else model
    find = pose.load(detector, mode=mode, device=device) if isinstance(detector, str) else detector
    if net.card.family not in FAMILIES:
        msg = f"restore_faces needs a face restoration model (gfpgan-v1.4 or codeformer), got {net.variant.ref}"
        raise InputError(msg)

    def one(photo: ImageLike) -> RestorationResult:
        x = to_rgb_batch(photo, torch.device(net.device))
        if len(x) != 1:
            msg = f"restore_faces takes one photo or a list of photos, got a batch of {len(x)}"
            raise InputError(msg)
        return RestorationResult(restored(x[0], net, find), net.variant.ref, net.backend, net.options)

    results = [arrays.convert(one(i), arrays.get_outputs()) for i in (image if isinstance(image, list) else [image])]
    return results if isinstance(image, list) else results[0]


def restored(image: torch.Tensor, model: Any, detector: Any) -> torch.Tensor:  # noqa: ANN401 - loaded models
    """`image` `[3, H, W]` in `[0, 1]` with every face `detector` finds restored by `model`."""
    out = image.float()
    for points in landmarks(detector, image):
        face, m = crop(image, points, "ffhq")
        out = paste(out, torch.as_tensor(model(face.clamp(0, 1)).image).float().to(out.device), m)
    return out


def _erode(mask: torch.Tensor, k: int) -> torch.Tensor:
    """`cv2.erode` with a `k` x `k` box (anchor at its centre) of a `[H, W]` mask."""
    if k <= 1:
        return mask
    lo, hi = (k - 1) // 2, k // 2
    x = tf.pad(mask[None, None], (lo, hi, lo, hi), value=1.0)
    return -tf.max_pool2d(-x, k, 1)[0, 0]


def _blur(mask: torch.Tensor, k: int) -> torch.Tensor:
    """`cv2.GaussianBlur(mask, (k, k), 0)` (sigma from the size, reflected borders) of a `[H, W]` mask."""
    if k <= 1:
        return mask
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    r = torch.arange(k, device=mask.device, dtype=mask.dtype) - (k - 1) / 2
    g = torch.exp(-(r**2) / (2 * sigma * sigma))
    g = g / g.sum()
    x = tf.pad(mask[None, None], (k // 2, k // 2, k // 2, k // 2), mode="reflect")
    x = tf.conv2d(x, g.view(1, 1, 1, k))
    return tf.conv2d(x, g.view(1, 1, k, 1))[0, 0]


def paste(image: torch.Tensor, face: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """`image` `[3, H, W]` with the restored crop `face` `[3, 512, 512]` (aligned by `m`) blended back in.

    facexlib's full-image blend, computed in the face's box only: outside the warped crop plus the reach of the erosion
    and the blur the soft mask is exactly 0, so the image is unchanged there
    (a 4K photo, RTX 5060 Ti: 30 -> 3 ms a face).
    """
    h, w = image.shape[-2:]
    inv = invert(m)
    fh, fw = face.shape[-2:]
    corners = torch.tensor([[0.0, 0.0, 1.0], [fw - 1, 0, 1], [0, fh - 1, 1], [fw - 1, fh - 1, 1]]) @ inv.cpu().float().T
    lo, hi = corners.amin(0).tolist(), corners.amax(0).tolist()  # (x, y) of the warped crop; bilinear: 1 px more
    tight = _clip((math.floor(lo[0]) - 2, math.floor(lo[1]) - 2, math.ceil(hi[0]) + 3, math.ceil(hi[1]) + 3), (h, w))
    out = image.float().clone()
    if tight[0] >= tight[2] or tight[1] >= tight[3]:  # the face lies outside the image
        return out
    ones = torch.ones_like(face[:1])
    mask = _erode(_region_warp(ones, inv, tight, (h, w))[0], 2)  # facexlib: `np.ones((2 * upscale_factor, ...))`
    edge = int(math.sqrt(float(mask.sum()))) // 20  # the full image's sum: the mask is 0 outside the box
    reach = 4 * edge + 4  # the erosion and the blur read 2 * edge px around the mask (reflected at the box): twice that
    box = _clip((tight[0] - reach, tight[1] - reach, tight[2] + reach, tight[3] + reach), (h, w))
    restored = _region_warp(face, inv, box, (h, w))
    mask = _erode(_region_warp(ones, inv, box, (h, w))[0], 2)
    soft = _blur(_erode(mask, 2 * edge), 2 * edge + 1) if edge else mask
    soft = soft.clamp(0, 1)[None]
    region = out[:, box[1] : box[3], box[0] : box[2]]
    region.copy_(soft * (mask[None] * restored) + (1 - soft) * region)
    return out


def _clip(box: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    """`(x0, y0, x1, y1)` clipped to an `H x W` image."""
    h, w = size
    return max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)


def _region_warp(
    face: torch.Tensor, inv: torch.Tensor, box: tuple[int, int, int, int], size: tuple[int, int]
) -> torch.Tensor:
    """`warp(face, inv, size, None)` in the pixels of `box` `(x0, y0, x1, y1)` (clipped to the image `size`)."""
    x0, y0, x1, y1 = _clip(box, size)
    shifted = inv.clone()
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    return warp(face, shifted, (max(y1 - y0, 0), max(x1 - x0, 0)), None)
