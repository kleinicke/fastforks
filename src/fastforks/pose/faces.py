"""Face crops for the models that need them: a detector's five landmarks -> an aligned square crop.

Face recognition (LVFace) and face restoration (GFPGAN, CodeFormer) are trained on faces whose eyes, nose and mouth
corners lie at fixed places of the crop. `align_faces` moves each face there with the least-squares similarity
transform (shift, rotation, one scale) of its landmarks, as insightface's `norm_crop` and facexlib's
`FaceRestoreHelper` do (OpenCV's LMEDS fit there gives the same transform for five consistent points).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, get_args

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.small_linalg import linalg

if TYPE_CHECKING:
    import numpy as np
    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Template", "align_faces"]

Template = Literal["arcface", "ffhq"]
# (side, (x, y) of both eyes, nose and mouth corners, colour outside the photo) of the crop
_TEMPLATES: dict[str, tuple[int, tuple[tuple[float, float], ...], tuple[float, float, float]]] = {
    # insightface `norm_crop`: `arcface_dst`, black outside
    "arcface": (
        112,
        ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041)),
        (0.0, 0.0, 0.0),
    ),
    # facexlib `FaceRestoreHelper`: `face_template`, `borderValue=(135, 133, 132)` (BGR)
    "ffhq": (
        512,
        (
            (192.98138, 239.94708),
            (318.90277, 240.1936),
            (256.63416, 314.01935),
            (201.26117, 371.41043),
            (313.08905, 371.15118),
        ),
        (132 / 255, 133 / 255, 135 / 255),
    ),
}
_DETECT_SHORT_SIDE = 640  # CodeFormer's `get_face_landmarks_5(resize=640)`: small images are scaled up for detection
_EYE_DISTANCE = 5.0  # pixels between the eyes below which a detection is skipped (both restorers' scripts)


def align_faces(
    image: ImageLike, keypoints: torch.Tensor | np.ndarray, template: Template = "arcface"
) -> torch.Tensor | np.ndarray:
    """The faces of a photo as aligned crops, for face recognition or restoration models.

    ```python
    faces = pose.load("retinaface-resnet50")("group.jpg")  # or yunet-n
    crops = pose.align_faces("group.jpg", faces.keypoints)  # [N, 3, 112, 112]
    descriptors = retrieval.load("lvface-b")(crops).descriptor  # [N, 512]
    descriptors @ descriptors.T  # cosine similarity of every two faces
    ```

    Args:
        image: One photo (path, PIL, numpy HWC or torch CHW).
        keypoints: `[N, 5, 2]` landmarks in pixels of `image` (eyes, nose, mouth corners), as RetinaFace and YuNet
            return them, or `[5, 2]` for one face.
        template: `"arcface"`: 112 x 112, for LVFace and other recognition models. `"ffhq"`: 512 x 512, for GFPGAN and
            CodeFormer (`restoration.restore_faces` does all steps).

    Returns:
        `[N, 3, S, S]` float32 RGB in `[0, 1]` (`[3, S, S]` for one face), on the device of a tensor `image`, else on
        that of `keypoints`. Black (`"ffhq"`: gray) where the crop reaches outside the photo.

    Raises:
        InputError: An unknown `template`, or `keypoints` that are not five points per face.
    """
    if template not in _TEMPLATES:
        msg = f"template must be one of {', '.join(get_args(Template))}, got {template!r}"
        raise InputError(msg)
    points = torch.as_tensor(keypoints)
    if points.dim() not in {2, 3} or points.shape[-2:] != (5, 2):
        msg = f"keypoints must be five (x, y) landmarks per face, [N, 5, 2], got {tuple(points.shape)}"
        raise InputError(msg)
    photo = to_rgb_batch(image, image.device if isinstance(image, torch.Tensor) else points.device)
    if len(photo) != 1:
        msg = f"align_faces takes one photo, got a batch of {len(photo)}"
        raise InputError(msg)
    size = _TEMPLATES[template][0]
    each = [crop(photo[0], p, template)[0] for p in points.reshape(-1, 5, 2)]
    out = torch.stack(each) if each else photo.new_zeros((0, 3, size, size))
    return arrays.convert(out[0] if points.dim() == 2 else out, arrays.get_outputs())  # noqa: PLR2004 - one face


def crop(image: torch.Tensor, points: torch.Tensor, template: Template) -> tuple[torch.Tensor, torch.Tensor]:
    """The aligned crop `[3, S, S]` of the face with landmarks `points` in `image` `[3, H, W]`, and the transform."""
    size, target, fill = _TEMPLATES[template]
    m = similarity(points.cpu(), torch.tensor(target))
    return warp(image, m, (size, size), fill), m


def similarity(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """The `[2, 3]` rotation + uniform scale + translation taking the points `src` `[N, 2]` nearest `dst` (Umeyama)."""
    src, dst = src.double(), dst.double()
    ms, md = src.mean(0), dst.mean(0)
    s, d = src - ms, dst - md
    var = (s**2).sum() / len(src)
    cov = d.T @ s / len(src)
    u, sv, vt = linalg.svd(cov)
    e = torch.ones(2, dtype=torch.float64, device=src.device)
    if linalg.det(u) * linalg.det(vt) < 0:
        e[-1] = -1  # no reflection
    r = u @ torch.diag(e) @ vt
    scale = (sv * e).sum() / var
    t = md - scale * r @ ms
    return torch.cat([scale * r, t[:, None]], 1)


def invert(m: torch.Tensor) -> torch.Tensor:
    """The inverse of a `[2, 3]` affine transform (`cv2.invertAffineTransform`)."""
    a = linalg.inv(m[:, :2])
    return torch.cat([a, -(a @ m[:, 2:])], 1)


def warp(
    image: torch.Tensor, m: torch.Tensor, size: tuple[int, int], fill: tuple[float, float, float] | None = None
) -> torch.Tensor:
    """`cv2.warpAffine(image, m, size)`: `[C, H, W]` -> `[C, h, w]`, bilinear, outside pixels `fill` (None: zero).

    `m` maps input pixel coordinates to output ones (pixel centres at integers, as OpenCV).
    """
    c, h_in, w_in = image.shape
    h, w = size
    inv = invert(m).to(image.device, torch.float32)
    ys, xs = torch.meshgrid(
        torch.arange(h, device=image.device, dtype=torch.float32),
        torch.arange(w, device=image.device, dtype=torch.float32),
        indexing="ij",
    )
    sx = inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]
    sy = inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]
    grid = torch.stack([(2 * sx + 1) / w_in - 1, (2 * sy + 1) / h_in - 1], -1)[None]
    x = image[None].float()
    if fill is None or not any(fill):
        return tf.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)  # ones, sampled too: below 1 the pixel reaches outside
    out = tf.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    return out[:c] + (1 - out[c:]) * torch.tensor(fill, device=out.device, dtype=out.dtype).view(c, 1, 1)


def landmarks(detector: Any, image: torch.Tensor) -> list[torch.Tensor]:  # noqa: ANN401 - a loaded face `PoseModel`
    """Five landmarks `[5, 2]` (pixels of `image` `[3, H, W]`) of each face `detector` finds, best score first.

    As the scripts of GFPGAN and CodeFormer: images with a short side below 640 pixels are scaled up for the detector,
    faces whose eyes are less than 5 pixels apart are left out.
    """
    h, w = image.shape[-2:]
    scale = max(1.0, _DETECT_SHORT_SIDE / min(h, w))
    x = image.to(detector.device)
    if scale > 1:
        size = (int(h * scale), int(w * scale))
        x = tf.interpolate(x[None].float(), size=size, mode="bilinear", align_corners=False)[0].clamp(0, 1)
    points = torch.as_tensor(detector(x).keypoints).float() / scale
    return [p for p in points if torch.linalg.vector_norm(p[0] - p[1]) >= _EYE_DISTANCE]
