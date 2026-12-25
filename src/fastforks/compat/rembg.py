"""Drop-in for `rembg` (MIT, danielgatis/rembg): `remove`, `new_session` and `sessions_names` on fastforks matting.

```python
from fastforks.compat.rembg import remove, new_session  # was: from rembg import remove, new_session

session = new_session("birefnet-general")
cutout = remove(Image.open("photo.jpg"), session=session)  # RGBA PIL image, like rembg
```

The session names of rembg map to fastforks matting models (`SESSIONS`). The default (no `session`) is
`birefnet-general` (MIT code and weights); rembg's default `bria-rmbg` is non-commercial (RMBG-1.4 weights) and is
mapped to the RMBG-2.0 weights of BRIA (`rmbg-2.0`, CC-BY-NC-4.0, labelled) only when named. Names of rembg without a
fastforks model (`silueta`, `isnet-anime`, `birefnet-dis` / `-hrsod` / `-cod` / `-massive`, `u2net_cloth_seg`,
`sam`, the cloud sessions) raise `ValueError` with the available names. `FASTFORKS_COMMERCIAL_ONLY=1`
blocks the non-commercial ones as everywhere else.

Differences to rembg: masks come from the fastforks runner (GPU, fp16 where the card says so), not from ONNX
Runtime; `alpha_matting=True` and `vitmatte=True` both run ViTMatte on a trimap built from the mask thresholds
(`alpha_matting_*`), not closed-form matting (no pymatting); `decontaminate=True` estimates the foreground colours
with `MattingResult.foreground`, not with pymatting.
"""

# ruff: noqa: PLR0917, PLR0913, PLR0912, C901, FBT001, FBT002 - signatures copied from the original library

from __future__ import annotations

import functools
import io
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as tf
from PIL import Image, ImageOps

from fastforks._core.errors import ArgumentError
from fastforks._core.image import to_rgb_batch
from fastforks.matting.foreground import estimate

if TYPE_CHECKING:
    from fastforks.matting import MattingModel

__all__ = ["SESSIONS", "BaseSession", "new_session", "remove", "sessions_names"]

# rembg session name -> (fastforks matting model, why it differs). Non-commercial entries are listed in `NONCOMMERCIAL`.
SESSIONS: dict[str, str] = {
    "birefnet-general": "birefnet",
    "birefnet-general-lite": "birefnet-lite",
    "birefnet-general-fp16": "birefnet",  # the fastforks BiRefNet runs fp16 on CUDA by default
    "birefnet-portrait": "birefnet-portrait",
    "u2net": "u2net",
    "u2netp": "u2netp",
    "u2net_human_seg": "u2net-human-seg",
    "isnet-general-use": "isnet-general-use",
    # fastforks models rembg does not ship
    "birefnet": "birefnet",
    "birefnet-lite": "birefnet-lite",
    "birefnet-matting": "birefnet-matting",
    "birefnet-hr-matting": "birefnet-hr-matting",
    "ben2": "ben2",
    "inspyrenet": "inspyrenet",
    "inspyrenet-fast": "inspyrenet-fast",
    "isnet": "isnet",
    # non-commercial (labelled): BRIA RMBG-2.0 weights; rembg's `bria-rmbg` is RMBG-1.4, a different checkpoint
    "bria-rmbg": "rmbg-2.0",
    "rmbg-2.0": "rmbg-2.0",
}
NONCOMMERCIAL = frozenset({"bria-rmbg", "rmbg-2.0"})
sessions_names = list(SESSIONS)
_DEFAULT = "birefnet-general"
_VITMATTE = {"small-composition-1k": "vitmatte-s", "base-composition-1k": "vitmatte-b"}  # rembg's `vitmatte_model`


def _model(name: str, **kwargs: Any) -> MattingModel:  # noqa: ANN401 - load options
    from fastforks import matting  # noqa: PLC0415 - torch-free import of this module

    return matting.load(name, **kwargs)


@functools.lru_cache(maxsize=1)
def _vitmatte_model(name: str) -> MattingModel:
    return _model(name)  # kept, as a session keeps its model


class BaseSession:
    """A rembg session: `predict(img)` gives a list with one `L` mask (`[0, 255]`) of the image size."""

    def __init__(self, model_name: str, **load: Any) -> None:  # noqa: ANN401 - fastforks `matting.load` options
        """Load the fastforks model behind the rembg name `model_name`."""
        if model_name not in SESSIONS:
            msg = f"No session class found for model {model_name!r}; fastforks.compat.rembg has: {', '.join(SESSIONS)}"
            raise ValueError(msg)
        self.model_name = model_name
        self.fastforks_model = SESSIONS[model_name]
        self.noncommercial = model_name in NONCOMMERCIAL
        self.inner_session = _model(self.fastforks_model, **load)

    def predict(self, img: Image.Image, *args: object, **kwargs: object) -> list[Image.Image]:  # noqa: ARG002
        """The foreground mask of `img` (rembg's `predict`)."""
        rgb = img.convert("RGB")
        k = max(1, -(-_MIN_SIDE // min(rgb.size)))  # images under _MIN_SIDE px are enlarged, the mask is shrunk back
        if k > 1:
            mask = _to_mask(self.inner_session(rgb.resize((rgb.width * k, rgb.height * k), Image.BILINEAR)).alpha)  # ty: ignore[unresolved-attribute]
            return [mask.resize(rgb.size, Image.BILINEAR)]  # ty: ignore[unresolved-attribute]
        return [_to_mask(self.inner_session(rgb).alpha)]

    @classmethod
    def name(cls, *args: object, **kwargs: object) -> str:  # noqa: ARG003
        """The default session name."""
        return _DEFAULT


_MIN_SIDE = 32


def _to_mask(alpha: torch.Tensor) -> Image.Image:
    return Image.fromarray(alpha.mul(255).round().clamp_(0, 255).to(torch.uint8).cpu().numpy(), mode="L")


def new_session(model_name: str = _DEFAULT, *args: object, **kwargs: Any) -> BaseSession:  # noqa: ANN401, ARG001
    """A session for a rembg model name (`sessions_names`); keyword arguments are `fastforks.matting.load` options.

    `sess_opts` and `providers` of rembg (ONNX Runtime) are accepted and ignored.
    """
    kwargs.pop("sess_opts", None)
    kwargs.pop("providers", None)
    return BaseSession(model_name, **kwargs)


def _post_process(mask: np.ndarray) -> np.ndarray:
    """Rembg's `post_process_mask`: 3x3 elliptical opening, Gaussian (sigma 2), threshold 127."""
    m = torch.from_numpy(mask.copy()).float()[None, None]
    cross = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.bool)  # cv2 MORPH_ELLIPSE (3, 3)
    pad = tf.pad(m, (1, 1, 1, 1), value=255.0)
    eroded = torch.stack(
        [pad[..., i : i + m.shape[2], j : j + m.shape[3]] for i in range(3) for j in range(3) if cross[i, j]]
    ).amin(0)
    pad = tf.pad(eroded, (1, 1, 1, 1))
    opened = torch.stack(
        [pad[..., i : i + m.shape[2], j : j + m.shape[3]] for i in range(3) for j in range(3) if cross[i, j]]
    ).amax(0)
    x = torch.arange(-8, 9, dtype=torch.float32)
    k = torch.exp(-(x**2) / 8.0)  # sigma 2, truncate 4
    k /= k.sum()
    blur = tf.conv2d(tf.pad(opened, (8, 8, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    blur = tf.conv2d(tf.pad(blur, (0, 0, 8, 8), mode="reflect"), k.view(1, 1, -1, 1))
    return np.where(blur[0, 0].numpy() < 127, 0, 255).astype(np.uint8)  # noqa: PLR2004


def _trimap(mask: np.ndarray, fg: int, bg: int, erode: int) -> np.ndarray:
    """Rembg's trimap: eroded foreground (> fg) 255, eroded background (< bg) 0, the rest 128."""
    m = torch.from_numpy(mask.copy())[None, None]

    def erode_mask(b: torch.Tensor) -> torch.Tensor:  # the image border does not erode, as scipy's border_value=1
        if erode <= 0:
            return b
        p = (erode // 2, erode - 1 - erode // 2)
        padded = tf.pad(b.float(), (p[0], p[1], p[0], p[1]), value=1.0)
        return -tf.max_pool2d(-padded, erode, stride=1) > 0.5  # noqa: PLR2004

    is_fg = erode_mask(m > fg)
    is_bg = erode_mask(m < bg)
    tri = torch.full(m.shape, 128, dtype=torch.uint8)
    tri[is_fg] = 255
    tri[is_bg] = 0
    return tri[0, 0].numpy()


def _vitmatte(img: Image.Image, mask: Image.Image, name: str | None, fg: int, bg: int, erode: int) -> Image.Image:
    kind = name or "base-composition-1k"
    if kind not in _VITMATTE:
        msg = f"vitmatte_model={name!r}: fastforks has {', '.join(_VITMATTE)}"
        raise ArgumentError(msg)
    tri = _trimap(np.asarray(mask), fg, bg, erode)
    out = _vitmatte_model(_VITMATTE[kind])(img.convert("RGB"), trimap=tri).alpha
    return _to_mask(out)


def _foreground(img: Image.Image, mask: Image.Image) -> Image.Image:
    """`img` with the colours of the old background taken out of its half-transparent pixels."""
    rgb = to_rgb_batch(img.convert("RGB"), torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    alpha = torch.from_numpy(np.array(mask)).to(rgb.device).float() / 255
    fg = estimate(rgb[0], alpha)
    return Image.fromarray((fg * 255).round().byte().permute(1, 2, 0).cpu().numpy())


def remove(
    data: bytes | Image.Image | np.ndarray,
    alpha_matting: bool = False,
    alpha_matting_foreground_threshold: int = 240,
    alpha_matting_background_threshold: int = 10,
    alpha_matting_erode_size: int = 10,
    session: BaseSession | None = None,
    only_mask: bool = False,
    post_process_mask: bool = False,
    decontaminate: bool = False,
    vitmatte: bool = False,
    vitmatte_model: str | None = None,
    bgcolor: tuple[int, int, int, int] | None = None,
    force_return_bytes: bool = False,
    *args: object,
    **kwargs: Any,  # noqa: ANN401
) -> bytes | Image.Image | np.ndarray:
    """Remove the background of an image (bytes, PIL or numpy), the result has the type of the input.

    The arguments are those of `rembg.remove`; see the module docstring for the differences. `putalpha=True` keeps the
    image colours and only sets the alpha; without it the cutout is the mask applied to the image (colours of the
    background pixels zeroed), as rembg's `naive_cutout`.

    Raises:
        ArgumentError: A `vitmatte_model` fastforks does not have.
        ValueError: An input type that is not bytes, PIL or numpy (use `force_return_bytes` for a file object).
    """
    if isinstance(data, bytes) or force_return_bytes:
        kind = "bytes"
        img = Image.open(io.BytesIO(data))  # ty: ignore[invalid-argument-type]
    elif isinstance(data, Image.Image):
        kind, img = "pil", data
    elif isinstance(data, np.ndarray):
        kind, img = "np", Image.fromarray(data)
    else:
        msg = (
            f"Input type {type(data)} is not supported. Try using force_return_bytes=True to force python bytes output"
        )
        raise ValueError(msg)
    putalpha = bool(kwargs.pop("putalpha", False))
    img = ImageOps.exif_transpose(img) or img
    if session is None:
        session = new_session(_DEFAULT, *args, **kwargs)
    cutouts = []
    for mask in session.predict(img):
        if post_process_mask:
            mask = Image.fromarray(_post_process(np.asarray(mask)), mode="L")  # noqa: PLW2901
        if only_mask:
            cutout = mask
        else:
            if vitmatte or alpha_matting:
                mask = _vitmatte(  # noqa: PLW2901
                    img,
                    mask,
                    vitmatte_model if vitmatte else None,
                    alpha_matting_foreground_threshold,
                    alpha_matting_background_threshold,
                    alpha_matting_erode_size,
                )
            colours = _foreground(img, mask) if decontaminate else img
            if putalpha:
                cutout = colours.copy()
                cutout.putalpha(mask)
            else:
                cutout = Image.composite(colours, Image.new("RGBA", img.size, 0), mask)
        cutouts.append(cutout)
    cutout = cutouts[0]
    if bgcolor is not None and not only_mask:
        cutout = Image.alpha_composite(Image.new("RGBA", cutout.size, tuple(bgcolor)), cutout.convert("RGBA"))
    if kind == "pil":
        return cutout
    if kind == "np":
        return np.asarray(cutout)
    bio = io.BytesIO()
    cutout.save(bio, "PNG")
    return bio.getvalue()
