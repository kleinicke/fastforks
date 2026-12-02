"""Drop-in for `controlnet_aux` (Apache-2.0, huggingface/controlnet_aux): the annotator classes on fastforks models.

```python
from fastforks.compat.controlnet_aux import HEDdetector  # was: from controlnet_aux import HEDdetector

hed = HEDdetector.from_pretrained("lllyasviel/Annotators")  # the repo id is accepted and ignored: fastforks weights
hint = hed(image, detect_resolution=512, image_resolution=512)  # PIL, like controlnet_aux
```

| controlnet_aux | fastforks model | licence of code + weights |
|---|---|---|
| `HEDdetector` | `edges` hed | commercial |
| `MLSDdetector` | `edges` mlsd | commercial |
| `TEEDdetector`, `AnylineDetector` | `edges` teed, anyline | commercial |
| `MidasDetector` | `depth` midas-dpt-beit-large-512 (rather than DPT-Hybrid) | commercial |
| `ZoeDetector` | `depth` zoedepth-nk | commercial |
| `OpenposeDetector`, `DWposeDetector` | `detection` rtmdet-m-person + `pose` rtmw-x (whole body) | commercial |
| `PidiNetDetector` | `edges` pidinet | NC (research-only), labelled |
| `LineartDetector`, `LineartAnimeDetector` | `edges` lineart, lineart-anime | no licence on the weights |

Not available (raise `NotImplementedError`): `LeresDetector`, `NormalBaeDetector`, `SamDetector`,
`MediapipeFaceDetector`,
`ContentShuffleDetector`, `CannyDetector`, `LineartStandardDetector`, `BinaryDetector`, `ColorDetector`.

Differences: the networks run through the fastforks runners (GPU, fp16 where the card says so), so the maps agree with
controlnet_aux closely but not bit for bit; the `Midas` model is the larger BEiT one; the OpenPose / DWpose pictures
are drawn from RTMW keypoints (whole body, 133 points) with the OpenPose colours, not from the OpenPose / DWpose
checkpoints. `from_pretrained` ignores the weight repo, `filename`, `cache_dir` and `local_files_only` (weights come
from the fastforks model cache). `FASTFORKS_COMMERCIAL_ONLY=1` blocks the non-commercial ones.
"""

# ruff: noqa: PLR0917, PLR0913, PLR0912, C901, FBT001, FBT002 - signatures copied from the original library

from __future__ import annotations

import colorsys
import math
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import torch
import torch.nn.functional as tf
from PIL import Image, ImageDraw

from fastforks._core.errors import ArgumentError
from fastforks._core.netsize import check_network_size

if TYPE_CHECKING:
    from fastforks.detection import DetectionResult
    from fastforks.pose import PoseResult

__all__ = [
    "AnylineDetector",
    "DWposeDetector",
    "HEDdetector",
    "LineartAnimeDetector",
    "LineartDetector",
    "MLSDdetector",
    "MidasDetector",
    "OpenposeDetector",
    "PidiNetDetector",
    "TEEDdetector",
    "ZoeDetector",
]  # fmt: skip

_UNSUPPORTED = (
    "LeresDetector", "NormalBaeDetector", "SamDetector", "MediapipeFaceDetector", "ContentShuffleDetector",
    "CannyDetector", "LineartStandardDetector", "BinaryDetector", "ColorDetector",
)  # fmt: skip


def __getattr__(name: str) -> object:
    if name in _UNSUPPORTED:
        msg = f"controlnet_aux.{name} has no fastforks model (available: {', '.join(__all__)})"
        raise NotImplementedError(msg)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def _hwc3(img: Image.Image | np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 2:  # noqa: PLR2004
        a = a[:, :, None]
    if a.shape[2] == 2:  # noqa: PLR2004 - grey + alpha: composite over white like RGBA
        a = np.concatenate([np.repeat(a[:, :, :1], 3, 2), a[:, :, 1:]], 2)
    if a.shape[2] == 1:
        return np.repeat(a, 3, 2)
    if a.shape[2] == 4:  # noqa: PLR2004 - alpha composited over white, as controlnet_aux
        alpha = a[:, :, 3:4].astype(np.float32) / 255
        return (a[:, :, :3] * alpha + 255 * (1 - alpha)).clip(0, 255).astype(np.uint8)
    return a


def _target_size(h: int, w: int, resolution: int) -> tuple[int, int]:
    """controlnet_aux `resize_image`: the short side becomes `resolution`, both sides a multiple of 64 (rounded)."""
    k = resolution / min(h, w)
    nh, nw = (max(64, int(np.round(x * k / 64.0)) * 64) for x in (h, w))
    return check_network_size(h, w, nh, nw)


def _prep(image: Image.Image | np.ndarray, output_type: str | None) -> tuple[np.ndarray, str]:
    if output_type is None:
        output_type = "pil" if isinstance(image, Image.Image) else "np"
    if output_type not in ("pil", "np"):
        msg = f"output_type must be 'pil' or 'np', got {output_type!r}"
        raise ArgumentError(msg)
    a = _hwc3(image)
    return a, output_type


def _resize(m: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`[H, W]` -> `[h, w]` (bilinear, antialiased when shrinking)."""
    if tuple(m.shape) == size:
        return m
    return tf.interpolate(m[None, None].float(), size=size, mode="bilinear", antialias=True, align_corners=False)[0, 0]


def _out(m: torch.Tensor, size: tuple[int, int], output_type: str, *, rgb: bool = True) -> Image.Image | np.ndarray:
    """A `[H, W]` map in `[0, 1]` -> uint8 3-channel image of `size`, as controlnet_aux returns."""
    u8 = _resize(m, size).mul(255).round().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    if rgb:
        u8 = np.repeat(u8[:, :, None], 3, 2)
    return Image.fromarray(u8) if output_type == "pil" else u8


class _Detector:
    """Shared plumbing: `from_pretrained`, `.to(device)`, `output_type`."""

    _device: str | None = None

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_or_path: str | None = None,  # noqa: ARG003
        filename: str | None = None,  # noqa: ARG003
        cache_dir: str | None = None,  # noqa: ARG003
        local_files_only: bool = False,  # noqa: ARG003
        **load: Any,  # noqa: ANN401 - fastforks load options
    ) -> Any:  # noqa: ANN401
        """The detector with its fastforks model (the weight repo of controlnet_aux is ignored)."""
        return cls(**load)

    def to(self, device: str | torch.device) -> Any:  # noqa: ANN401
        """Accepted for compatibility; fastforks models pick the GPU themselves (`device=` at load)."""
        self._device = str(device)
        return self


class _EdgeDetector(_Detector):
    model_id: str

    def __init__(self, **load: Any) -> None:  # noqa: ANN401
        """Load the fastforks edges model `model_id` (options: `fastforks.edges.load`)."""
        self._load = load
        self._models: dict[tuple, Any] = {}

    def _get(self, short_side: int, **opts: Any) -> Any:  # noqa: ANN401
        from fastforks import edges  # noqa: PLC0415

        key = (self.model_id, short_side, *sorted(opts.items()))
        if key not in self._models:
            self._models.clear()  # one resolution at a time keeps the memory flat
            self._models[key] = edges.load(self.model_id, short_side=short_side, **self._load, **opts)
        return self._models[key]

    def _run(self, a: np.ndarray, detect_resolution: int, **opts: Any) -> torch.Tensor:  # noqa: ANN401
        return self._get(detect_resolution, **opts)(a).edges

    def _call(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int, image_resolution: int,
        output_type: str | None, **opts: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        a, output_type = _prep(input_image, output_type)
        m = self._run(a, detect_resolution, **opts)
        return _out(m, _target_size(*a.shape[:2], image_resolution), output_type)


class HEDdetector(_EdgeDetector):
    """HED soft edges (`edges` hed)."""

    model_id = "hed"

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, image_resolution: int = 512,
        safe: bool = False, output_type: str | None = None, scribble: bool = False, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The HED map (white edges on black); `scribble` thins and binarises it as controlnet_aux does."""
        del kwargs
        a, output_type = _prep(input_image, output_type)
        m = self._run(a, detect_resolution, safe=safe)
        size = _target_size(*a.shape[:2], image_resolution)
        if scribble:
            m = _scribble(_resize(m, size))
        return _out(m, size, output_type)


def _scribble(m: torch.Tensor) -> torch.Tensor:
    """controlnet_aux `nms(x, 127, 3.0)` + blur + threshold 4 (a fixed 3x3 box blur stands in for cv2.GaussianBlur)."""
    x = m * 255
    blur = tf.avg_pool2d(x[None, None], 3, 1, 1, count_include_pad=False)[0, 0]
    return (blur > 4).float()  # noqa: PLR2004


class LineartDetector(_EdgeDetector):
    """Lineart (`edges` lineart, or `lineart-coarse` with `coarse=True`). The weights carry no licence."""

    model_id = "lineart"

    def __call__(
        self, input_image: Image.Image | np.ndarray, coarse: bool = False,
        detect_resolution: int = 512, image_resolution: int = 512, output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The white-on-black line drawing."""
        del kwargs
        self.model_id = "lineart-coarse" if coarse else "lineart"
        return self._call(input_image, detect_resolution, image_resolution, output_type)


class LineartAnimeDetector(_EdgeDetector):
    """Anime lineart (`edges` lineart-anime). The weights carry no licence."""

    model_id = "lineart-anime"

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, image_resolution: int = 512,
        output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The white-on-black line drawing."""
        del kwargs
        return self._call(input_image, detect_resolution, image_resolution, output_type)


class PidiNetDetector(_EdgeDetector):
    """PiDiNet edges (`edges` pidinet; research-only weights, non-commercial)."""

    model_id = "pidinet"

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, image_resolution: int = 512,
        safe: bool = False, output_type: str | None = None, scribble: bool = False, apply_filter: bool = False,
        **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The PiDiNet map; `scribble` as in `HEDdetector`."""
        del kwargs
        a, output_type = _prep(input_image, output_type)
        m = self._run(a, detect_resolution, safe=safe, apply_filter=apply_filter)
        size = _target_size(*a.shape[:2], image_resolution)
        if scribble:
            m = _scribble(_resize(m, size))
        return _out(m, size, output_type)


class MLSDdetector(_EdgeDetector):
    """M-LSD straight lines (`edges` mlsd)."""

    model_id = "mlsd"

    def __call__(
        self, input_image: Image.Image | np.ndarray, thr_v: float = 0.1,
        thr_d: float = 0.1, detect_resolution: int = 512,
        image_resolution: int = 512, output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The line map (white lines on black)."""
        del kwargs
        return self._call(input_image, detect_resolution, image_resolution, output_type, thr_v=thr_v, thr_d=thr_d)


class TEEDdetector(_EdgeDetector):
    """TEED edges (`edges` teed); the map has the size of the input image, as in controlnet_aux."""

    model_id = "teed"

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, safe_steps: int = 2,
        output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The edge map at the input size."""
        del kwargs
        a, output_type = _prep(input_image, output_type)
        m = self._run(a, detect_resolution, safe_steps=safe_steps)
        return _out(m, a.shape[:2], output_type)


class AnylineDetector(_EdgeDetector):
    """AnyLine (`edges` anyline: TEED plus a lineart-intensity layer); the map has the input size."""

    model_id = "anyline"

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 1280, guassian_sigma: float = 2.0,
        intensity_threshold: int = 3, output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The line map at the input size (`guassian_sigma`, `intensity_threshold` are the model's own settings)."""
        del kwargs, guassian_sigma, intensity_threshold
        a, output_type = _prep(input_image, output_type)
        m = self._run(a, detect_resolution)
        return _out(m, a.shape[:2], output_type)


class _DepthDetector(_Detector):
    model_id: ClassVar[str]

    def __init__(self, **load: Any) -> None:  # noqa: ANN401
        """Load the fastforks depth model `model_id` (options: `fastforks.depth.load`)."""
        self._load = load
        self._model: Any = None

    def _depth(self, a: np.ndarray) -> Any:  # noqa: ANN401
        if self._model is None:
            from fastforks import depth  # noqa: PLC0415

            self._model = depth.load(self.model_id, **self._load)
        return self._model(a)


class MidasDetector(_DepthDetector):
    """MiDaS inverse depth (`depth` midas-dpt-beit-large-512)."""

    model_id = "midas-dpt-beit-large-512"

    def __call__(
        self,
        input_image: Image.Image | np.ndarray,
        a: float = math.pi * 2.0,
        bg_th: float = 0.1,
        depth_and_normal: bool = False,
        detect_resolution: int = 512,
        image_resolution: int = 512,
        output_type: str | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """The min-max normalised inverse depth (near = white); with `depth_and_normal` also the normal map."""
        del kwargs, detect_resolution
        img, output_type = _prep(input_image, output_type)
        d = self._depth(img).inverse_depth.float()
        d = (d - d.min()) / (d.max() - d.min()).clamp_min(1e-8)
        size = _target_size(*img.shape[:2], image_resolution)
        depth_img = _out(d, size, output_type)
        if not depth_and_normal:
            return depth_img
        dd = _resize(d, size)
        kx = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        g = tf.conv2d(tf.pad(dd[None, None], (1, 1, 1, 1), mode="replicate"), torch.stack([kx, kx.T])[:, None].to(dd))[
            0
        ]
        x, y = g[0] * a, g[1] * a
        x[dd < bg_th] = 0
        y[dd < bg_th] = 0
        n = torch.stack([x, y, torch.full_like(x, a)])
        n = n / n.norm(dim=0, keepdim=True).clamp_min(1e-8)
        n_img = ((n.permute(1, 2, 0) * 127.5 + 127.5).clamp(0, 255).to(torch.uint8)).cpu().numpy()
        return depth_img, (Image.fromarray(n_img) if output_type == "pil" else n_img)


class ZoeDetector(_DepthDetector):
    """ZoeDepth (`depth` zoedepth-nk), normalised as in controlnet_aux (2nd to 85th percentile, inverted)."""

    model_id = "zoedepth-nk"

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, image_resolution: int = 512,
        output_type: str | None = None, gamma_corrected: bool = False, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The relative depth image (near = white)."""
        del kwargs, detect_resolution
        if gamma_corrected:
            msg = "gamma_corrected is not implemented in fastforks.compat.controlnet_aux"
            raise ArgumentError(msg)
        img, output_type = _prep(input_image, output_type)
        d = self._depth(img).depth.float().cpu()
        vmin, vmax = np.percentile(d.numpy(), [2, 85])
        d = 1.0 - (d - vmin) / (vmax - vmin if vmax > vmin else 1.0)
        return _out(d.clamp(0, 1), _target_size(*img.shape[:2], image_resolution), output_type)


# OpenPose BODY_18 limbs (1-based in the original), colours and the hand skeleton
_LIMBS = [(2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13),
          (13, 14), (2, 1),
          (1, 15), (15, 17), (1, 16), (16, 18)]  # fmt: skip
_COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
           (0, 255, 85),
           (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
           (255, 0, 255), (255, 0, 170), (255, 0, 85)]  # fmt: skip
_HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13),
         (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]  # fmt: skip
_BODY_18 = (0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3)  # COCO-17 index of each OpenPose point


def _draw_pose(
    xy: np.ndarray, c: np.ndarray, size: tuple[int, int], *, body: bool, hands: bool, face: bool, thr: float,
) -> np.ndarray:  # fmt: skip
    """OpenPose-style picture on black: `xy` `[P, 133, 2]` pixels of the output image, `c` `[P, 133]` scores."""
    h, w = size
    canvas = Image.new("RGB", (w, h))
    dr = ImageDraw.Draw(canvas)
    for kp, sc in zip(xy, c, strict=True):
        order = [max(k, 0) for k in _BODY_18]
        b, bs = kp[order].copy(), sc[order].copy()
        b[1], bs[1] = (kp[5] + kp[6]) / 2, min(sc[5], sc[6])
        if body:
            for (i, j), col in zip(_LIMBS, _COLORS, strict=False):
                if bs[i - 1] < thr or bs[j - 1] < thr:
                    continue
                (x0, y0), (x1, y1) = b[i - 1], b[j - 1]
                length = math.hypot(x1 - x0, y1 - y0)
                ang = math.atan2(y1 - y0, x1 - x0)
                ca, sa = math.cos(ang), math.sin(ang)
                pts = []
                for t in np.linspace(0, 2 * math.pi, 24, endpoint=False):  # ellipse (length / 2, 4) around the midpoint
                    ex, ey = length / 2 * math.cos(t), 4 * math.sin(t)
                    pts.append(((x0 + x1) / 2 + ex * ca - ey * sa, (y0 + y1) / 2 + ex * sa + ey * ca))
                dr.polygon(pts, fill=tuple(int(v * 0.6) for v in col))
            for k in range(18):
                if bs[k] >= thr:
                    x, y = b[k]
                    dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=_COLORS[k])
        if hands:
            for sl in (slice(91, 112), slice(112, 133)):
                p, s = kp[sl], sc[sl]
                for e, (i, j) in enumerate(_HAND):
                    if s[i] >= thr and s[j] >= thr:
                        r, g, bl = colorsys.hsv_to_rgb(e / len(_HAND), 1, 1)
                        dr.line([tuple(p[i]), tuple(p[j])], fill=(int(r * 255), int(g * 255), int(bl * 255)), width=2)
                for k in range(21):
                    if s[k] >= thr:
                        x, y = p[k]
                        dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(0, 0, 255))
        if face:
            for k in range(23, 91):
                if sc[k] >= thr:
                    x, y = kp[k]
                    dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255))
    return np.asarray(canvas)


class _PoseBase(_Detector):
    """Whole-body pose picture (`detection` rtmdet-m-person + `pose` rtmw-x), drawn OpenPose-style."""

    threshold = 0.3

    def __init__(self, pose_model: str = "rtmw-x", det_model: str = "rtmdet-m-person", **load: Any) -> None:  # noqa: ANN401
        """Options: the fastforks `pose_model` / `det_model` ids and `pose.load` options."""
        self._ids = (det_model, pose_model)
        self._load = load
        self._models: tuple[Any, Any] | None = None

    def _people(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._models is None:
            from fastforks import detection, pose  # noqa: PLC0415

            self._models = (detection.load(self._ids[0]), pose.load(self._ids[1], **self._load))
        det, pose_model = self._models
        boxes = cast("DetectionResult", det(a)).boxes
        if len(boxes) == 0:
            return np.zeros((0, 133, 2), np.float32), np.zeros((0, 133), np.float32)
        r = cast("PoseResult", pose_model(a, boxes=boxes))
        return r.keypoints.float().cpu().numpy(), r.keypoint_scores.float().cpu().numpy()

    def _picture(
        self,
        image: Image.Image | np.ndarray,
        image_resolution: int,
        output_type: str | None,
        parts: tuple[bool, bool, bool],
    ) -> Image.Image | np.ndarray:
        a, output_type = _prep(image, output_type)
        xy, c = self._people(a)
        h, w = _target_size(*a.shape[:2], image_resolution)
        xy = xy * np.array([w / a.shape[1], h / a.shape[0]], np.float32)
        out = _draw_pose(xy, c, (h, w), body=parts[0], hands=parts[1], face=parts[2], thr=self.threshold)
        return Image.fromarray(out) if output_type == "pil" else out


class DWposeDetector(_PoseBase):
    """Body, hands and face (`detection` rtmdet-m-person + `pose` rtmw-x), drawn OpenPose-style."""

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, image_resolution: int = 512,
        output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The pose picture (coloured on black) of size `image_resolution` (multiples of 64)."""
        del kwargs, detect_resolution
        return self._picture(input_image, image_resolution, output_type, (True, True, True))


class OpenposeDetector(_PoseBase):
    """OpenPose picture from RTMW keypoints; `include_hand` / `include_face` choose extra parts."""

    def __call__(
        self, input_image: Image.Image | np.ndarray, detect_resolution: int = 512, image_resolution: int = 512,
        include_body: bool = True, include_hand: bool = False, include_face: bool = False,
        hand_and_face: bool | None = None, output_type: str | None = None, **kwargs: Any,  # noqa: ANN401
    ) -> Image.Image | np.ndarray:  # fmt: skip
        """The pose picture; `hand_and_face=True` sets both `include_hand` and `include_face`."""
        del kwargs, detect_resolution
        if hand_and_face is not None:
            include_hand = include_face = hand_and_face
        return self._picture(input_image, image_resolution, output_type, (include_body, include_hand, include_face))
