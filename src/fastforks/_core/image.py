"""Input images -> float32 RGB tensors `[B, 3, H, W]` in `[0, 1]`.

Accepted: file paths, encoded image bytes (`bytes`, `bytearray`, `io.BytesIO`: a PNG / JPEG / ... file's content, e.g.
an upload; decoded like a path), PIL images, numpy arrays (channel-last: `HW`, `HWC`, `BHWC`), MLX arrays (`mx.array`,
channel-last like numpy; copied to the host once) and torch tensors (channel-first: `HW`, `CHW`, `BCHW`). Integer
images are scaled by their dtype's maximum (uint8: 255, uint16: 65535);
floating-point images must already be in `[0, 1]`. One channel is replicated to RGB, a fourth (alpha) channel is
dropped. numpy arrays and PIL images are RGB (convert OpenCV's BGR first). Files (paths, URLs, bytes) are read
upright: the EXIF orientation tag (phone photos, orientation 2-8) is applied, so width and height swap for 5-8;
intrinsics `K` passed with a file are those of the upright photo. To read the stored pixels set the environment
variable `FASTFORKS_EXIF_ORIENTATION=0` (or `decode_image(..., exif=False)`). Arrays, tensors and PIL images are never
rotated (pass `PIL.ImageOps.exif_transpose(img)` yourself).

Paths are a convenience for standard images read with Pillow: PNG, JPEG, BMP, WebP, and 8/16-bit grayscale TIFF / PNG.
Files Pillow would read lossily (16-bit colour PNG / TIFF, float or 32-bit integer images) raise `InputError`; load
anything else (scientific TIFF, EXR, raw, .npy, OpenCV) yourself and pass a numpy array (HWC, RGB) or a torch tensor
(CHW).
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import functools
import io
import itertools
import logging
import os
import re
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, TypeAlias, TypeGuard, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.upload import own_copy

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Sequence

    import torch
    from PIL import Image
else:
    torch = lazy("torch")
    Image = lazy("PIL.Image")  # files and PIL inputs only: array inputs never import Pillow

ImageLike: TypeAlias = (  # a string: importing this module does not import torch (as `depth.ArrayLike`)
    "str | os.PathLike[str] | bytes | bytearray | io.BytesIO | Image.Image | np.ndarray | torch.Tensor"
)
"""Anything `to_rgb_batch` accepts."""

VideoLike: TypeAlias = "Sequence[ImageLike] | np.ndarray | torch.Tensor | str | os.PathLike[str]"
"""The frames of a video: a sequence of images, a `[T, H, W, 3]` / `[T, 3, H, W]` batch or a folder of images."""

_INT_MAX = {"uint8": 255.0, "uint16": 65535.0}  # by dtype name (torch's without its `torch.` prefix)
_PIL_MODES = ("L", "I;16", "I;16L", "I;16B", "RGB", "RGBA")  # read as they are
_PIL_TO_RGB = ("P", "1", "LA")  # 8-bit or less per channel: convert("RGB") is lossless
_PIL_8BIT_OTHER = ("CMYK", "YCbCr", "LAB", "HSV")  # 8 bits per channel, not RGB
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_GRAY = 0  # IHDR colour type
_HEAD = 26  # bytes of a PNG up to its colour type
_BYTE = 8
_UINT16_BITS, _UINT16_MAX = 16, 65535
_12BIT_MAX = 4095
_EXIF_ORIENTATION = 0x0112
_MAX_ORIENTATION, _FIRST_SWAPPED = 8, 5  # orientations 5-8 swap width and height
_TIFF_BITS, _TIFF_SAMPLES = 258, 277  # BitsPerSample, SamplesPerPixel
_CHECKED: ContextVar[bool] = ContextVar("fastforks_images_checked", default=False)  # see `checked_ranges`
_DEFERRED: ContextVar[list | None] = ContextVar("fastforks_images_deferred", default=None)  # `deferred_ranges`
_LATE: ContextVar[list | None] = ContextVar("fastforks_images_late", default=None)  # `late_ranges`
_LOSSLESS_FIX = (
    "load it with tifffile or cv2.imread(path, cv2.IMREAD_UNCHANGED) (then BGR->RGB) and pass the numpy array"
    " (HWC, uint16 or float in [0, 1])"
)
_RGB, _RGBA = 3, 4
_DIGITS = re.compile(r"(\d+)")
_FRAMES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")  # of a folder given as a video
_BATCH_DIMS = 4
_URL_TIMEOUT_S, _URL_MAX_BYTES = 30, 100 * 2**20
_FILE = (str, os.PathLike, bytes, bytearray, io.BytesIO)  # inputs `decode_image` reads
_DECODERS = 8  # threads at most for the files of one call
_pool: tuple[int, ThreadPoolExecutor] | None = None  # (pid, pool): a forked child starts its own threads
_CONVERTERS = 4  # row bands of a large integer image converted at once on the host (`_unit_float`)
_THREADED = 1 << 21  # values from which it is: below, handing out the bands costs what they save


def _is_pil(img: object) -> TypeGuard[Image.Image]:
    """Whether `img` is a PIL image (never imports Pillow: without it nothing is one)."""
    pil = sys.modules.get("PIL.Image")
    return pil is not None and isinstance(img, pil.Image)


def _as_tensor(img: ImageLike, *, host: bool = False) -> Any:  # noqa: ANN401, C901 - tensor, or array with `host`
    """Channel-first tensor `[B, C, H, W]` in the input dtype, except float64 -> float32.

    The one conversion of every image input (model calls, calibrated / two-view calls, `run_many`): models compute in
    float32 and MPS has no float64, so float64 images give the same numbers as their float32 copy on every path.

    `host`: a NumPy array `[B, C, H, W]` instead (a view of a numpy input; a tensor input is copied to the host), for
    the array runners (`Runner.arrays`); torch is not imported.
    """
    if isinstance(img, _FILE):
        return _as_tensor(decode_image(img), host=host)
    shape = tuple(getattr(img, "shape", ()))  # as the caller passed it, for the error messages
    if _is_pil(img):
        img = _pil_image(img)
    if type(img).__module__.partition(".")[0] == "mlx":  # an `mx.array`, without importing mlx: laid out as numpy
        img = np.array(img)
    if isinstance(img, np.ndarray):
        t = _from_numpy(img, host=host)
    elif arrays.is_tensor(img):
        t = img.float() if img.dtype in {torch.float64, torch.bfloat16} and host else img
        t = t.float() if t.dtype == torch.float64 else t
        if host:
            t = t.detach().cpu().numpy()
    else:
        hint = (
            ": not an image (a model call takes a flat list of images; a batch is a BHWC array or BCHW tensor)"
            if isinstance(img, (list, tuple))
            else " (path, encoded bytes, PIL image, numpy array or torch tensor)"
        )
        msg = f"unsupported image type {type(img).__name__}{hint}"
        raise InputError(msg)
    if t.ndim == 2:  # noqa: PLR2004 - HW
        t = t[None]
    if t.ndim == 3:  # noqa: PLR2004 - CHW
        t = t[None]
    if t.ndim != 4:  # noqa: PLR2004 - BCHW
        msg = f"image must have 2-4 dimensions, got shape {tuple(t.shape)}"
        raise InputError(msg)
    if 0 in t.shape:
        msg = f"empty image or batch, shape {shape or tuple(t.shape)}"
        raise InputError(msg)
    _check_channels(t, img, shape or tuple(t.shape))
    return t


def _check_channels(t: torch.Tensor, img: object, shape: tuple[int, ...]) -> None:
    """Raise `InputError` unless `t` (`[B, C, H, W]`) has 1, 3 or 4 channels; `shape` is the caller's input shape."""
    if t.shape[1] in (1, _RGB, _RGBA):
        return
    hint = "numpy is HWC, torch is CHW"
    if isinstance(img, np.ndarray) and img.ndim == _RGB and img.shape[-1] > _RGBA:
        hint += "; a gray batch BHW? use arr[..., None] (BHW1)"
    msg = f"image must have 1, 3 or 4 channels, got {t.shape[1]} (shape {shape}; {hint})"
    raise InputError(msg)


def is_url(source: object) -> TypeGuard[str]:
    """Whether `source` is a `str` with an `http://` or `https://` URL (local paths are never URLs)."""
    return isinstance(source, str) and source.startswith(("http://", "https://"))


def _download(url: str) -> bytes:
    """The body of `url` (30 s timeout, at most 100 MB); `InputError` naming the URL on any HTTP / network error."""
    import urllib.error  # noqa: PLC0415 - URL inputs only
    import urllib.request  # noqa: PLC0415

    try:
        with urllib.request.urlopen(url, timeout=_URL_TIMEOUT_S) as r:  # noqa: S310 - http(s) only, checked by is_url
            data = r.read(_URL_MAX_BYTES + 1)
    except (OSError, ValueError, urllib.error.URLError) as e:  # HTTPError is a URLError; timeouts are OSError
        if isinstance(e, urllib.error.HTTPError):
            e.close()  # python 3.14 warns about the response body's temp file otherwise
        msg = f"cannot download image {url!r}: {e}"
        raise InputError(msg) from e
    if len(data) > _URL_MAX_BYTES:
        msg = f"cannot download image {url!r}: larger than {_URL_MAX_BYTES >> 20} MB"
        raise InputError(msg)
    return data


def decode_image(
    source: str | os.PathLike[str] | bytes | bytearray | io.BytesIO, *, exif: bool | None = None
) -> np.ndarray:
    """Read an image file, an `http(s)://` URL (downloaded) or encoded bytes as the numpy array the model calls use.

    The array is channel-last (`HW` / `HWC`), uint8 / uint16. The decode of every path / URL / bytes input (Pillow, same
    checks); thread-safe, so pipelines call it from reader threads. The EXIF orientation is applied unless `exif` is
    False (None: on, unless `FASTFORKS_EXIF_ORIENTATION=0`).

    Raises:
        InputError: The file is missing or unreadable, the URL cannot be downloaded, the bytes are not an image, or
            Pillow would read it lossily (see the module docstring).
    """
    if is_url(source):
        source = _download(str(source))
    if isinstance(source, (bytes, bytearray, io.BytesIO)):
        data = source.getvalue() if isinstance(source, io.BytesIO) else bytes(source)
        name, head, fp = f"<{type(source).__name__}>", data[:_HEAD], io.BytesIO(data)
    else:
        name = os.fsdecode(source)
        head, fp = None, name
    try:
        with Image.open(fp) as im:
            gray16 = _check_lossless_file(im, name, head)
            arr = _pil_array(im, f"{name}: ", gray16=gray16)
            return _orient(arr, _orientation(im) if _exif_on(exif) else 1)
    except InputError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as e:  # missing, not an image, truncated, too large
        msg = f"cannot read image {name!r}: {e}"
        raise InputError(msg) from e


def read_images(
    sources: Iterable[str | os.PathLike[str] | bytes | bytearray | io.BytesIO], *, workers: int = 4
) -> Iterator[np.ndarray]:
    """Decode a stream of image files in background threads, in order, ahead of the loop that uses them.

    `for image in fastforks.read_images(paths): model(image)` gives the results of `model(path)`; the next files
    decode while the model runs, so a small model no longer waits for the JPEG decoder. For pairs zip two readers.
    At most `2 * workers` decoded images wait in memory.

    Args:
        sources: Paths, URLs or encoded bytes (what a model call reads as a file); may be a generator.
        workers: Decode threads.

    Raises:
        InputError: As the model call would for that file, when the loop reaches it.
    """
    it = iter(sources)
    ahead: collections.deque[Future[np.ndarray]] = collections.deque()
    with ThreadPoolExecutor(workers, thread_name_prefix="fastforks-read") as pool:
        try:
            while True:
                for src in itertools.islice(it, 2 * workers - len(ahead)):
                    try:
                        ahead.append(pool.submit(decode_image, src))
                    except RuntimeError:  # interpreter shutdown (an `atexit` handler): no new work for threads
                        yield from (f.result() for f in ahead)
                        ahead.clear()
                        yield from map(decode_image, itertools.chain((src,), it))
                        return
                if not ahead:
                    return
                yield ahead.popleft().result()
        finally:  # error or abandoned loop: drop what has not started
            for f in ahead:
                f.cancel()


def natural_key(text: str) -> tuple[list[int | str], str]:
    """Sort key that orders the digit runs numerically: `frame_2` before `frame_10`."""
    return [int(t) if t.isdigit() else t.casefold() for t in _DIGITS.split(text)], text


def video_frames(frames: object, what: str = "frames") -> Sequence[ImageLike] | np.ndarray | torch.Tensor:
    """The frames of a video argument as an indexable sequence (a folder: its image files in natural order).

    Raises:
        InputError: A video file, a folder without images, no frames, or not a sequence.
    """
    if isinstance(frames, str | os.PathLike):
        path = Path(frames)
        if not path.is_dir():
            msg = (
                f"{path} is not a folder of frames: video files are not decoded (FFmpeg is LGPL); extract the frames "
                f"first, e.g. `ffmpeg -i {path.name} frames/%05d.png`, and pass the folder"
            )
            raise InputError(msg)
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in _FRAMES), key=lambda p: natural_key(p.name))
        if not files:
            msg = f"{path} has no frames ({', '.join(_FRAMES)})"
            raise InputError(msg)
        return [str(p) for p in files]
    if isinstance(frames, bytes) or not hasattr(frames, "__len__") or not hasattr(frames, "__getitem__"):
        msg = f"{what} must be a sequence of frames, a [T, ...] batch or a folder, got {type(frames).__name__}"
        raise InputError(msg)
    if len(cast("Any", frames)) == 0:
        msg = "video has no frames"
        raise InputError(msg)
    return cast("Any", frames)


def _threads() -> ThreadPoolExecutor:
    """The process's threads for image work that releases the GIL: decoding files, converting large images."""
    global _pool  # noqa: PLW0603 - one pool per process
    if _pool is None or _pool[0] != os.getpid():
        workers = min(_DECODERS, os.cpu_count() or 1)
        _pool = os.getpid(), ThreadPoolExecutor(workers, thread_name_prefix="fastforks-decode")
    return _pool[1]


def _decoded(imgs: Sequence[ImageLike]) -> Sequence[ImageLike]:
    """`imgs` with the files of a pair / view list decoded in parallel (Pillow decodes without the GIL).

    One file (or none) is left to the sequential path; errors are those of the sequential order.
    """
    files = [i for i, img in enumerate(imgs) if isinstance(img, _FILE)]
    if len(files) < 2:  # noqa: PLR2004 - nothing to overlap
        return imgs
    try:
        rest = [_threads().submit(decode_image, imgs[i]) for i in files[1:]]  # ty: ignore[invalid-argument-type]
    except RuntimeError:  # interpreter shutdown (an `atexit` handler): the sequential path decodes
        return imgs
    out = list(imgs)
    try:
        out[files[0]] = decode_image(imgs[files[0]])  # ty: ignore[invalid-argument-type]
        for i, f in zip(files[1:], rest, strict=True):
            out[i] = f.result()
    finally:
        for f in rest:
            f.cancel()
    return out


class _Ahead:
    """The frames of a list with files: reading frame `t` starts to decode the files after it (`_DECODERS` at most)."""

    def __init__(self, frames: Sequence[ImageLike]) -> None:
        self.frames = frames
        self.ahead: dict[int, Future[np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, t: int) -> ImageLike:
        decoded = self.ahead.pop(t, None)
        window = range(t + 1, min(t + 1 + _DECODERS, len(self.frames)))
        for i in [i for i in self.ahead if i not in window]:  # the reader jumped: hold no frame it may never ask for
            self.ahead.pop(i).cancel()
        for i in window:
            if i not in self.ahead and isinstance(self.frames[i], _FILE):
                try:
                    self.ahead[i] = _threads().submit(decode_image, self.frames[i])  # ty: ignore[invalid-argument-type]
                except RuntimeError:  # interpreter shutdown (an `atexit` handler): the caller decodes
                    break
        return self.frames[t] if decoded is None else decoded.result()


def read_ahead(frames: Sequence[ImageLike] | np.ndarray | torch.Tensor) -> Any:  # noqa: ANN401 - the same frames
    """`frames` (of `video_frames`) for a model that reads them in order: files are decoded in threads ahead of it."""
    if isinstance(frames, (list, tuple)) and any(isinstance(f, _FILE) for f in frames):
        return _Ahead(frames)
    return frames


def _exif_on(exif: bool | None = None) -> bool:  # noqa: FBT001 - a tri-state, not a flag
    """Whether to apply the EXIF orientation: the argument, else on unless `FASTFORKS_EXIF_ORIENTATION` is 0 / off."""
    if exif is not None:
        return exif
    return os.environ.get("FASTFORKS_EXIF_ORIENTATION", "1").strip().lower() not in {"0", "false", "off", "no"}


def _late_metadata(png: IO[bytes]) -> bool:
    """Whether a PNG file has text or EXIF chunks after its pixels (reads the chunk headers only)."""
    png.seek(len(_PNG_SIGNATURE))
    pixels = False
    while len(head := png.read(8)) == 8:  # noqa: PLR2004 - length, type; then the data and a CRC of 4 bytes
        if pixels and head[4:] in {b"eXIf", b"tEXt", b"zTXt", b"iTXt"}:
            return True
        pixels |= head[4:] == b"IDAT"
        png.seek(int.from_bytes(head[:4], "big") + 4, os.SEEK_CUR)
    return False


def _orientation(im: Image.Image, *, header: bool = False) -> int:
    """The EXIF orientation (1-8) of an opened file; 1 when absent, damaged or out of range.

    `header`: the pixels are not wanted. Pillow decodes a PNG to look for metadata behind them.
    """
    try:
        fast = header and im.format == "PNG" and not _late_metadata(cast("Any", im).fp)
        value = int((Image.Image.getexif(im) if fast else im.getexif()).get(_EXIF_ORIENTATION, 1))
    except Exception:  # noqa: BLE001 - a damaged EXIF block must not fail the decode
        return 1
    return value if 1 <= value <= _MAX_ORIENTATION else 1


def _orient(arr: np.ndarray, orientation: int) -> np.ndarray:
    """`arr` (`HW` / `HWC`) shown upright: the numpy form of `PIL.ImageOps.exif_transpose` for orientation 1-8."""
    if orientation == 1:
        return arr
    if orientation in {5, 6, 7, 8}:
        arr = arr.swapaxes(0, 1)  # transpose; 6 and 8 then flip one axis (5: transpose, 7: transverse)
    flips = {2: (1,), 3: (0, 1), 4: (0,), 5: (), 6: (1,), 7: (0, 1), 8: (0,)}[orientation]
    return np.ascontiguousarray(np.flip(arr, flips) if flips else arr)


def orient_points(xy: np.ndarray, size: tuple[int, int], orientation: int) -> np.ndarray:
    """Pixel-centre coordinates `[..., 2]` (x, y) in a stored image of `size` (width, height) -> the upright image."""
    w, h = size
    x, y = xy[..., 0] + 0.5, xy[..., 1] + 0.5  # continuous coordinates: pixel i spans [i, i + 1]
    nx, ny = {
        1: (x, y),
        2: (w - x, y),
        3: (w - x, h - y),
        4: (x, h - y),
        5: (y, x),
        6: (h - y, x),
        7: (h - y, w - x),
        8: (y, w - x),
    }[orientation]
    return np.stack([nx, ny], -1) - 0.5


def image_info(source: str | os.PathLike[str] | bytes | bytearray | io.BytesIO) -> tuple[tuple[int, int], int]:
    """`((width, height), EXIF orientation)` of a file from its header: the stored size, not swapped."""
    fp = (
        io.BytesIO(bytes(source) if not isinstance(source, io.BytesIO) else source.getvalue())
        if isinstance(source, (bytes, bytearray, io.BytesIO))
        else source
    )
    with Image.open(fp) as im:
        return im.size, _orientation(im, header=True)


def image_size(
    source: str | os.PathLike[str] | bytes | bytearray | io.BytesIO, *, exif: bool | None = None
) -> tuple[int, int]:
    """`(width, height)` of the image `decode_image` returns for `source`, from the file header (no decode)."""
    (w, h), orientation = image_info(source)
    return (h, w) if _exif_on(exif) and orientation >= _FIRST_SWAPPED else (w, h)


@functools.cache
def _say_rotated() -> None:
    """One warning per process: a PIL image from a phone lies on its side, the same file by path does not."""
    logging.getLogger("fastforks").warning(
        "a PIL image has an EXIF rotation, which is not applied: pass the file's path, or %s first",
        "PIL.ImageOps.exif_transpose(image)",
    )


@functools.cache
def _say_12bit() -> None:
    logging.getLogger("fastforks").warning(
        "a uint16 image has no value above %d. uint16 images are divided by 65535, so 10- or 12-bit camera data comes"
        " out nearly black: pass image / 1023.0 or image / 4095.0 instead",
        _12BIT_MAX,
    )


def _check_12bit(a: np.ndarray) -> None:
    """One warning per process for 10- and 12-bit data in a uint16 image `[..., H, W]` (every fourth row is read)."""
    rows = a[..., ::4, :]
    if rows.size and 0 < rows.max() <= _12BIT_MAX:
        _say_12bit()


def _pil_image(im: Image.Image) -> np.ndarray:
    """`_pil_array` of a passed PIL image; a lazily opened truncated or oversized file is an `InputError`."""
    try:
        arr = _pil_array(im, "PIL image: ")
    except InputError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        msg = f"cannot read the PIL image: {e}"
        raise InputError(msg) from e
    if "exif" in im.info and _exif_on() and _orientation(im) > 1:
        _say_rotated()
    return arr


def _pil_array(im: Image.Image, where: str, *, gray16: bool = False) -> np.ndarray:
    """The pixels of `im` as numpy; modes that `convert("RGB")` would clip or round raise.

    `gray16`: the file header says 16-bit grayscale, which Pillow < 13 opens as mode `I` (int32) instead of `I;16`;
    such an image is returned as uint16.
    """
    if im.mode in _PIL_MODES:
        return np.asarray(im)
    if im.mode == "I" and gray16:
        a = np.asarray(im)
        if a.size and (a.min() < 0 or a.max() > _UINT16_MAX):
            msg = f"{where}16-bit grayscale file with values outside [0, {_UINT16_MAX}] ({a.min()}..{a.max()})"
            raise InputError(msg)
        return a.astype(np.uint16)
    if im.mode in _PIL_TO_RGB:
        return np.asarray(im.convert("RGB"))
    if im.mode in _PIL_8BIT_OTHER:  # 8-bit per channel: the Pillow conversion is the right one
        msg = f'{where}Pillow mode {im.mode} is not RGB; convert it yourself: Image.open(path).convert("RGB")'
        raise InputError(msg)
    msg = f"{where}Pillow mode {im.mode} would be converted to 8-bit RGB lossily; {_LOSSLESS_FIX}"
    raise InputError(msg)


def _check_lossless_file(im: Image.Image, path: str, head: bytes | None = None) -> bool:
    """Raise for files Pillow opens in a lossy 8-bit mode (16-bit colour PNG, >8-bit multi-channel TIFF).

    Returns:
        Whether the header says 9-16-bit grayscale (one channel), so a mode `I` image of it is uint16 data.
    """
    if im.format == "PNG":
        if head is None:
            with Path(path).open("rb") as f:
                head = f.read(_HEAD)  # signature, IHDR length + type, width, height, bit depth, colour type
        if head[:8] == _PNG_SIGNATURE and head[24] > _BYTE and head[25] != _PNG_GRAY:
            msg = f"{path}: {head[24]}-bit colour PNG, which Pillow reads as 8-bit; {_LOSSLESS_FIX}"
            raise InputError(msg)
        return head[:8] == _PNG_SIGNATURE and head[24] > _BYTE and head[25] == _PNG_GRAY
    if im.format == "TIFF":
        tags = getattr(im, "tag_v2", {})
        bits = tags.get(_TIFF_BITS, 1)
        bits = max(bits) if isinstance(bits, tuple) else bits
        samples = tags.get(_TIFF_SAMPLES, 1)
        if bits > _BYTE and samples > 1:
            msg = f"{path}: {samples}-channel {bits}-bit TIFF, which Pillow reads as 8-bit; {_LOSSLESS_FIX}"
            raise InputError(msg)
        return samples == 1 and _BYTE < bits <= _UINT16_BITS
    return False


def _from_numpy(img: np.ndarray, *, host: bool = False) -> Any:  # noqa: ANN401 - tensor, or array with `host`
    """Channel-last numpy (`HW`, `HWC`, `BHWC`, any byte order) -> channel-first tensor (`host`: array view)."""
    if img.ndim not in (2, 3, 4):
        msg = f"numpy image must be HW, HWC or BHWC, got shape {img.shape}"
        raise InputError(msg)
    if img.ndim == _RGB and img.shape[0] in (1, _RGB, _RGBA) and img.shape[-1] not in (1, _RGB, _RGBA):
        msg = (
            f"numpy images are channel-last (HWC), got shape {img.shape}: CHW? use img.transpose(1, 2, 0);"
            " a gray batch BHW? use img[..., None] (BHW1)"
        )
        raise InputError(msg)
    if img.dtype.kind == "f" and img.dtype.itemsize == 8:  # noqa: PLR2004 - float64, any byte order
        img = img.astype(np.float32)  # see `_as_tensor`; one copy, also for the byte order
    elif not img.dtype.isnative:
        img = img.astype(img.dtype.newbyteorder("="))
    if host:
        if img.dtype.kind not in "biuf":  # object, string, datetime arrays
            msg = f"unsupported image dtype {img.dtype} (use uint8, uint16 or float in [0, 1])"
            raise InputError(msg)
        return img[None] if img.ndim == 2 else np.moveaxis(img, -1, -3)  # noqa: PLR2004 - HW has no channel axis
    try:
        if img.ndim >= _RGB and img.strides[-1] < 0:  # `bgr[..., ::-1]`: NumPy copies it five times slower than torch
            t = torch.from_numpy(np.require(img[..., ::-1], requirements="CW")).flip(-1)
        else:
            t = torch.from_numpy(np.require(img, requirements="CW"))  # PIL arrays are read-only: copy those
    except TypeError as e:  # object, string, datetime arrays
        msg = f"unsupported image dtype {img.dtype} (use uint8, uint16 or float in [0, 1])"
        raise InputError(msg) from e
    return t[None] if t.ndim == 2 else t.movedim(-1, -3)  # noqa: PLR2004 - HW has no channel axis


def to_rgb_batch(img: ImageLike, device: torch.device, *, keep_uint8: bool = False) -> torch.Tensor:
    """Convert one image (or a batch) to float32 RGB `[B, 3, H, W]` in `[0, 1]` on `device`.

    With `keep_uint8`, uint8 images stay uint8 (levels 0..255; no full-size float32 copy, see `Runner.uint8_input`).

    Raises:
        InputError: Unsupported type, shape, channel count, dtype or value range.
    """
    t, _, bounds = _to_rgb(img, device, keep_uint8=keep_uint8)
    _check_ranges([bounds])
    return t


def to_rgb_batches(imgs: Sequence[ImageLike], device: torch.device) -> list[torch.Tensor]:
    """`to_rgb_batch` of each image, with one host sync for all value-range checks.

    Raises:
        InputError: As `to_rgb_batch` (the first image out of range is named).
    """
    conv = [_to_rgb(img, device) for img in _decoded(imgs)]
    _check_ranges([b for _, _, b in conv])
    return [t for t, _, _ in conv]


def _rgb8_photos(imgs: Sequence[ImageLike]) -> TypeGuard[Sequence[np.ndarray]]:
    first = imgs[0]
    return (
        isinstance(first, np.ndarray)
        and first.ndim == _RGB
        and first.shape[-1] == _RGB
        and first.size > 0
        and all(isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.shape == first.shape for x in imgs)
    )


def to_rgb_stack(
    imgs: Sequence[ImageLike], device: torch.device, check: Callable[[list[tuple[int, ...]]], None]
) -> torch.Tensor:
    """Join a nonempty image sequence after its task checks the individual BCHW shapes.

    For equally sized byte RGB photos, convert each into its final slice. This avoids keeping a second
    float stack alive during concatenation. Other inputs share the usual conversion and range checks.
    """
    decoded = _decoded(imgs)
    if (
        len(decoded) > 1
        and device is not arrays.HOST
        and device.type in ("cpu", "cuda")
        and _rgb8_photos(decoded)
        and torch.get_default_dtype() == torch.float32
    ):
        shape = (1, _RGB, *decoded[0].shape[:2])
        check([shape] * len(decoded))
        out = torch.empty((len(decoded), *shape[1:]), dtype=torch.float32, device=device)
        for i, img in enumerate(decoded):
            frame = _as_tensor(img)
            if device.type == "cuda":
                torch.div(own_copy(frame, device).to(device, non_blocking=True), 255.0, out=out[i : i + 1])
            else:
                out[i : i + 1].copy_(frame).div_(255.0)
        return out
    parts = to_rgb_batches(decoded, device)
    check([tuple(t.shape) for t in parts])
    return arrays.cat(parts) if len(parts) > 1 else parts[0]


def to_rgb_pair(
    left: ImageLike, right: ImageLike, device: torch.device, names: tuple[str, str] = ("left", "right")
) -> tuple[torch.Tensor, torch.Tensor]:
    """`to_rgb_batch` of both images of a pair, which must have the same shape and both be gray or both colour.

    Args:
        left: First image of the pair.
        right: Second image.
        device: Target device.
        names: What the two images are called in error messages.

    Raises:
        InputError: As `to_rgb_batch`, or the two images differ in shape or in gray / colour.
    """
    left, right = _decoded((left, right))
    (lt, lc, lb), (rt, rc, rb) = _to_rgb(left, device), _to_rgb(right, device)
    _check_ranges([lb, rb])  # one host sync for both
    a, b = names
    if lt.shape != rt.shape:
        msg = f"{a} and {b} differ in shape: {tuple(lt.shape)} vs {tuple(rt.shape)}"
        raise InputError(msg)
    if (lc == 1) != (rc == 1):
        msg = f"{a} and {b} differ in colour: {lc} vs {rc} channel(s); convert both to RGB (or both to gray)"
        raise InputError(msg)
    return lt, rt


@contextlib.contextmanager
def checked_ranges() -> Generator[None]:
    """Internal: inside, float images are not range-checked (the caller checked these pixel values already).

    For a second model run on the same images within one logical call (stereo `views="both"`: the mirrored pair).
    """
    token = _CHECKED.set(True)
    try:
        yield
    finally:
        _CHECKED.reset(token)


@contextlib.contextmanager
def deferred_ranges() -> Generator[None]:
    """Internal: inside, float value-range checks are collected and run once on leaving (one host sync in all).

    For per-frame video decoding: one check per frame would wait for the device once per frame. An out-of-range frame
    then raises (naming its values) after the block's work, not before it; a block left by an exception checks nothing.
    """
    pending: list[tuple[torch.Tensor, torch.Tensor]] = []
    token = _DEFERRED.set(pending)
    try:
        yield
    finally:
        _DEFERRED.reset(token)
    _check_ranges(pending)


@contextlib.contextmanager
def late_ranges() -> Generator[None]:
    """Internal: inside, the float value-range checks of CUDA images are read once on leaving, without a host sync.

    Every model `__call__` runs inside (`Model.__init_subclass__`). The check's `[min, max]` goes to pinned host memory
    behind a CUDA event, so the host launches the network without waiting for the device; on leaving it waits only for
    that event (stream-ordered before the network, so usually done). An out-of-range image then raises after the
    call's work was queued; when the call itself fails, an out-of-range image is reported instead (chained), as the
    likelier cause.
    """
    pending: list[tuple[torch.cuda.Event, torch.Tensor]] = []
    token = _LATE.set(pending)
    try:
        yield
    except Exception as e:
        err = None
        with contextlib.suppress(Exception):  # the original error stands if the check cannot be read (a CUDA fault)
            err = _late_error(pending)
        if err is not None:
            raise err from e
        raise
    finally:
        _LATE.reset(token)
    err = _late_error(pending)
    if err is not None:
        raise err


def _late_error(pending: Sequence[tuple[torch.cuda.Event, torch.Tensor]]) -> InputError | None:
    """The error of the first out-of-range image among the queued checks of `late_ranges`, or `None`."""
    for event, host in pending:
        event.synchronize()
        for lo, hi in host.tolist():
            if not (lo >= 0 and hi <= 1):  # also NaN (every comparison with NaN is False)
                return _range_error(lo, hi)
    return None


def _range_error(lo: float, hi: float) -> InputError:
    return InputError(
        f"float images must be finite and in [0, 1], got [{lo:.9g}, {hi:.9g}]"
        " (divide 0..255 images by 255; clamp(0, 1) values that overshoot, e.g. after bicubic resizing)"
    )


def _check_ranges(bounds: Sequence[tuple[torch.Tensor, torch.Tensor] | None]) -> None:
    """Raise `InputError` for the first float image whose `[min, max]` (`bounds`) is not finite and in `[0, 1]`."""
    given = [b for b in bounds if b is not None]
    if not given:
        return
    for lo, hi in given:  # NumPy images (array runners): plain floats, checked now
        if isinstance(lo, float) and not (lo >= 0 and hi <= 1):  # also NaN
            raise _range_error(lo, hi)
    given = [b for b in given if not isinstance(b[0], float)]
    if not given:
        return
    pending = _DEFERRED.get()
    if pending is not None:
        pending.extend(given)
        return
    late = _LATE.get()
    device = given[0][0].device
    if (
        late is not None
        and device.type == "cuda"
        and all(lo.device == device for lo, _ in given)
        and not torch.compiler.is_compiling()
    ):
        host = torch.empty((len(given), 2), dtype=given[0][0].dtype, pin_memory=True)
        for row, b in zip(host, given, strict=True):  # no `stack`: many models use its GPU kernels for nothing else
            for value, bound in zip(row, b, strict=True):
                value.copy_(bound, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        late.append((event, host))
        return
    ok = [(lo >= 0) & (hi <= 1) for lo, hi in given]  # also rejects NaN (every comparison with NaN is False)
    if bool(ok[0] if len(ok) == 1 else torch.stack(ok).all()):  # one host sync
        return
    lo, hi = next(b for b, good in zip(given, ok, strict=True) if not bool(good))
    raise _range_error(lo.item(), hi.item())


def _to_rgb(
    img: ImageLike, device: torch.device, *, keep_uint8: bool = False
) -> tuple[torch.Tensor, int, tuple[torch.Tensor, torch.Tensor] | None]:
    """`to_rgb_batch` without the value-range check: the image, its input channels and its float `[min, max]`.

    The bounds are `None` for integer images and inside `checked_ranges`. On `arrays.HOST` the image is a NumPy array
    and the bounds are floats (`_to_rgb_host`).
    """
    if device is arrays.HOST:
        return cast("Any", _to_rgb_host(img, keep_uint8=keep_uint8))  # NumPy on `HOST` (see above)
    t = _as_tensor(img)
    if t.device.type == "meta":
        msg = "image is a meta tensor (it has no data)"
        raise InputError(msg)
    c = t.shape[1]  # 1, 3 or 4 (checked by `_as_tensor`)
    if c == _RGBA:
        t = t[:, :_RGB]
    t = own_copy(t, device)
    bounds = None
    lazy = t.device.type != "mps"  # an unawaited copy off MPS reads the host tensor before its values arrive
    if t.is_floating_point():
        t = t.to(device, torch.float32, non_blocking=lazy)
        if not _CHECKED.get():
            bounds = t.aminmax()
    elif keep_uint8 and t.dtype == torch.uint8:
        t = t.to(device, non_blocking=lazy)
    else:
        scale = _INT_MAX.get(str(t.dtype).removeprefix("torch."))
        if scale is None:
            msg = f"unsupported image dtype {t.dtype} (use uint8, uint16 or float in [0, 1])"
            raise InputError(msg)
        if scale == _UINT16_MAX and t.device.type == "cpu":
            _check_12bit(t.numpy())
        t = _integer_rgb(t.to(device, non_blocking=lazy), scale, lazy=lazy)
    if t.shape[1] == 1:
        t = t.expand(-1, _RGB, -1, -1)
    return t.contiguous(), c, bounds


def _integer_rgb(t: torch.Tensor, scale: float, *, lazy: bool) -> torch.Tensor:
    """Convert integer samples directly into the planar float result when possible."""
    if torch.get_default_dtype() == torch.float32:
        # Interleaved RGB(A) would otherwise require a full-size temporary before contiguous().
        if t.device.type == "cuda" and not t.is_contiguous():
            return torch.div(t, scale, out=torch.empty(t.shape, dtype=torch.float32, device=t.device))
        if t.device.type == "cpu":
            return t.to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(scale)
    return torch.div(t, scale).float() if lazy else t.to(torch.float32).div_(scale)


class _VImageBuffer(ctypes.Structure):
    _fields_ = (
        ("data", ctypes.c_void_p),
        ("height", ctypes.c_ulong),
        ("width", ctypes.c_ulong),
        ("row_bytes", ctypes.c_size_t),
    )


_VIMAGE_NO_TILE = 16  # `kvImageDoNotTile`: on the calling thread only


@functools.lru_cache(maxsize=1)
def _vimage_deinterleave() -> Callable[..., int] | None:
    """Accelerate's `vImageConvert_RGB888toPlanar8` (every Mac has it), else `None`."""
    if sys.platform != "darwin":
        return None
    try:
        f = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate").vImageConvert_RGB888toPlanar8
    except (OSError, AttributeError):
        return None
    f.restype = ctypes.c_ssize_t
    f.argtypes = (*(ctypes.POINTER(_VImageBuffer),) * 4, ctypes.c_uint32)
    return f


def _planar_rgb8(a: np.ndarray) -> np.ndarray | None:
    """A contiguous copy of uint8 `[B, 3, H, W]` that views interleaved RGB rows, by Accelerate; else `None`.

    NumPy's strided copy takes about 12 ms for a 12 MP photo, Accelerate's deinterleave under 2.
    """
    if a.ndim != _BATCH_DIMS or a.shape[1] != _RGB or not a.size:
        return None
    b, _, h, w = a.shape
    row = a.strides[2]
    if a.strides[1] != 1 or a.strides[3] != _RGB or row < _RGB * w:
        return None
    f = _vimage_deinterleave()
    if f is None:
        return None
    out = np.empty(a.shape, np.uint8)
    for i in range(b):
        src = _VImageBuffer(a[i, 0].ctypes.data, h, w, row)
        planes = [_VImageBuffer(out[i, c].ctypes.data, h, w, w) for c in range(_RGB)]
        if f(src, *planes, _VIMAGE_NO_TILE):
            return None
    return out


def _unit_float(a: np.ndarray, scale: float) -> np.ndarray:
    """The integer `[B, C, H, W]` as a contiguous float32 `a / scale`, large ones in row bands on threads.

    The same values either way (each is one float32 division). A 12 MP uint8 photo takes 5 ms instead of 16.
    """
    s = np.float32(scale)
    if a.size >= _THREADED:
        out = np.empty(a.shape, np.float32)
        rows = -(-a.shape[2] // _CONVERTERS)

        def band(y: int) -> None:
            np.divide(a[:, :, y : y + rows], s, out=out[:, :, y : y + rows], dtype=np.float32)

        try:
            rest = [_threads().submit(band, y) for y in range(rows, a.shape[2], rows)]
        except RuntimeError:  # interpreter shutdown (an `atexit` handler): converted below
            pass
        else:
            band(0)
            for f in rest:
                f.result()
            return out
    # planar in one pass: an interleaved float copy would need a second one for the contiguous result
    out = a.astype(np.float32, order="C")
    out /= s  # in float32, as the tensor path's `div_`
    return out


def interleaved(a: np.ndarray) -> np.ndarray:
    """A `[C, H, W]` NumPy image as a contiguous `[H, W, C]`, large ones copied in row bands on threads.

    No copy if its memory is interleaved already. A planar float 1080p image takes 1.5 ms instead of 7.
    """
    view = np.moveaxis(a, 0, -1)
    if view.flags.c_contiguous or a.size < _THREADED:
        return np.ascontiguousarray(view)
    out = np.empty(view.shape, a.dtype)
    rows = -(-a.shape[1] // _CONVERTERS)

    def band(y: int) -> None:
        for c, plane in enumerate(a):  # plane by plane: NumPy's own transposed copy is far slower
            out[y : y + rows, :, c] = plane[y : y + rows]

    try:
        rest = [_threads().submit(band, y) for y in range(rows, a.shape[1], rows)]
    except RuntimeError:  # interpreter shutdown (an `atexit` handler)
        return np.ascontiguousarray(view)
    band(0)
    for f in rest:
        f.result()
    return out


def _to_rgb_host(img: ImageLike, *, keep_uint8: bool = False) -> tuple[np.ndarray, int, tuple[float, float] | None]:
    """`_to_rgb` as NumPy (`arrays.HOST`): the same float32 values as the tensor path, computed on the host."""
    a = _as_tensor(img, host=True)
    c = a.shape[1]
    if c == _RGBA:
        a = a[:, :_RGB]
    bounds = None
    if a.dtype.kind == "f":
        a = a.astype(np.float32, copy=False)
        if not _CHECKED.get():
            bounds = (float(a.min()), float(a.max()))
    elif not (keep_uint8 and a.dtype == np.uint8):
        scale = _INT_MAX.get(str(a.dtype)) if a.dtype.kind == "u" else None
        if scale is None:
            msg = f"unsupported image dtype {a.dtype} (use uint8, uint16 or float in [0, 1])"
            raise InputError(msg)
        if scale == _UINT16_MAX:
            _check_12bit(a)
        a = _unit_float(a, scale)
    if a.shape[1] == 1:
        a = np.broadcast_to(a, (a.shape[0], _RGB, *a.shape[2:]))
    planar = _planar_rgb8(a) if a.dtype == np.uint8 else None
    return np.ascontiguousarray(a) if planar is None else planar, c, bounds


def is_batch(img: ImageLike) -> bool:
    """Whether `img` is a batch (`BHWC` numpy / `BCHW` torch), i.e. whether results keep the leading `B`."""
    return getattr(img, "ndim", 0) == _BATCH_DIMS


def unbatch(maps: dict[str, torch.Tensor], img: ImageLike) -> dict[str, torch.Tensor]:
    """`maps` of a `[1, ...]` batch without the leading dim, unless `img` was a batch."""
    # `np.asarray`: indexing a NumPy `[1]` array gives a scalar, not the 0-d array (calibration's roll / pitch / vfov)
    if is_batch(img):
        return maps
    return {  # ty: ignore[invalid-return-type] - an array runner's maps are NumPy where the base is torch-typed
        k: np.asarray(v[0]) if isinstance(v, np.ndarray) else v[0] for k, v in maps.items()
    }
