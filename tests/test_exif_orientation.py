"""EXIF orientation 1-8 of JPEG / PNG files is applied by the one shared decoder (pixels, sizes, points)."""

import io

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngImageFile

from fastforks._core.image import (
    _say_rotated,
    decode_image,
    image_info,
    image_size,
    orient_points,
    read_images,
    to_rgb_batch,
)

W, H = 6, 4


def _stored() -> np.ndarray:
    a = np.zeros((H, W, 3), np.uint8)
    a[..., 0] = np.arange(W) * 40  # red grows with x
    a[..., 1] = np.arange(H)[:, None] * 60  # green grows with y
    return a


def _file(orientation: int, fmt: str = "PNG") -> bytes:
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    Image.fromarray(_stored()).save(
        buf, fmt, exif=exif, **({"quality": 100, "subsampling": 0} if fmt == "JPEG" else {})
    )
    return buf.getvalue()


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_decode_matches_pillow_exif_transpose(orientation, fmt):
    data = _file(orientation, fmt)
    expected = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    got = decode_image(data)
    assert got.shape == expected.shape
    np.testing.assert_array_equal(got, expected)
    assert image_size(data) == got.shape[1::-1]
    assert to_rgb_batch(data, "cpu").shape[-2:] == got.shape[:2]


@pytest.mark.parametrize("orientation", range(1, 9))
def test_switch_off_gives_stored_pixels(orientation, monkeypatch):
    data = _file(orientation)
    np.testing.assert_array_equal(decode_image(data, exif=False), _stored())
    assert image_size(data, exif=False) == (W, H)
    monkeypatch.setenv("FASTFORKS_EXIF_ORIENTATION", "0")
    np.testing.assert_array_equal(decode_image(data), _stored())
    assert image_size(data) == (W, H)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_orient_points_follow_the_pixels(orientation):
    """A stored pixel's (x, y) maps to the pixel holding the same colour in the upright image."""
    (w, h), o = image_info(_file(orientation))
    assert ((w, h), o) == ((W, H), orientation)
    up = decode_image(_file(orientation))
    stored = _stored()
    xy = np.array([[x, y] for y in range(H) for x in range(W)], float)
    moved = np.rint(orient_points(xy, (W, H), orientation)).astype(int)
    assert np.allclose(orient_points(xy, (W, H), orientation), moved)  # whole pixels stay whole
    for (x, y), (nx, ny) in zip(xy.astype(int), moved, strict=True):
        np.testing.assert_array_equal(up[ny, nx], stored[y, x])


def test_arrays_and_pil_images_are_not_rotated():
    img = Image.open(io.BytesIO(_file(6)))
    assert to_rgb_batch(img, "cpu").shape[-2:] == (H, W)
    assert to_rgb_batch(_stored(), "cpu").shape[-2:] == (H, W)


def test_read_images_and_paths(tmp_path):
    p = tmp_path / "a.jpg"
    p.write_bytes(_file(8, "JPEG"))
    assert next(read_images([p])).shape[:2] == (W, H)
    assert image_size(p) == (H, W)
    assert to_rgb_batch(str(p), "cpu").shape[-2:] == (W, H)


@pytest.mark.parametrize("late", [False, True])
def test_png_size_reads_no_pixels(monkeypatch, late):
    """The orientation may stand before or behind the pixels; only the second case needs Pillow's full read."""
    data = _file(6)
    if late:  # move the eXIf chunk behind the pixels
        at = data.index(b"eXIf") - 4
        end = at + 12 + int.from_bytes(data[at : at + 4], "big")
        data = data[:at] + data[end:-12] + data[at:end] + data[-12:]
    want = decode_image(data).shape[1::-1]
    loads = []
    load = PngImageFile.load
    monkeypatch.setattr(PngImageFile, "load", lambda im: (loads.append(1), load(im))[1])
    assert image_size(data) == want
    assert bool(loads) == late


def test_a_rotated_pil_image_is_named_once(caplog):
    _say_rotated.cache_clear()
    for _ in range(2):
        assert to_rgb_batch(Image.open(io.BytesIO(_file(6, "JPEG"))), torch.device("cpu")).shape == (1, 3, H, W)
    assert [r.message.count("EXIF rotation") for r in caplog.records] == [1]
