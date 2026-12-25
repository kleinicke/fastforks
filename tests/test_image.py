from __future__ import annotations

import functools
import http.server
import importlib
import struct
import threading
import types
import warnings
import zlib

import numpy as np
import pytest
import torch
from PIL import Image

import fastforks
from fastforks import InputError
from fastforks._core import image as image_mod
from fastforks._core.image import interleaved, to_rgb_batch, unbatch, video_frames
from fastforks._core.upload import device_tensor, to_host
from fastforks.stereo import pipeline

CPU = torch.device("cpu")
RGB = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)  # H=2, W=3, C=3


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_flipped_channels(dtype):
    """`bgr[..., ::-1]` of an image or a batch."""
    a = (np.random.default_rng(0).random((2, 5, 7, 3)) * (255 if dtype == np.uint8 else 1)).astype(dtype)
    for x in (a, a[0]):
        assert torch.equal(to_rgb_batch(x[..., ::-1], CPU), to_rgb_batch(x[..., ::-1].copy(), CPU))


def test_numpy_hwc_uint8():
    t = to_rgb_batch(RGB, CPU)
    assert t.shape == (1, 3, 2, 3)
    assert t.dtype == torch.float32
    torch.testing.assert_close(t[0], torch.from_numpy(RGB).permute(2, 0, 1).float() / 255)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_stack_byte_photos(device, tmp_path):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    target = torch.device(device)
    rgb = np.arange(19 * 23 * 3, dtype=np.uint8).reshape(19, 23, 3)
    path = tmp_path / "photo.png"
    Image.fromarray(rgb).save(path)
    rgb.flags.writeable = False
    frames = [path, rgb[:, ::-1], path, rgb]
    want = torch.cat(image_mod.to_rgb_batches(frames, target))
    seen = []
    got = image_mod.to_rgb_stack(frames, target, seen.extend)
    assert seen == [(1, 3, 19, 23)] * len(frames)
    assert got.is_contiguous()
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_stack_mixed_inputs_and_ranges():
    frames = [RGB, RGB[..., 0], np.zeros((2, 2, 3, 4), dtype=np.float32)]
    seen = []
    got = image_mod.to_rgb_stack(frames, CPU, seen.extend)
    assert seen == [(1, 3, 2, 3), (1, 3, 2, 3), (2, 3, 2, 3)]
    torch.testing.assert_close(got, torch.cat(image_mod.to_rgb_batches(frames, CPU)), rtol=0, atol=0)
    with pytest.raises(InputError, match="float images must be finite"):
        image_mod.to_rgb_stack([RGB, RGB.astype(np.float32)], CPU, seen.extend)


def test_layouts_agree(tmp_path):
    ref = to_rgb_batch(RGB, CPU)
    path = tmp_path / "x.png"
    Image.fromarray(RGB).save(path)
    for img in (torch.from_numpy(RGB).permute(2, 0, 1), RGB[None], Image.fromarray(RGB), path, str(path)):
        torch.testing.assert_close(to_rgb_batch(img, CPU), ref)


def test_gray_alpha_uint16_float():
    gray = to_rgb_batch(RGB[..., 0], CPU)
    assert gray.shape == (1, 3, 2, 3)
    assert torch.equal(gray[:, 0], gray[:, 2])
    rgba = np.concatenate([RGB, np.full((2, 3, 1), 7, np.uint8)], -1)
    torch.testing.assert_close(to_rgb_batch(rgba, CPU), to_rgb_batch(RGB, CPU))
    u16 = to_rgb_batch(np.full((2, 2), 65535, np.uint16), CPU)
    assert torch.all(u16 == 1)
    f = np.full((2, 2, 3), 0.5, np.float32)
    assert torch.all(to_rgb_batch(f, CPU) == 0.5)


@pytest.mark.parametrize(("top", "warned"), [(4095, 1), (65535, 0), (0, 0)])
def test_a_12bit_image_in_uint16_warns_once(top, warned, caplog):
    image_mod._say_12bit.cache_clear()
    img = np.linspace(0, top, 64 * 64 * 3).astype(np.uint16).reshape(64, 64, 3)
    for x in (img, torch.from_numpy(img).permute(2, 0, 1)):
        to_rgb_batch(x, CPU)
    assert caplog.text.count("no value above 4095") == warned


@pytest.mark.parametrize(
    ("img", "match"),
    [
        (np.zeros((2, 2, 2), np.uint8), "1, 3 or 4 channels"),
        (np.zeros((2, 2, 3), np.int32), "unsupported image dtype"),
        (np.full((2, 2, 3), 255.0, np.float32), r"finite and in \[0, 1\]"),
        (np.zeros((1, 1, 2, 2, 3), np.uint8), "HW, HWC or BHWC"),
        ([[0, 1]], "unsupported image type list: not an image"),
        ({"a": 1}, r"unsupported image type dict \(path"),
        (torch.zeros(3, 2, 2, 2, 2), "2-4 dimensions"),
        (np.full((2, 2, 3), np.nan, np.float32), "finite and in"),
        (torch.full((3, 2, 2), float("nan")), "finite and in"),
        (np.zeros((0, 2, 2, 3), np.uint8), "empty image or batch"),
        (torch.zeros(0, 3, 2, 2), "empty image or batch"),
        (np.zeros((3, 4, 5), np.uint8), "CHW"),
    ],
)
def test_rejects(img, match):
    with pytest.raises(InputError, match=match):
        to_rgb_batch(img, CPU)


def test_byte_order():
    big = (np.arange(12, dtype=np.uint16).reshape(2, 2, 3) * 1000).astype(">u2")
    torch.testing.assert_close(to_rgb_batch(big, CPU), to_rgb_batch(big.astype("<u2"), CPU))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(1, 37, 53, 3), (2, 3, 40, 3), (1, 5, 9, 4), (1, 64, 48, 1)])
def test_host_threaded_conversion(monkeypatch, dtype, shape):
    """Large integer images are converted in row bands on threads on the host: the values of one pass."""
    top = np.iinfo(dtype).max
    img = np.random.default_rng(0).integers(0, top, shape, dtype, endpoint=True)
    want = np.broadcast_to(
        img[..., :3].transpose(0, 3, 1, 2).astype(np.float32) / np.float32(top), (shape[0], 3, *shape[1:3])
    )
    for threshold in (1 << 62, 1):
        monkeypatch.setattr(image_mod, "_THREADED", threshold)
        got = image_mod._to_rgb_host(img)[0]
        assert (got.dtype, got.flags.c_contiguous) == (np.float32, True)
        np.testing.assert_array_equal(got, want)


def _png16(path, rgb):
    """Write `rgb` (uint16 HWC) as a 16-bit colour PNG (Pillow cannot write one)."""

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    h, w, _ = rgb.shape
    rows = b"".join(b"\x00" + rgb[y].astype(">u2").tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )


def _tiff16(path, rgb):
    """Write `rgb` (uint16 HWC) as an uncompressed 16-bit RGB TIFF (Pillow cannot write one)."""
    h, w, c = rgb.shape
    bits_at, data_at = 8 + 2 + 10 * 12 + 4, 8 + 2 + 10 * 12 + 4 + 2 * c
    entries = [  # tag, type (3 SHORT, 4 LONG), count, value
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, c, bits_at),
        (259, 3, 1, 1),
        (262, 3, 1, 2),
        (273, 4, 1, data_at),
        (277, 3, 1, c),
        (278, 4, 1, h),
        (279, 4, 1, rgb.nbytes),
        (284, 3, 1, 1),
    ]
    ifd = struct.pack("<H", len(entries)) + b"".join(struct.pack("<HHII", *e) for e in entries) + struct.pack("<I", 0)
    path.write_bytes(
        b"II*\x00" + struct.pack("<I", 8) + ifd + struct.pack(f"<{c}H", *[16] * c) + rgb.astype("<u2").tobytes()
    )


RGB16 = (np.arange(2 * 3 * 3, dtype=np.uint16).reshape(2, 3, 3) * 3000 + 7).astype(np.uint16)


def test_rejects_16bit_colour_png(tmp_path):
    _png16(tmp_path / "x.png", RGB16)
    with Image.open(tmp_path / "x.png") as im:
        assert im.mode == "RGB"  # what Pillow would silently give: 8 bits
    with pytest.raises(InputError, match=r"16-bit colour PNG.*cv2.IMREAD_UNCHANGED"):
        to_rgb_batch(tmp_path / "x.png", CPU)


def test_rejects_16bit_rgb_tiff(tmp_path):
    _tiff16(tmp_path / "x.tif", RGB16)
    with Image.open(tmp_path / "x.tif") as im:
        assert im.mode == "RGB"
    with pytest.raises(InputError, match=r"3-channel 16-bit TIFF.*tifffile"):
        to_rgb_batch(tmp_path / "x.tif", CPU)


def test_rejects_float_tiff(tmp_path):
    Image.fromarray(np.full((2, 3), 0.25, np.float32)).save(tmp_path / "x.tif")
    with pytest.raises(InputError, match="mode F would be converted"):
        to_rgb_batch(tmp_path / "x.tif", CPU)


def test_rejects_mode_i(tmp_path):
    im = Image.fromarray(np.full((2, 3), 70000, np.int32))
    assert im.mode == "I"
    im.save(tmp_path / "x.tif")
    with pytest.raises(InputError, match="mode I would be converted"):
        to_rgb_batch(tmp_path / "x.tif", CPU)
    with pytest.raises(InputError, match="PIL image: Pillow mode I"):
        to_rgb_batch(im, CPU)


def test_lossless_files_load(tmp_path):
    Image.fromarray(RGB).save(tmp_path / "rgb.png")
    torch.testing.assert_close(to_rgb_batch(tmp_path / "rgb.png", CPU), to_rgb_batch(RGB, CPU))
    gray16 = RGB16[..., 0]
    for ext in ("png", "tif"):
        Image.fromarray(gray16).save(tmp_path / f"g16.{ext}")
        torch.testing.assert_close(to_rgb_batch(tmp_path / f"g16.{ext}", CPU), to_rgb_batch(gray16, CPU))
    Image.fromarray(RGB).convert("P").save(tmp_path / "pal.png")
    with Image.open(tmp_path / "pal.png") as im:
        pal = np.asarray(im.convert("RGB"))
    torch.testing.assert_close(to_rgb_batch(tmp_path / "pal.png", CPU), to_rgb_batch(pal, CPU))


def test_16bit_gray_files_opened_as_mode_i(tmp_path, monkeypatch):
    """Pillow < 13 opens 16-bit grayscale PNG / TIFF as mode `I` (int32): the header makes that lossless uint16."""
    gray16 = RGB16[..., 0]
    real_open = Image.open

    def old_pillow_open(path):
        im = real_open(path)
        out = im.convert("I")  # values unchanged, as int32
        out.format = im.format
        if hasattr(im, "tag_v2"):
            out.tag_v2 = im.tag_v2  # TIFF only
        return out

    monkeypatch.setattr(Image, "open", old_pillow_open)
    for ext in ("png", "tif"):
        Image.fromarray(gray16).save(tmp_path / f"g16.{ext}")
        with Image.open(tmp_path / f"g16.{ext}") as im:
            assert im.mode == "I"
            assert np.asarray(im).max() > 255  # 16-bit values
        torch.testing.assert_close(to_rgb_batch(tmp_path / f"g16.{ext}", CPU), to_rgb_batch(gray16, CPU))


def test_mode_i_needs_a_16bit_gray_header():
    im = Image.fromarray(RGB16[..., 0].astype(np.int32))
    assert im.mode == "I"
    np.testing.assert_array_equal(image_mod._pil_array(im, "x: ", gray16=True), RGB16[..., 0])
    with pytest.raises(InputError, match="mode I would be converted"):
        image_mod._pil_array(im, "x: ")
    with pytest.raises(InputError, match="outside"):
        image_mod._pil_array(Image.fromarray(np.full((2, 2), 70000, np.int32)), "x: ", gray16=True)


@pytest.fixture
def served(tmp_path):
    """A local http server (thread) serving `x.png` from tmp_path; yields its base URL."""
    Image.fromarray(RGB).save(tmp_path / "x.png")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *_: None  # type: ignore[attr-defined]
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", tmp_path / "x.png"
    srv.shutdown()
    srv.server_close()


def test_url_decodes_like_bytes(served):
    url, path = served
    np.testing.assert_array_equal(image_mod.decode_image(f"{url}/x.png"), image_mod.decode_image(path.read_bytes()))
    torch.testing.assert_close(to_rgb_batch(f"{url}/x.png", CPU), to_rgb_batch(path, CPU))


def test_url_errors_are_input_errors(served):
    url, _ = served
    with pytest.raises(InputError, match=r"missing\.png"):
        image_mod.decode_image(f"{url}/missing.png")
    with pytest.raises(InputError, match="cannot download"):
        image_mod.decode_image("http://127.0.0.1:9/x.png")


def test_url_size_cap(served, monkeypatch):
    url, _ = served
    monkeypatch.setattr(image_mod, "_URL_MAX_BYTES", 10)
    with pytest.raises(InputError, match="larger than"):
        image_mod.decode_image(f"{url}/x.png")


def test_url_in_stereo_pipeline(served):

    url, path = served
    names = [f"{url}/x.png?v=1"]
    left, right, n, _ = pipeline.check_inputs(names, f"{url}/x.png")
    assert n == 1
    assert [nm for _, nm in left] == ["x"]
    assert [nm for _, nm in right] == ["x"]
    assert pipeline._path(names[0]) is None
    assert pipeline._peek(names[0]) is None
    assert pipeline._peek(str(path)) is not None


def test_files_of_one_call_decode_in_parallel(tmp_path, monkeypatch):
    """A pair / view list of files: the same tensors as one by one, decoded on several threads, first error first."""
    rng = np.random.default_rng(0)
    arrays = [rng.integers(0, 255, (9, 12, 3), dtype=np.uint8) for _ in range(3)]
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    for a, p in zip(arrays, paths, strict=True):
        Image.fromarray(a).save(p)
    threads = set()
    decode = image_mod.decode_image
    monkeypatch.setattr(image_mod, "decode_image", lambda src: (threads.add(threading.get_ident()), decode(src))[1])
    mixed = [paths[0], arrays[1], paths[2].read_bytes()]
    for got, a in zip(image_mod.to_rgb_batches(mixed, CPU), (arrays[0], arrays[1], arrays[2]), strict=True):
        assert torch.equal(got, image_mod.to_rgb_batch(a, CPU))
    assert len(threads) == 2  # the caller's thread and one worker
    left, right = image_mod.to_rgb_pair(paths[0], str(paths[0]), CPU)
    assert torch.equal(left, right)
    with pytest.raises(InputError, match="missing_a"):
        image_mod.to_rgb_batches([tmp_path / "missing_a.png", tmp_path / "missing_b.png"], CPU)


def test_read_images_decodes_ahead_in_order(tmp_path) -> None:
    """`read_images`: the arrays of `decode_image` in order, from a generator, bounded ahead; errors at their item."""
    paths = []
    for i in range(12):
        paths.append(tmp_path / f"{i}.png")
        Image.fromarray(np.full((4, 6, 3), i, np.uint8)).save(paths[-1])
    taken = []
    reader = image_mod.read_images((taken.append(p) or p for p in paths), workers=2)
    assert not taken  # nothing is read before the loop starts
    first = next(reader)
    assert len(taken) == 4  # 2 * workers ahead, not the whole stream
    out = [first, *reader]
    assert [int(a[0, 0, 0]) for a in out] == list(range(12))
    assert not [t for t in threading.enumerate() if t.name.startswith("fastforks-read")]
    mixed = [paths[0], paths[1].read_bytes(), str(tmp_path / "missing.png"), paths[2]]
    reader = image_mod.read_images(mixed)
    assert [int(next(reader)[0, 0, 0]) for _ in range(2)] == [0, 1]
    with pytest.raises(InputError, match="missing"):
        next(reader)
    assert fastforks.read_images is image_mod.read_images


def test_deferred_ranges_checks_once_on_leaving():
    """Inside `deferred_ranges` float range checks wait until the block ends; an error inside checks nothing."""
    cpu = torch.device("cpu")
    good, bad = torch.full((3, 8, 8), 0.5), torch.full((3, 8, 8), 1.5)
    seen = []

    def convert_all() -> None:
        with image_mod.deferred_ranges():
            to_rgb_batch(good, cpu)
            to_rgb_batch(bad, cpu)
            seen.append("after bad")  # not raised yet

    def fail_inside() -> None:
        with image_mod.deferred_ranges():
            to_rgb_batch(bad, cpu)
            msg = "inner"
            raise RuntimeError(msg)

    with pytest.raises(InputError, match="float images must be finite and in"):
        convert_all()
    assert seen == ["after bad"]
    with pytest.raises(RuntimeError, match="inner"):  # the block's own error, not the range check
        fail_inside()
    with image_mod.deferred_ranges():
        to_rgb_batch(good, cpu)


@pytest.mark.gpu
@pytest.mark.parametrize("value", [1.5, -0.25, float("nan"), float("inf")])
def test_late_ranges_check_cuda_images_without_a_host_sync(value: float) -> None:
    """Inside `late_ranges` (every model call) a CUDA image's range is read at the end, with no host sync before it."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cuda = torch.device("cuda")
    good, bad = torch.full((3, 8, 8), 0.5, device=cuda), torch.full((3, 8, 8), 0.5, device=cuda)
    bad[0, 1, 2] = value
    seen = []

    def queue_all() -> None:
        with image_mod.late_ranges():
            with warnings.catch_warnings():  # "a prototype feature": it does see the syncs of these ops
                warnings.simplefilter("ignore", UserWarning)
                torch.cuda.set_sync_debug_mode("error")  # a host sync inside the block raises
            try:
                to_rgb_batch(good, cuda)
                image_mod.to_rgb_pair(good, bad, cuda)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            seen.append("queued")

    with pytest.raises(InputError, match=r"finite and in \[0, 1\], got \[") as e:
        queue_all()
    assert seen == ["queued"]
    assert f"{value:.9g}" in str(e.value)
    with image_mod.late_ranges():  # in range: nothing raised
        to_rgb_batch(good, cuda)

    def fail_inside() -> None:
        with image_mod.late_ranges():
            to_rgb_batch(bad, cuda)
            msg = "inner"
            raise ValueError(msg)

    with pytest.raises(InputError) as e:  # the likelier cause is reported, chained to the call's own error
        fail_inside()
    assert isinstance(e.value.__cause__, ValueError)


def test_device_tensor_matches_torch_tensor() -> None:
    for data, dtype in (([1.5, 2.0], None), ([[1, 2]], torch.long), ([0.25], torch.float64)):
        want = torch.tensor(data, dtype=dtype)
        got = device_tensor(data, device="cpu", dtype=dtype)
        assert got.dtype == want.dtype
        assert torch.equal(got, want)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_to_host_matches_cpu(device: str) -> None:
    """`to_host`: the `.cpu()` values and dtypes of mixed tensors (CUDA ones via pinned buffers, one wait)."""
    ts = (torch.arange(6, dtype=torch.float16, device=device).view(2, 3), torch.tensor([3, -1], device=device))
    got = to_host(*ts)
    for g, t in zip(got, ts, strict=True):
        assert g.device.type == "cpu"
        assert g.dtype == t.dtype
        assert torch.equal(g, t.cpu())
        assert g.is_pinned() == (device == "cuda")


def test_unbatch_keeps_zero_dim_numpy_arrays() -> None:
    """The first of an array runner's `[1]` map is a 0-d array (not a NumPy scalar that `to_torch` rejects)."""
    out = unbatch({"roll": np.zeros(1, np.float32), "t": torch.zeros(1)}, "x.png")
    assert isinstance(out["roll"], np.ndarray)
    assert out["roll"].shape == ()
    assert out["t"].shape == ()


def test_float64_arrays_stay_on_the_cpu_for_mps() -> None:
    """MPS has no float64: `to_torch` keeps such an array on the CPU instead of raising."""
    import numpy as np  # noqa: PLC0415

    from fastforks._core import arrays  # noqa: PLC0415

    t = arrays.to_torch(np.zeros((2, 2)), "mps")
    assert t.device.type == "cpu"
    assert str(t.dtype) == "torch.float64"


@pytest.mark.parametrize("shape", [(1, 1, 3), (7, 13, 3), (2, 33, 17, 3), (64, 48, 4)])
def test_host_uint8_images_become_planar_bit_for_bit(shape):
    a = np.random.default_rng(0).integers(0, 256, shape, np.uint8)
    views = [a, a[..., ::-1]]  # a flipped channel order is not interleaved RGB: NumPy's copy
    if a.shape[-3] > 4:
        views += [a[..., 2:-1, 1:-2, :], a[..., ::2, :, :]]  # padded and skipped rows
    for v in views:
        x, _, _ = image_mod._to_rgb_host(v, keep_uint8=True)
        want = np.moveaxis(v[..., :3] if v.ndim == 4 else v[None, ..., :3], -1, 1)
        assert x.dtype == np.uint8
        assert x.flags.c_contiguous
        np.testing.assert_array_equal(x, want)


@pytest.mark.parametrize("size", [(5, 7), (900, 801)])  # below and above the threaded copy's threshold
@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_interleaved(size: tuple[int, int], dtype: type) -> None:
    planar = np.random.default_rng(0).integers(0, 255, (3, *size)).astype(dtype)
    out = interleaved(planar)
    assert out.flags.c_contiguous
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, np.moveaxis(planar, 0, -1))
    assert np.shares_memory(interleaved(np.moveaxis(out, -1, 0)), out)  # interleaved memory: no copy


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_integer_conversion_matches_interleaved_division(device: str, dtype: type, channels: int) -> None:
    """Every integer level, even with dropped alpha, on a batch of non-square images."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    values = np.arange(65536, dtype=np.int32).astype(dtype).reshape(2, 128, 256)
    images = np.stack([np.roll(values, i, axis=2) for i in range(channels)], axis=-1)
    target = torch.device(device)
    x = torch.from_numpy(images).permute(0, 3, 1, 2)[:, :3].to(target)
    expected = torch.div(x, float(np.iinfo(dtype).max)).float().expand(-1, 3, -1, -1)
    for source in (images, x, x.contiguous()):
        got = to_rgb_batch(source, target)
        assert got.is_contiguous()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_video_frames(tmp_path):
    clip = np.zeros((3, 2, 4, 3), np.uint8)
    assert video_frames(clip) is clip
    for name in ("f_10.png", "f_2.PNG", "f_1.tif", "notes.txt"):
        (tmp_path / name).touch()
    assert [p.rsplit("f_")[-1] for p in video_frames(tmp_path)] == ["1.tif", "2.PNG", "10.png"]
    (tmp_path / "empty").mkdir()
    for bad, match in (
        ("clip.mp4", r"ffmpeg -i clip\.mp4"),
        (tmp_path / "empty", "has no frames"),
        ([], "video has no frames"),
        (b"mp4", "got bytes"),
        (iter([clip[0]]), "got list_iterator"),
    ):
        with pytest.raises(InputError, match=match):
            video_frames(bad)


@pytest.mark.parametrize("task", ["depth", "features", "matting", "tracking", "promptable_segmentation"])
def test_every_video_method_names_the_ffmpeg_command(task):
    cls = {
        "depth": "DepthModel",
        "features": "FeaturesModel",
        "matting": "MattingModel",
        "tracking": "TrackingModel",
        "promptable_segmentation": "PromptableSegmentationModel",
    }[task]
    api = importlib.import_module(f"fastforks.{task}")
    model = object.__new__(getattr(api, cls))
    model.device = CPU
    model._runner = types.SimpleNamespace(video=True, clip_frames=False, tubelet=2, prompts=("points",))
    model.variant = types.SimpleNamespace(ref=task)
    call = {
        "matting": lambda: model.video("clip.mp4", mask=RGB[..., 0]),
        "tracking": lambda: model("clip.mp4", [[0, 1, 1]]),
        "promptable_segmentation": lambda: model.video("clip.mp4", input_points=[[1, 1]]),
    }.get(task, lambda: model.video("clip.mp4"))
    with pytest.raises(InputError, match=r"ffmpeg -i clip\.mp4"):
        call()


@pytest.mark.gpu
def test_a_page_locked_frame_may_be_refilled_after_the_call() -> None:
    """A camera's ring buffer: the upload is still queued behind GPU work when the caller writes the next frame."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cuda = torch.device("cuda")
    busy = torch.randn(4096, 4096, device=cuda)
    frame = torch.full((3, 1080, 1920), 200, dtype=torch.uint8).pin_memory()
    for keep_uint8 in (False, True):
        frame.fill_(200)
        for _ in range(20):
            busy = busy @ busy
            busy /= busy.abs().max()
        got = to_rgb_batch(frame, cuda, keep_uint8=keep_uint8)
        frame.zero_()
        torch.testing.assert_close(
            got.float(), torch.full_like(got, 1, dtype=torch.float32) * (200 if keep_uint8 else 200 / 255)
        )


def test_video_files_decode_ahead_of_the_reader(tmp_path, monkeypatch) -> None:
    """`read_ahead`: the same frames in any order, a bounded number ahead, a broken file raises at its own index."""
    frames = [np.full((4, 6, 3), i, np.uint8) for i in range(20)]
    paths = [tmp_path / f"{i}.png" for i in range(20)]
    for path, frame in zip(paths, frames, strict=True):
        Image.fromarray(frame).save(path)
    video = image_mod.read_ahead([*paths[:19], frames[19]])
    for t in (0, 1, 2, 9, 10, 3, 3, 18, 19):
        assert len(video.ahead) <= image_mod._DECODERS
        np.testing.assert_array_equal(image_mod.to_rgb_batch(video[t], "cpu", keep_uint8=True)[0, 0], frames[t][..., 0])
    assert not video.ahead
    decoded, decode = [], image_mod.decode_image
    monkeypatch.setattr(image_mod, "decode_image", lambda p: decoded.append(p) or decode(p))
    paths[2].write_bytes(b"no image")
    video = image_mod.read_ahead(paths)
    assert video[0] is paths[0]
    assert video[1].shape == (4, 6, 3)
    with pytest.raises(InputError, match=r"2\.png"):
        video[2]
    assert len(decoded) <= 2 + image_mod._DECODERS
    assert image_mod.read_ahead(frames) is frames  # nothing to decode
