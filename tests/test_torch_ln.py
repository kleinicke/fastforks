"""`torch_ln`: as close to float64 as PyTorch's LayerNorm / RMSNorm; the window layouts equal the separate steps."""

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.torch_ops import ops_of, swapped
from fastforks.kernels import torch_ln

pytestmark = pytest.mark.gpu
HALF, FLOAT = torch.float16, torch.float32


@pytest.fixture(autouse=True)
def _inference():
    with torch.inference_mode():
        yield


def _affine(c: int, dtype: torch.dtype = HALF) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator("cuda").manual_seed(c)
    return tuple((torch.randn(c, device="cuda", generator=g) * s + m).to(dtype) for s, m in ((0.5, 1), (0.1, 0)))


def _norm(c: int) -> torch_ln.Norm:
    return (*_affine(c), 1e-6)


def _exact(x: torch.Tensor, w: torch.Tensor | None, b: torch.Tensor | None, eps: float, kind: str) -> torch.Tensor:
    x = x.double()
    mean = x.mean(-1, keepdim=True)
    square = (x if kind == "rms" else x - mean).square().mean(-1, keepdim=True)
    y = (x - mean if kind == "layer" else x) / (square + eps).sqrt()
    y = y if w is None else y * w.double()
    return y if b is None else y + b.double()


def _as_close(got: torch.Tensor, other: torch.Tensor, want: torch.Tensor) -> None:
    assert got.shape == want.shape
    assert got.dtype is other.dtype
    ours, theirs = ((t.double() - want).abs() for t in (got, other))
    last = (
        0 if got.dtype is HALF else torch.finfo(FLOAT).eps * want.abs().max()
    )  # float32: both differ in the last bits
    assert ours.max() <= 1.01 * theirs.max() + last
    near = 1.03 if torch.cuda.get_device_properties(0).is_integrated else 1.01  # 1.02 on an Orin
    assert ours.mean() <= near * theirs.mean() + last / 8


@pytest.mark.parametrize("dtype", [HALF, FLOAT])
@pytest.mark.parametrize("c", [4, 28, 36, 64, 180, 256, 300, 768, 1024, 1280, 2044, 4096])
def test_norms_are_as_close_as_pytorchs(c: int, dtype: torch.dtype) -> None:
    w, b = _affine(c, dtype)
    g = torch.Generator("cuda").manual_seed(c)
    for scale, shift in ((1.0, 0.0), (300.0, -100.0), (0.003, -7.0)):
        x = (torch.randn(2, 67, c, device="cuda", generator=g) * scale + shift).to(dtype)
        for affine in ((w, b), (w, None), (None, None)):
            got = torch_ln._norm(x, *affine, 1e-6)
            _as_close(got, F.layer_norm(x, (c,), *affine, 1e-6), _exact(x, *affine, 1e-6, "layer"))
        got = torch_ln._norm(x, w, None, 1e-6, torch_ln._RMS)
        _as_close(got, F.rms_norm(x, (c,), w, 1e-6), _exact(x, w, None, 1e-6, "rms"))


@pytest.mark.parametrize("bias", [True, False])
def test_bias_free_norm(*, bias: bool) -> None:
    """Restormer's variant divides by the deviation and keeps the mean."""
    w, b = _affine(48)
    x = torch.randn(77, 48, device="cuda").half() * 3 + 1
    b = b if bias else None
    y = torch_ln.norm_rows(x, w, b, 1e-5, bias_free=True)
    s = x.float()
    plain = s * torch.rsqrt(s.var(-1, correction=0, keepdim=True) + 1e-5) * w.float() + (0 if b is None else b.float())
    _as_close(y, plain.half(), _exact(x, w, b, 1e-5, "free"))


def test_strided_empty_and_short_rows() -> None:
    w, b = _affine(64)
    x = torch.randn(64, 300, device="cuda").half()
    assert torch.equal(torch_ln.norm_rows(x.t(), w, b, 1e-5), torch_ln.norm_rows(x.t().contiguous(), w, b, 1e-5))
    assert torch_ln.norm_rows(x.t()[:0], w, b, 1e-5).shape == (0, 64)
    assert torch_ln.layer_norm(x.t()[:0], (64,), w, b).shape == (0, 64)
    with pytest.raises(ValueError, match="4 n"):
        torch_ln.norm_rows(x[:, :6], w[:6], b[:6], 1e-5)


def test_padded_rows() -> None:
    n = _norm(180)
    x = torch.randn(3, 41, 180, device="cuda").half()
    torch.full((3, 41, 192), float("nan"), device="cuda", dtype=HALF)  # freed: the rows' memory
    y = torch_ln.padded_layer_norm(x, n, 192)
    assert torch.equal(y[..., :180], torch_ln.norm_rows(x, *n))
    assert not y[..., 180:].any()


def _partition(x: torch.Tensor, ws: int, shift: int) -> torch.Tensor:
    """Zero padding, Swin's roll and `window_partition`."""
    b, h, w, c = x.shape
    x = torch.roll(F.pad(x, (0, 0, 0, -w % ws, 0, -h % ws)), (-shift, -shift), (1, 2))
    hp, wp = x.shape[1:3]
    return x.view(b, hp // ws, ws, wp // ws, ws, c).transpose(2, 3).reshape(-1, ws, ws, c)


def _unpartition(r: torch.Tensor, ws: int, shape: torch.Size, shift: int) -> torch.Tensor:
    b, h, w, c = shape
    hp, wp = h + -h % ws, w + -w % ws
    x = r.view(b, hp // ws, wp // ws, ws, ws, c).transpose(2, 3).reshape(b, hp, wp, c)
    return torch.roll(x, (shift, shift), (1, 2))[:, :h, :w]


SHAPES = [(1, 16, 16, 96, 8, 0), (2, 13, 17, 192, 4, 0), (1, 6, 10, 36, 4, 0), (1, 16, 16, 96, 8, 4)]
SHAPES += [(2, 13, 17, 192, 4, 2), (1, 9, 9, 384, 14, 7), (1, 6, 10, 36, 4, 1)]


@pytest.mark.parametrize("case", SHAPES)
def test_window_layouts(case: tuple[int, ...]) -> None:
    b, h, w, c, ws, shift = case
    torch.manual_seed(0)
    x = (torch.randn(b, h, w, c, device="cuda") * 3).half()
    n, shape = _norm(c), torch_ln.windows_shape(x, ws)
    torch.full(shape, float("nan"), device="cuda", dtype=HALF)  # freed: padding rows left unwritten would show
    got = torch_ln.layer_norm_windows(x, n, ws, shift=shift)
    assert torch.equal(got, _partition(torch_ln.norm_rows(x, *n), ws, shift))
    r = torch.randn(shape, device="cuda").half()
    s, y = torch_ln.add_layer_norm(x, r, n, window=ws, shift=shift)
    assert torch.equal(s, x + _unpartition(r, ws, x.shape, shift))
    assert torch.equal(y, torch_ln.norm_rows(s, *n))


def test_add_without_windows_and_wrong_layouts() -> None:
    x, r = torch.randn(2, 2, 5, 7, 32, device="cuda").half()
    n = _norm(32)
    s, y = torch_ln.add_layer_norm(x, r, n)
    assert torch.equal(s, x + r)
    assert torch.equal(y, torch_ln.norm_rows(s, *n))
    with pytest.raises(ValueError, match="residual"):
        torch_ln.add_layer_norm(x, r, n, window=4)
    with pytest.raises(ValueError, match="shift 4 needs"):
        torch_ln.layer_norm_windows(x, n, 4, shift=4)


def _launches(monkeypatch: pytest.MonkeyPatch, call: Callable[[], torch.Tensor]) -> int:
    seen, run = [], torch_ln._run
    with monkeypatch.context() as m:
        m.setattr(torch_ln, "_run", lambda *a, **k: (seen.append(a[0]), run(*a, **k)))
        call()
    return len(seen)


def test_which_calls_the_kernel_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model's fp16 / fp32 rows; PyTorch's kernel for other layouts and autograd, and for short maps."""
    monkeypatch.setattr(torch_ln, "_quick_rows", lambda _: 1024)
    x = torch.randn(1024, 64, device="cuda").half()
    with swapped(ops_of(["torch_ln"])):
        assert _launches(monkeypatch, lambda: F.layer_norm(x, (64,))) == 0
        assert _launches(monkeypatch, lambda: F.layer_norm(x.repeat(2, 1), (64,))) == 1
    with swapped(ops_of(["torch_ln"], every=True)):
        norm = torch.nn.LayerNorm(64, device="cuda", dtype=HALF)
        assert _launches(monkeypatch, lambda: norm(x)) == 1
        assert _launches(monkeypatch, lambda: F.layer_norm(x.float(), (64,))) == 1
        assert _launches(monkeypatch, lambda: F.rms_norm(x, (64,), eps=1e-6)) == 1
        assert _launches(monkeypatch, lambda: F.layer_norm(x.view(1024, 8, 8), (8, 8))) == 0
        with torch.autocast("cuda"):
            assert _launches(monkeypatch, lambda: F.layer_norm(x, (64,))) == 1
            assert F.layer_norm(x, (64,)).dtype is FLOAT
        with torch.inference_mode(mode=False), torch.enable_grad():
            leaf = torch.randn(9, 64, device="cuda", requires_grad=True)
            assert F.layer_norm(leaf, (64,)).requires_grad


def test_norm16_keeps_fp16_under_autocast() -> None:
    norm = torch.nn.LayerNorm(64, device="cuda")
    x = torch.randn(9, 64, device="cuda").half()
    with torch.autocast("cuda"):
        assert torch.equal(torch_ln.norm16(norm, x), torch_ln.norm_rows(x, *torch_ln.affine16(norm), norm.eps))


def test_half_norms_leave_what_the_kernel_does_not_take() -> None:
    """ReSplat-base normalises rows of 8192 channels, wider than the kernel."""
    for c in (256, 2 * torch_ln.MAX_CHANNELS):
        norm, x = torch.nn.LayerNorm(c, device="cuda"), torch.randn(3, 5, c, device="cuda").half()
        with torch.inference_mode(), torch.autocast("cuda"):
            want = norm(x)
            torch_ln.half_norms(norm)
            got = norm(x)
        assert got.dtype is (torch.float16 if c == 256 else torch.float32)
        assert (got - want).abs().max() < 4e-3


@pytest.mark.parametrize(("rows", "c"), [((1, 7, 5), 40), ((1, 32, 24), 384), ((1, 14, 14), 2048)])
def test_response_scale_is_convnext_v2s(rows, c):
    x, weight = (torch.randn(*s, c, device="cuda", dtype=torch.float16) for s in (rows, ()))
    norms = x.double().square().sum((0, 1, 2)).sqrt()
    want = 1 + weight.double() * norms / (norms.mean() + 1e-6)
    assert (torch_ln.response_scale(x, weight, 1e-6) - want).abs().max() < 1e-5
