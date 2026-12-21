"""`window_norm.add_layer_norm` / `layer_norm_windows` / `layer_norm`: bit-equal to the separate fp16 add, window
(un)partition (zero padding, Swin's shifted-window roll) and `sr_norm.layer_norm`, for both vector widths, padded and
unpadded windows."""

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import sr_norm, window_norm


def _norm(c: int) -> window_norm.Norm:
    g = torch.Generator().manual_seed(c)
    w, b = torch.randn(c, generator=g) * 0.5 + 1, torch.randn(c, generator=g) * 0.1
    return w.cuda(), b.cuda(), 1e-6


def _partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    """Upstream `window_partition` (zero padding)."""
    b, h, w, c = x.shape
    ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
    x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = h + ph, w + pw
    x = x.view(b, hp // ws, ws, wp // ws, ws, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws, ws, c)


def _unpartition(r: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    hp, wp = -(-h // ws) * ws, -(-w // ws) * ws
    b = r.shape[0] // (hp // ws * (wp // ws))
    x = r.view(b, hp // ws, wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
    return x[:, :h, :w]


CASES = [(1, 16, 16, 96, 8), (2, 13, 17, 192, 4), (1, 9, 9, 384, 14), (1, 6, 10, 36, 4), (1, 5, 7, 768, 0)]


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w", "c", "ws"), CASES)
@torch.inference_mode()
def test_add_layer_norm_is_bit_equal(b: int, h: int, w: int, c: int, ws: int) -> None:
    torch.manual_seed(0)
    x = (torch.randn(b, h, w, c, device="cuda") * 3).half()
    full = torch.randn(b, h, w, c, device="cuda").half()
    r = _partition(full, ws).contiguous() if ws else full
    n = _norm(c)
    s, y = window_norm.add_layer_norm(x, r, n, window=ws)
    ref_s = (x + (_unpartition(r, ws, h, w) if ws else r)).contiguous()
    assert torch.equal(s, ref_s)
    assert torch.equal(y, sr_norm.layer_norm(ref_s, *n))


def _poison(x: torch.Tensor, ws: int) -> None:
    """Leave NaNs in the cached block the windows will be allocated from (unwritten padding rows would show)."""
    torch.full(window_norm.windows_shape(x, ws), float("nan"), device=x.device, dtype=x.dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("case", [cs for cs in CASES if cs[-1]])
@pytest.mark.parametrize("window_rows", [True, False], ids=["window-rows", "older-build"])
@torch.inference_mode()
def test_layer_norm_windows_is_bit_equal(
    monkeypatch: pytest.MonkeyPatch, case: tuple[int, ...], *, window_rows: bool
) -> None:
    """Shifted-window builds write the padding rows' zeros themselves; older builds zero-fill the output."""
    if window_rows:
        _shifts()
    else:
        monkeypatch.setattr(window_norm, "shifts", lambda _: False)
    b, h, w, c, ws = case
    torch.manual_seed(1)
    x = (torch.randn(b, h, w, c, device="cuda") * 3).half()
    n = _norm(c)
    _poison(x, ws)
    assert torch.equal(window_norm.layer_norm_windows(x, n, ws), _partition(sr_norm.layer_norm(x, *n), ws))


@pytest.mark.gpu
def test_add_layer_norm_rejects_mismatched_windows() -> None:
    x = torch.zeros(1, 8, 8, 32, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="residual shape"):
        window_norm.add_layer_norm(x, torch.zeros(2, 4, 4, 32, device="cuda", dtype=torch.float16), _norm(32), window=4)


def _shifts() -> None:
    if not window_norm.shifts(torch.device("cuda")):
        pytest.skip("window_norm build without the shifted-window kernels")


def _padded(h: int, w: int, ws: int) -> tuple[int, int]:
    return -(-h // ws) * ws, -(-w // ws) * ws


SHIFTED = [(1, 16, 16, 96, 8, 4), (2, 13, 17, 192, 4, 2), (1, 9, 9, 384, 14, 7), (1, 6, 10, 36, 4, 1)]


@pytest.mark.gpu
@pytest.mark.parametrize("case", SHIFTED)
@torch.inference_mode()
def test_shifted_layer_norm_windows_is_bit_equal(case: tuple[int, ...]) -> None:
    """Swin's shifted block: `window_partition(roll(pad(layer_norm(x)), -shift))`, padding tokens zero."""
    _shifts()
    b, h, w, c, ws, shift = case
    torch.manual_seed(2)
    x = (torch.randn(b, h, w, c, device="cuda") * 3).half()
    n = _norm(c)
    hp, wp = _padded(h, w, ws)
    rolled = torch.roll(F.pad(sr_norm.layer_norm(x, *n), (0, 0, 0, wp - w, 0, hp - h)), (-shift, -shift), (1, 2))
    _poison(x, ws)
    assert torch.equal(window_norm.layer_norm_windows(x, n, ws, shift=shift), _partition(rolled, ws))


@pytest.mark.gpu
@pytest.mark.parametrize("case", SHIFTED)
@torch.inference_mode()
def test_shifted_add_layer_norm_is_bit_equal(case: tuple[int, ...]) -> None:
    """`x + roll(window_unpartition(r), shift)` cropped, and its LayerNorm."""
    _shifts()
    b, h, w, c, ws, shift = case
    torch.manual_seed(3)
    x = (torch.randn(b, h, w, c, device="cuda") * 3).half()
    hp, wp = _padded(h, w, ws)
    r = torch.randn(b * (hp // ws) * (wp // ws), ws, ws, c, device="cuda").half()
    n = _norm(c)
    s, y = window_norm.add_layer_norm(x, r, n, window=ws, shift=shift)
    ref_s = (x + torch.roll(_unpartition(r, ws, hp, wp), (shift, shift), (1, 2))[:, :h, :w]).contiguous()
    assert torch.equal(s, ref_s)
    assert torch.equal(y, sr_norm.layer_norm(ref_s, *n))


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(2, 37, 192), (5, 36), (3, 7, 5, 1536)])
@torch.inference_mode()
def test_layer_norm_is_bit_equal(shape: tuple[int, ...]) -> None:
    torch.manual_seed(4)
    x = (torch.randn(shape, device="cuda") * 3).half()
    n = _norm(shape[-1])
    y = window_norm.layer_norm(x, n)
    assert y.shape == x.shape
    assert torch.equal(y, sr_norm.layer_norm(x, *n))


@pytest.mark.gpu
def test_shift_must_be_inside_the_window() -> None:
    _shifts()
    x = torch.zeros(1, 8, 8, 32, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="shift 4 needs"):
        window_norm.layer_norm_windows(x, _norm(32), 4, shift=4)
