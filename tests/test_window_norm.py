"""`window_norm.add_layer_norm` / `layer_norm_windows`: bit-equal to the separate fp16 add, window
(un)partition (zero padding) and `sr_norm.layer_norm`, for both vector widths, padded and unpadded windows."""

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


@pytest.mark.gpu
@pytest.mark.parametrize(("b", "h", "w", "c", "ws"), [cs for cs in CASES if cs[-1]])
@torch.inference_mode()
def test_layer_norm_windows_is_bit_equal(b: int, h: int, w: int, c: int, ws: int) -> None:
    torch.manual_seed(1)
    x = (torch.randn(b, h, w, c, device="cuda") * 3).half()
    n = _norm(c)
    assert torch.equal(window_norm.layer_norm_windows(x, n, ws), _partition(sr_norm.layer_norm(x, *n), ws))


@pytest.mark.gpu
def test_add_layer_norm_rejects_mismatched_windows() -> None:
    x = torch.zeros(1, 8, 8, 32, device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="residual shape"):
        window_norm.add_layer_norm(x, torch.zeros(2, 4, 4, 32, device="cuda", dtype=torch.float16), _norm(32), window=4)
