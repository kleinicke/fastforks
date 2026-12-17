"""`_nnunet._upsample` (1x1 conv taps + bias-add scatter, kernel = stride) vs nn.ConvTranspose3d (cuDNN): equality, time.
The size threshold is bypassed (`_TAPS_UP_ELEMENTS` = 0) so small maps are timed too."""
import torch
from torch import nn

from fastforks.volume import _nnunet
from fastforks.volume._nnunet import _upsample

_nnunet._TAPS_UP_ELEMENTS = 0

torch.manual_seed(0)


def ms(f, n=20):
    for _ in range(3):
        f()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


with torch.inference_mode():
    for n, cin, cout, dims, s in [(1, 64, 32, (64, 64, 64), (2, 2, 2)), (1, 128, 64, (32, 32, 32), (2, 2, 2)),
                                  (2, 64, 32, (48, 48, 48), (2, 2, 2)), (1, 64, 32, (40, 48, 48), (1, 2, 2)),
                                  (1, 320, 256, (8, 8, 8), (2, 2, 2)), (1, 256, 128, (16, 16, 16), (2, 2, 2))]:
        up = nn.ConvTranspose3d(cin, cout, s, s).cuda().half()
        x = torch.randn(n, cin, *dims, device="cuda").half().contiguous(memory_format=torch.channels_last_3d)
        ref = up(x)
        got = _upsample(up, x)
        ref32 = nn.functional.conv_transpose3d(x.float(), up.weight.float(), up.bias.float(), s)
        e_ref = (ref.float() - ref32).abs().max().item()
        e_got = (got.float() - ref32).abs().max().item()
        same_fmt = got.is_contiguous(memory_format=torch.channels_last_3d)
        t_ref = ms(lambda: up(x))
        t_got = ms(lambda: _upsample(up, x))
        buf = torch.empty(n, 2 * cout, *ref.shape[2:], device="cuda", dtype=torch.half,
                          memory_format=torch.channels_last_3d)
        t_ref_into = ms(lambda: buf[:, :cout].copy_(up(x)))
        t_got_into = ms(lambda: _upsample(up, x, buf[:, :cout]))
        torch.testing.assert_close(buf[:, :cout], got, rtol=0, atol=0)
        print(f"{n}x{cin}->{cout} {dims} s={s}: max err vs fp32 cuDNN {e_ref:.2e} taps {e_got:.2e}, channels-last {same_fmt}, equal to cuDNN {torch.equal(ref, got)};"
              f" new map {t_ref:.3f} -> {t_got:.3f} ms; into concat slice {t_ref_into:.3f} -> {t_got_into:.3f} ms")
