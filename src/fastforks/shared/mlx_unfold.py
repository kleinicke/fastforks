"""A 3 x 3 convolution on a small, wide map as one GEMM of the unfolded input (Apple MLX).

`mx.conv2d` runs maps of a few thousand pixels with 1000+ channels at 1.7-3 TFLOP/s (M1 Pro, float16: 64 x 48 x 1536 ->
1536, 50.5 ms). The input unfolded into `[pixels, 9 Cin]` (a zero-padded copy, nine shifted slices concatenated along
the channels) times the weight `[9 Cin, Cout]` is one `mx.matmul` at 3.6-4.3 TFLOP/s (35.5 ms), at nine times the
input's memory. Where MLX switches to its Winograd path (maps from about 4000 pixels with up to 768 channels) the
convolution is faster again, so `worth` limits the form to the sizes measured to win (docs/plans/
mlx-improvement-carryover.md).

Weights are made once, as `[9 Cin, Cout]` with the rows in (row, column, channel) order (`unfold_weight`).
"""

from __future__ import annotations

from fastforks._core.mlx import mx

__all__ = ["MAX_BYTES", "conv3x3", "unfold_weight", "worth"]

MAX_BYTES = 192 * 2**20  # the unfolded input of one map; larger maps stay on `mx.conv2d`
_SMALL = 3072  # up to this many pixels the unfolded form wins from 384 channels in and 256 out ...
_SMALL_CIN = 384
_SMALL_COUT = 256
_MID = 6144  # ... up to this many it wins where MLX has no Winograd path: 1024+ channels in and out
_MID_C = 1024


def worth(h: int, w: int, cin: int, cout: int, itemsize: int = 2) -> bool:
    """Whether a 3 x 3 stride-1 zero-padded conv of an `[h, w, cin]` map to `cout` channels is faster unfolded.

    Measured on an M1 Pro (float16; `tests/test_mlx.py` holds the equality, the table is in docs/plans/
    mlx-improvement-carryover.md): 1.1-1.5x faster on maps of up to 3072 pixels with 384+ channels in and 256+ out,
    1.3-2.5x on up to 6144 pixels with 1024+ channels in and out; slower (0.5-0.95x) on larger maps, with fewer output
    channels, and where MLX's Winograd conv applies (up to 768 channels from about 4000 pixels on).
    """
    if 9 * h * w * cin * itemsize > MAX_BYTES:
        return False
    pixels = h * w
    return (pixels <= _SMALL and cin >= _SMALL_CIN and cout >= _SMALL_COUT) or (
        pixels <= _MID and min(cin, cout) >= _MID_C
    )


def unfold_weight(w: mx.array) -> mx.array:
    """An OHWI conv weight `[Cout, 3, 3, Cin]` as the `[9 Cin, Cout]` matrix `conv3x3` takes."""
    cout, _, _, cin = w.shape
    return w.transpose(1, 2, 3, 0).reshape(9 * cin, cout)


def conv3x3(x: mx.array, w: mx.array) -> mx.array:
    """3 x 3 conv, stride 1, zero padding 1, of `x` `[..., H, W, Cin]` with an `unfold_weight` -> `[..., H, W, Cout]`.

    The product accumulates in float32 once, as `mx.conv2d`'s does; the result is in `x`'s dtype.
    """
    *lead, h, wd, c = x.shape
    pad = [(0, 0)] * len(lead) + [(1, 1), (1, 1), (0, 0)]
    xp = mx.pad(x, pad)
    cols = mx.concatenate([xp[..., i : i + h, j : j + wd, :] for i in range(3) for j in range(3)], axis=-1)
    return (cols.reshape(-1, 9 * c) @ w).reshape(*lead, h, wd, -1)
