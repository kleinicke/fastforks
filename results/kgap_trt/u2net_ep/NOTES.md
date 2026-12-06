# u2net pre / post resizes on `torch_resize` (LOG 184)

These are new kernels that reproduce ATen's resizes bit for bit, in a new library `torch_resize` (gated off). The u2net
kernels runner uses them when the card lists `torch_resize`. Base b8f3ff802, RTX 5060 Ti, torch 2.14.1+cu130,
2026-12-06.

## Why

On the GPU the u2net call around the network is pure PyTorch: an antialiased resize to 320², `/ amax`, mean / std,
fp16, channels-last, then after the net `float`, amin / amax, a normalisation and a bilinear resize back. ATen's resize
kernels are far from bandwidth bound at image size.

GPU time from CUDA-graph replays (`tr_probe.py`, 1080x1920 input, us):

| step | torch | torch_resize |
|---|---|---|
| antialias 1080x1920x3 -> 320² fp32 | 124.9 | 57.1 |
| pre total (aa, /max, mean/std, fp16 CL) | 143.6 | 61.5 |
| bilinear 320² -> 1080x1920 fp32 | 142.0 | 26.3 |
| minmax of the fp16 map | - | 5.5 |
| post total (float, minmax, norm, bilinear) | 163.8 | 45.3 |

## Exactness: ATen's float32 operation order

These were found with `aa_weights.py` (ATen's weights read off an identity-matrix resize, 318 tables, fp32 + fp16),
`aa_emul.py` (a numpy emulation of `_compute_weights_span` / `_compute_weights`) and `aa_data.py` (1-D data paths).

- Bilinear: `src = fma(scale, dst + 0.5, -0.5)` clamped at 0. The rows are `fma(w0, a, w1 * b)`, then
  `fma(h0, row0, h1 * row1)`. The scale is the float32 `in / out`.
- Antialias span:
  - `center = scale * (i + 0.5)` is compiled as a float multiply and contracted into both `center -+ support` and
    `xmin - center` (one fma each).
  - The `+ 0.5` before the int cast is a double add.
  - Without the fma in `center - support`, 459 -> 195 output 163 got an extra tap.
- Antialias weights:
  - The filter `1 - |(j + xmc + 0.5) * invscale|` has no fma. `invscale` is `(float)(1.0 / (double)scale)`.
  - fp16 weights are stored as half and divided by the half-rounded total (c10 `Half /= float`).
- Antialias data: float products contracted into fma for fp16 too (the accscalar path, not a half product). Each row
  sum is stored as the element type before the column pass.

## A/B (`ab.py`, 1080x1920 bench input, graphs on both sides via the `allows` patch, off then on in one process)

| ref | off ms | on ms | delta | peak over resident off / on (MiB) |
|---|---|---|---|---|
| u2netp | 2.454 | 2.277 | -7.2 % | 18.2 / 17.5 |
| u2net | 4.378 | 4.202 | -4.0 % | 18.2 / 16.8 |

- Alpha is bit-equal off vs on: the bench input plus 4 COCO images at their own sizes, 3 calls each (13 outputs per
  ref).
- The on side's resident is higher only because the off side's outputs are still held.
- Rows are in `ab.jsonl`.

## Tests

- `tests/test_kernel_fuzz.py::test_torch_resize`: bilinear, antialias, the min-max normalised resize, `norm_cl`; fp32
  and fp16; sizes 1..600 up and down. 100 seeds passed, 3 by default, 0.1 s each.
- Declaration / bounds / policy / contract / docs / kernels tests: 3563 passed. One failed, unrelated:
  `test_prepared_launch_matches_torch` needs a `keypoint_nms` fatbin that is neither built locally nor hosted (HTTP
  404).

## Enabling on the card (not done)

1. Add `torch_resize` to `[modes.kernels] kernels` in `matting/models/u2net/card.toml`.
2. Add a `torch_resize@<id>:sm_120` tag to `_U2NET_KERNELS` (`_core/_measured_graphs.py`).
3. Re-check graph parity (LOG 50 / 101).
4. Update the golden kernel tags.

isnet (plain bilinear pre, min-max after the full-size resize) needs a different fused post: a resize with block min /
max, then an in-place normalisation.
