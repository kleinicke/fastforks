# isnet pre / post resizes on `torch_resize` (LOG 185)

These kernels extend `torch_resize` (LOG 184, gated off) to isnet's call. Commit 3003ae9a3, RTX 5060 Ti, torch
2.14.1+cu130, 2026-12-06.

## What changed

- isnet pre: a bilinear resize to 1024² (no antialias), `(x - 0.5) / 1`, fp16 and channels-last become one kernel,
  `bilinear_cl` (32 x 8 tiles).
- isnet post: the resize of the fp16 map back to the image size, then its min-max, become two kernels
  (`bilinear_minmax`). `blmm_*` computes the resized values without writing them and stores per-block min / max.
  `bl_mmnorm_*` reduces these partials and writes `(v - lo) / max(hi - lo, tiny)`.
- `bl_*` (bilinear, also u2net's post) now uses row-strided blocks of 256 threads (16 per SM) instead of an
  image-sized grid of 32 x 8 tiles. The tiles were bound by block launches: 1024² -> 1080 x 1920 fp32 took 62 us with
  tiles and 20 us row-strided. Contiguous row bands per block were no faster.
- For `bl_cl`'s downscale the tiles stayed faster (27.7 vs 33 us).

## GPU time (CUDA-graph replays, `probe.py` / `split.py` / `split_cl.py`, 1080x1920 input, us)

| step | torch | torch_resize |
|---|---|---|
| isnet pre (bilinear 1024², mean / std, fp16 CL) | 196.8 | 27.7 |
| isnet post (float, bilinear 1080x1920, amin / amax, norm) | 189.2 | 33.7 |
| u2net post (320² map, LOG 184) | 163.7 | 45.3 -> 38.8 |
| bilinear 320² -> 1080x1920 fp32 | 141.8 | 26.3 -> 20.4 |

- `probe.py` checks bit-equality over 45 sizes, including constant maps (den = tiny).
- `u2net_ep/tr_probe.py` checks 49 cases after the row-strided change.
- Both report 0 mismatches.

## A/B (`ab.py`, graphs on both sides via the `allows` patch, off then on in one process; `ab.jsonl`)

| ref | off ms | on ms | delta | peak over resident off / on (MiB) |
|---|---|---|---|---|
| isnet-general-use | 8.862 | 8.639 | -2.5 % | 136.3 / 117.9 |
| isnet | 8.879 | 8.612 | -3.0 % | 136.3 / 117.9 |
| u2netp (row-strided bl) | 2.453 | 2.270 | -7.5 % | 18.2 / 17.5 |
| u2net (row-strided bl) | 4.379 | 4.195 | -4.2 % | 18.2 / 16.8 |

- Off vs on, 13 alphas per ref are bit-equal: the bench input plus 4 COCO images, 3 calls each.
- First call is 0.071 -> 0.010 s. The off side runs first and pays the process warm-up.
- The u2net rows are in `u2net_ep/ab.jsonl`.

## Tests

`tests/test_kernel_fuzz.py::test_torch_resize` now also covers `bilinear_minmax` (fp32 / fp16, sizes 1..600) and
`bilinear_cl` (up and down to 1..1100). 60 seeds passed.

## Enabling (not done)

As for u2net (`u2net_ep/NOTES.md`):

1. Add `torch_resize` to the isnet card's kernels.
2. Re-pin the measured-graph kernel tags.
3. Check graph parity.
4. Update the golden tags.

## Open

u2net's `bl_norm_*` normalises 4 taps per output pixel (4 divisions). Normalising the 320² map first (one small
kernel) and then running `bl_f` would save about 10 us (0.2 %).
