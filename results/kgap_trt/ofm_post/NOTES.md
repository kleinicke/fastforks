# OneFormer semantic post-processing: gated `mask_up` (LOG 217)

Date 2026-12-07, RTX 5060 Ti, base commit 3b115d115, toolkit 13.0 (pip cu13). Build mask_up e4912de04dd1 (local only, no card lists it).

## What
`Portable._rows` formed, per query chunk, `F.interpolate(masks, (hp, wp))[..., :rh, :rw]` -> `resize(.., (H, W))` ->
`sigmoid` into row strips, then `einsum(probs, strip)`. Two full-size fp16 grids per chunk (+150 MiB at 1080p for the
mask part, 1189 MiB total call peak over resident) and three passes.
`mask_up.sigmoid_rows` writes the sigmoid strip directly from the 1/4-size mask logits:
- PyTorch `upsample_bilinear2d` (align_corners=False) index maths (`fmaf(scale, o + .5, -.5)`, clamp, i1 = i0 + (i0 < in-1))
  and value maths (`fmaf(l0, a, l1 * b)`, x then y, fp16 rounding after each step) -> bit-identical strips.
- sigmoid: clamp -80, `1 + __expf(-s)`, rcp.approx + one Newton step: equal to torch.sigmoid for all 65536 fp16 inputs
  (`sig0.py`, `sig_test` in the fuzz test). `__fdividef` gave 2 mismatches (rejected).
- Block = 16 rows x 128 (or 64) columns x 32 queries. Per query the intermediate-grid region the tile reads (one extra
  clamped row/column, so taps are always (i, i+1)) is built in fp32 smem separably (x-pass over mask rows, y-pass);
  3-stage pipeline (outputs q / y-pass q+1 / x-pass q+2, loads first), one barrier per query. 64-column tile when the
  128 region exceeds 48 KB (downscaled outputs).
Gate: `Kernels.use_mask_up = "mask_up" in card.kernel_libs_on(device)`; eager CUDA only.

## Numbers
Kernel vs the torch ops (`mb0.py`, `mb0.log`, median of 5 after 3 warm-ups; all 0 differing elements, +0 MiB peak):

| input | torch | mask_up |
|---|---|---|
| 1080x1920 (real masks) | 14.63 ms | 3.41 ms (qper 32) |
| 720x1280 | 7.87 | 2.40 (qper 16) |
| 1024x2048 | 15.07 | 3.70 |
| 512x683 | 3.93 | 2.02 |
| 480x640 | 3.73 | 2.19 |
| 333x500 | 3.13 | 2.76 (64 tile) |
| 2000x3000 | 40.24 | 8.74 |

Whole call oneformer-swinl-ade20k, kernels mode, `ab.py` (`ab.log` / `ab.jsonl`, 3 rounds x median of 5, two A/B pairs):

| input | before | after (EXTRA=mask_up) | peak over resident | labels |
|---|---|---|---|---|
| 1080x1920 | 91.31 / 91.34 ms | 80.19 / 80.36 ms | 1189.4 -> 594.4 MiB | 0 differing |
| 480x640 | 57.20 / 57.17 | 55.66 / 55.69 | 447.6 -> 447.6 | 0 differing |

First call ~0.35 s both. Goldens SEGON=mask_up: pass (mean 3.65e-5, p99 0.00197; bounds 1e-3 / 1e-2), `tests.log`.
test_kernel_fuzz::test_mask_up 6 seeds 0.54 s. CPU rule tests: the 28 known test_kernels_validated failures only (`rules.log`).

## Kernel versions tried (1080x1920)
| version | ms |
|---|---|
| double-buffered fp16 region, direct 4-tap first step | 5.93 |
| separable, fp16 region (mu2) | 5.52 |
| fp32 region + extra row/col + Newton sigmoid, qper 8 | 3.82 |
| same, qper 16 | 3.54 |
| same, qper 32 (kept) | 3.41 |
Rejected: minb 2 / 4 launch bounds (slower or equal), qper 4, `__fdividef` sigmoid (inexact). Downscaled outputs gain
little (333x500 -12 %): the region per tile is large; an on-the-fly y-pass would be the next step there.

## Next
The einsum over the strips (~6 ms at 1080p) could take the sigmoid-mask tiles directly (fused GEMM) and drop the strip.
