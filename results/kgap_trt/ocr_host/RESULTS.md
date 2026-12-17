# ppocr host DB post-process (O57), 2026-12-05

- Base commit: 61981b9e3 (before = `git archive HEAD src/fastforks`, after = working tree with the `_db.py` change; committed right after)
- Command: `TAG=2026-12-05 bash results/kgap_trt/ocr_host/ab_host.sh ppocrv5-mobile@1 ppocrv5-server@1 ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
  (each run in `systemd-run --user --wait -p MemoryMax=20G` under `gpulock-low`; raw: `ab_2026-12-05.jsonl`)
- GPU: RTX 5060 Ti 16 GB; kernels mode, fp16; same document image, protocol = first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5

## What changed (`src/fastforks/ocr/_db.py`, shared by all ppocr families, torch + MLX host)
- `_line` (OpenCV 4 Line in `fill_poly`): closed form of the Bresenham diagonal steps k(i) = (2dy·i + dx − 1)//(2dx); one slice write per minor-axis run (≤ 16 runs), one index-array write above. Replaces the per-pixel Python loop.
- `box_score`: masked sum over a bool view, `np.count_nonzero` for n (exact: fp16/fp32 values in [0, 1] sum exactly in float64).
- `min_area_rect` rotating calipers: gathers through flat arrays and a precomputed `row0`; fewer numpy ops per iteration.

## End to end (ms, peak MiB over resident)

| model | full before | full after | det | rec | peak | texts |
|---|---|---|---|---|---|---|
| ppocrv5-mobile | 44.70 | 42.57 | 3.13 | 23.8 | 186 = | identical |
| ppocrv5-server | 103.84 | 101.83 | 24.4 | 62.6-62.9 | 375 = | identical |
| ppocrv6-tiny | 28.99 | 26.65 | 5.9 | 8.9 | 118 = | identical |
| ppocrv6-small | 47.26 | 44.98 | 6.79 | 23.1 | 181 = | identical |
| ppocrv6-medium | 88.42 | 86.15 | 18.0 | 54.8 | 310 = | identical |

## DB sub-steps, ppocrv5-mobile frame (`dbparts.py`, ms)

| step | before | after |
|---|---|---|
| boxes_from_rows (total) | 9.58 | 6.78 |
| box_score | 4.17 | 1.94 |
| fill_poly only | 3.23 | 1.24 |
| min_area_rect (call 1 / call 2) | 1.41 / 1.48 | 1.21 / 1.26 |

Still on the host per mobile frame: components 0.92, hulls 0.66, unclip 0.94 ms.

## Exactness
- fill_poly new == old on 30000 random polygons (3-7 vertices, partly off-image); `_line` == stepped OpenCV line in the test (now 200 extra small-drift lines, both axes and directions).
- box_score bitwise identical (fp16 and fp32 maps); min_area_rect bitwise identical on 1500 hull sets.
- Goldens ppocrv5/v6: 17 passed; OCR tests pass.
- Note: cv2 5.0.0 in the venv draws lines differently from OpenCV 4 (the reference of upstream and the goldens), so the old and new code both differ from cv2 5; no cv2-based test.

## Rejected
- Vectorized fill_poly spans (all rows at once): slower for the typical 15-row text boxes; kept the per-row loop.
- fp16 pred map to the host (half the D2H bytes): numpy fp16 cast (3.35 ms at 1088x1920) and the ~2x slower fp16 masked gather ate the gain; no net change, reverted.

# ppocr detector input in one kernel (O58), 2026-12-05

- Base commit: 26c044f67 (before = `git archive HEAD src/fastforks`, after = working tree; committed right after)
- Command: `TAG=2026-12-05b bash results/kgap_trt/ocr_host/ab_host.sh ppocrv5-mobile@1 ppocrv5-server@1 ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`,
  v6-tiny repeated twice with `TAG=2026-12-05c` (raw: `ab_2026-12-05b.jsonl`, `ab_2026-12-05c.jsonl`); same GPU, image and protocol as above
- Stage split before the change (`stages.py`, sync per stage, ms): levels+det_input 1.75, detect 3.1-6.8, components 0.84-0.93,
  pred to host 1.01, boxes 6.2-7.0, crops 2.1-2.2, rec prep 1.2-1.3, rec 9.0-24.6, decode 0.9. `micro.py`: cv2_linear 1.6 ms of ~20 torch ops.

## What changed
- `ocr_levels.det_page_f16/_f32` (`levels.cu`; new unpublished build id 0b7fc30c6ec7, pip CUDA 13.0): OpenCV INTER_LINEAR resize
  (cached `_device_taps` tables; identity copy and exact 2x area branches as in `cv2_linear`), `x*(1/255/std) + (-mean/std)` with the
  same fp32 roundings and the dtype cast in one launch. ppocrv5/v6 Kernels runners use it through a `_det_input` hook; portable unchanged.

## End to end (ms, peak MiB over resident)

| model | full before | full after | peak before | peak after | texts |
|---|---|---|---|---|---|
| ppocrv5-mobile | 42.55 | 41.00 | 186 | 186 | identical |
| ppocrv5-server | 101.88 | 100.34 | 375 | 376 | identical |
| ppocrv6-tiny | 26.59 / 26.85 / 26.80 | 26.30 / 26.41 / 26.44 | 118 | 94 | identical |
| ppocrv6-small | 45.15 | 43.48 | 181 | 181 | identical |
| ppocrv6-medium | 86.32 | 84.87 | 310 | 286 | identical |

First call unchanged or lower (0.37-0.51 s). v6-tiny gains less (-0.4 ms): its detector work overlaps the removed host launches.

## Exactness
- `tests/test_kernel_fuzz.py::test_ocr_det_page`: `torch.equal` vs `cv2_linear` + normalisation (fp16, fp32) on 64x64 .. 1080x1920,
  flipped and transposed pages, at the det size, half size and identity size. ppocrv5/v6 tests and goldens: 60 passed.

# ppocr host DB boxes: calipers, hull, box_score (O76), 2026-12-05

- Base commit: 71ddbed07 (before = `git archive HEAD src`, after = working tree with the `_db.py` change; committed right after)
- Command: `TAG=2026-12-05w bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`
  (capped unit under `gpulock-low`; raw: `ab_2026-12-05w.jsonl`); same GPU (RTX 5060 Ti), image and protocol as above
- CPU bench: `o76_dump.py` (kernels fp16 pred maps + components of 3 models x 4 page sizes, 80 MB pickle, not kept) and
  `o76_bench.py` (old `_db.py` copy vs new, bitwise + medians of 31), in `systemd-run --user --wait -p MemoryMax=8G`; log `o76_bench_2026-12-05.log`

## What changed (`src/fastforks/ocr/_db.py`, shared by all ppocr families, torch + MLX host)
- `min_area_rect`: the caliper loop only advances the calipers and records each step; widths, heights and areas of all steps are computed in one pass after the loop.
- `_hull`: monotone chain with the cross product inline (one helper for the lower and upper chain).
- `box_score`: corner bounds and the truncated polygon from Python floats (exact: float32 `x - xmin` with integer `xmin` is exact), no per-box numpy temporaries.

## End to end (ms, peak MiB over resident)

| model | full before | full after | peak | texts |
|---|---|---|---|---|
| ppocrv6-tiny | 21.37 | 20.46 | 82 = | identical |
| ppocrv6-small | 36.29 | 35.23 | 114 = | identical |
| ppocrv6-medium | 74.10 | 73.17 | 242 = | identical |
| ppocrv5-mobile | 39.47 | 38.37 | 177 = | identical |

## Host CPU bench (ms, old -> new, all outputs bit-equal)

| page | boxes_from_rows | min_area_rect (component hulls) | min_area_rect (grown hulls) |
|---|---|---|---|
| v6-tiny 1080x1920 | 5.98 -> 5.01 | 0.97 -> 0.72 | 1.03 -> 0.75 |
| v5-mobile 1080x1920 | 6.80 -> 5.67 | 1.19 -> 0.86 | 1.03 -> 0.76 |
| v5-mobile 1920x1080 (57 comps) | 10.56 -> 8.91 | 1.57 -> 1.17 | 1.17 -> 0.88 |

## Exactness
- `o76_bench.py`: boxes_from_rows and min_area_rect bit-equal on all 12 dumped pages, 300 random hull sets, 3000 random `_hull` point sets and 3000 random boxes for `box_score` (partly off the map, fractional and integer corners): bad 0.
- ppocrv5/v6 tests + slow goldens + OCR kernel fuzz: 103 passed; policy/contract/docs: only the 2 known mlx failures.

# ppocr box_score: axis-aligned boxes without fill_poly (O77), 2026-12-05

- Base commit: 3652c09e8; command `TAG=2026-12-05x bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`
  (raw `ab_2026-12-05x.jsonl`; same GPU, image and protocol as above); CPU bench `o76_bench.py` (now with 20000 axis-aligned boxes), log `o77_bench_2026-12-05.log`
- Change: `box_score` takes the closed box directly when the truncated quad is an axis-aligned rectangle inside the mask
  (OpenCV fills exactly that box; the same elements in the same order as the masked gather, so the float64 sum is bit-equal).
  Other quads (rotated, or clipped at the map border, where OpenCV clamps its spans) keep `fill_poly`. 167 of 303 boxes of the dumped pages take the fast path.

| model | full before | full after | peak | texts |
|---|---|---|---|---|
| ppocrv6-tiny | 20.52 | 19.85 | 82 = | identical |
| ppocrv6-small | 35.09 | 34.38 | 114 = | identical |
| ppocrv6-medium | 73.22 | 72.29 | 242 = | identical |
| ppocrv5-mobile | 38.23 | 37.84 | 177 = | identical |

CPU bench boxes_from_rows (old O75 code -> now, ms): v6-tiny 1080x1920 6.01 -> 4.26, v5-mobile 1080x1920 6.83 -> 5.10, v5-mobile 1920x1080 10.65 -> 8.35; bad 0 (all outputs bit-equal). Tests: OCR tests + slow goldens + OCR fuzz 103 passed.

# ppocr host: CTC decode and v6 program buffer lookups (O78), 2026-12-05

- Base commit: 3946ac88c; command `TAG=2026-12-05y bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`
  (raw `ab_2026-12-05y.jsonl`; same GPU, image and protocol as above). Found with `hostprof.py` (cProfile of 20 kernels calls, v6-tiny).
- `_runner.ctc_decode_best` (all ppocr families): keep mask for the whole batch at once, characters looked up with Python ints
  (`tolist`); CPU bench `o78_ctc_bench.py`: 300 random batches identical to the old code, 6 x 240 steps 0.185 -> 0.118 ms.
- ppocrv6 `Program._run`: buffer inputs read from `self._buffers` instead of `nn.Module.__getattr__` per input.

| model | full before | full after | det | rec | peak | texts |
|---|---|---|---|---|---|---|
| ppocrv6-tiny | 19.88 | 19.39 | 3.52 -> 3.38 | 5.63 -> 5.46 | 82 = | identical |
| ppocrv6-small | 34.47 | 34.15 | 4.22 -> 4.21 | 18.38 = | 114 = | identical |
| ppocrv6-medium | 72.35 | 72.19 | 12.77 = | 49.72 = | 242 = | identical |
| ppocrv5-mobile | 37.76 | 37.50 | 3.01 = | 22.5-22.6 | 177 = | identical |

Tests: OCR tests + slow goldens + OCR fuzz 103 passed.

# ppocr host: caliper loop and component hulls (O79), 2026-12-05

- Base commit: 65d484e61; command `TAG=2026-12-05z bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`
  (raw `ab_2026-12-05z.jsonl`; same GPU, image and protocol as above).
- `min_area_rect` step loop: calipers kept as flat edge indices (advanced by +4 with wrap), the main-caliper choice
  looked up from the six pair bits (`_MAIN`), `a < b` instead of `a + -b < 0` (equal in float32); ~half the numpy ops
  per step.
- `_component_hull`: monotone chain over (y, x), left ends for one chain and right ends for the other (half the
  points); the strict hull is unique, so the output equals `_hull` of all ends (segments still go through `_hull`).
- CPU bench `o76_bench.py` (old = base commit): 12 dumped pages, 300 random hull sets, 20000 random row-span
  components: all bit-equal; `boxes_from_rows` per page 4.28 -> 3.70 ms (tiny 1080x1920), mar 0.72 -> 0.56 ms per call,
  component hulls 0.44 -> 0.23 ms (`o79_bench_2026-12-05.log`).

| model | full before | full after | det | rec | peak | texts |
|---|---|---|---|---|---|---|
| ppocrv6-tiny | 19.37 | 18.65 | 3.37 -> 3.34 | 5.33 -> 5.36 | 82 = | identical |
| ppocrv6-small | 34.13 | 33.35 | 4.21 = | 18.37 = | 114 = | identical |
| ppocrv6-medium | 72.58 | 71.65 | 12.76 = | 49.92 -> 49.72 | 242 = | identical |
| ppocrv5-mobile | 37.58 | 36.84 | 3.01 = | 22.62 -> 22.52 | 177 = | identical |

Tests: OCR tests + slow goldens + OCR fuzz 103 passed; policy/contract/docs 2856 passed, 2 pre-existing mlx failures.

# ppocr host: perspective maps of all crops at once (O80), 2026-12-05

- Base commit: 3d451410b; command `TAG=2026-12-05za bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`
  (raw `ab_2026-12-05za.jsonl`; same GPU, image and protocol as above).
- `_crop.perspective` (per crop, Python 8 x 8 LU) -> `_crop.perspectives` (all crops at once in NumPy float64, the same
  operations in the same order per element; pivot = first largest |a|). Used by the torch, kernels, NumPy and MLX hosts.
- CPU bench `o80_persp_bench.py` (old = base commit): 12 dumped pages and 2980 random quad batches bitwise equal (20
  random batches with an exact zero pivot skipped: the old code raises there); 22 crops 0.66 -> 0.33 ms
  (`o80_persp_bench_2026-12-05.log`).

| model | full before | full after | det | rec | peak | texts |
|---|---|---|---|---|---|---|
| ppocrv6-tiny | 18.66 | 18.27 | 3.30 -> 3.31 | 5.30 -> 5.34 | 82 = | identical |
| ppocrv6-small | 33.35 | 33.03 | 4.21 = | 18.38 = | 114 = | identical |
| ppocrv6-medium | 71.51 | 71.22 | 12.77 = | 49.74 -> 49.73 | 242 = | identical |
| ppocrv5-mobile | 36.82 | 36.43 | 3.01 = | 22.51 -> 22.53 | 177 = | identical |

Tests: OCR tests + slow goldens + OCR fuzz 103 passed (MLX host test skipped: no mlx here).

# ppocr host: unclip area, perimeter and paths of all boxes at once (O81), 2026-12-05

- Base commit: 490907590; command `TAG=2026-12-05zb bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`
  (raw `ab_2026-12-05zb.jsonl`; same GPU, image and protocol as above).
- `_contour_area` / `_arc_length` per box (NumPy scalar ops) -> `_area_length` over all candidate boxes: float32 sides
  and lengths, exact float64 cross products, the same corner-by-corner float64 sums; integer paths by one truncating cast.
- CPU bench `o81_area_bench.py` (old = base commit): 12 dumped pages (box_thresh as set, 0.0 and 0.9) and 20000 random
  quad batches bitwise equal; boxes_from_rows -0.26 to -0.39 ms per page (`o81_area_bench_2026-12-05.log`).

| model | full before | full after | det | rec | peak | texts |
|---|---|---|---|---|---|---|
| ppocrv6-tiny | 18.35 | 18.21 | 3.34 -> 3.39 | 5.36 -> 5.38 | 82 = | identical |
| ppocrv6-small | 33.14 | 32.76 | 4.21 = | 18.37 -> 18.38 | 114 = | identical |
| ppocrv6-medium | 71.24 | 70.88 | 12.77 = | 49.69 -> 49.72 | 242 = | identical |
| ppocrv5-mobile | 36.41 | 36.17 | 3.01 = | 22.65 = | 177 = | identical |

Tests: OCR tests + slow goldens + OCR fuzz 103 passed (MLX host test skipped: no mlx here).

# ppocr host: batched round-join offsets (O82, rejected), 2026-12-05

- Base commit: 614becbc2; tried `offset_rounds` (all convex box offsets of a page at once in NumPy, non-convex paths through
  `offset_round`), ~60 added lines. Bitwise equal (12 pages x 5 settings, 20000 random path batches;
  `o82_offset_bench.py`, log `o82_offset_bench_2026-12-05.log`); boxes_from_rows -0.35 to -0.69 ms per page on the CPU.
- End to end (`TAG=2026-12-05zc bash results/kgap_trt/ocr_host/ab_host.sh ...`, raw `ab_2026-12-05zc.jsonl`): full ms
  v6 tiny/small/medium 18.15/32.81/70.91 -> 17.91/32.69/70.83, v5-mobile 36.11 -> 36.02; peak and texts equal.
  Only tiny moves beyond run-to-run noise (~0.1-0.2 ms): not worth the code, reverted.
