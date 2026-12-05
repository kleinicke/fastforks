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
