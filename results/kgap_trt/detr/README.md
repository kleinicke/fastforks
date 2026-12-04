# DETR kernels: input step in three launches; ResNet stem pool without indices (2026-12-04)

- Commit: e2a43929c + working tree (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
- Profile: `prof.py REF H W` (q24, `prof.log`): full call, peak, top CUDA kernels.
- A/B: `gpulock-low timeout 175 .venv/bin/python results/kgap_trt/detr/ab_input.py REF H W` (unit ff-q26,
  MemoryMax=12G, `scratch/kgap/q26.sh`). Kernels mode, bench inputs, median of 7 x 5 calls, every variant twice in one
  process. The thread setup is not the admitted graph profile, so all calls run eagerly (see `../mobile_sam/README.md`).
  Rows: `ab_input.jsonl`. Output diffs vs base: `OUT_DIFF` / `INPUT_DIFF` lines in `ab_input.log`.

## Profile (before)

DETR-R50 at 800x1344: 7.10 ms, 6.62 ms GPU in 419 launches. TRT is 4.40 ms. Besides the convs, the kernels outside
the network are:

- the Pillow-exact input resize as 6 gathers + 4 addcmul (0.46 ms);
- PyTorch's NHWC max pool of the stem, which also writes int64 indices (0.36 ms);
- the fp32 normalisation and the fp16 cast.

The table_h row for detr-r101 (13.69 ms) is stale. The current figure is 9.71 ms against TRT's 6.60.

## Changes

1. **Kernels `_input`** (`detection/models/detr/model.py`): when both axes are resized and the run is float16, the
   step is `detr_ops.prepare` (round, Pillow's two bilinear passes, / 255, in float16 channels-last, two launches;
   already used by RT-DETR) followed by one `addcmul` normalisation (float32 math, float16 output). Otherwise it falls
   back to the portable `prepare`.
   - The card's kernels list gains `detr_ops`.
   - The input differs from the portable step cast to float16 by at most 0.002, mean 0.0004 (fp16 rounding of x / 255).
2. **`Convs.max_pool`** (`detection/_convs.py`): PyTorch's `F.max_pool2d` in portable mode. `FusedConvs` runs it as
   `fvm_conv`'s NHWC fp16 pool, which writes no indices; PyTorch's pool is still used for other dtypes or when
   C % 8 != 0. The result is exact.
   - Used by the ResNet stems of DETR, R-CNN (`rcnn/model.py`) and RT-DETRv2 (`rtdetrv2/net.py`). This is a general
     fix; the fvm maxpool kernel was already fuzz-tested in `tests/test_kernel_fuzz.py`.

## A/B (ms, eager; pass 1 / pass 2)

| ref | input | base | pool | input + pool | peak alloc / reserved MB base -> new |
|---|---|---|---|---|---|
| detr-r101-coco | 800x1344 | 9.774 / 9.791 | 9.490 / 9.498 | **8.978 / 9.021** | 257 / 308 -> 250 / 326 |
| detr-r101-coco | 480x640 | 8.286 / 8.316 | 8.024 / 8.051 | **7.873 / 7.873** | 227 / 278 -> 223 / 258 |
| detr-r101-coco | 1080x1920 | 9.830 / 9.885 | 9.616 / 9.601 | **8.674 / 8.680** | 267 / 352 -> 261 / 288 |
| detr-r50-coco | 800x1344 | 7.972 / 7.994 | 7.984 / 7.980 | **7.318 / 7.680** | 219 / 272 -> 213 / 290 |
| detr-r50-coco | 480x640 | 7.120 / 7.954 | 7.116 / 7.992 | **7.003 / 7.782** | 190 / 240 -> 186 / 220 |
| detr-r50-coco | 1080x1920 | 7.101 / 7.875 | 7.031 / 7.914 | 7.663 / **7.625** | 230 / 316 -> 224 / 252 |
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 14.133 / 14.149 | **13.863 / 13.859** | | 352 / 462 -> 352 / 462 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 15.503 / 15.552 | **15.251 / 15.260** | | 363-370 / 462-482 -> 367-371 / 482 |
| rtdetrv2-s-coco | 640x640 | 6.553 / 6.610 | 6.544 / 6.618 | | 119 / 162, unchanged |
| rtdetrv2-l-coco | 640x640 | 10.459 / 10.557 | 10.547 / 10.467 | | 175 / 230, unchanged |

- **DETR-R101:** -0.8 to -1.2 ms (-8 to -12 %).
- **DETR-R50:** host-bound when eager (the base itself moves 7.1-8.0 ms between passes). Within a pass the new path is
  -0.1 to -0.7 ms; its GPU time drops by the same ~0.5-0.8 ms, which shows directly under an admitted CUDA graph.
- **R-CNN:** -0.27 ms (-1.8 %), with identical outputs.
- **RT-DETRv2:** the 64 x 320 x 320 pool is too small to measure (exact, kept for the shared code path).
- Detections: the pool variant is identical to base everywhere. With input + pool, the labels are equal, scores
  differ by at most 0.0016, and boxes differ by up to 0.55 px.

## Tests and goldens

- `tests/test_detection_models.py::test_stem_max_pool_matches_pytorch` (CPU + CUDA, fp16 / fp32, C = 3 / 64, exact)
  and `::test_detr_kernels_input_matches_prepare` (5 sizes, incl. the unresized fallback): `tests.log`.
- Goldens (`FF_TEST_DEFAULT_CACHES=1`) for detr-r50/r101, faster/mask-rcnn and rtdetrv2-s/l kernels pass
  (`goldens.log`). detr-r50/r101 were re-recorded because their card kernels list changed (`goldens_record.log`).
