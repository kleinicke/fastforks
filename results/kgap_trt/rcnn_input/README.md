# R-CNN kernels input step via `detr_ops.prepare`, bit-exact (2026-12-04)

- Commit: 34ecdffcc + working tree (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
- A/B: `gpulock-low timeout 175 .venv/bin/python results/kgap_trt/rcnn_input/ab_input.py REF H W` (unit ff-q29,
  MemoryMax=12G). Kernels mode, bench inputs, median of 7 x 5 calls, base / new twice in one process, eager (thread
  setup is not the admitted graph profile). Rows: `ab_input.jsonl`; `OUT_DIFF` lines in `ab_input.log`.

## Change

`Kernels._network_input` (`detection/models/rcnn/model.py`): when both axes are resized in float16, the Pillow-exact
resize is `detr_ops.prepare` (two launches, float16 channels-last `k / 255` of the Pillow uint8 values `k`). `* 255` and
rounding recover `k` exactly (fp16 error of `k / 255` times 255 is at most 0.06), then BGR flip, minus the pixel mean,
written into the zero-padded channels-last canvas: 5 small launches instead of ~16 (6 gathers + 4 addcmul, flip, sub,
pad, cast, channels-last copy). The network input is bit-identical to portable's `prepare` cast to float16; otherwise
the portable step runs. Card kernels list gains `detr_ops`.

## A/B (ms, eager; pass 1 / pass 2)

| ref | input | base | new | peak alloc / reserved MB base -> new |
|---|---|---|---|---|
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 13.810 / 13.843 | **13.299 / 13.329** | 346 / 462 -> 346 / 426 |
| faster-rcnn-r50-fpn-3x-coco | 480x640 | 12.002 / 12.236 | **11.830 / 11.842** | 310 / 394 -> 308 / 374 |
| faster-rcnn-r50-fpn-3x-coco | 1080x1920 | 13.710 / 13.760 | **12.813 / 12.853** | 357 / 456 -> 356 / 424 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 15.261 / 15.261 | **14.738 / 14.723** | 357-364 / 462-482 -> 360-364 / 440-460 |
| mask-rcnn-r50-fpn-3x-coco | 480x640 | 11.612 / 11.657 | **11.450 / 11.423** | 313 / 396 -> 314 / 376 |
| mask-rcnn-r50-fpn-3x-coco | 1080x1920 | 16.354 / 16.356 | **15.422 / 15.441** | 417-437 / 538-582 -> 427-437 / 530 |

-0.2 to -0.9 ms (-1.4 to -6.6 %); detections identical (scores, boxes) at every size.

## Tests and goldens

`tests/test_detection_models.py::test_rcnn_kernels_input_is_bit_exact` (5 sizes, exact) with the DETR input and
stem-pool tests: `tests.log`. Goldens faster/mask-rcnn kernels pass and were re-recorded (card kernels list changed),
`test_kernels_validated` passes: `goldens.log`.
