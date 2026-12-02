# Speed rows added 2026-12-02 (gap fill for xfeat, teed, uvdoc, sapiens2, sam3dbody)

GPU RTX 5060 Ti, torch 2.14.1+cu130, base commit 80e4cefd4, protocol "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5".

| ref | mode | ms | peak alloc / reserved MB | first call s | source |
|---|---|---|---|---|---|
| sapiens2-pose-0.4b | compile (COCO, 1 person) | 102.6 | 1034 / 1082 | 31.8 | raw/2026-12-02_speed_rows_pose_coco.jsonl |
| sapiens2-pose-1b | compile (COCO, 1 person) | 299.8 | 3168 / 3246 | 45.6 | same |
| sapiens2-pose-0.4b | tensorrt (1 crop) | 61.5 | torch 913 / 960, device 1092 | build 30.4 s, load 0.64 s, first call 0.065 s | raw/2026-12-02_speed_rows_pose_trt.jsonl |
| sapiens2-pose-1b | tensorrt (1 crop) | 184.3 | torch 3000 / 3026, device 3246 | build 57.3 s, load 2.11 s, first call 0.19 s | same |
| sam-3d-body-dinov3-h | upstream (Meta code, fp16 own config) | 575.8 | 3492 / 3712 | 2.01 | raw/2026-12-02_sam3d_original_fp16.jsonl |
| sam-3d-body-dinov3-h | upstream-default (fp32) | 1016.7 | 5236 / 5386 | 2.14 | raw/2026-12-02_sam3d_original_fp32.jsonl |
| sam-3d-body-dinov3-h | portable fp32 / fp16 (floor false) | 946.7 / 343.4 | 4503 / 4584, 2853 / 2910 | 1.26 / 0.66 | results/sam3d/rows.jsonl |
| sam-3d-body-dinov3-h | kernels fp16 (mhr_rig local-only) | 223.1 | 2844 / 2890 | 0.63 | same |
| sam-3d-body-dinov3-h | compile fp16 (manual, no m.compile) | 331.2 | 2838 / 2954 | 29.5 | same |

Commands: `results/2026-12-02_speed_rows_driver.py run --modes compile|tensorrt --only REF --force --sides lib` (pose: COCO val2017
000000013291.jpg, GT box, same input as the kernels row; TRT in `fastforks/.venv` with `PYTHONPATH=src`, the worktree venv has no tensorrt;
the engine is built from the example input, so the TRT row's scene is "synthetic", 1 view); `results/2026-12-02_sam3d_original_speed.py --tier fp16|fp32`
(Meta sam-3d-body b5c765a0d, CUDA shims as tools/golden/sam3dbody.py, whole `process_one_image` call incl. host crop).
`kernel_gaps.py` now lists sapiens2-pose as matched (1.04x / 1.01x) and sam3dbody as matched (0.67x kernels vs compile).
Not measured: gemx (dev/gemx-cuda not merged into dev/v0.4.1); sam3dbody TensorRT (no tensorrt mode in the card); xfeat-lighterglue TensorRT
(documented export/accuracy failure, row 2026-11-30). sam3dbody kernels row needs local mhr_rig binaries (HF upload at release).
