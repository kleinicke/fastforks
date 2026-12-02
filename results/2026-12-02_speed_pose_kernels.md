# sapiens2-pose kernels rows on the floor input, 2026-12-02

RTX 5060 Ti, torch 2.14.1+cu130, commit 00de5552c. Input = the floor's: COCO val2017 000000013291.jpg (335x500), one GT person box (288.33, 138.57, 499.11, 300.42), float CUDA image in, 1024x768 crop. Driver: `tools/speed_check.py` worker (3 warm-ups, 3 rounds x 5, median) with `lib_inputs` replaced by the COCO image + box, `--modes portable kernels`, under gpulock-low + systemd-run (20 GB cap). Rows: `2026-12-02_speed_pose_kernels.jsonl`.

| ref | portable ms (floor row) | portable ms (now) | kernels ms | speedup | MB reserved portable -> kernels |
|---|---|---|---|---|---|
| sapiens2-pose-0.4b | 127.01 | 126.56 | 106.51 | 1.19x | 1160 -> 1160 |
| sapiens2-pose-1b | 349.76 | 349.56 | 301.94 | 1.16x | 3306 -> 3206 |

The re-measured portable matches the floor row (same input). Upstream rows are unchanged (same input, independent of kernels).
