# Fast-ACVNet: normalized correlation volume as one batched matmul (2026-12-06, RTX 5060 Ti)

Change: `fast_acvnet/model.py::norm_correlation_volume` (portable and kernels) builds the normalized correlation
volume with one fp32 `torch.bmm` per tile of 32 left pixels against the 32 + d - 1 right pixels they can see, then
reads the disparity band with a strided view, instead of a product + mean + slice copy per disparity (48 x 3 kernels at
1/4 for Fast-ACVNet+, 24 x 3 at 1/8 for Fast-ACVNet). Base commit 07d0eb475.

Command: `SRC=<HEAD src | tree> [XENV=MODE MODE=portable] bash results/kgap_trt/ocr_v5rec/env.sh acv force_ab.py
fast-acvnet-plus-sceneflow:994x1482 fast-acvnet-sceneflow:994x1482` (scratch force_ab.py: real admission, first
call, 3 warm-ups, peak reset, median of 3 x median of 5; capped unit under gpulock-low). Rows: `ab_2026-12-06.jsonl`.

| ref (994x1482) | mode | before ms | after ms | peak over resident MiB | reserved MiB |
|---|---|---|---|---|---|
| fast-acvnet-plus-sceneflow | kernels | 45.481 | **38.543** (-15.3 %, compile 42.0) | 470.6 -> 502.6 | 620 -> 652 |
| fast-acvnet-sceneflow | kernels | 36.891 | 36.142 (-2.0 %) | 467.7 -> 468.4 | 664 -> 684 |
| fast-acvnet-plus-sceneflow | portable | 70.478 | 63.796 (-9.5 %) | 620.8 -> 653.8 | 1066 -> 1208 |
| fast-acvnet-sceneflow | portable | 54.667 | 53.916 (-1.4 %) | 617.9 -> 616.1 | 1066 -> 994 |

The +32 MiB is cuBLAS's workspace (first cuBLAS call in the process; the second model in the same process shows it
in its resident memory instead, 52 -> 84 MiB). The volume function alone at 256x376 d48: 8.05 -> 1.41 ms (scratch
corr_ab.py / corr_t.py; tile 16..94 all 1.26-1.50 ms; 32 chosen for the lower peak with 12 groups).

Exactness: not bit-exact (fp32 summation order). Volume max |diff| 5.6e-09 vs the per-disparity mean. Disparity
before vs after (`before_after_diff_2026-12-06.log`): mean |diff| 0.0002-0.0005 px, p99 <= 0.008 px, > 1 px on
<= 0.0005 % of pixels (top-k ties). Goldens pass: GPU portable + kernels for all 8 fast-acvnet refs, the stereo graph
tests and test_fast_acv_volume (`gpu_goldens_2026-12-06.log`), CPU portable (`cpu_goldens_2026-12-06.log`). New CPU
test: `tests/test_fast_acv_volume.py::test_norm_correlation_volume_matches_per_disparity_mean`.
