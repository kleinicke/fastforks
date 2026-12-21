# kgap3: zipdepth + locotrack kernels vs compile vs TensorRT, export rows (2026-12-02/03)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, branch `attempt/kgap3`. Protocol (all ms rows): first call, 3 warm-ups,
peak reset, median of 3 rounds x median of 5 (`tools/speed_check.py run --sides lib`, every worker under
`gpulock-low`). Memory = torch peak alloc/reserved MiB (first call). Default env = expandable_segments (the docs
floor). Graph env = `PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4`.

Commits: e89ae283c (zipdepth kernels + admitted graphs), c5a6257f8 (nlf plain entry), cf662aa5c (locotrack CMDTop).

## Changes

- **zipdepth kernels** (e89ae283c): eager 2.69 -> 2.29 ms (518x770). CUDA-graph replay is admitted in
  `_measured_graphs.APPROVED` for 518x770 and 994x1482 (bit-identical, measured). It **replays only under the native
  allocator env**; under the default expandable_segments env the model runs eagerly (the floor rows below).
- **locotrack kernels** (cf662aa5c):
  - The first CMDTop conv runs as one GEMM per direction and output row, over only the input rows that row reads,
    written in place. The next dense map's rows are reordered to match. This applies only where it halves the work:
    base yes, small no.
  - GroupNorm + ReLU of every stage runs as one new `locotrack_sample.group_norm_relu` kernel (fp32 statistics).
  - b: 86.9 -> 74.2 ms; s: 58.1 -> 56.4 ms.
  - Parity vs the previous kernels output: b mean 0.009 px, p99 0.13 px, 0/6144 visibility flips. vs portable fp32:
    b p99 0.19 px. Goldens re-recorded: b mean 0.00151 px (was 0.00164), s 0.00177 px. New GPU tests (kernel vs
    `F.group_norm`, GEMM CMDTop vs the module, base + small).

## Kernels vs compile vs TensorRT

TRT ms is the comparison column. TRT memory is torch-side only (the allocator does not see the engine or its
workspace); it is listed separately and is **not comparable or rankable**. Compile and TRT rows come from
`docs/data/speed_compile.jsonl`, except locotrack compile, which is kgap2's same-protocol re-measure (exported).

| ref | input | portable ms | kernels ms (default env) | kernels MiB | kernels graph ms (native env only) | compile ms (MiB) | TRT ms | kernels / TRT | TRT torch-side MiB (not comparable) | TRT start from zero |
|---|---|---|---|---|---|---|---|---|---|---|
| zipdepth-base | 518x770 | 3.06 | **2.29** | 74/92 | 1.14 (75/104) | – | – | – | – | – |
| zipdepth-base | 994x1482 | 3.07 | **2.33** | 87/112 | 1.26 (99/154) | 1.60 (112/130) | 0.725 | 3.2x | 138/182; engine device 54 MB | ONNX 3.3 s + build 20.6 s + load 0.016 s |
| zipdepth-base-npu | 994x1482 | 3.13 | **2.35** | 80/92 | – | 1.63 | 0.669 | 3.5x | – | – |
| locotrack-s | 480x854 | 143.1 | **56.4** | 359/440 | – | 68.6 (696/754, first 124 s) | 49.8 | 1.13x | 714/762 | – |
| locotrack-b | 480x854 | 168.0 | **74.2** | 410/474 | – | 78.1 (825/860, first 133 s) | 65.8 | 1.13x | 849/882 | – |
| lvface-t | 480x640 | 3.45 | 3.38 | 73/102 | 0.76 (73/92) | 2.05 | 0.371 | 9.1x (graph 2.1x) | 140/164 | – |
| lvface-s | 480x640 | 3.59 | 3.39 | 183/232 | 1.18 (183/194) | 2.22 | 0.756 | 4.5x (graph 1.6x) | – | – |
| lvface-b | 480x640 | 6.47 | 5.93 | 255/278 | 1.78 (256/282) | 3.79 | 1.24 | 4.8x (graph 1.4x) | – | – |
| lvface-l | 480x640 | 6.89 | 6.52 | 527/546 | 2.61 (541/562) | 4.28 | 2.00 | 3.3x (graph 1.3x) | – | – |
| teed | 1024x1024 | 2.47 | **1.22** | 32/46 | – | 1.10 | 0.799 | 1.5x | – | – |
| teed | 1080x1920 | 3.95 | **1.31** | 59/84 | – | 1.58 | 1.953 | 0.67x | – | – |
| uvdoc | 512x512 | 4.96 | **3.24** | 33/42 | – | 1.98 | 0.846 | 3.8x | – | – |
| xfeat | 768x1024 | 8.14 | **6.60** | 132/152 | – | 5.65 | 5.496 | 1.2x | – | – |
| xfeat-lighterglue | 768x1024 | 21.54 | **19.98** | 445/478 | – | 16.23 | no TRT path | – | – | – |
| sapiens2-seg-0.4b | 1024x768 | 119.2 | 98.2 | 1018/1180 | – | 95.0 | 291.0 | 0.34x | – | – |
| sapiens2-seg-1b | 1024x768 | 331.3 | 283.8 | 3048/3166 | – | 281.8 | 403.4 | 0.70x | – | – |
| sapiens2-normal-0.4b | 1024x768 | 151.4 | **129.9** | 1396/1498 | – | 127.0 | 280.4 | 0.46x | – | – |
| sapiens2-normal-1b | 1024x768 | 368.2 | **319.3** | 3467/3546 | – | 317.6 | 394.4 | 0.81x | – | – |
| sapiens2-pose-0.4b | 335x500 | 127.0 | 106.5 | – | – | 102.6 | 61.5 | 1.7x | – | – |
| sapiens2-pose-1b | 335x500 | 349.8 | 301.9 | – | – | 299.8 | 184.3 | 1.6x | – | – |

Bold = new floor row exported in this pass. Unbolded kernels cells are unchanged floor rows.

- **xfeat-lighterglue: no TRT path.** Whole-model export stops at the sparse keypoint selection, and the staged FP32
  CNN engine caused a new pose failure on MegaDepth pair 95 (existing `speed_compile.jsonl` note).
- **TRT start from zero** is recorded only for zipdepth. The other TRT rows in docs/data have no start fields, and
  they were not re-measured here.
- **locotrack clip input (8x480x854)** was not re-measured: kernels 17.4 / 15.5 ms vs compile 9.2 / 8.8 ms vs
  TRT 6.1 / 5.7 ms (b / s). That gap is still open.

## Exported rows (docs/data)

- `speed.jsonl` (28 rows), from `speed_export.jsonl` and `speed_export_kp2.jsonl`:
  - locotrack-s/b portable + kernels
  - zipdepth-base / -npu kernels
  - teed portable + kernels
  - uvdoc portable + kernels
  - xfeat / xfeat-lighterglue portable + kernels
  - lvface-t/s portable
  - sapiens2-normal-0.4b/1b portable + kernels
- `speed_compile.jsonl` (2 rows): locotrack-s/b compile (kgap2 re-measure).
- `speed_allowlist.json`: 6 xfeat / xfeat-lighterglue entries removed. Kernels is now faster than portable, and both
  are faster than upstream.
- `tools/speed_check.py static`: **0 violations, 0 stale entries.**

Kept (not exported), so the floor does not regress:

| rows | why |
|---|---|
| lvface kernels (today 3.40-6.66 ms) | within noise of the floor (+0.5-2 %); no lvface code change in kgap3 |
| lvface-b/l portable | same reason as lvface kernels |
| sapiens2-seg | same reason as lvface kernels |
| zipdepth portable (3.06-3.13 vs floor 2.94-3.01) | the portable path is unchanged; the floor rows are 11-28 rows with no side recorded |
| sapiens2-pose | speed_check's synthetic pose input is not the floor input (COCO 000000013291 with a GT box, `results/2026-12-02_speed_pose_kernels.md`); it gives 3x the ms |

Binaries: these rows were measured with **local, unpublished** kernel builds. They must be published at release
prep:

| build | source |
|---|---|
| `locotrack_sample@0a5bbd6a64de` | wt-kgap3/build |
| `smish@255046f9f723` | wt-teed-uvdoc-fuse/build (the dev sources) |
| `keypoint_nms@3197f5fcd2db` | wt-xfeat-kspeed/build (the dev sources) |

Without them, teed and xfeat kernels fail to load on dev (HF 404).

## Commands and files (results/kgap3/)

- `run.sh` (16 G capped unit; gpu = gpulock-low)
- `speed_export.sh` (runs: `speed_export.jsonl` KP=wt-kgap3/build/kernels; `speed_export_kp2.jsonl` KP + the two local
  build dirs; `speed_export_pose.jsonl` is a repeat without KP)
- `speed_loco.sh` -> `speed_loco_step1.jsonl` (row split only: s 61.1, b 83.6 ms) and `speed_loco_step2.jsonl` (final)
- `loco_par.sh` / `loco_parity.py` (parity)
- `loco_prof.sh` -> `profile_loco_b*.jsonl`
- zipdepth: `speed_zipdepth.jsonl`, `speed_zipdepth_graph.jsonl`, `zipdepth_graph_admit.jsonl`
- `export_rows1.jsonl`, `export_rows2.jsonl`, `export_compile.jsonl` (what went into docs/data)
- lvface graph and compile rows: `wt-kgap2/results/kgap2/speed_lvface_graph.jsonl`

The export rows carry `commit c5a6257f8+dirty` (`speed_export.jsonl`; the dirty tree is the locotrack code committed
as cf662aa5c) or `cf662aa5c` (`speed_export_kp2.jsonl`).
