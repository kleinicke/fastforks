# ppocr kernels: launch-bound v6-tiny, CUDA graphs and SE gates (O59), 2026-12-05

GPU RTX 5060 Ti 16 GB (sm_120), torch cu130, 1080x1920 `text_page`, kernels mode fp16. Protocol of `../ocr_v5rec/ab.py`
(first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5); peak = MiB over resident.

## Where the v6-tiny time goes (base a7ba1b0cd, `gpu_vs_wall.py`, log `gpu_vs_wall_2026-12-05.log`)

| model | det wall | det GPU | det launches | det with a manual graph | rec wall | rec GPU | rec launches |
|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 5.85 | 3.67 | 214 | 3.64 | 10.45 | 7.10 | 336 |
| ppocrv6-small | 7.51 | 6.76 | 222 | 6.71 | 23.13 | 23.19 | 668 |
| ppocrv6-medium | 17.98 | 18.07 | 231 | 17.99 | 54.83 | 55.23 | 720 |
| ppocrv5-mobile | 3.33 | 3.07 | 118 | 3.04 | 23.99 | 24.22 | 592 |
| ppocrv5-server | 24.50 | 24.61 | 203 | 24.46 | 62.98 | 63.36 | 676 |

Only v6-tiny is host-bound. Its `SmallShapeGraphs` never replay on Linux: graphs need an entry in
`_core/_measured_graphs.py` APPROVED (binary tags, checkpoint digest, receipt), and ppocr has none. Raising the pixel
limit (`ab_graph.py`, `ab_2026-12-05.jsonl`) changes nothing for that reason. Adding entries is an owner decision
(manual graph: det 5.85 -> 3.64 ms, pool ~18 MiB).

## SE gates in two launches (O59)

The v6 det/rec SE blocks (`se_steps.py`) ran mean, 1x1 relu (GEMM + bias_act), 1x1 (GEMM + bias_act), hardsigmoid
(3 ops), multiply: ~8 launches and Program steps per block (tiny det 13 blocks, rec 3). `Program.se_gates` replaces the
two 1x1 layers and the hardsigmoid by one `se_gate` step: `ocr_levels.se_fc_f16` twice (blocks over output rows,
one warp per row, fp32 sums, every step rounded to fp16 as the separate ops). New unpublished ocr_levels id 7fa8d46d2dc7
(pip CUDA 13.0). Fires on all v6 models (`se_count.py`, sizes `se_sizes.py`: C x R from 16x4 to 896x224).

A first one-block-per-image version (one launch) was 0.1-0.6 ms slower on small/medium (`ab_2026-12-05d.jsonl`: each warp
walked up to 28 rows of 896 serially); the multi-block two-launch version is faster on all three.

Command: `TAG=2026-12-05e bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(raw `../ocr_host/ab_2026-12-05e.jsonl`; before = `git archive a7ba1b0cd src`, after = working tree)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 26.34 | 23.54 | 5.87 | 3.95 | 8.83 | 7.18 | 94 / 94 | identical |
| ppocrv6-small | 43.66 | 43.17 | 6.80 | 6.71 | 23.12 | 22.96 | 181 / 181 | identical |
| ppocrv6-medium | 84.91 | 84.33 | 18.11 | 18.03 | 54.91 | 54.52 | 286 / 286 | identical |

First call 0.52 -> 0.48 s (tiny). Tiny det now 3.95 ms, near the manual-graph 3.64 ms without a graph.

Exactness: `tests/test_kernel_fuzz.py::test_ocr_se_gate` (C up to 700, R up to 180, batch 1/6) vs fp32-sum + fp16-rounded
reference, atol 4e-3 (summation order only); ppocrv6 tests + ocr fuzz tests 41 passed; recognised texts identical
(md5 above). The GPU goldens for ppocr are not available locally (`FASTFORKS_GOLDEN_PATH`), skipped.

## SE scale (O60)

`Program.se_gates` also turns each gate's `multiply` into `se_scale` (`ocr_levels.se_scale_f16`: 8 fp16 per thread,
channels-last or NCHW, one fp32 rounding = PyTorch's `x * s` bit for bit; other layouts fall back to `x * s`). New
unpublished ocr_levels id 6056d78bb9ad (pip CUDA 13.0). GPU (`det_kernels.py`, v6-small det): the 13 broadcast multiplies
~0.24 ms -> 0.133 ms.

Command: `TAG=2026-12-05f bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive c0fb50633 src`, after = working tree; raw `../ocr_host/ab_2026-12-05f.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.51 | 23.53 | 3.93 | 4.03 | 7.18 | 7.11 | 94 / 94 | identical |
| ppocrv6-small | 43.22 | 42.81 | 6.71 | 6.65 | 22.89 | 22.56 | 181 / 181 | identical |
| ppocrv6-medium | 84.28 | 83.57 | 18.03 | 17.94 | 54.53 | 53.82 | 286 / 286 | identical |

Tiny (host-bound) unchanged within noise. Exactness: `test_ocr_se_scale` (torch.equal, CL / NCHW / fallback),
ppocrv6 tests + ocr fuzz tests 44 passed, texts identical.

Next (per-step profile `det_stem.py`, logs in the next section): the stem concat of the strided SAME max-pool view
and the conv branch runs PyTorch's generic cat (v6-small 0.81 ms, medium 0.73); the neck concat of 4 nearest-upsampled
maps 0.35 / 0.38 ms plus 0.16 / 0.29 ms upsample copies.

## NHWC concat (O61)

`Program.nhwc_concats` (channels-last fp16 CUDA only) turns each 2-input channel `concat` whose first input is a
once-used `combine` into one `cat_nhwc` step; once-used nearest upsamples by a power-of-two integer scale inside the
combine are folded into the gather as shifts. `ocr_levels.cat_nhwc_f16`: up to 4 sources (strided views allowed, e.g.
the stem's SAME max-pool crop), 8 fp16 per thread, pure copy (bit-equal); other shapes fall back to
`repeat_interleave` + `torch.cat`. New unpublished ocr_levels id d3e069c33d27 (pip CUDA 13.0). GPU (`det_kernels.py`,
v6-small det): stem + neck concats and their upsample copies ~1.5 ms -> 0.317 ms (2 launches); det kernels 5.74 ms total.

Command: `TAG=2026-12-05g bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive b95116b4f src`, after = working tree; raw `../ocr_host/ab_2026-12-05g.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.56 | 23.41 | 4.05 | 3.95 | 7.10 | 7.12 | 94 / 94 | identical |
| ppocrv6-small | 42.82 | 41.84 | 6.64 | 5.82 | 22.60 | 22.44 | 181 / 181 | identical |
| ppocrv6-medium | 83.57 | 83.09 | 17.95 | 17.60 | 53.87 | 53.84 | 286 / 286 | identical |

Exactness: `test_ocr_cat_nhwc` (torch.equal vs cat of F.interpolate nearest; 1-4 sources, shifts 0-3, cropped views,
a C % 8 != 0 fallback, channels-last out), ppocrv6 tests + ocr fuzz tests 47 passed, texts identical.

## Residual adds folded (O62)

`Program.residual_adds` folds each 2-input `add` into its once-used `se_scale` (RSE blocks: `x * s + r`) or its once-used
power-of-two `nearest_interp` (FPN top-down path: `add_up`, the low-resolution map read at `(y >> k, x >> k)`).
`ocr_levels.se_scale_f16` gained an optional gate and an optional (upsampled) channels-last residual; every step rounded
to fp16 as PyTorch's separate ops (bit-equal). New unpublished ocr_levels id 410064f07a0a (pip CUDA 13.0). Fires on det
(`step_count.py`): tiny/small 8 se_scale+r + 3 add_up, medium 3 add_up. Medium FPN (`det_stem.py`): nearest 0.303 + add
0.512 ms -> add_up 0.405 ms at 272x480.

Command: `TAG=2026-12-05h bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive e3000c94c src`, after = working tree; raw `../ocr_host/ab_2026-12-05h.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.34 | 23.17 | 3.85 | 3.78 | 7.07 | 7.08 | 94 / 94 | identical |
| ppocrv6-small | 41.89 | 41.46 | 5.82 | 5.46 | 22.43 | 22.46 | 181 / 181 | identical |
| ppocrv6-medium | 83.14 | 82.77 | 17.59 | 17.16 | 54.03 | 53.86 | 286 / 286 | identical |

Exactness: `test_ocr_se_scale` extended (residual, residual at 1/2^k resolution vs F.interpolate nearest + add,
torch.equal), ppocrv6 tests + ocr fuzz tests 47 passed, texts identical.

## NHWC depthwise (O63)

`fvm_depthwise` steps with stride 1 and a 5/7/9 kernel run on `ocr_levels.dw_nhwc{5,7,9}_f16`: one thread = 2 channels
(half2) x 8 consecutive outputs of a row, each input row segment loaded once for the 8 outputs (fvm_conv's `dwconv_tw`
reloads per output pair), fp32 sums from the bias in the same tap order (bit-equal); other shapes stay on fvm_conv.
New unpublished ocr_levels id 2fb88520411c (pip CUDA 13.0). Microbench (`dw_bench.py`, GPU ms, all `torch.equal`):

| shape | fvm_conv | ocr_levels |
|---|---|---|
| C256 272x480 k9 | 1.772 | 1.391 |
| C256 136x240 k9 | 0.439 | 0.329 |
| C64 272x480 k9 | 0.448 | 0.307 |
| C96 272x480 k7 | 0.440 | 0.271 |
| C96 136x240 k7 relu | 0.116 | 0.071 |
| C48 37x33 k5 | 0.027 | 0.029 |
| C24 11x9 k9 relu | 0.035 | 0.029 |

Command: `TAG=2026-12-05i bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive 43b9b12c2 src`, after = working tree; raw `../ocr_host/ab_2026-12-05i.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.26 | 23.20 | 3.81 | 3.74 | 7.12 | 7.10 | 94 / 94 | identical |
| ppocrv6-small | 41.42 | 41.20 | 5.46 | 5.21 | 22.43 | 22.44 | 181 / 181 | identical |
| ppocrv6-medium | 82.63 | 82.14 | 17.16 | 16.40 | 53.80 | 53.83 | 286 / 286 | identical |

Exactness: `test_ocr_depthwise_nhwc` (torch.equal vs fvm_conv `dwconv`, K 5/7/9, relu, no bias, padding 0 / K//2,
odd sizes; plus F.conv2d fp32 tolerance and the unsupported-C fallback), ppocrv6 tests + ocr fuzz tests 50 passed.

## Stem max pool folded into the concat (O64)

`Program.nhwc_concats` also folds a once-used 2 x 2 stride-1 SAME `fvm_maxpool` source (the PP-HGNetV2 stem) into
`cat_nhwc` as shift -1: the kernel takes the 2 x 2 window max on the fly (fvm_conv's tap order, `__hmax2` from -inf,
out-of-range taps skipped: bit-equal), so the pool output is never written. New unpublished ocr_levels id 719c4568ed78
(pip CUDA 13.0). v6-medium det stem before: fvm_maxpool 0.370 + cat 0.743 ms (`det_stem.py`).

Command: `TAG=2026-12-05j bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive a2424769d src`, after = working tree; raw `../ocr_host/ab_2026-12-05j.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.09 | 23.17 | 3.73 | 3.73 | 7.12 | 7.13 | 94 / 94 | identical |
| ppocrv6-small | 41.21 | 40.76 | 5.22 | 5.08 | 22.45 | 22.10 | 181 / 181 | identical |
| ppocrv6-medium | 82.19 | 81.28 | 16.40 | 16.07 | 54.08 | 53.44 | 286 / 286 | identical |

Exactness: `test_ocr_cat_nhwc` extended (shift -1 vs `F.max_pool2d` of the -inf right/bottom padded map, torch.equal),
ppocrv6 tests + ocr fuzz tests 50 passed, texts identical.

## Stem convs on conv_small (O65)

New `ocr_levels.conv_small_f16`: a direct channels-last convolution for few channels (Co % 4 == 0, Co R S Ci <= 4096,
`Co % 8` or `Ci % 8` so not fvm_conv's), one thread = one pixel x 4 output channels, the weight staged in shared memory
as fp32 [R, S, Ci, Co], fp32 sums from the bias, act none / relu / exact gelu, 32-bit indices, the 3x3x3 / 2x2x12 /
2x2x24 stems fully unrolled with 8-byte input loads. It replaces cuDNN's generic kernels + `F.pad` (SAME) + the separate
relu of the PP-HGNetV2 stems. `Program.fvm_convs` also folds an inference `batch_norm_` into the conv before it (new
bias buffer), so the tiny recogniser stem (conv 3 -> 24, batch norm, gelu) is one launch. New unpublished ocr_levels id
09ad88b79170 (pip CUDA 13.0).

Step times (`det_stem.py`, ms, before -> after): v6-small det stem 3 -> 24 s2 + relu 0.364 -> 0.227, 24 -> 12 2x2 SAME
+ relu 0.388 -> 0.278, 12 -> 24 + relu 0.387 -> 0.280; v6-medium det 3 -> 64 + relu 0.966 -> 0.511; v6-tiny rec stem
(6 x 3 x 48 x 960) conv + bn + gelu 0.107 -> 0.069. A first version (64-bit index math, scalar loads) was slower than
cuDNN on the recogniser batches (rec v6-tiny +0.3 ms, ab_2026-12-05k.jsonl); balancing the grid helped the rec stems a
little, a one-wave grid cap made the large det stems slower (rejected).

Command: `TAG=2026-12-05l bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive 6f9b51b0e src`, after = working tree; raw `../ocr_host/ab_2026-12-05l.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.19 | 23.09 | 3.72 | 3.65 | 7.12 | 7.09 | 94 / 96 | identical |
| ppocrv6-small | 40.74 | 40.50 | 5.08 | 4.83 | 22.02 | 22.10 | 181 / 181 | identical |
| ppocrv6-medium | 81.13 | 80.67 | 16.06 | 15.62 | 53.47 | 53.23 | 286 / 286 | identical |

Exactness: new `test_ocr_conv_small` (fp32 F.conv2d reference, stride 1/2, pads, far side by bounds, act 0/1/5) and
`test_fvm_convs_fold_batch_norm_and_gelu`; ppocrv6 tests + ocr fuzz tests 54 passed, texts identical.

## IntraCL convs merged, neck batch norms folded (O66)

Pure graph rewrites, no new kernel. `Program.fvm_convs` now first merges centred stride-1 biased convs of one input
whose outputs are only summed (PP-OCRv6-medium's detector neck IntraCL blocks: k x k + k x 1 + 1 x k, then two adds,
k = 7 / 5 / 3, 4 blocks x 3 groups) into one k x k conv (zero-padded weights summed in fp32, biases summed), then folds
the inference batch norm after a 1x1 `pointwise_act` (act none) into its bias, and the following relu into the
`fvm_pointwise` epilogue. det v6-medium profile (`det_stem.py ppocrv6-medium@1 1000`, sum of step GPU times) 20.56 ->
18.18 ms: fvm_conv 43 -> 19 steps (4.82 -> 3.37 ms), add 32 -> 8 (0.83 -> 0.26 ms), batch_norm_ / relu 8 -> 0 steps.
v6-tiny / v6-small have no such blocks (unchanged).

Command: `TAG=2026-12-05m bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = `git archive 41ed0d68e src`, after = working tree; raw `../ocr_host/ab_2026-12-05m.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.14 | 23.31 | 3.72 | 3.72 | 7.08 | 7.09 | 96 / 96 | identical |
| ppocrv6-small | 40.48 | 40.48 | 4.81 | 4.82 | 22.09 | 22.08 | 181 / 181 | identical |
| ppocrv6-medium | 80.44 | 80.06 | 15.60 | 14.76 | 53.41 | 53.36 | 286 / 286 | identical |

(tiny full +0.17 ms is noise: same program, det and rec unchanged.) Exactness: new
`test_fvm_convs_merge_parallel_convs` (5x5 + 5x1 + 1x5 group, two adds -> one fvm_conv, close to the unmerged
reference); ppocrv6 tests + ocr fuzz tests 74 passed, texts identical. GPU RTX 5060 Ti, 2026-12-05.

## DB head in one kernel (O67)

New `ocr_levels.db_head_f16` (unpublished ocr_levels id d9b3d8955aa0): the DB head tail of the v6 detectors,
conv transpose 2x2/2 (C -> C, bias, relu) -> conv transpose 2x2/2 (C -> 1) + bias -> sigmoid, in one launch; the
2x middle map (C x 2H x 2W fp16) is never stored. One warp = 16 input pixels; both stages on tensor cores (mma
m16n8k16, fp32 sums), the first stage's accumulator tile (+ bias, relu, rounded to fp16 as when stored) is the A
operand of the second; weights staged once per block (grid capped at 144 blocks: 72 / 288 / 1152 measured, 144 or
72 best). `Program._db_heads` matches fvm_convt (2x2, relu) -> conv2d_transpose (C,1,2,2) -> add (1 value) ->
sigmoid, each output used once (C 16 / 24 / 32 / 64, else the unfused ops). A first CUDA-core version (one thread
= one pixel x one tap) was compute bound on v6-medium (0.575 ms); the mma version replaced it.

Step GPU time (`det_stem.py REF 400`, 1080x1920 text_page, sum of the replaced steps before):

| model | before (fvm_convt + convt + add + sigmoid) | CUDA-core db_head | mma db_head |
|---|---|---|---|
| ppocrv6-tiny | ~0.33 ms | 0.079 | 0.064 |
| ppocrv6-small | ~0.46 ms | 0.115 | 0.076 |
| ppocrv6-medium | ~0.96 ms | 0.575 | 0.170 |

Command: `TAG=2026-12-05n bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = commit 781bd5174, after = working tree; raw `../ocr_host/ab_2026-12-05n.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 23.19 | 22.98 | 3.71 | 3.50 | 7.08 | 7.10 | 96 / 96 | identical |
| ppocrv6-small | 40.57 | 40.20 | 4.83 | 4.51 | 22.08 | 22.11 | 181 / 181 | identical |
| ppocrv6-medium | 79.99 | 79.24 | 14.75 | 14.05 | 53.58 | 53.34 | 286 / 286 | identical |

Exactness: new `test_ocr_db_head` (C 16 / 24 / 32 / 64 vs an fp32 conv_transpose reference with the middle map
rounded to fp16, atol 2e-3; None for unsupported C); ppocrv6 tests + ocr fuzz tests 77 passed, texts identical.
GPU RTX 5060 Ti, 2026-12-05.

## v5-mobile DB head on db_head (O68)

`_FvmDBHead` without the local refinement (ppocrv5-mobile, C 24) now calls `ocr_levels.db_head` for conv2 (+ folded
batch norm, relu) -> conv3 + sigmoid instead of the conv2 GEMM, the block-diagonal conv3 addmm and the shuffled
sigmoid (falls back to them when unsupported). The server head (local 3x3 refinement) is unchanged.

Command: `TAG=2026-12-05o bash results/kgap_trt/ocr_host/ab_host.sh ppocrv5-mobile@1` (before = commit 5312265d3;
raw `../ocr_host/ab_2026-12-05o.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv5-mobile | 41.12 | 40.93 | 3.14 | 3.00 | 23.93 | 24.05 | 186 / 186 | identical |

Exactness: `test_fvm_mobile_neck_and_head_keep_the_output` (now through db_head) + ppocrv5 + ocr fuzz tests 63
passed. GPU RTX 5060 Ti, 2026-12-05.

## Depthwise: two / three output rows per thread (O69)

`ocr_levels.dw_nhwc{5,7,9}_f16` now computes R output rows x 8 columns x 2 channels per thread (R 3 for 5x5, 2 for
7x7 / 9x9; `__launch_bounds__(128, 4)`, 128 registers, no spills): each loaded input row segment feeds all R rows, taps
still summed in row-major order per output (input rows ascending), so still bit-equal to fvm_conv's `dwconv`. Variant
sweep on C256 272x480 k9 (GPU ms): 1 row 1.375, 2 rows 0.914 (0.970 without the 4-block register cap), 3 rows 1.058,
4 rows x 4 columns 1.286; 5x5: 3 rows 0.073 vs 2 rows 0.081 / 0.092 (C64 272x480). A 3x3 variant (4 rows) was no faster
than fvm_conv's dwconv on the tiny/small 3x3 shapes (0.029 vs 0.028 ms at C64 68x120, equal at C96 272x480; only
C256 136x240 0.041 vs 0.074) and was dropped. New unpublished ocr_levels id 7e951f78f814.

`dw_bench.py` (GPU ms, all `torch.equal` with fvm_conv):

| shape | fvm_conv | 1 row (O63) | R rows (O69) |
|---|---|---|---|
| C256 272x480 k9 | 1.774 | 1.375 | 0.921 |
| C256 136x240 k9 | 0.436 | 0.329 | 0.215 |
| C64 272x480 k9 | 0.448 | 0.307 | 0.210 |
| C96 272x480 k7 | 0.434 | 0.268 | 0.213 |
| C96 136x240 k7 relu | 0.116 | 0.071 | 0.054 |
| C64 272x480 k5 | 0.163 | 0.112 | 0.073 |
| C96 136x240 k5 | 0.065 | 0.046 | 0.037 |
| C48 37x33 k5 | 0.027 | 0.029 | 0.029 |

Command: `TAG=2026-12-05p bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = commit 54f9f4a0c; raw `../ocr_host/ab_2026-12-05p.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 22.97 | 22.90 | 3.47 | 3.55 | 7.05 | 7.09 | 96 / 96 | identical |
| ppocrv6-small | 40.29 | 40.16 | 4.52 | 4.45 | 22.11 | 22.11 | 181 / 181 | identical |
| ppocrv6-medium | 79.22 | 78.44 | 14.04 | 13.31 | 53.58 | 53.28 | 286 / 286 | identical |

(tiny det +0.08 ms is noise: its 5x5 steps got faster in the step profile, 0.151 -> 0.108 ms at C64 272x480, its
3x3 steps are unchanged on fvm_conv.) Exactness: `test_ocr_depthwise_nhwc` (torch.equal, odd sizes) + ppocrv6 + ocr
fuzz tests 77 passed. GPU RTX 5060 Ti, 2026-12-05.

## Stem concat: the conv writes into the concat buffer (O70)

The PP-HGNetV2 stem concatenates a 2 x 2 SAME max pool (folded into `cat_nhwc`, shift -1) with a conv output, and the
cat copied that conv output a second time (v6-medium det: 0.74 ms for the cat, 134 MB written at 1088x1920). Now
`Program.nhwc_concats` moves the cat of the other sources before the conv, with the conv's channels left free
(`ocr_levels.cat_nhwc(..., extra)`, kernel `cat_nhwc_f16` gets an output pixel stride `ldo`), and the conv runs as
`fvm_conv_into` (fvm_conv's `conv_fused_into` writes a channel slice). Applies where the last source is a once-used
`fvm_conv` that is not fvm_conv's direct 8-channel stem kernel: v6-medium det + rec, v6-small rec (tiny det's 8->16
conv and small det's conv_small are left as they were). New unpublished ocr_levels id ae9083df7a29.

Command: `TAG=2026-12-05q bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = commit c9433704d; raw `../ocr_host/ab_2026-12-05q.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 22.99 | 22.95 | 3.50 | 3.49 | 7.06 | 7.07 | 96 / 96 | identical |
| ppocrv6-small | 40.21 | 39.88 | 4.45 | 4.45 | 22.11 | 21.80 | 181 / 181 | identical |
| ppocrv6-medium | 78.56 | 77.63 | 13.31 | 12.93 | 53.54 | 52.83 | 286 / 254 | identical |

Exactness: `test_stem_concat_conv_writes_in_place` (torch.equal with the copy), `test_ocr_cat_nhwc` with extra
channels; ppocrv5/v6 + ocr fuzz tests 99 passed. GPU RTX 5060 Ti, 2026-12-05.

## conv_small: up to 32 output channels per thread (O71)

`conv_small_f16` ran one thread per pixel x 4 output channels, so the 3 -> 64 stem reloaded each input pixel in 16
threads. Now the unrolled stems take `vec` channels per thread (3x3x3: 32 / 24 / 16 / 8, 2x2x12: 24 / 8, 2x2x24:
12 / 8, the largest that divides Co; others 4), channel groups interleaved (group g + j * Co / vec) so a warp's
shared-memory weight reads and 8-byte stores stay contiguous (a contiguous block per thread was slower: 64 ch 0.64 ms,
bank conflicts). Same fp32 sum order per channel: bit-equal (`cs_bench.py cmp`, all 7 shapes). New unpublished
ocr_levels id 105dd2b07a4b.

`cs_bench.py` (GPU ms, median of 3 x 20):

| shape | vec 4 (before) | after (vec) |
|---|---|---|
| 1x3x1088x1920 -> 64 s2 (v6-medium det) | 0.463 | 0.303 (32) |
| 1x3x1088x1920 -> 24 s2 (v6-small det) | 0.185 | 0.114 (24) |
| 1x3x1088x1920 -> 16 s2 (v6-tiny det) | 0.118 | 0.073 (16) |
| 1x24x544x960 -> 12 2x2 (v6-small det) | 0.243 | 0.157 (12) |
| 1x12x544x960 -> 24 2x2 (v6-small det) | 0.244 | 0.147 (24) |
| 6x3x48x960 -> 48 s2 (v6-small rec) | 0.057 | 0.031 (24) |
| 6x3x48x960 -> 24 s2 gelu (v6-tiny rec) | 0.033 | 0.022 (24) |

Command: `TAG=2026-12-05r bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`
(before = commit b25bbc07c; raw `../ocr_host/ab_2026-12-05r.jsonl`)

| model | full before | full after | det before | det after | rec before | rec after | peak before/after | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 22.98 | 22.88 | 3.48 | 3.49 | 7.05 | 7.00 | 96 / 96 | identical |
| ppocrv6-small | 39.84 | 39.41 | 4.45 | 4.22 | 21.80 | 21.62 | 181 / 181 | identical |
| ppocrv6-medium | 77.51 | 77.20 | 12.93 | 12.76 | 53.10 | 52.69 | 254 / 254 | identical |

Exactness: `test_ocr_conv_small` (now also Co 48 / 16 / 8) 40 seeds passed; ppocrv5/v6 + ocr fuzz tests 99 passed.
GPU RTX 5060 Ti, 2026-12-05.

## O72 fused CTC tail (2026-12-05)

The recogniser ended with `add` (classifier bias) -> `softmax` over 6906 / 18710 classes -> `max(-1)` in the host
decode: three passes over [B, T, C] fp16 plus two stored maps. `ocr_levels.softmax_best(x, bias)` does bias add (the
fp16 rounding of PyTorch's half add), max, exp-sum and the first index whose fp16 probability equals the maximum one
in one launch per row; `Program.logits_head` drops the trailing `add` + `softmax` of the ppocrv6 program, ppocrv5's
`CTCHead.logits` drops its softmax (Kernels only; Portable unchanged). New unpublished ocr_levels id 6f3a0294ae75.

`sb_bench.py` (GPU ms, median of 3 x 20; real logits of the text_page rec batches via `logits_head`):

| input | add + softmax + max (before) | softmax_best (after) | exactness |
|---|---|---|---|
| random 6x337x18385 (+-bias) | 0.595 | 0.192 | bit-equal |
| v6-medium batches 6x334..347x18710 | 1.00-1.04 | 0.247-0.253 | bit-equal |
| v6-small batches | 1.00-1.05 | 0.245-0.254 | bit-equal |
| v6-tiny batches 6x357..391x6906 | 0.39-0.43 | 0.080-0.089 | bit-equal |
| v6-tiny batch 4x400 | 0.292 | 0.061 | k equal, one p 1 fp16 ulp off (sum order) |

Command: `TAG=2026-12-05s bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1
ppocrv5-mobile@1 ppocrv5-server@1` (before = commit 8f4b142de; raw `../ocr_host/ab_2026-12-05s.jsonl`)

| model | full before | full after | det | rec before | rec after | peak before/after MiB | first call s | texts |
|---|---|---|---|---|---|---|---|---|
| ppocrv6-tiny | 22.96 | 21.85 | 3.50 / 3.47 | 7.01 | 6.32 | 96 / 94 | 0.44 / 0.40 | identical |
| ppocrv6-small | 39.38 | 36.41 | 4.21 / 4.22 | 21.54 | 18.54 | 181 / 126 | 0.25 / 0.24 | identical |
| ppocrv6-medium | 77.12 | 74.17 | 12.76 / 12.77 | 52.90 | 49.84 | 254 / 254 | 0.27 / 0.25 | identical |
| ppocrv5-mobile | 40.95 | 39.59 | 3.00 / 3.01 | 23.90 | 22.66 | 186 / 186 | 0.36 / 0.35 | identical |
| ppocrv5-server | 100.64 | 99.19 | 24.56 / 24.57 | 62.98 | 61.52 | 376 / 376 | 0.21 / 0.20 | identical |

v6-small and v6-medium full calls are now below the TRT pipeline estimate (38 / 83 ms); tiny 21.85 vs 20.
Exactness: new `test_ocr_softmax_best` (ties, unaligned rows, +-bias; k equal, p within 1e-3 rel); ppocrv5/v6 tests
incl. slow goldens + ocr fuzz 158 passed; policy/contract/docs: only the 2 known mlx contract failures.
GPU RTX 5060 Ti, 2026-12-05.

### O72b rejected: softmax_best with the row in registers

Each thread kept its <= 10 uint4 of `x + b` in registers (one global read instead of three). `sb_bench.py` (GPU ms):
v6-medium batches 0.247-0.253 -> 0.233-0.242, but v6-tiny 0.080-0.089 -> 0.091-0.100 (lower occupancy; the re-reads
hit L1/L2). Net ~0, reverted (build 8b1c0a6363d2 deleted). 2026-12-05, RTX 5060 Ti.

## O73 recogniser lines straight to float16 (2026-12-05)

`ocr_levels.rec_lines` writes the recogniser batch as float16 (`rec_lines_f16`, NCHW, PP-OCRv5 Kernels) or float16
channels-last (`rec_lines_nhwc_f16`, the PP-OCRv6 Kernels recogniser's layout); `__float2half_rn` of the same float32
value = `.to(torch.float16)`, so the batch is bit-equal (test_ocr_rec_lines checks both layouts). This drops the
per-batch cast and channels-last copy passes and the float32 batch. New unpublished ocr_levels id 33af2bc16949
(pip CUDA 13.0 toolchain), base commit 0bbc194fe, RTX 5060 Ti 16 GB, fp16 kernels, 1 image, 22 lines.

Command: `TAG=2026-12-05t bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1
ppocrv5-mobile@1 ppocrv5-server@1` (protocol of ab_host.sh: first call, 3 warm-ups, peak reset, median of 3 x 5).

| model | full ms | rec ms | peak MiB | texts |
|---|---|---|---|---|
| v6-tiny | 21.74 -> 21.90 | 6.27 -> 6.19 | 94 = | equal |
| v6-small | 36.47 -> 36.27 | 18.51 -> 18.41 | 126 = | equal |
| v6-medium | 74.25 -> 74.27 | 50.11 -> 49.79 | 254 = | equal |
| v5-mobile | 39.66 -> 39.64 | 22.53 -> 22.64 | 186 -> 177 | equal |
| v5-server | 99.13 -> 99.25 | 61.53 -> 61.50 | 376 -> 366 | equal |

Full-call times are flat within noise; v6 rec -0.1 to -0.3 ms, v5 peak -9 / -10 MiB (the float32 batch). Kept
(no cost). Raw: results/kgap_trt/ocr_host/ab_2026-12-05t.jsonl.

## O74 recogniser neck: batch norm and hardswish into the convolutions (2026-12-05)

The PP-OCRv6 recogniser neck ran `unsqueeze -> depthwise_conv2d 1x5 -> squeeze -> batch_norm -> hardswish ->
unsqueeze -> conv2d 1x1 -> squeeze -> batch_norm -> hardswish`, with the conv weights made at run time
(`assign -> unsqueeze` of a parameter): no pass reached them (cuDNN grouped conv, PyTorch BN + hardswish). General
`net.Program` changes (all v6 programs): `assign` / `unsqueeze` of constants fold at load; `_sink_squeezes` moves a
squeeze of a convolution output's H / W axis after its per-channel consumers (batch norm, hardswish); the batch-norm
fold also takes depthwise and bias-less pointwise convolutions; hardswish rides the fvm epilogue (code 4). The neck
is now `fvm_depthwise` + `fvm_pointwise`, hardswish in both epilogues. Base fed4dacca, RTX 5060 Ti, fp16 kernels.

Command: `TAG=2026-12-05u bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1`

| model | full ms | det ms | rec ms | peak MiB | texts |
|---|---|---|---|---|---|
| v6-tiny | 21.61 -> 21.40 | 3.50 -> 3.45 | 6.22 -> 5.56 | 94 = | equal |
| v6-small | 36.35 -> 36.26 | 4.22 -> 4.21 | 18.41 -> 18.34 | 126 = | equal |
| v6-medium | 74.16 -> 74.17 | 12.77 = | 49.90 -> 49.76 | 254 = | equal |

v6-tiny rec GPU (rec_kernels.py, 4 batches): 5.50 -> 5.25 ms, 240 -> 200 launches. Goldens (--slow v5/v6) pass.
Raw: results/kgap_trt/ocr_host/ab_2026-12-05u.jsonl.

## O75 detector pages straight to channels-last float16 (2026-12-05)

The v6 detector profile (det_kernels.py, kernels fp16, text_page 1080x1920 -> 1088x1920; tiny GPU 2.71 ms in 126
launches, small 4.15 ms) showed a `direct_copy` of the page (0.072 ms): `Program.forward`'s channels-last copy of the
NCHW fp16 page from `ocr_levels.det_page`. `det_page` gains `channels_last` (kernel `det_page_nhwc_f16`, same bits;
ocr_levels build 4907aef5d90a, toolkit 13.0); the v6 Kernels runner and the v5-mobile fp16 runner (`_ConvBNCL` stem)
take pages in that layout, so the NCHW page and its copy are gone. Base b2f9db847, RTX 5060 Ti, fp16 kernels.

Command: `TAG=2026-12-05v bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv6-small@1 ppocrv6-medium@1 ppocrv5-mobile@1`

| model | full ms | peak MiB | texts |
|---|---|---|---|
| v6-tiny | 21.50 -> 21.41 | 94 -> 82 | equal |
| v6-small | 36.25 -> 36.37 | 126 -> 114 | equal |
| v6-medium | 74.16 -> 74.08 | 254 -> 242 | equal |
| v5-mobile | 39.50 -> 39.45 | 177 = | equal |

Speed within noise (the host-bound full call hides the 0.07 ms copy; ab.py's det_ms runs the generic float32 page, so
it does not see the change); peak -12 MiB on every v6 size. Fuzz (det_page NHWC = NCHW bits) and goldens pass.
Raw: results/kgap_trt/ocr_host/ab_2026-12-05v.jsonl.
