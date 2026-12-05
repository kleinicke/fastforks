# Volume (nnU-Net ResEnc) kernels: nnfoundation-cnn, nninteractive, 2026-12-06

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1, code commit f6248d855 (before: 2458952d4).
Input: `fastforks.volume._api.bench_inputs` at 200x200 (randn CT volume 200^3 at 1.5 mm; promptable: centre point).
Gap at start (kernel_gaps, table_i): nnfoundation-cnn kernels 212-232 ms vs compile 169.7, nninteractive 193.5 vs 161.7.

## Profile (prof_nnfoundation_kernels.log, before)

GPU 208.5 ms of 238.9: convs ~124 ms; 26 separate fp16 residual adds + LeakyReLU (18.6 ms: nnfoundation's `_prepare` and
nninteractive's `_build` never set `_BasicBlock.fuse_residual`, only the nnU-Net runner did); `_AvgPool` of the 5 strided
blocks as 8 float32 strided passes (35 float adds + copies, ~13.6 ms); z-score stats via a 32 MB pageable DtoH copy and
CPU float64 (17 ms copy + CPU time).

## Changes (f6248d855)

1. `_nnunet_runner.fuse_blocks`: one helper installs the `vol_norm` paths (bias + InstanceNorm + act, float16 residual
   epilogue) for nnunet / totalsegmentator, nnfoundation (cnn) and nninteractive kernels.
2. `_AvgPool`, CUDA float16: one `mean` over a split channels-last view (float accumulation). pool_bench.py
   (pool_bench.log): 32ch 224^3 10.43 -> 1.94 ms, 64ch 112^3 2.60 -> 0.49 ms; differs from the float32 view sum in
   8 of 45M values (1 fp16 ulp, summation order).
3. `_nnunet.zscore_stats`: float64 mean / population std on the device in 32 MiB slices (CPU elsewhere: MPS has no
   float64); used by nnfoundation's `normalise` and nnU-Net's ZScoreNormalization.

## Results

speed_check (lib side, protocol first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; before = base.jsonl
at 2458952d4, after = after.jsonl at the working tree of f6248d855):

| model | mode | before ms | after ms | first call s | peak alloc MB |
|---|---|---|---|---|---|
| nnfoundation-cnn | kernels | 212.43 | 167.86 | 0.256 -> 0.265 | 2092 = |
| nnfoundation-cnn | portable | 250.50 | 219.36 | 0.351 -> 0.347 | 2092 = |
| nninteractive | kernels | - | 164.04 | 0.323 | 1991 |
| nninteractive | portable | - | 203.98 | 0.398 | 2018 |
| totalsegmentator-total-3mm | kernels | 35.64 | 35.23 | 0.159 = | 897 = |

A/B with prof.py (native allocator, `PYTORCH_CUDA_ALLOC_CONF=backend:native`; before = HEAD archive):

| model | mode | before ms | after ms | peak over resident MiB | output vs before | file |
|---|---|---|---|---|---|---|
| nnfoundation-cnn | kernels | 241.29 | 225.68 (residual only) | 3220.8 = | identical | ab_resfuse |
| nninteractive | kernels | 179.88 | 170.92 (residual only) | 1803.4 = | identical mask | ab_resfuse |
| totalsegmentator-total-3mm | kernels | 35.26 | 35.26 | 875.1 = | identical | ab_resfuse |
| nnfoundation-cnn | kernels | 238.96 | 167.76 (all) | 3220.8 -> 3221.7 | max 2.0e-3, mean 7.9e-7 | ab_all3 |
| nnfoundation-cnn | portable | 275.65 | 219.45 (all) | 3220.8 -> 3221.7 | max 1.2e-3, mean 1.6e-7 | ab_all3_portable |
| nninteractive | kernels | 179.77 | 164.01 (all) | 1803.4 = | identical mask | ab_all3_nni |
| nninteractive | portable | 210.64 | 203.92 (all) | 1830.1 = | identical mask | ab_all3_nni_portable |

Goldens (kernels + portable) pass: nnfoundation-cnn, nnfoundation-vit, nninteractive, totalsegmentator-total-3mm,
totalsegmentator-v3-total-3mm, totalsegmentator-v3-total-small(-3mm). Targeted tests: test_volume (+2 new GPU tests),
test_volume_post, test_nninteractive_compile, policy / contract / docs (only the 2 known contract failures).

nnfoundation-cnn kernels is now below compile (167.9 vs 169.7 ms); nninteractive 164.0 vs 161.7.
