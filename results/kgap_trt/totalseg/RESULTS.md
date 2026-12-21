# totalsegmentator-total (1.5 mm): decoder transposed convs (2026-12-06)

GPU RTX 5060 Ti 16 GB, torch 2.14.1+cu130, the example CT. Code commit 75c067829 (before = 4ac21551b).
Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5.

## Profile (kernels, before: 1431.2 ms, `prof_kernels.log`, `op_prof.log`)

- Main 3x3x3 convs run at ~41 TFLOP/s (32->32 at 128^3 226 ms, 64->32 222 ms, the 64^3 convs ~200 ms).
- InstanceNorm: in_apply_h 115.6 ms + in_stats_h 66.8 ms (880 calls each).
- Transposed convs (kernel = stride 2): cuDNN dgrad 60 + 29 ms, bias add_ 30 + 7 ms, then the concat copy_ into the skip
  buffer 59 ms. **This step.**
- Seg-head 1x1 convs (27/25/19/24 classes at 128^3) ~52 ms + bias add 10 ms; vol_accum_h 37 ms; argmax ~6-20 ms.

## Change

`_nnunet._upsample`: on CUDA fp16 inference, a ConvTranspose3d with kernel = stride (no overlapping taps) becomes a 1x1
conv to taps*cout channels (cuDNN), and one `torch.add(taps, bias, out=<strided view>)` scatters the taps into place,
directly into the concat slice when there is one. Below 2^21 input elements the cuDNN transpose stays (it is as fast
at 8^3 x 320). Probe (`up_probe.py`/`.log`, into a concat slice, ms):

| case | cuDNN | taps |
|---|---|---|
| 64^3 64->32 | 2.959 | 1.354 |
| 32^3 128->64 | 1.081 | 0.383 |
| 2x48^3 | 2.503 | 1.143 |
| (1,2,2) stride | 0.349 | 0.235 |
| 8^3 320->256 | 0.072 | 0.082 |
| 16^3 256->128 | 0.130 | 0.132 |

Bit-identical to the cuDNN transpose on all six shapes.

Rejected: the same taps as a cuBLAS GEMM (`up_probe2`, `ab_up_gemm*`): equal speed (totalseg 1430.6 -> 1338.5 ms) but
+32 MiB peak (the cuBLAS workspace in these cuDNN-only networks: 894 -> 926 MB over resident), so the 1x1 conv is used.

## A/B (before = HEAD archive, after = working tree; `ab_up*.jsonl`, outputs identical, max diff 0)

| model | mode | before ms | after ms | first call s | peak over resident MB |
|---|---|---|---|---|---|
| totalsegmentator-total | kernels | 1429.3 | 1340.1 | 1.552 -> 1.457 | 894 = |
| nninteractive | kernels | 164.0 | 156.2 | | 1803.4 = |
| totalsegmentator-total-3mm | kernels | 35.29 | 33.59 | | 875.1 = |
| totalsegmentator-total | portable | 2044.4 | 1972.0 | 2.275 -> 2.191 | 1550.6 = |
| nninteractive | portable | 203.9 | 196.0 | | 1830.1 = |

## speed_check after (`after_sc.jsonl`; the last docs/data/speed.jsonl rows as before)

| model | mode | before ms (date) | after ms | first call s | peak alloc / reserved MB | compile / TRT ms |
|---|---|---|---|---|---|---|
| totalsegmentator-total | kernels | 1429.2 (11-25) | 1341.5 | 1.550 -> 1.455 | 1194 -> 1182 / 1302 | 1503.5 / 1582.2 |
| totalsegmentator-total | portable | 2052.7 (11-25) | 1804.8 | 2.286 -> 1.974 | 1851 -> 1840 / 1924 | |
| nninteractive | kernels | 193.5 (11-19) | 156.2 | 0.328 -> 0.313 | 2423 -> 1991 / 2352 | 161.7 / 261.6 |
| nninteractive | portable | 204.4 (11-20) | 196.0 | 0.293 -> 0.385 | 2145 -> 2018 / 2352 | |

Kernels now beat compile and TRT on both. (The speed_check before rows are older; changes since then are in them too.)

Tests: goldens of totalsegmentator / nninteractive / nnfoundation / nnunet families (24) pass; tests/test_volume.py
(+ new test_cuda_tap_upsample_matches_transposed_conv), test_volume_post, test_nninteractive_compile pass;
policy/contract/docs: only failures unrelated to volume (2 known contract failures; test_flipped_sam_box_raises and
test_fork_warning_once fail with AttributeError in promptable_segmentation / _core stubs).

# Step 2: segmentation head fused into the window accumulation (2026-12-06)

Code commit 1e3ba8217 (merged as 29d3449aa; before = e63bed4fc). vol_norm build e93b43fce2f2 (local only, pip CUDA 13.0;
published a4dcb5f2cf0e unchanged).

## Profile after step 1 (`op_prof_step1.log`, 1340 ms)

3x3x3 convs still dominate (cuDNN ~41 TFLOP/s); in_apply_h 115.6 + in_stats_h 66.8 ms; tap scatter add 38 ms;
copy_ [1,32,128^3] 30 ms; the four seg heads (1x1 conv 32 -> 19..27 classes at 128^3) ~24 ms + cuDNN padding 22.6 ms
+ bias add + vol_accum_h 37 ms; argmax ~20 ms. **This step: the head.**

## Change

New kernel `vol_head_accum_h` (vol_norm.cu): one block per (z, y) row, 128 voxels per chunk; each thread reads its
voxel's 32 fp16 features (4 x uint4), computes every class as an fp32 dot (weights in shared memory), rounds like cuDNN
(fp32 sum -> fp16, + fp16 bias -> fp16), multiplies by the fp16 Gaussian and stages the scores in shared memory; a
coalesced pass then adds them into the channels-last fp16 sums. No logits tensor, no bias pass, no cuDNN padding copy.
`_nnunet._sweep` routes a single-net, mirror-free, channels-last kernels run with a supported head through the
tiled-head path with the whole window as one tile; `_merge_head_tile` uses the fused kernel when `head_supported`
(32 inputs, <= 40 classes, 1x1x1, bias).

Probe (`head_probe.py`/`.log`, ms per window; about 4.7e-5 of the scores differ by one fp16 ulp, fp32 sum order):

| window | classes | cuDNN head + accumulate | fused |
|---|---|---|---|
| 128^3 | 27 | 3.086 | 1.108 |
| 128^3 | 19 | 2.364 | 0.841 |
| 112^2 x 128 | 40 | 2.274 | 1.420 |
| 112^2 x 128 | 64 | 3.478 | 3.775 |
| 112^2 x 128 | 118 | 6.287 | 9.577 |

Ungated (`ab_head_ungated*`): totalseg 1338.0 -> 1277.5 but totalseg-3mm (118 classes) 33.57 -> 36.88, so the fused
head is gated to <= 40 classes (large class counts are compute bound without tensor cores; open idea: an MMA version).

## A/B (before = HEAD archive, after = working tree; `ab_head*.jsonl`, labels identical, max diff 0)

| model | before ms | after ms | first call s | peak over resident MB |
|---|---|---|---|---|
| totalsegmentator-total | 1339.9 | 1280.0 | 1.457 -> 1.347 | 894 = |
| totalsegmentator-v3-total | 1336.8 | 1280.5 | 1.452 -> 1.346 | 894 = |
| totalsegmentator-total-3mm | 33.59 | 33.58 | 0.157 -> 0.158 | 875.1 = |

## speed_check after (`after_head_sc.jsonl`)

| model | mode | before ms (`after_sc.jsonl`) | after ms | first call s | peak alloc / reserved MB | compile / TRT ms |
|---|---|---|---|---|---|---|
| totalsegmentator-total | kernels | 1341.5 | 1282.1 | 1.455 -> 1.35 | 1182 / 1304 | 1503.5 / 1582.2 |

Tests: new test_fused_head_accumulation_matches_head_then_accumulate (19 and 32 classes, rows longer than one chunk,
strided window) and tests/test_volume.py pass; goldens of totalsegmentator / nninteractive / nnfoundation pass (two
chunks); policy/contract/docs: only the known unrelated failures.

# Step 3: nnU-Net 3x3x3 convs on cudnn_hacc (fp16 accumulation, tuned plans) (2026-12-06)

Base 5c53c835b + working tree, branch dev/v0.4.1, RTX 5060 Ti 16 GB (sm_120), torch cu130, fp16 kernels mode.
Command: `D=results/kgap_trt/totalseg PY=results/kgap_trt/volume/ab.py TAG=hacc_final results/kgap_trt/lineart/ab.sh
<ref> 200 200 ...` (each side in a capped unit under gpulock-low; first call, 3 warm-ups, peak reset, median of 3 rounds
x median of 5).

## Change

- The segmentation nets' kernels runners (TotalSegmentator, nnInteractive: `fuse_blocks(..., half_acc=True)`) mark
  3x3x3 convs with >= 8 input channels `half_acc`; in fp16 inference they run through `cudnn_hacc.conv_half_acc(..., tune=True)` (fp16 accumulation; the 1 -> 32 input conv stays in torch).
- Tuning a deep 3D conv: timed on a 16-slice depth slab (`TUNE_DEPTH`), the full geometry gets the slab winner's
  engine + knobs. New: the slab winner is cached by geometry without depth / depth padding, so a model's depth slabs
  (same conv at several depths, inner padding) are timed once; slab candidates are timed with one run each (runs take
  ms; `hacc_rank_probe.log`: warm-up ~= t1 ~= t2).
- Knob A/B (`hacc_knobs.jsonl`, ms (first call s)): depth/reps 16/2: nninteractive 115.0 (1.68), nnfoundation-cnn 119.8
  (0.92), totalseg 970.5 (1.52); 16/1: 115.4 (1.18), 120.4 (0.69), 974.1 (1.38); 8/1: 115.8 (0.67), 121.0 (0.54),
  983.3 (1.33). Kept 16 slices (8 costs ~1 % steady), one run per slab candidate (2D tuning keeps TUNE_REPS = 2).
  Tuning time per geometry: `hacc_tunetime*.log`.

## A/B (`ab_hacc_final.jsonl`, `ab_hacc_final_exact.log`)

| model | before ms | after ms | first call s | peak over resident MB |
|---|---|---|---|---|
| totalsegmentator-total | 1279.7 | 977.4 | 1.346 -> 1.422 | 894 = |
| totalsegmentator-v3-total | 1279.1 | 977.7 | 1.345 -> 1.415 | 894 = |
| totalsegmentator-total-3mm | 33.59 | 27.67 | 0.155 -> 0.417 | 875.1 = |
| nninteractive | 156.4 | 115.8 | 0.324 -> 1.213 | 1803.4 = |
| (nnfoundation-cnn, not shipped) | 167.6 | 120.5 | 0.277 -> 0.728 | 3221.7 = |

Outputs: labels differ only at a few boundary voxels (p99 0; mean label diff 1.2e-3 total, 6.2e-3 v3, 0.062 3mm,
3.8e-7 nninteractive); nnfoundation-cnn features max 1.2e-2, p99 7.3e-4. Accuracy (`hacc_dice.log`, 8 TotalSegmentator
cases): dice vs fp32-accumulate run 0.99981; vs ground truth 0.94294 (tuned) vs 0.94295 (before).
nnfoundation-cnn stays on torch convs: its outputs are the features, and fp16 accumulation doubles their golden error
(`nnf_golden_rows.py`, relative mean vs bound: features.1 0.0112 -> 0.0203 (< 0.020), features.2 0.0244 -> 0.0643
(< 0.053), features.3 0.0259 -> 0.0580 (< 0.059); portable fp16 0.0131 / 0.0350 / 0.0392). The segmentation nets'
goldens pass (labels) and TotalSegmentator's dice is unchanged.
First-call cost: plan tuning (once per geometry and process; the killed worker's version paid 1.54 / 2.11 / 1.29 s on
totalseg / nninteractive / nnfoundation-cnn).
