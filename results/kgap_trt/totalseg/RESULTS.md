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
