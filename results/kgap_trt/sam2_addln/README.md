# O30: sam2 Hiera windowed blocks on `window_norm` (fused residual add + LayerNorm with window gather / scatter)

Date 2026-12-04, RTX 5060 Ti 16 GB (sm_120), base commit d5d251752 (+ this change), kernels mode, 1024x1024, CUDA graphs.

New kernel lib `src/fastforks/kernels/window_norm` (copy of the `sr_norm` row LayerNorm math, so bit-equal):
- `layer_norm_windows(x, norm, ws)` = `window_partition(layer_norm(x), ws)` (norm1 written straight into the zero-padded windows).
- `add_layer_norm(x, r, norm, window=ws)` = `s = x + window_unpartition(r)` and `layer_norm(s)` in one pass (residual + norm2).
A separate lib (not new `sr_norm` symbols) so the restoration families' validated `sr_norm` symbol sets stay unchanged;
only the four sam2 goldens were re-recorded (`--record`, outputs bit-identical to before).

Expected gain: windowed block 11 -> 6 memory passes over the token map, ~0.4 ms of 10.2 ms (tiny), more for large.

| ref | before ms | after ms | gain | peak over resident MB | max abs diff |
|---|---|---|---|---|---|
| sam2.1-hiera-tiny | 10.22 | 9.87 | -3.5 % | 138 -> 138 | 0 |
| sam2.1-hiera-small | 11.72 | 11.28 | -3.8 % | 138 -> 138 | 0 |
| sam2.1-hiera-base-plus | 18.54 | 17.61 | -5.0 % | 159 -> 159 | 0 |
| sam2.1-hiera-large | 41.51 | 39.72 | -4.3 % | 201 -> 201 | 0 |

(median of two A/B rounds each, `ab.log`; gate `fused.FUSE_ADD_LN`.)

Tests: `tests/test_window_norm.py` (bit-equality vs torch add + unpartition + `sr_norm.layer_norm`, 10 passed, `tests_gpu.log`);
goldens sam2.1-hiera-{tiny,small,base-plus,large}@1-kernels re-recorded + PASS, tiny portable PASS, `test_kernels_validated`
sam2 PASS (`golden.log`); CPU kernels/policy/contract/docs: only the known flash80 + 2 contract failures (`tests_cpu.log`).

Command: `systemd-run --user -p MemoryMax=16G --collect --unit=ff-q91 q91.sh` (copy in this dir); ptxas: 29-107 registers, no spills.
Not uploaded to HF (local build `window_norm@acfae19bd347`); HF upload of the lib at release prep.
