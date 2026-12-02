# XFeat kernels mode: faster than portable at IEEE FP32 (2026-12-02)

- Branch `attempt/xfeat-kernels-speed`, base `12f4c9060` (dev/v0.4.1), code commit `d8c38a5a9`.
  Speed rows carry `commit = 12f4c9060+dirty`: the measured tree is that code commit.
- GPU: NVIDIA GeForce RTX 5060 Ti (sm_120), torch 2.14.1+cu130, driver CUDA 13; kernel build
  `keypoint_nms@3197f5fcd2db` (local `build/kernels`, cu128 fatbin).
- Every GPU step ran in a capped unit under `gpulock-low` (`results/xfeat_kspeed/run.sh`).

## Change

1. Wide 3 x 3 convs (>= 64 channels) of the dense extractor: im2col (`F.unfold`) + FP32 GEMM instead of cuDNN at
   IEEE FP32. cuDNN's heuristic picks a slow algorithm with a 216 MiB workspace for these shapes (1.18 ms on
   64 x 96 x 128); im2col + mm is 0.18 ms with 27 MiB and 8x lower error than that cuDNN algorithm (`alts.jsonl`).
   cuDNN benchmark mode finds a fast IEEE algorithm too (0.14 ms) but only when it runs before the slow one in the
   process (cache order), so it is not used.
2. 1 x 1 convs as mm. BatchNorm + ReLU fused into one in-place kernel (`keypoint_nms` `bn_relu`, rounding as PyTorch).
3. Host launch cost (shared, all kernel families): `CubinModule` binds `torch._C._cuda_getDevice`,
   `_cuda_getCurrentRawStream` and `torch.Tensor` once (the lazy `torch` proxy cost a `__getattr__` per use):
   `launch` 12.6 -> 8.2 us. New `CubinModule.prepare(kernel)` (`PreparedLaunch`, argument slots allocated once): 5.5 us,
   used by `keypoint_nms.BnRelu` (~20 launches per image).

## Speed and memory (`tools/speed_check.py`, 768 x 1024, FP32, median of 3 rounds x 5)

Command: `results/xfeat_kspeed/run.sh xfk-speed gpu tools/speed_check.py run --only xfeat xfeat-lighterglue
--modes kernels portable --sides lib --force --out results/xfeat_kspeed/speed_prepared.jsonl`

| ref | mode | ms | peak alloc / reserved MiB | first call s |
|---|---|---|---|---|
| xfeat | kernels before (floor row) | 15.75 | 296 | - |
| xfeat | kernels after | **6.578** | 132 / 152 | 0.573 |
| xfeat | portable | 8.249 | 122 / 154 | 0.619 |
| xfeat | compile (floor row) | 5.65 | - | - |
| xfeat-lighterglue | kernels after | **19.853** | 445 / 478 | 0.634 |
| xfeat-lighterglue | portable | 21.478 | 444 / 478 | 0.695 |

Intermediate steps (same protocol): im2col only 9.29 ms (`speed_im2col.jsonl`), + 1 x 1 mm 8.57 (`speed_try.jsonl`),
+ BN/ReLU kernel with plain launch 8.38 (`speed_after.jsonl`), + bound launch / flat dispatch (`speed_flat.jsonl`),
+ prepared launch 6.58 (`speed_prepared.jsonl`). The net is host-bound at this size: on a 64 x 64 input the kernels
net issues in 1457 us vs portable 2453 us (`hostops.py`). Stage split (`stages.py`, ms kernels / portable): net
1.69 / 2.38, detectAndCompute 2.59 / 3.40, match 0.96 / 0.96, full 6.64 / 8.25. CUDA graphs are not admitted at
768 x 1024 (pixel limit 2**19), so the gap to compile (5.65) is the remaining host time.

The speed floor (`docs/data/speed.jsonl`) is not changed here; its xfeat kernels rows can be refreshed from
`speed_prepared.jsonl` on merge.

## Accuracy

- Goldens: `pytest -m gpu tests/test_golden.py -k "xfeat and kernels"` pass; re-recorded for the new build
  (Linux slot of `golden.toml`).
- Agreement on 32 MegaDepth-1500 pairs (every 47th, long side 1600, 2048 keypoints; `agree.py`, `agree.jsonl`),
  recall vs the CPU FP32 reference (keypoints / matches):

| ref | kernels after | old kernels (IEEE cuDNN) | portable TF32 |
|---|---|---|---|
| xfeat | 0.99999 / 1.0 | 1.0 / 1.0 | 0.99575 / 0.98605 |
| xfeat-lighterglue | 0.99999 / 0.99218 | 1.0 / 0.99264 | 0.99575 / 0.97332 |

  kernels after vs old kernels: keypoints 0.99999 (min 0.99976), matches 1.0 (xfeat) / 0.9973 (lighterglue).
- Pose AUC (MegaDepth-1500, every 5th pair = 300 pairs, `auc_ab.sh`, `auc.jsonl`): seed-0 AUC@5 xfeat 26.75 vs
  base 26.80, xfeat-lighterglue 38.42 vs base 40.93. The lighterglue gap is RANSAC noise: re-scoring both match
  sets with 10 RANSAC seeds (`pairdiff.py`, `seeds.jsonl`) gives AUC@5 base 40.37 +- 1.42 vs new 40.40 +- 0.98
  (mean delta +0.03); xfeat 28.02 +- 2.03 vs 28.07 +- 2.04 (+0.05, 183/300 pairs with identical matches).
  Eval at long side 1600 also dropped from 21.0 to 11.5 ms/img and 2255 to 347 MiB peak (xfeat).

## Tests

- `tests/test_kernels.py`: launch device check covers `prepare`; new GPU test `test_prepared_launch_matches_torch`.
- Targeted CPU tests (no `--slow`): test_kernels, test_kernel_bounds/declarations/fuzz, test_kernels_structure,
  test_meta_build, test_matching_xfeat, test_cards, test_card_sync, test_select_tests, test_lazy, test_policy,
  test_contract, test_docs, test_testuser_fixes_1-5, test_review_*: 3689 passed, 258 skipped, 1 failed
  (policy: module-level `_WIDE = 64` in xfeat model.py; fixed in `cbb9c87cf`, policy test re-run: pass).
- GPU goldens of other cubin families (shared launch change): neuflow-v2 (3 refs), gmflow (9 refs), uvdoc kernels pass;
  teed kernels needs the local-only `smish@255046f9f723` build (404 on the host, not this change), re-run with
  that build on `FASTFORKS_KERNEL_PATH`: teed + xfeat + xfeat-lighterglue kernels goldens pass (3/3).
- Full CPU/GPU suites not run (release gate only).
