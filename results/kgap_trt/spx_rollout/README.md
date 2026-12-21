# IGEV-style final upsampling as one `stereo_ops.spx_upsample` (2026-12-04)

- Commit: 13b8c997a + working tree (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
- Command: `gpulock-low timeout 175 .venv/bin/python results/kgap_trt/spx_rollout/ab_spx.py REF H W`
  (unit ff-q19, MemoryMax=20G, `scratch/kgap/q19.sh`). Kernels mode, bench inputs, median of 7 x 5 calls, order
  base / spx / base / spx in one process. Peak: allocated above the model / reserved MB. Rows: `ab_spx.jsonl`.

## Change

`stereo_ops.convex_upsample(disp, logits, scale=4)` = `context_upsample(disp * scale, softmax(logits, 1))` as one
kernel (the LAS2 / rt-monster `spx_upsample`): no fp32 logits and no unfolded `[N, 9, H, W]` disparity at the output
size. Used by the kernels paths of igev_stereo, selective_igev, great_igev, igev_plusplus, monster,
monster_plusplus, mocha_stereo, foundationstereo and c_foundationstereo (portable unchanged). Each card's kernels list
gains `stereo_ops`. Test: `tests/test_stereo_ops.py::test_convex_upsample_matches_family_context_upsample`,
parametrized over the six `context_upsample` copies of these families (`tests.log`).

## A/B

| ref | input | base ms | spx ms | peak MB base -> spx | max / mean diff (px) |
|---|---|---|---|---|---|
| igev-stereo-sceneflow | 1080x1920 | 381.58 / 383.42 | 380.37 / 381.14 | 927 / 1402-1422 -> 927 / 1406-1430 | 2.9e-6 / 3.9e-7 |
| foundationstereo-vit-s | 1080x1920 | 1505.74 | 1504.28 | 1981 / 3208 -> 1981 / 3226 | 2.4e-6 / 3.9e-7 |
| monster-mix-all | 994x1482 | 631.43 / 631.88 | 628.05 / 628.03 | 988 / 2208-2244 -> 988 / 2232-2244 | 0.0195 / 5.6e-5 |
| c-fast-foundationstereo | 1080x1920 | 182.91 / 183.37 | 183.22 / 183.20 | 1360 / 1672-1690 -> 1360 / 1696-1712 | 0 (see below) |

Result: -1 to -4 ms per call (0.2-0.6 %), peak allocated unchanged. The upsample is one op at the end of a
long forward, so the gain is small but free; kept. c-fast-foundationstereo replays a CUDA graph captured on the first
(base) call, so its in-process A/B measures the same graph twice; its golden ran the new path.

## Goldens

`pytest --slow --record tests/test_golden.py::test_gpu[<ref>@1-kernels]` with `FF_TEST_DEFAULT_CACHES=1`
(`goldens.log`, `goldens_full.log`): all 31 stereo refs of these families pass and were re-recorded (the record
asserts the tolerances first). Same queue: cellpose-sam (acc16 GEMMs, `../cellpose_gemm/README.md`) and
ppocrv5-mobile/server, ppocrv6-tiny/small/medium (`ocr_levels` functions unrecorded since 8b591b674) pass and were
re-recorded. sam-3d-body-dinov3-h was skipped: its golden npz (written on a Mac from Meta's code) is not in the local
golden directory, and the family has never had a `[validated]` record, so `test_kernels_validated` fails for it
independently of this change.
