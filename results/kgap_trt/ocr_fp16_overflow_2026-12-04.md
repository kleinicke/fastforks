# OCR fp16 overflow check on CUDA + two memory fixes (2026-12-04)

Trigger: MLX ppocrv5-mobile fp16 squeeze-excitation mean overflowed to NaN (fixed earlier on MLX). Question: does CUDA
have anything similar?

- Commit: 0b1552504 + worktree changes (this commit), branch dev/v0.4.1. GPU: RTX 5060 Ti 16 GB (sm_120), torch cu130.
- Refs: ppocrv5-mobile, ppocrv5-server, ppocrv6-tiny/small/medium. Modes: portable, kernels (fp16 only: kernels
  refuses fp32 by design), compiled (v5-mobile, v6-tiny), fp16 and fp32.
- Inputs: `tests/test_files/table.jpg` at x1, x1.5, x2, x4, x6, x8 and a white 2828 x 4000 page with the table pasted.
- Commands (each in a capped unit under `gpulock-low`, `FASTFORKS_KERNEL_PATH=build/kernels`):
  `fp16_sweep.py REF MODE OUT.jsonl`, `ab_live.py`, `ab_strips.py REF MODE DTYPE INPUTS` (all in `ocr_fp16/`).
- Raw rows: `ocr_fp16/fp16sweep.jsonl` (with module hooks), `fp16sweep_nohook.jsonl`, `liveness_ab.jsonl`,
  `strips_ab.jsonl`.

## 1. fp16 overflow: none on CUDA

- No NaN / inf in any detector map, recogniser output or (portable, hooked) module output, in any ref, mode, dtype or
  input size.
- Headroom: largest finite fp16 activation 450 (v5-mobile) and 645 (v5-server). The server neck is already rescaled for
  fp16 (`det.scale_neck(FP16_NECK_SCALE)`); unscaled fp32 reaches 2.3e6 at `det.head.binarize.conv1`, which would
  overflow. The CUDA SE mean accumulates in fp32, so the MLX failure mode does not exist here.
- Text diffs vs portable fp32 (all fp16 rounding at box borders, no NaN):
  - v5-mobile x6, kernels and portable fp16: two lines in swapped order.
  - v5-mobile x8, portable fp16: `江、` -> `江`.
  - v6-small x6, kernels and portable fp16: order swap (`$709.` / `2.72`).
- Compiled fp16/fp32: texts equal to portable fp32.
- The errors in the hooked sweep were OOMs. Cause: the hooks keep activations alive, and the interpreter kept every
  intermediate alive (see 2). The no-hook reruns pass.

## 2. Root cause: the TFLite/interpreter graphs kept every intermediate alive (v6, shared)

`shared/tflite.py`, `shared/mlx_tflite.py` and ppocrv6 `net.py`/`mlx_net.py` stored every op output in an
env dict until the end of the graph. The fix is new `shared/liveness.py` `release_after`: each value is dropped after
its last reader, for all interpreter graphs on CUDA and MLX. Test: `tests/test_liveness.py`. Texts are equal.

| model, mode | input | peak before (MB) | peak after (MB) | ms before | ms after |
|---|---|---:|---:|---:|---:|
| v6-medium portable | 1920 x 1080 | 2776 | 553 | 220.86 | 220.63 |
| v6-medium portable | 2828 x 4000 | 14919 | 2977 | | |
| v6-medium portable | 4000 x 4000 | OOM | 4229 | | |
| v6-medium kernels | 1920 x 1080 | 2314 | 553 | 127.83 | 127.54 |
| v6-medium kernels | 2828 x 4000 | 12429 | 2977 | | |
| v6-medium kernels | 4000 x 4000 | OOM | 4229 | | |
| v6-small kernels | 1920 x 1080 | 991 | 234 | 57.54 | 57.49 |
| v6-small kernels | 2828 x 4000 | 4655 | 1258 | | |
| v6-small kernels | 4000 x 4000 | 6636 | 1790 | | |
| v6-tiny kernels | 1920 x 1080 | 562 | 170 | 32.38 | 32.44 |
| v6-tiny kernels | 2828 x 4000 | 3030 | 914 | | |
| v6-tiny kernels | 4000 x 4000 | 4292 | 1299 | | |

Peak is allocated memory above the loaded model, median of 5 calls.

## 3. v5-server fp32: local refinement ran at full resolution

`PFHeadLocal` (DBHead `local=True`) runs a 3x3 conv on [B, 64+1, H, W] at full input resolution. Row strips with a
1-row halo existed, but only for fp16 on CUDA. fp32 held three full maps plus a 5.9 GB cuDNN workspace request
(4000 x 4000: OOM).

Fix (`ppocrv5/net/heads.py`): strips are now used in every dtype and on every device.
- Half precision uses 128 rows (measured fastest).
- fp32 uses max(128, 2^20 / width) rows (2-3 % faster than 128 rows).
- Test: `test_local_detector_uses_strips_in_every_dtype`.

Texts are equal for all variants. "before" is the old path for that dtype: full for fp32, 128-row strips for fp16.
Each row is allocated / reserved MB and ms.

| mode, dtype | input | before | after |
|---|---|---|---|
| portable fp32 | 1920 x 1080 | 2373 / 3254 MB, 463.96 ms | 1604 / 3006 MB, 465.02 ms |
| portable fp32 | x8 (4408 x 1056) | 4366 / 5836 MB, 280.06 ms | 1872 / 3592 MB, 282.34 ms |
| portable fp32 | 2828 x 4000 | 12795 / 13160 MB, 801.27 ms | 3397 / 5672 MB, 783.38 ms |
| portable fp32 | 4000 x 4000 | OOM | 4823 / 8130 MB, 1094.6 ms |
| portable fp16 | 1920 x 1080 / x8 / 2828 x 4000 / 4000² | unchanged | unchanged |
| kernels fp16 | 1920 x 1080 / x8 / 2828 x 4000 | unchanged | unchanged |

Pixel-budget strips (2^20 px) in fp16 were measured and rejected:
- kernels fp16 was 3-5 % slower: 188.8 vs 183.3 ms, 137.1 vs 133.8 ms and 372.7 vs 353.4 ms;
- portable fp16 was equal.
