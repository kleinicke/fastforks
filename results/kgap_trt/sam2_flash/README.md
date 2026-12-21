# O24: flash_hacc head dims 56 / 72 / 96, SAM 2.1 attention on native kernels

Base commit 58a345ea5 (+ this change), RTX 5060 Ti (sm_120), torch 2.14.1+cu130, nvcc 13.0.88, 2026-12-04.

## Change
- `flash_hacc.cu`: new exports `flash{56,72,96}{,s}_m{1,2}`. 96 uses an unpadded row stride with an XOR swizzle
  (`tile_ptr` RS==96: `chunk ^ ((row >> 1) & 3)`, 48 KiB static smem exactly), 72 pads to 88, 56 to 64 rows.
  ptxas (ptxas.log): no spills, 96 m1 174 regs / 49152 B smem, 72 m1 ~150 / 45056, 56 m1 ~124 / 32768.
  Build flash_hacc@22094ea725f8 (was 213b87912db3); `NATIVE_DIMS = (64, 40, 80, 72, 96, 56)`.
- `sam2/fused.py`: every Hiera block uses flash_hacc (tiles=1) when its head dim is native; all SAM 2.1 variants are
  (tiny / small 96, base-plus 56, large 72). Removes the O23 zero-pad-to-64 path (base-plus only).
- Tests: `test_flash_hacc.py` d in [64, 40, 80, 72, 96, 56, 32] (68 passed, test_flash_hacc.log);
  `test_sam2_fused.py::test_head_dims_are_native` per variant (CPU 10 passed, tests_cpu.log).

## A/B (ab_proc.py / ab_proc.log; 1024 x 1024 encoder + decoder call, one process, A B A B, median ms)
| variant | SDPA every block | flash_hacc native dims | O23 committed | TRT | peak over resident |
|---|---|---|---|---|---|
| tiny | 10.84 / 10.96 | 10.18 / 10.18 | 10.91 | 8.56-8.84 | 138 MB (unchanged) |
| small | 12.50 / 12.53 | 11.73 / 11.72 | 12.60 | 9.93 | 138 MB (unchanged) |
| base-plus | 21.51 / 21.54 | 18.40 / 18.43 | 19.29 | 16.7 | 159 MB (unchanged) |
| large | 44.64 / 44.63 | 41.13 / 41.27 | 44.68 | - | 201 MB (unchanged) |

Mask sign agreement vs SDPA 0.9996-0.99996 (fp16 PV accumulation). ab_flash.log: m2 tiles slower (tiles=1 kept);
flash in the patch-grid blocks too beats SDPA there (tiny 10.11 vs 10.20).

## Goldens (q77.sh, golden.log)
The template / `tile_ptr` change changes every flash_hacc symbol hash, so all 12 cards using flash_hacc were
re-recorded with `pytest tests/test_golden.py::test_gpu[<ref>@1-kernels] -m gpu --slow --record` under gpulock-low:
sam2.1 tiny / small / base-plus / large, vitmatte-s / -b, depthfm-v1, marigold-depth-v1-1, marigold-normals-lcm-v0-1,
stablenormal-turbo, lotus-normal-d / -g (all PASSED; kernels_validated CPU check 13 passed). Only sam2 outputs
change: mean / p99 px small 0.00836 / 0.0257 -> 0.00402 / 0.0128, tiny 0.00351 / 0.0157 -> 0.00332 / 0.0153,
base-plus 0.00339 / 0.0135 -> 0.00294 / 0.0146, large 0.00935 / 0.0414 -> 0.0170 / 0.0619 (bound 0.057 / 0.27;
portable 0.023 / 0.1).

Queue scripts: q74.sh (build + ptxas), q75.sh / q76.sh (tests + A/B), q77.sh (goldens).
