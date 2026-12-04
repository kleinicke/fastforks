# O29: rt-monster++ kernels, warp + subtract of the flaw features in one kernel

Base commit 0b355fddc (+ this change), RTX 5060 Ti (sm_120), torch 2.14.1+cu130, nvcc 13.0.88, 2026-12-04.

## Change
- `monster_gwc/correlation.cu`: new export `warp_sub` (one thread per pixel x 8 channels): border-clamped bilinear
  warp of the right features by a disparity (same grid arithmetic as upstream `warp`: `__fsub_rn/__fmul_rn/__fdiv_rn`)
  minus the left features, fp16 channels-last, written at a channel offset of a (strided) output.
  ptxas (ptxas.log): 40 registers, no spills. Build monster_gwc@ae91cf593883.
- `rt_monster_plusplus`: the last 1/4 iteration's two flaw maps (`warp(right, d) - left` for the mono and stereo
  disparities) go through `_flaws` (net: one NCHW conversion, `torch.sub(out=)`); kernels mode uses `warp_sub`,
  falling back to `_flaws` when the layout does not fit.
- Test: `test_stereo_monster_gwc.py::test_warp_sub_matches_torch` (3 shapes, out-of-range disparities, slice write,
  NCHW rejection). GPU 30 passed (tests_gpu.log); CPU tests_cpu.log (only the known flash80 manifest failure).

## A/B (ab.py / ab.log; kernels mode, one process, A B A B, median ms)
| input | base | warp_sub | peak alloc | max px diff |
|---|---|---|---|---|
| 994x1482 | 48.95 / 49.08 | 48.03 / 48.17 | 674 MB (unchanged) | 0.0029 |
| 1920x1080 | 73.69 / 73.71 | 72.37 / 72.41 | 959 MB (unchanged) | 0.00073 |

## Goldens (q90.sh, golden.log)
rt-monster-plusplus-mix-all@1-kernels re-recorded (new monster_gwc build), kernels and portable PASSED.
Queue scripts: q88.sh (build, ptxas, tests, A/B), q89.sh (rerun after the `empty_like` fix), q90.sh (goldens).
