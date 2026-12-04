# O28: rt-monster++ GRU input filled in place (motion encoder + `interp_into` write the [h | x] buffer)

Base 45b46fdef (O27) + this change, RTX 5060 Ti (sm_120), 2026-12-04, kernels mode, eager.

## Change (`rt_monster_plusplus/kernels/inference.py`, model-local)
- `BasicMultiUpdateBlock` / `BasicMultiUpdateBlock_mix2` forwards (test-mode branches; others fall back to upstream):
  the GRU input buffer [h | motion 128 | interp(coarser state)] is allocated once, the motion encoder's last conv
  writes its slice (`conv_ep_into`), the coarser state is upsampled by the igev `interp_into` kernel (bilinear,
  align_corners, fp32 math, batch 1; else `update.interp` + copy). Removes the 128-channel motion copy and the fp32
  interpolate + cast + cat per GRU call. `_gru` = O27 core on the filled buffer.
- Test: `test_update_block_fill_matches_upstream` (16 / 08 / 04 / mix2 x batch 1, 2) vs upstream (fuse_gru=False),
  max abs < 1e-2 (tests_gpu.log: 23 passed).

## A/B (ab.py / ab.log; base = O27 with `_BLOCK_FORWARDS` emptied; median 7 x 5, A B A B)
| input | O27 ms | O28 ms | peak O27 -> O28 (over resident) | max / mean px diff |
|---|---|---|---|---|
| 994x1482 | 49.71 / 49.88 | 49.07 / 49.08 | 745 -> 709 MB | 0.0031 / 3e-5 |
| 1080x1920 | 74.83 / 74.73 | 73.66 / 73.71 | 1055 -> 1007 MB | 0.0033 / 6e-5 |

TRT (fp16) 994x1482: 44.1 ms.

## Goldens (golden.log, q86.sh)
rt-monster-plusplus-mix-all@1 kernels and portable PASSED without re-record (Python-only change).
