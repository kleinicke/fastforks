# O27: rt-monster++ kernels ConvGRU on the igev gate kernels

Base 49f109f69 (O26) + this change, RTX 5060 Ti (sm_120), torch 2.14.1+cu130, 2026-12-04, gpulock-low.

## Change (`rt_monster_plusplus/kernels/inference.py`, kernels mode only)
- every `ConvGRU` gets a merged z|r conv (`convzr`, biases in its epilogue; registered before `prepare_generic`)
- `_gru_forward`: [h | x] buffer, z|r conv, `gru_zr` (z = sigmoid(zr + cz), r*h over h's slice), q conv,
  `gru_update` (h = (1 - z) h + z tanh(q + cq), in place, fp32 math). The hidden dims are 32 / 64 / 96, so the
  CUTLASS GRU epilogues of IGEV (hard-wired to 128) do not apply. Upstream: 3 convs + 10 elementwise passes.
- `prepare_part(fuse_gru=False)` keeps the upstream ConvGRU (A/B, tests).

## A/B (ab.py / ab.log; two models in one process, eager, bench inputs, median of 7 x 5 calls, base/new twice)
| input | base ms | new ms | gpu ms base / new | peak over resident | max / mean px diff |
|---|---|---|---|---|---|
| 994x1482 | 50.21 / 50.35 | 49.77 / 49.85 | 49.86-50.38 / 49.67 | 745 MB (unchanged) | 0.0125 / 0.00066 |
| 1080x1920 | 76.12 / 76.17 | 74.78 / 74.83 | 75.74-76.28 / 74.82-75.07 | 1055 MB (unchanged) | 0.0079 / 0.00061 |

TRT at 994x1482: 44.1 ms.

## Tests / goldens (q85.sh)
- tests_gpu.log: `test_rt_monster_relu_fusion.py` (new `test_gru_fusion_matches_upstream`, hd 32 / 96, batch 1 / 2,
  max abs < 4e-3) + `test_monster_gru_cl.py`: 15 passed.
- golden.log: rt-monster-plusplus-mix-all@1 kernels and portable PASSED (no kernel library change, no re-record).
