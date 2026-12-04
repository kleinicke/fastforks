# metric3d-vit-large: merged ConvGRU gate convs + lerp epilogue (2026-12-04)

- Commit: cfa827e59 + working tree (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130, CUDA 13.0.
- Change (`src/fastforks/depth/models/metric3d/model.py`): `_merge_gate_convs` concatenates the convz/convr weights
  of each ConvGRU into one conv (one cuDNN launch instead of two, same input), and `_inference_gru` computes the
  update as `torch.lerp(hidden, q, z)` in place instead of `(1-z)*h + z*q`. Used by Portable (CUDA) and Kernels.
- Test: `tests/test_depth_models.py::test_metric3d_merged_gate_convs_share_weights` (parametrized).

## A/B (`ab_gru.py 994 1482`, one process, two runs; `ab_gru.jsonl`)

| variant | ms (run 1 / run 2) | peak alloc / reserved MB | depth max rel. vs base |
|---|---|---|---:|
| base | 111.01 / 111.68 | 314 / 1402 | 0 |
| merged convs | 110.44 / 110.72 | 321 / 1412-1440 | 0 (bit-identical) |
| merged + lerp | 109.39 / 110.01 | 321 / 1428-1434 | 7.5e-5 (fp16 rounding) |

## speed_check (`tools/speed_check.py`, protocol: first call, 3 warm-up, median 3x5; `speed_rows.jsonl`)

| mode | input | before (d1cb7b903) ms | after ms | peak alloc / reserved MB before -> after | TRT ms |
|---|---|---:|---:|---|---:|
| kernels | 994x1482 | 112.64 | 110.13 (-2.2 %) | 1164 / 1344 -> 1164 / 1266 | 91.42 |
| kernels | 518x770 | 111.84 | 109.83 | 1152 / 1300 -> 1152 / 1246 | |
| portable | 994x1482 | - | 165.08 | 1135 / 1190 | |

speed_check reports 0 regressions for both modes. Remaining kernels/TRT ratio 1.20 (was 1.23).
