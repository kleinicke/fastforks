# swin2sr / HAT kernels vs TensorRT: the table rows are stale (2026-12-04)

- Commit: 34ecdffcc (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
- Command: `gpulock-low timeout 175 .venv/bin/python results/kgap_trt/swin_sr/prof.py REF 512 512` (unit ff-q28,
  MemoryMax=12G): kernels mode, bench input, median of 5 x 2 calls, peak allocated, top CUDA kernels (`prof.log`).

| ref | 512x512 | table_h kernels (date) | kernels now | compile | TRT |
|---|---|---|---|---|---|
| swin2sr-x2 | ms | 720.52 (2026-11-16) | **488.6** | 481.7 | 547.5 |
| real-hat-gan-x4 | ms | 1234.19 (2026-11-19) | **822.2** | 1185.3 | 960.7 |
| | peak alloc MB | 1459 / 1312 | 1171 / 1043 | 1308 / 1811 | 4941 / 2515 |

Both kernels paths are faster than TensorRT now (swin2sr-x2 0.89x, real-hat-gan-x4 0.86x); the table rows predate the
qk_cosine kernel (54fc82c1f) and the HAT window/stream work. No code change. Remaining GPU time: swin2sr GEMMs 35 %,
attention 10 %, elementwise adds / GELU / copies ~25 %; HAT attention 24 %, GEMMs 23 %, cuDNN `nhwcAddPadding` 5 %
(CAB convs, C % 8 != 0; in the pad-scan scope of the other workstream).
