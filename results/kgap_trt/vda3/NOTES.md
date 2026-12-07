# LOG 215: frame_attn follow-up (VDA motion modules), 2026-12-07, RTX 5060 Ti

Base d2473c34b (LOG 214, frame_attn@bbcd218dbc4d). New build frame_attn@3b0f15a16682 (CUDA 13.0 pip), still gated
(SEGON=frame_attn; owner decides enabling).

Changes:
- `fa_ln`: S = 8 / 16 / 32 lanes per row (C <= 256 / 512 / 1024), 16-byte loads and stores, <= 4 vectors per lane
  (before: one warp per row, 4-byte half2 per lane, so C = 64 rows had one load in flight per lane). Output still
  bit-equal to torch LN (+pe) on the module shapes (fraction 1.0000). Signature + S.
- `fa_geglu`: 32-bit index maths (no speed change: it is at DRAM bandwidth, 1.07 ms for 400 MB on module 3).
- `_FrameMotion`: GEGLU projection chunk = half the L2, >= 16 MB, <= 64 MB (was 64 MB): the fa_geglu and ff2 reads
  mostly hit L2. Peak unchanged or lower.

Microbench (`mb2.py`, `q1.sh`, `mb.log`; one 32-frame 994x1482 window, base = HEAD snapshot):

| | base | new |
|---|---|---|
| LN + pe, module 3 (32x74x110x64) | 0.364 ms | 0.196 ms |
| LN + pe, module 2 (32x37x55x64) | 0.107 ms | 0.052 ms |
| all LNs per window | 2.03 ms | 1.34 ms |
| 4 motion modules, 64 MB chunks | 16.02 ms | 15.11 ms |
| 4 motion modules, 16 MB chunks | 14.56 ms | 13.64 ms |
| 8 / 4 MB chunks (new) | | 13.90 / 15.10 ms |

Whole call A/B (`q2.sh`, `ab.log`, protocol, SEGON=frame_attn, base = HEAD snapshot, same process order base/new x2):

| ref | input | before | after | peak over resident | first call |
|---|---|---|---|---|---|
| video-depth-anything-s | 32x994x1482 clip | 172.78 / 173.08 ms | 168.75 / 169.04 ms (-2.3 %) | 946.2 = 946.2 MiB | 0.287 -> 0.283 s |
| video-depth-anything-metric-s | 32x994x1482 clip | 172.58 | 168.63 (-2.3 %) | 946.2 = | |
| video-depth-anything-s | 480x640 image | 20.36 | 18.28 (-10.2 %) | | 0.111 -> 0.109 s |
| video-depth-anything-metric-s | 480x640 image | 20.29 | 18.24 (-10.1 %) | | |

Outputs vs base: rel mean 0.00021 / 0.00019 (LN sum order). Goldens (SEGON=frame_attn) pass: s mean 0.00036
(unchanged), metric-s 0.00224 (unchanged). Fuzz test_frame_attn 9 seeds pass (LN channels now also 320 / 576: the
S = 16 / 32 paths with partial vectors). CPU rule tests: only the 28 known test_kernels_validated failures.
