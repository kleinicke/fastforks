# rtmpose family: SimCC head keypoint-map convs with output channels padded to a multiple of 8 (PAD_HEAD, active)

Status (2026-12-04, opus-a3abd159): ACTIVE (plain PyTorch, no new binary), src/fastforks/pose/models/rtmpose/model.py
`PAD_HEAD = True`, `_pad_head`. tests/test_rtmw_precision.py::test_padded_head_convs_match_and_keep_parameters.

What: the kernels runner's fp16 head runs as plain PyTorch (cuDNN, fp32 accumulation). Its 7x7 keypoint-map convs have
17 / 26 / 106 / 133 output channels; cuDNN picks its slow "indexed" fallback kernels plus a tensorTransformGeneric for
them (rtmw-x-384 profile, ../rtmw_f32conv/prof.log: 3.51 + 1.52 + 0.88 ms of 34.4). The weights (and bias) are zero-padded
to a multiple of 8 output channels, stored channels-last, and the output is sliced back; the parameters are views of the
padded tensors (state_dict keys and shapes unchanged, +1-3 MB resident). RTMW's `conv_dec` (320 / 256 channels) is
left alone: making its weights channels-last too (q100) moved its cuDNN algorithm and one rtmw-l golden keypoint past the
p99 bound (1.81 vs 1.8; golden_stats.log mode 1); padding only the odd-channel convs (mode 2) passes all 28 refs with
errors equal to or below the old ones (rtmw-x-384 p99 2.28 -> 2.15 px).

Measured (RTX 5060 Ti, 1080x1920, kernels, A B A B in one process, median of 30, commit bdf58fc17 + this diff,
2026-12-04, ab2.log / q102.sh); keypoints on the bench input bit-identical:

| ref | base ms | new ms | peak over resident MB | TRT ms |
|---|---|---|---|---|
| rtmw-x-384 | 36.78 | 35.65 | 195 / 195 | 19.26 |
| rtmw-x-384 (FUSED_PRECISE) | 34.98 | 33.99 | 161 / 161 | 19.26 |
| rtmw-x | 13.15 | 12.08 | 71 / 71 | |
| rtmw-l | 8.41 | 7.55 | 67 / 67 | 5.17 |
| rtmw-m | 6.17 | 5.57 | 63 / 63 | |
| dwpose-l | 4.63 | 4.56 | 66 / 66 | |
| rtmpose-m | 3.48 | 3.48 | 63 / 63 | |

Goldens: all 56 rtmpose / rtmw / dwpose GPU goldens pass with FUSED_PRECISE off and on (golden2.log);
kernels_validated 28 passed (kv.log); CPU tests (cpu_tests.log): 2832 passed, the one failure is the pre-existing
tests/test_contract.py mlx import of insid3 (commit a784552bc, not this change).
