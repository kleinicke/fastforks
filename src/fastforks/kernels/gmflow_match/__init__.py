"""Global matching of float32 features in one pass, without storing the `[N, M]` scores (`match.cu`).

`match_fused(qt, kt, v, out, n, m)`: `out[b, i] = sum_j softmax_j(q_i . k_j) v_j` for 128-channel queries `qt`
`[B, 128, N]` and keys `kt` `[B, 128, M]` (channel-major, keys pre-scaled), two-channel values `v` `[B, M, 2]` and
`out` `[B, N, 2]`, all float32 and contiguous. Grid `(ceil(N / 128), B)`, 256 threads, `SMEM` bytes of shared memory.
"""

from pathlib import Path

from fastforks._core.kernels import cubin_library

CHANNELS = 128  # fixed: the kernel's feature width
ROWS = 128  # fixed: query rows per block
SMEM = (128 + 2 * 32) * 128 * 4  # fixed: the queries plus two 32-channel key stages
SIGNATURES = {"match_fused": "ppppii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
