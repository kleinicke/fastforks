# metric3d-vit-large kernels: Readout broadcast add + Token2Feature on the channels-last token view (2026-12-04)

Upstream `Readout` adds an expanded copy of the class-token projection; `Token2Feature` makes an NCHW copy of the
token grid, which the cudnn_hacc convs then copy back to channels-last (twice per ResidualBlock input: conv1 and
downsample). `_readout_broadcast` adds by broadcasting; `_token2feature_nhwc` keeps the channels-last view (the
fractional-scale read_0 still projects before the nearest replication, like `_project_fine_features`).

GPU: RTX 5060 Ti, 994x1482 (internal 616x1064), one process, A B A B, median of 9 after 3 warm-ups (ab_proc.py, q67.sh).
Base commit fb29c4114 + working tree.

| | ms | peak over resident (MB) | copy traffic / call |
|---|---|---|---|
| base | 92.48 / 92.92 | 401 | 764 MB (m3d_ln/ops.log) |
| new | 91.27 / 90.90 | 401 | 425 MB (ops.log) |

Depth bit-identical (max rel 0.0); normal p99 0.028 deg (the acos of the normalized dot, rounding).
Golden `test_gpu[metric3d-vit-large@1-kernels]`: pass (golden.log). TRT row: 91.42 ms.
