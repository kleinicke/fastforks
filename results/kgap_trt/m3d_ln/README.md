# metric3d-vit-large kernels: LayerNorm2d in fp16 on the channels-last view (2026-12-04)

Upstream `LayerNorm2d` permutes NCHW -> NHWC -> NCHW with two contiguous copies and runs in fp32 under autocast.
`_layer_norm_nhwc` (model.py) runs `F.layer_norm` in fp16 (fp32 statistics) on the channels-last view and returns
channels-last, the layout the cudnn_hacc convs read.

GPU: RTX 5060 Ti, input 994x1482 (internal 616x1064), one process, A B A B, median of 9 after 3 warm-ups (ab_proc.py, q65.sh).
Base commit 2f949135b + working tree.

| | ms | peak over resident (MB) |
|---|---|---|
| base (upstream LN) | 95.06 / 95.84 | 401 |
| new | 93.25 / 92.96 | 401 |

depth rel diff new vs base: mean 5.4e-6, max 9.7e-5; normal p99 0.028 deg.
Golden `test_gpu[metric3d-vit-large@1-kernels]` + test_metric3d_fused_gru: pass (golden.log, q66.sh);
CPU policy/contract/docs: 2787 passed (tests_cpu.log). ops.log: remaining copy traffic 764 MB per call.
