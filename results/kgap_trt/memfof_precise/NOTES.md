# memfof: ResNet block convs on pad_conv's fp32-accumulate fused conv

Status (2026-12-04, opus-a3abd159): committed on dev/v0.4.1, GATED OFF (`FUSED_PRECISE = False` in
src/fastforks/flow/models/memfof/model.py). Needs the unpublished `pad_conv` binary (`pad_conv@257900c10f53`).

What: the 52 non-hacc BasicBlock convs (context encoder, fnet stage 3; dilation 1, groups 1) run as one
`shared.precise_conv.conv` each (fp32 accumulation, bias + residual + ReLU on the fp32 sum, one rounding) instead of a
cuDNN fp32-accumulate conv + `raft_flow.bias_res_relu_` (two roundings).

Measured (RTX 5060 Ti, 1080x1920, kernels, median of 7 x 2 interleaved, commit c1d6617c9 + memfof diff, 2026-12-04,
ab.log / q98.sh):

| ref | base ms | precise ms | peak over resident MB | flow diff vs base px (max / mean / p99) |
|---|---|---|---|---|
| memfof | 217.70 / 217.77 | 213.91 / 214.09 | 530 -> 530 | 0.0079 / 0.00057 / 0.0028 |

Goldens with the switch on (golden.log): memfof, memfof-kitti, memfof-sintel PASS; memfof-spring FAILS
(mean |diff| 0.0010 vs its bound, the same margin the hacc prefix comment in model.py names). TRT 160.1 ms.

Expected gain: -3.7 ms (-1.7 %), peak unchanged. Before activation the spring bound needs a decision (re-record, or keep
fnet stage 3 on cuDNN: untested). The rest of the gap to TRT is the fp32-accumulate cuDNN convs of the update block
(cutlass_5x s16816 fprop, ~55 ms of 217) that miss the bound with fp16 accumulation.
