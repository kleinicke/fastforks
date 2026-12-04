# rtmo: neck convs on fp32-accumulate fused convs (pad_conv precise cfgs)

Status (2026-12-04, opus-a3abd159): committed on dev/v0.4.1, GATED OFF (`NECK_KERNELS = False`,
`HEAD_KERNELS = False` in src/fastforks/pose/models/rtmo/model.py). Needs the unpublished `pad_conv` binary
(`pad_conv@257900c10f53`, local build/kernels only); the card does not list it.

What: the RTMO neck (input_proj + CSPRep FPN / PAN, `Neck.fuse`) through `optimize` (fused conv + BN + act graphs)
with every `conv_fused` swapped for `shared.precise_conv.conv` (fp32 accumulation, one rounding; `precise_conv.rewrite`).
The fp16-accumulate fused convs alone were faster too but missed the keypoint bound (rtmo-t p99 0.2247 > 0.22,
golden3.log). The duplicate portable neck is stripped to the encoder part (`Neck.encoded`), so weights grow only +3-6 MB.
The head on the fused kernels (`HEAD_KERNELS`) gave ~0 (rtmo-l slower, ab3.log) and stays off.

To activate (next agent): build + publish pad_conv (see results/kgap_trt/rtmw_f32conv/NOTES.md), set
`NECK_KERNELS = True`, add `"pad_conv"` to the rtmo cards' kernels lists, re-record the 4 rtmo kernels golden pins.

Measured (RTX 5060 Ti, 1080x1920, bs 1, median of 30 x 2 interleaved, commit c8a396755 + this diff, 2026-12-04,
ab4.log / golden4.log, q97 in results/kgap_trt/rtmw_f32conv/q97.sh):

| ref | base ms | precise neck ms | peak over resident MB base -> new | weights MB base -> new | golden (kernels) |
|---|---|---|---|---|---|
| rtmo-t | 5.67 | 5.20 | 13 -> 9 | 14 -> 17 | PASS |
| rtmo-s | 5.65 | 5.29 | 31 -> 22 | 20 -> 23 | PASS |
| rtmo-m | 6.32 | 5.92 | 35 -> 26 | 44 -> 50 | PASS |
| rtmo-l | 7.93 | 7.81 | 38 -> 29 | 89 -> 93 | PASS |

Expected gain: -0.1 to -0.5 ms (-2 to -8 %), -9 MB peak; TRT rtmo-m 2.03 ms.
