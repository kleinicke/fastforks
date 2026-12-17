# rtmw-x-384: fp32-accumulate fused convs (pad_conv precise cfgs)

Status (2026-12-04, opus-a3abd159): code + build script + tests committed on dev/v0.4.1, GATED OFF
(`FUSED_PRECISE = False` in src/fastforks/pose/models/rtmpose/model.py). The `pad_conv` binary (`pad_conv@257900c10f53`,
local build/kernels only) is NOT published; the rtmpose card does not list it.

What: RTMW-X 384 runs its wide convs (Cin >= 64, `conv_accumulation_channels`) with fp32 accumulation for accuracy
(`_precise_conv`): a cuDNN conv, then `conv_ops.affine_act` (bias + act, one rounding), or conv + add_ + act when a
residual is present. `shared/precise_conv.py` instead calls `pad_conv`'s CUTLASS fp32-accumulating fused conv
(cfg 6 = 128x32 tile for 3x3 with K <= 160, cfg 7 = 64x64 otherwise; `pad_conv.precise_cfg`) with bias, residual and
relu6 / SiLU / hardswish on the fp32 sum and one rounding to fp16; stride and padding supported, the output may be a
channel slice of a channels-last buffer (`conv_fused_into`).

To activate (next agent):
1. `tools/build_kernels.py pad_conv` (all arches) + publish with the next kernel upload (user decides).
2. Set `FUSED_PRECISE = True`; add `"pad_conv"` to the rtmw-x-384 kernels list in src/fastforks/pose/models/rtmpose/card.toml.
3. Re-record the rtmw-x-384 kernels golden pin (kernels_validated), GPU tests tests/test_pad_conv.py.

Measured (RTX 5060 Ti, 1080x1920, bs 1, median of 30 x 2 interleaved, commit c8a396755 + this diff, 2026-12-04,
ab.log / q97.sh):

| ref | base ms | fused precise ms | base peak over resident MB | new peak MB | golden (kernels) |
|---|---|---|---|---|---|
| rtmw-x-384 | 36.71 / 36.82 | 35.04 / 35.06 | 195 | 161 | PASS both (golden.log) |

Per-shape conv sum of one call (shapes_ab.log, q95): cuDNN 22.48 ms vs the precise_cfg rule 17.97 ms (best per shape
17.84); max error vs float32 ~0.008 (fp16 rounding). Expected gain: -1.7 ms wall (-4.6 %), -34 MB peak; the wall gain is
below the conv-sum gain (prof.py: pending profile). Keypoints vs base on the random bench image: mean 1.67 px (low-confidence
peaks on noise; the golden bound passes). tests/test_pad_conv.py: 48 passed on GPU (tests_gpu.log).
