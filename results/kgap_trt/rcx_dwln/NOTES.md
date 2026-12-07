# LOG 216: ReCoVEr ConvNeXt 7x7 depthwise conv + LayerNorm on the gated dw_conv lib

RTX 5060 Ti, base commit 32a48a01f, 2026-12-07. `dw_conv` is gated (not in the card): measured with `EXTRA=dw_conv`
(ab.py) / `SEGON=dw_conv` (goldens). No kernel binary changed (dw_conv build as LOG 209, recover_motion unchanged).

Change: `recover/model.py` `_prepare_dw_norm(conv, dw=...)` registers fp16 `[7, 7, C]` taps (`dw_w16`) when
`dw_conv` is on and C is in `dw_conv.LN_CHANNELS` (all recover widths: 96 / 192 / 384 / 768); `_dw_norm` then calls
`dw_conv.dw7_layer_norm` (16-byte aligned channels-last input), else the old `recover_motion.dwconv7_layer_norm`.

Microbench (mb0.py / mb0.log, recover-cx 1080x1920, the 26 dw+LN calls of one call):

| shape | calls | recover_motion dwln7_8 | dw_conv | err vs fp32 (max, mean): old / new |
|---|---|---|---|---|
| 96 x 270 x 480 | 3 | 718.6 us | 244.8 us | 0.026, 4.3e-4 / 0.0078, 2.4e-4 |
| 192 x 135 x 240 | 3 | 187.4 us | 134.8 us | 0.0036, 9.4e-5 / 0.0015, 4.3e-5 |
| 384 x 135 x 240 | 17 | 367.9 us | 248.0 us | 0.0022, 4.3e-5 / 0.0012, 2.2e-5 |
| 768 x 135 x 240 | 3 | 723.6 us | 525.4 us | 0.025, 2.5e-4 / 0.0081, 1.2e-4 |
| total | 26 | 11.14 ms (tiles 16 / 32: 11.50 / 11.79) | 6.93 ms | |

dw_conv is also closer to fp32 (its LN in fp32 from the fp16-rounded conv, as torch).

Whole calls (ab.py, protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; ab.log):

| ref | input | before | after | peak over resident |
|---|---|---|---|---|
| recover-cx | 1080x1920 | 52.02 ms | 48.16 ms (-7.4 %, TRT 47.5) | 453.5 MiB both |
| recover-cx | 540x960 | 12.98 ms | 11.92 ms (-8.1 %) | 33.8 MiB both |
| recover-rn | 1080x1920 | 30.62 ms | 29.67 ms (-3.1 %) | 328.0 MiB both |
| recover-mn | 1080x1920 | 22.43 ms | 21.51 ms (-4.1 %) | 223.0 MiB both |

Bench-input output vs before: max |d| 0.011 px, mean 1e-3 px (random-noise pairs diverge in the iterations, as any
rounding change). GPU goldens SEGON=dw_conv (golden.log): cx mean 0.00264 / p99 0.0081 (validated 0.00239 / 0.0075),
mn 0.00660 / 0.0192 (0.00663 / 0.0196), rn 0.00230 / 0.0093 (0.00229 / 0.0096), bounds 0.01 / 0.06. test_flow_recover
14/14 (GPU). CPU rule tests (cpu_tests.log): the 28 known kernels_validated failures only.

To publish: add `dw_conv` to the recover card's kernels list and re-record the three goldens (owner decision).
