# RT-DETR / D-FINE: SiLU in the fvm_conv epilogue + upsample2x (2026-12-04, opus-a3abd159)

Change: `Convs.conv_silu` (FusedConvs: fvm_conv act=3; DepthwiseConvs: dwconv act=3) used by `_rtdetr` ConvBn(silu) / RepVgg; FPN top-down upsample via `_convs.upsample2x` in rtdetrv2 and dfine (also deim, rtdetrv4).
Base commit d83b43d9f, RTX 5060 Ti, torch 2.14.1+cu130, kernels mode, eager, 800x1344 bench input; command: `scratch/kgap/q36.sh` = `gpulock-low timeout 175 python results/kgap_trt/rtdetr_silu/ab.py REF 800 1344 1` per line of refs.txt (base = conv then F.silu, F.interpolate).

| ref | input | GPU ms base | GPU ms new | change | eager ms base / new (pass 2) | peak alloc / reserved MB | outputs |
|---|---|---|---|---|---|---|---|
| rtdetrv2-s-coco | 1x800x1344 | 2.573 | 2.532 | -1.6 % | 8.04 / 7.69 | 128 / 168 -> 128 / 154 | DIFF |
| rtdetrv2-l-coco | 1x800x1344 | 4.688 | 4.648 | -0.9 % | 11.56 / 11.23 | 185 / 224 -> 184 / 222 | DIFF |
| rtdetrv2-x-coco | 1x800x1344 | 6.933 | 6.861 | -1.0 % | 13.25 / 12.79 | 250 / 292 -> 249 / 292 | DIFF |
| dfine-l-coco | 1x800x1344 | 5.472 | 5.454 | -0.3 % | 19.19 / 19.07 | 157 / 186 -> 157 / 186 | equal |
| dfine-n-coco | 1x800x1344 | 1.816 | 1.813 | -0.2 % | 12.31 / 12.40 | 79 / 96 -> 79 / 96 | equal |

rtdetrv2 outputs not bit-equal (SiLU on the fp32 accumulator instead of the rounded fp16 conv output): score max_abs ~1e-3, one box near the threshold moves; dfine/deim/rtdetrv4 equal (upsample2x only, dense convs on cudnn_hacc).
Goldens (kernels + portable) pass: rtdetrv2 s/m/ms/l/x, dfine n/s/m/l/x, deim n/s/m/l/x, rtdetrv4 s/m/l/x (tests.log). Unit test `test_conv_silu_matches_conv_then_silu` (6 cases) passes (tests_unit2.log; first run failed because the test conv weight was not channels-last).
