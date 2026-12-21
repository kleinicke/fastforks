# WAFT: narrow CUTLASS fused convs (2026-12-06)

RTX 5060 Ti (sm_120), base 3006512e5, change in this commit: `cnn_kernels.fuse_narrow(model, 48)` after
`prepare_generic` in `stereo/models/waft_stereo/kernels/inference.py` and `flow/models/waft/kernels/inference.py`.

Why: waft-stereo-s 994x1482 profile (`gap_scan2/prof.py`) had 213 separate `affine_act8` passes (19.2 ms of 204 ms):
the 48 / 96-channel cuDNN hacc convs (ResNet stages, resconvs, Mlp) wrote fp16 without bias, then an epilogue pass
added bias / residual (census: 143 bias-only, 70 with residual, all at 48-384 channels). `fuse_narrow` moves the
48 <= out < 128 convs (144 in waft-stereo-s, 65 in waft-a1) to CUTLASS narrow tiles with the epilogue fused.
Threshold 32 vs 48 measured the same (197.18 vs 197.25 ms); 96 gives nothing (only 10 convs).

Command (real admission, first call, 3 warm-ups, peak reset, median of 3x5; before = `git archive HEAD src` as SRC):
`bash results/kgap_trt/ocr_v5rec/env.sh wab results/kgap_trt/rescan/repin_ab.py REF:HxW`

| ref | input | before ms | after ms | change | peak alloc MiB | reserved MiB | first call s |
|---|---|---|---|---|---|---|---|
| waft-stereo-s | 994x1482 | 204.10 | **197.32** | -3.3 % | 838.6 -> 838.6 | 1050 -> 1050 | 0.306 -> 0.304 |
| waft-stereo-s | 1080x1920 | 304.13 | **293.38** | -3.5 % | 1105.9 -> 1105.9 | 1368 -> 1368 | 0.406 -> 0.395 |
| waft-stereo-b | 994x1482 | 280.48 | **273.32** | -2.6 % | 1304.5 -> 1304.5 | 1518 -> 1518 | 0.389 -> 0.378 |
| waft-a1 | 1080x1920 | 362.64 | **357.07** | -1.5 % | 1170.8 -> 1170.8 | 2390 -> 2390 | 0.456 -> 0.451 |

Not bit-equal (different conv engine; waft-stereo-s 994x1482 max |d disparity| 0.018 px, mean 0.0009 px vs before).
Goldens (`tests/test_golden.py -k "waft and kernels" --slow`): 10 passed; mean / p99 vs bounds: waft-stereo-s
0.00112 / 0.00314 (0.02 / 0.25), waft-stereo-b 0.00128 / 0.00419, waft-a1 0.00436 / 0.01751 (0.008 / 0.04; before
0.00434 / 0.01851), -kitti 0.00567 / 0.02475, -sintel 0.00341 / 0.01295.

Raw rows: `ab_2026-12-06.jsonl`.

## Mlp fc1 GELU in the CUTLASS epilogue (follow-up commit)

Epilogue census after the change above (`ep_census.py`, 994x1482): 130 separate passes left; 17 were the
`Mlp(use_conv=True)` fc1 GELU at 48 x 504 x 744 (fused only with `_wave`). Setting `fc1._wave` on the fused fc1
convs: waft-stereo-s 994x1482 197.23 -> **195.63 ms**, 1080p 293.38 -> **290.71**, waft-stereo-b 994x1482 273.32 ->
**269.09**; peak / reserved unchanged. Goldens: waft-stereo-s mean / p99 0.00136 / 0.0039, -b 0.0013 / 0.00407
(bounds 0.02 / 0.25), 4 passed. Left: 58 residual adds (`_resconv` c1 + skip: the CUTLASS epilogue has only the
ReLU residual mode, ~7 ms at 504 x 744) and the batch-2 encoder convs (`conv_fused` is batch 1 only).
