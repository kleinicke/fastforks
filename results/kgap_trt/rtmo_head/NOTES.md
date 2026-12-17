# rtmo neck/head portable fp16 convs: channels-last weights / padded odd output channels (negative)

opus-a3abd159, 2026-12-04, RTX 5060 Ti, 1080x1920, kernels, commit 5cb07b178 + experiment diff (reverted).
Profile (prof.log, q104): cuDNN layout transforms in the eager neck/head (rtmo-l: 104 nchwToNhwc + 52
tensorTransformGeneric + 85 nhwcToNchw, ~0.8 ms GPU), from NCHW weights on channels-last activations and the 1/4/17/vec
output-channel 1x1 convs. Variants (ab.py, `HEAD_LAYOUT`): 1 channels-last weights for every neck/head conv, 2 odd
output channels zero-padded to x8 (`shared/padded_conv.pad_out_channels`), 3 both. Wall = this bench (no graph
replay: the "pose-image" graph admission did not apply here, so wall is host bound); GPU = profiler kernel time.

| ref | v0 wall | v1 wall | v3 wall | v0 GPU | v1 GPU | v2 GPU | v3 GPU | peak v0 -> v1 MB |
|---|---|---|---|---|---|---|---|---|
| rtmo-t | 5.74 | 5.34 | 5.44 | 1.284 | 1.147 | 1.225 | 1.147 | 11 -> 10 |
| rtmo-s | 5.66 | 5.33 | 5.41 | 1.999 | 2.030 | 1.932 | 2.031 | 30 -> 27 |
| rtmo-m | 6.37 | 6.02 | 6.12 | 3.458 | 3.366 | 3.364 | 3.369 | 34 -> 30 |
| rtmo-l | 8.02 | 7.98 | 7.96 | 6.214 | 6.220 | 6.071 | 6.198 | 38 -> 34 |

Goldens (8 rtmo refs) pass for v3 and v2 (golden.log). Not adopted: the wall gain is saved host launches, which the
admitted CUDA graph (LOG item 2a: rtmo-t 2.31 ms) already removes; the GPU gain is -0.14 / +0.03 / -0.09 / -0.15 ms
(t/s/m/l, best variant per row differs), i.e. noise-level for s/m/l. Same finding as Sonnet's LOG item 43 ("rtmo
channels_last neck/head: no gain"). The padding helper moved to `fastforks.shared.padded_conv` (rtmpose uses it).
