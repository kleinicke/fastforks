# CFNet kernels: residual adds in the conv epilogues (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Bench input 994x1482 (padded 1024x1536),
median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset before the rounds. Command:
`D=results/kgap_trt/cfnet PY=results/kgap_trt/waft/ab.py TAG=2026-12-05f1 bash results/kgap_trt/lineart/ab.sh
cfnet-sceneflow 994 1482` (before = HEAD de7afaaa5, after = the working tree, i.e. commit 43728c050).
Table reference (table_h_2026-12-04, other session): kernels 225.28 / compile 249.18 / TensorRT 170.89 ms.

Profile (bprof.py, kernels, before, this session 165.6 ms): kernel sum 165.4 ms, 816 launches; BatchNorm affine pass
after the cuDNN fp16-accumulate 3D convs (affine_act8) 104x 17.9 ms, PyTorch Mish 126x 15.5 ms, fp16 adds 38x 9.0 ms,
copies 4.5, nearest upsampling 4.2, the 3D convs / deconvs the rest.

| commit | change | ms | first call s | peak over resident MiB | file |
|---|---|---|---|---|---|
| 43728c050 | hourglass / hourglassup skip adds and the dres1 / confidence1 residuals in the last conv's BatchNorm epilogue (`cnn_kernels.conv_residual`, as psmnet / cas_gwcnet), Mish after them in place | 165.504 -> 160.069 | 0.327 -> 0.315 | 1028.9 -> 1028.9 | ab_2026-12-05f1.jsonl |
| 22d1483cb | feature decoder: the four `Upsample(2) + convbn 3x3` stages as one transposed conv each (`cnn_kernels.up_deconv`, as ben2) | 160.060 -> 154.680 | 0.325 -> 0.354 | 1028.9 -> 1029.9 | ab_2026-12-05f2.jsonl |
| 3c4656e78 | refinement stage volumes (65 / 33 channels) zero-padded to 72 / 40 (`cfnet_volume.volume(align=8)`), zero input weights in the first confidence conv: cuDNN's align-8 engines instead of align-2 + the NHWC padding pass | 154.366 -> 142.713 | 0.355 -> 0.289 | 1029.9 -> 874.2 | ab_2026-12-05f3.jsonl |

Not bit-exact (one fp16 rounding of conv + skip instead of two; deconv tap sums): before vs after mean 1.0e-3 / 1.3e-3 px,
p99 5.6e-3 / 5.8e-3 px, max 7.9 / 8.3 px at single ambiguous pixels (`ab_2026-12-05f1_exact.log`, `ab_2026-12-05f2_exact.log`); padded volumes (other cuDNN engine): mean 1.2e-3 px, p99 5.5e-3 px, max 3.5 px (`ab_2026-12-05f3_exact.log`). Goldens (portable + kernels) pass; test_cfnet_volume,
test_stereo_graphs, test_stereo_small_graphs, policy/contract/docs pass except the 2 pre-existing mlx contract failures.

Rejected: cuDNN tuned plans for all convs (`prepare_generic(..., tune=True)`): 142.754 -> 138.362 ms but first call
0.288 -> 5.411 s (`ab_2026-12-05f4.jsonl`).

Owner decision: a Mish code in the `igev` lib's affine_act8x epilogue (new binary) would fold the 126 Mish passes
(~15 ms, ~9 %) into the BatchNorm pass that already runs after every cuDNN 3D conv.
