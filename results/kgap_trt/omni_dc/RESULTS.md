# omni-dc kernels / portable: channels-last backbone, CNN parts in float16, 2026-12-06

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1, code commit c621eaad7 (before: be414beac).
Input: `fastforks._core.bench.bench_inputs` at 994x1482 (and 480x640 for the portable small row).
Gap at start (rescan/kernels_2026-12-06.jsonl, docs/data/speed_compile.jsonl): kernels 500.8 ms vs compile 410.9 ms.

## Profile (prof_kernels.log, op_prof_cl.log)

The RGB-D backbone ran in float32 (TF32) in NCHW: cuDNN paid nchwToNhwc / nhwcToNchw transposes around every conv
(~80 ms), plus separate bias adds (~39 ms) and ReLU (`clamp_min`, ~35 ms) at full and half resolution.
Channels-last alone removed the transposes (prof_kernels_cl.log, 500.9 -> 478.5 ms). cuDNN's fused conv+bias+ReLU
(conv_bench.log) helps only at 128 channels and is slower at 64, so it was not used.
range_probe.log (max |activation| over the bench input, 4 Middlebury and 4 NYUv2 images): the stem, ResNet stages,
`dec2` and the guidance / confidence heads stay below 1e3; the PVT stages and the decoders they feed reach 3e7.

## Change (c621eaad7)

`_half_cnn`: backbone channels-last; `conv1_rgb`, `conv1_dep`, `conv1`, `former.embed_layer1/2`, `dec2`, `gd_dec1/0`,
`cf_dec1/0` in float16 (`pure_half`); PVT stages, `patch_embed1` input and the other decoders stay float32. Used by the
kernels tier and by the portable float16 run on CUDA (MLX / CPU unchanged: fp32 backbone).

## Results

speed_check (lib side; protocol first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5).
Before = docs/data/speed.jsonl (210cf0134) and rescan/kernels_2026-12-06.jsonl (0471fda53); after = after_sc.jsonl.
Command: `OUT=results/kgap_trt/omni_dc/after_sc.jsonl MODES="kernels portable" bash results/kgap_trt/volume/sc.sh omni-dc`

| mode | input | before ms | after ms | first call s | peak alloc MB |
|---|---|---|---|---|---|
| kernels | 994x1482 | 500.80 | 319.67 | 0.933 -> 0.610 | 3779 -> 2640 |
| portable | 994x1482 | 558.42 | 394.64 | 0.946 -> 0.394 | 3849 -> 2670 |
| portable | 480x640 | - | 133.38 | 0.526 | 1334 |
| compile (ref) | 994x1482 | 410.85 | | | 4201 |

A/B with rescan/prof.py (native allocator; before = HEAD archive, after = working tree; same input):

| step | mode | before ms | after ms | peak over resident MiB | output vs before | file |
|---|---|---|---|---|---|---|
| channels-last only | kernels | 500.9 | 478.5 | 2824 -> 2841 | max 1.3e-2, mean 2.2e-4 | ab_cl |
| + float16 CNN parts | kernels | 500.8 | 319.7 | 2824 -> 1689 | max 3.8e-2, mean 8.6e-4, p99 7.7e-3 | ab_half |
| + float16 CNN parts | portable | 557.8 | 395.0 | 2894 -> 1721 | max 6.6e-2, mean 1.0e-3, p99 1.06e-2 | ab_half_portable |

Accuracy (tools/eval_prompt_depth, acc_after.jsonl; before = docs/data/depth_eval.jsonl):

| tier | NYU every4 AbsRel / d1 | iBims AbsRel / d1 | ms/img | peak alloc MB |
|---|---|---|---|---|
| kernels | 0.0232 / 0.9966 (=) | 0.0254 / 0.991 (=) | 120.4 -> 86.5 | 1774 -> 1323 |
| portable | 0.0231 / 0.9966 (=) | 0.0254 / 0.991 (=) | 165.0 -> 133.5 | 1771 -> 1335 |

Goldens omni-dc@1 (portable + kernels) pass; tests/test_depth_omni_cg.py, test_capture_native_ownership,
test_export -k omni (also --slow), policy / contract / docs (only the 2 known contract failures).

kernels is now 22 % below compile (319.7 vs 410.9 ms) with 37 % less peak memory.
