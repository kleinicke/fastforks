# ViTPose kernels: DARK blurs only the nine values it reads (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Bench input 1080x1920 (the task's
bench_inputs: 16 person crops at 256x192), median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset
before the rounds. Command: `D=results/kgap_trt/vitpose PY=results/kgap_trt/waft/ab.py TAG=2026-12-05v1_<ref>
bash results/kgap_trt/lineart/ab.sh <ref> 1080 1920` (before = HEAD, after = the working tree, i.e. the commit).
Table reference (table_h_2026-12-04): vitpose-plus-small kernels 5.99 / compile 7.54 / TensorRT 3.39 ms,
vitpose-base 11.86 / 16.39 / 8.88 ms.

Profile (bprof.py, kernels, before): kernel sum 5.31 ms; token GEMMs (fvm_conv) 2.36, deconvs 0.79, flash attention
0.48, LayerNorm 0.38, and ~0.6 ms in the DARK decode: the full [16, 17, 64, 48] maps blurred via 11-tap unfolds
(x * k materialised, two passes), clipped, logged and padded, of which DARK reads nine values per keypoint.

| commit | change | ref | ms | first call s | peak MiB | file |
|---|---|---|---|---|---|---|
| d93c4d26a | decode: blur only the 3 x 3 around the argmax (one gather of the 11 x 11 taps per neighbour, rows then columns as before; host `blurred_around` does the same) | vitpose-plus-small | 5.983 -> 5.516 | 0.388 -> 0.386 | 74.4 -> 74.4 | ab_2026-12-05v1_vitpose-plus-small.jsonl |
| d93c4d26a | same | vitpose-base | 11.801 -> 11.323 | 0.298 -> 0.313 | 79.5 -> 79.5 | ab_2026-12-05v1_vitpose-base.jsonl |

Shared by portable and kernels (all ViTPose variants). Old vs new decode on 20 x [16, 17, 64, 48] random maps with
border peaks (CPU): scores identical, max coordinate difference 3.8e-6 heatmap px (fp32 summation order). Goldens
(12: every vitpose variant, portable + kernels) pass; new `test_vitpose_decode_matches_the_full_blur` (vs host `dark`,
corner / edge peaks), tests/test_pose_heatmap_decode.py, test_vitpose_stream.py, policy/contract/docs pass except the
2 pre-existing mlx contract failures. The remaining TensorRT gap is in the GEMMs / LayerNorm (fvm_conv lib: not
changed) and the cuDNN deconvs.
