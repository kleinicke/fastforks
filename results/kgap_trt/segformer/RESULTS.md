# SegFormer kernels: residual adds fused with the next LayerNorm (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Bench input 1024x2048 (network at 512x512),
median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset before the rounds. Command:
`D=results/kgap_trt/segformer PY=results/kgap_trt/waft/ab.py TAG=2026-12-05s1_<ref> bash results/kgap_trt/lineart/ab.sh
<ref> 1024 2048` (before = HEAD 255c945dc, after = the working tree, i.e. commit 189afd3c1).
Table reference (table_h_2026-12-04, other session): b5-face-parsing kernels 9.53 / compile 13.27 / TensorRT 7.03 ms,
b2-clothes 3.85 / 4.85 / 3.33 ms.

Profile (bprof.py, b5-face-parsing kernels, before): kernel sum 7.92 ms, 806 launches; LayerNorm 161x 1.33 ms,
wmma GEMMs 1.10, depthwise conv + GELU 1.05, flash attention 0.84, fp16 residual adds 104x 0.16, copies 0.19.

| commit | change | ref | ms | first call s | peak over resident MiB | file |
|---|---|---|---|---|---|---|
| 189afd3c1 | each block's two residual adds + layernorm_after / next layernorm_before (stage norm after the last block) as one `window_norm.add_layer_norm` pass (fp32 affine copies) | segformer-b5-face-parsing | 7.991 -> 7.301 | 0.060 -> 0.065 | 68.2 -> 68.2 | ab_2026-12-05s1_segformer-b5-face-parsing.jsonl |
| 189afd3c1 | same | segformer-b2-clothes | 3.470 -> 3.012 | 0.084 -> 0.088 | 68.1 -> 68.1 | ab_2026-12-05s1_segformer-b2-clothes.jsonl |

Kernels mode only (all SegFormer variants). Outputs bit-identical before vs after (`*_exact.log`, max 0). `window_norm`
(published lib, used by BiRefNet) added to the card's kernels list. Goldens (8: every segformer, portable + kernels)
pass; tests/test_seg_labels.py, policy/contract/docs pass except the 2 pre-existing mlx contract failures.
