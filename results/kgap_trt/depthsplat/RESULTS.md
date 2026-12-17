# DepthSplat kernels: swin window attention fused, cuDNN masked attention, row-index keys (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Ref depthsplat-small-re10k, bench input
336x518 (the registry bench views), median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset before
the rounds. Command: `D=results/kgap_trt/depthsplat PY=results/kgap_trt/waft/ab.py TAG=<tag> bash
results/kgap_trt/lineart/ab.sh depthsplat-small-re10k 336 518` (before = HEAD, after = the working tree, i.e. the
commit). Table reference (table_h_2026-12-04): kernels 91.36, torch.compile 82.16, TensorRT 86.41 ms.

| commit | change | ms | first call s | peak MiB | file |
|---|---|---|---|---|---|
| 47140a05b | split-window attention as one SDPA over all windows (windows = heads, no score tensor) | 82.89 -> 70.94 | 0.656 -> 0.649 | 516.6 -> 516.4 | ab_2026-12-05d1 |
| bd3f2a36a | roll + window split as one gather per tensor (shared `multiview/_swin.py`) | 70.97 -> 69.38 | 0.648 -> 0.676 | 516.4 -> 516.4 | ab_2026-12-05d2 |
| 1d9cd2f04 | shift-masked call on cuDNN SDPA first (4-D mask; [8,4,640,4480] fp16 1.29 vs 3.04 ms memory-efficient) | 69.18 -> 66.96 | 0.671 -> 0.742 | 516.4 -> 516.4 | ab_2026-12-05d3 |
| a59a52dd7 | shared `swin_transformer`: neighbour keys / values by row index of the block input (no `[N*B, m, L, C]` stacks), mask cast once | 67.08 -> 65.11 | 0.745 -> 0.745 | 516.4 -> 516.8 | ab_2026-12-05d5 (d4: without the mask cast, 65.15) |

Total: 82.9 -> 65.1 ms (-21 %), below torch.compile (82.2) and TensorRT (86.4); peak unchanged; first call +~90 ms
(cuDNN builds an SDPA graph per new shape). Goldens (`tests/test_golden.py -k "mvsplat or depthsplat"`, portable +
kernels) pass at every step; `--slow tests/test_multiview_depthsplat.py` (incl. CUDA graphs vs eager) and
policy/contract/docs pass except the 2 pre-existing mlx contract failures. New tests:
`test_fused_window_attention_matches_split_windows`, `test_kernels_transformer_matches_upstream` (all views and
`nn_matrix`).

Note: `FASTFORKS_SDPA=torch` keeps the cuDNN-first order for the masked call (`sdpa.backends()` is None there).
