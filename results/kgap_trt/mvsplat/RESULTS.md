# MVSplat kernels: swin window attention fused, row-index cross-view keys, cuDNN masked attention (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Ref mvsplat-re10k, bench input 336x518,
median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset before the rounds. Command:
`D=results/kgap_trt/mvsplat PY=results/kgap_trt/waft/ab.py TAG=<tag> bash results/kgap_trt/lineart/ab.sh mvsplat-re10k
336 518` (before = HEAD, after = the working tree, i.e. the commit). Table reference (table_h_2026-12-04): kernels
122.81, torch.compile 114.66, TensorRT 105.68 ms.

| commit | change | ms | first call s | peak MiB | file |
|---|---|---|---|---|---|
| d4169b389 | `TransformerLayer.window_attention` hook, the shared fused window attention (one gather + one SDPA) | 122.29 -> 111.13 | 0.642 -> 0.792 | 1005.6 -> 1005.6 | ab_2026-12-05m1 |
| 65bcec776 | cross attention: k / v projected once per view, neighbours read by row index (no `[N*B, N-1, L, C]` stacks per layer) | 110.75 -> 102.40 | 0.795 -> 0.788 | 1005.6 -> 1006.6 | ab_2026-12-05m3 (m2: same change, earlier run) |
| 1d9cd2f04 | shift-masked call on cuDNN SDPA first (4-D mask) | 102.68 -> 96.75 | 0.788 -> 0.862 | 1006.6 -> 1006.6 | ab_2026-12-05m4 |
| a59a52dd7 | transformer forward moved to the shared `swin_transformer` (with DepthSplat), mask cast once | 97.00 -> 96.53 | 0.739 -> 0.862 | 1006.6 -> 1007.6 | ab_2026-12-05m6 (m5 without the cast: 96.95) |

Total: 122.3 -> 96.5 ms (-21 %), below TensorRT (105.7) and torch.compile (114.7); peak +2 MiB; first call +~70 ms from
the cuDNN SDPA graph build (the "before" first-call values vary 0.64-0.80 s with process load time). Goldens
(portable + kernels) pass at every step; `--slow tests/test_multiview_mvsplat.py` incl. the new
`test_kernels_transformer_matches_upstream` and policy/contract/docs pass except the 2 pre-existing mlx contract
failures.

Remaining (oprof, after 65bcec776): plane sweep (custom kernel) 22.5 ms, fp16 casts ~8.7 ms, flash ~4.2 ms, cat ~4 ms.
Rejected: flash for head 0 + masked rest (2.86 vs 3.04 ms memory-efficient, superseded by cuDNN 1.29 ms).
