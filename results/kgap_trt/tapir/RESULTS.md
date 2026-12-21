# TAPIR / BootsTAPIR kernels: refinement correlation, mixer group sum, query chunks (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Bench input 480x854, 24 frames (the
registry bench video), median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset before the rounds.
Command: `D=results/kgap_trt/tapir PY=results/kgap_trt/waft/ab.py TAG=<tag> bash results/kgap_trt/lineart/ab.sh <ref> 480 854`
(before = git archive of the parent commit, after = the commit's tree). Table reference (table_h_2026-12-04): kernels
tapir 140.75 / bootstapir 190.66, compile 130.72 / 182.61 ms (the TRT rows run a different workload).

| commit | change | tapir ms | bootstapir ms | peak MiB | exact (tapir / bootstapir, px mean / p99) | file |
|---|---|---|---|---|---|---|
| 826776f90 | refinement correlations from cost volumes (one batched GEMM per frame, then `grid_sample` of the 1-channel map) | 132.71 -> 106.78 | 184.24 -> 136.71 | 282 -> 282 | 0.009 / 0.082, 0.022 / 0.095 | ab_2026-12-05t1 |
| 142687fca | mixer channel-group sum as 4-wide avg_pool x 4 | 106.00 -> 101.82 | 136.97 -> 132.01 | 282 -> 282 | 0.006 / 0.046, 0.021 / 0.095 | ab_2026-12-05t2 |
| 9e0291307 | query chunks `max(64, min(256, 6144 // frames))`, initialisation 16 at a time | 101.98 -> 90.50 | 132.22 -> 121.07 | 282 -> 283 | 0.011 / 0.075, 0.024 / 0.104 | ab_2026-12-05t3 |

Total: tapir 132.7 -> 90.5 ms (-32 %), bootstapir 184.2 -> 121.1 ms (-34 %), both below torch.compile. Goldens
(`tests/test_golden.py -k tapir`, portable + kernels) pass; targeted tests (tests/test_tracking*.py + policy/contract/docs)
pass except the 2 pre-existing mlx contract failures.

## Query-chunk sweep (big.py, 256 random queries, 480x854, kernels, ms / peak over resident MiB)

`python results/kgap_trt/tapir/big.py <ref> FRAMES QUERIES [chunk,initial_chunk]` on 142687fca (chunks patched).

| frames | (64, all) old | (64, 16) | (128, 16) | (128, 32) | (256, 16) | (256, 64) | (256, all) | (32, 16) |
|---|---|---|---|---|---|---|---|---|
| 24 | 101.8 / 282 | 98.5 | - | 92.2 | 90.5 | 93.1 | 95.5 / 730 | - |
| 48 | 200.1 / 489 | 194.1 | 190.4 / 379 | - | 202.4 / 494 | - | - | - |
| 96 | 405.1 / 946 | 399.5 / 608 | - | 424.9 | - | 443.4 | 443.7 / 2825 | 419.3 |

24 frames (256, 8): 92.8. 48 frames, 1024 queries: (64, all) 640.8 / 491, (128, 16) 602.9 / 379, (64, 16) 617.1.
Rule: chunk x frames ~ 6144 mixer rows, initial chunk 16 (the initial cost-volume pass's transient is what grows).

## Rejected

- Fixed query chunks without the initial chunk (ab_qc128 / ab_qc256, bench): 101.9 -> 96.1 / 95.8 ms but peak 282 ->
  417 / 730 MiB, and slower than 64 at 96 frames.
- Grouped conv for the mixer group sum: 1.9 ms per call (slower than `.sum(-1)`).

## Remaining (bprof, after 9e0291307)

ResNet layout transforms (nchw <-> nhwc) ~8.9 ms, mixer GEMMs ~25 ms, fp16 copies / repeat_interleave of the mixer
input; no further change made.
