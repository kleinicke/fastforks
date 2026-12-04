# monster_gwc `selective_cl`: channels-last selective group-wise correlation (2026-12-04)

- Commit: cfa827e59 + working tree (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130, CUDA 13.0,
  monster_gwc build 24a1ada15c90 (was b5c19090d4db).
- Change: `src/fastforks/kernels/monster_gwc/correlation.cu` adds `selective_cl`, a thread-per-pixel kernel that
  reads 4 channels per bilinear corner with one 8-byte load (`uint2` -> two `__half2`) when both features are
  channels-last (C stride 1, 8-byte aligned, other strides % 4 == 0, C/groups % 4 == 0, C/groups <= 32). Same
  arithmetic order as `selective_px` (bit-identical); other layouts keep `selective_px` / `selective`.
  Dispatch in `monster_gwc/__init__.py`.
- Test: `tests/test_stereo_monster_gwc.py::test_selective_channels_last_matches_nchw` (3 shapes, samples with NaN, inf
  and out-of-range positions; `torch.equal` against the NCHW path). All 5 tests pass.
- Command: `gpulock-low .venv/bin/python results/kgap_trt/monster_gwc/ab_gwc.py rt-monster-plusplus-mix-all H W`
  in a capped unit (`scratch` queue q9). One process, variants px, cl, px, cl; ms = median of 7x5 calls (kernels mode,
  eager: graphs only <= 700k px); selective ms from the profiler. Raw rows: `monster_gwc/ab_gwc.jsonl`.

| input | px ms | cl ms | change | selective kernel ms px -> cl | peak alloc / reserved MB px -> cl | output hash | TRT ms |
|---|---:|---:|---:|---|---|---|---:|
| 994x1482 | 67.76 / 67.79 | 57.78 / 57.82 | -14.7 % | 11.67 -> 1.69 | 823 / 1086 -> 824 / 1058 | equal | 44.1 |
| 1080x1920 | 101.02 / 100.82 | 87.02 / 86.97 | -13.8 % | 16.35 -> 2.33 | 1160 / 1490 -> 1159 / 1506 | equal | |

Kernels/TRT ratio at 994x1482: 1.54 -> 1.31. Remaining GPU time (57.7 ms, 1424 launches; profile in q9 output
`scratch/kgap/out/rtprof.txt`): cuDNN/cutlass convs ~20 ms, cat 5.0 ms (54x), copy_ 5.7 ms (142x, mostly 1/4-res
1-channel maps), ViT addmm 3.0 ms, flash attention 2.9 ms, bilinear upsample 2.1 ms.
