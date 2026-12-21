# Kernel gaps round 2: LocoTrack and LVFace (2026-12-02)

RTX 5060 Ti, torch 2.14.1+cu130, branch `attempt/kgap2` (worktree `wt-kgap2`, off origin/dev/v0.4.1).
- Before: 80e4cefd4.
- After: 34ceca667 (LocoTrack) and 2790ac0f7 plus the comment refresh (LVFace).

Every run used gpulock-low inside a capped unit (`run.sh`). Protocol: `tools/speed_check.py`, with the first call, 3 warm-ups, a peak reset, then the median of 3 rounds x median of 5.

Units: ms, with (peak alloc / peak reserved MiB) in brackets.

## Speed and memory

| model, input | portable | kernels before | kernels after | compile |
|---|---|---|---|---|
| locotrack-s, 24x480x854, 256 queries | 143.0 (523 / 600) | 82.8 (485 / 558) | **58.1** (391 / 500) | 68.6 (696 / 754), first call 124 s |
| locotrack-b, same | 168.0 (535 / 596) | 107.5 (497 / 578) | **86.9** (431 / 542) | 78.1 (825 / 860), first call 133 s |
| lvface-t, 480x640 (to 112x112) | 3.44 (73 / 100) | 3.45 (73 / 102) | **0.76** (73 / 92) | 2.10 (105 / 122) |
| lvface-s | 3.65 (182 / 210) | 3.43 (183 / 212) | **1.18** (183 / 198) | 2.26 (214 / 226) |
| lvface-b | 7.64 (254 / 276) | 6.28 (255 / 278) | **1.78** (256 / 284) | 3.94 (287 / 312) |
| lvface-l | 6.94 (526 / 546) | 6.56 (527 / 546) | **2.61** (541 / 582) | 4.37 (572 / 592) |

- The first call in kernels mode is 0.41 s for locotrack-s and 0.13 s for lvface; compile needs 7-10 s for lvface and over 120 s for locotrack.
- Rows:
  - `speed_loco_before.jsonl`, `speed_loco_after.jsonl`, `speed_loco_final.jsonl` (commit 34ceca667), `compile_today.jsonl`.
  - `speed_lvface.jsonl`: default env, portable and compile.
  - `speed_lvface_graph.jsonl`: kernels and compile on the shipped graph-profile host runtime.
- What locotrack-b still costs: kernels is 11 % behind compile but uses 37 % less reserved memory and starts 300x faster. The rest of its GPU time is in frame_features and refine (cuDNN convs and sampling).

## LocoTrack (34ceca667)

Kernels mode (fp16) changed in three places:

1. **CMDTop on dense GEMMs.** The three 1x1-conv stacks run as dense GEMMs over padded 7x7 correlation patches (`_cmdtop`, `CORR_PAD=56`), with fp32 accumulation.
2. **One fused `initial_heat` kernel** (in `locotrack_sample`), one block per map. It does the bilinear upsampling of the low-res cost, the 3x3 heat conv, the argmax, and the 11x11 soft argmax, and it computes the six occlusion statistics. It replaces about 40 launches: the initial estimate drops from 15.9 to 1.5 ms (s).
3. **fp16 frame grids.** The unit-norm is computed in fp32 and written to fp16. A new `sample_half_xy32` keeps the fp32 sample coordinates. This removes the reserved-memory growth of step 1.

Accuracy:
- The goldens were re-recorded: s mean 0.00179 / p99 0.00755 px, b mean 0.00164 / p99 0.0084 px, both inside the tolerances 0.0036 / 0.021.
- Compared with portable fp32 on the bench input, there are 0 visibility flips. Tracks differ by mean 0.006 / p99 0.075 px (s) and mean 0.010 / p99 0.17 px (b), the same as the fp16 autocast path.
- New tests:
  - The fp16 `round_xy=False` sampler against fp32 grid_sample.
  - `test_initial_heat_matches_autocast_path`.

## LVFace (graph admission)

The kernels network already replayed from a `GraphCache`. Because no `_measured_graphs.APPROVED` entry existed, every call ran eagerly, and at about 3.4 ms that is host-bound.

Changes:
- New card option `cuda_graphs`, default true. With `false` the network always runs eagerly and no graph pool is kept.
- `APPROVED` entries for t/s/b/l at 480x640 (the bench size) and at 112x112 (aligned face crops), on `_TORCH_214_NATIVE`.
- The graph descriptors are bit-identical to eager (max abs diff 0.0). The LVFace GPU goldens pass (8/8).

Receipts are in `lvface_graph_admit.jsonl`, produced by `lv_admit.sh`, which runs `results/kgap/graph_admit.py` with `PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4`.

The speed_check graph rows use the same env plus `graphenv/sitecustomize.py`, which sets one torch thread (`speed_lv_graph.sh`). Under speed_check's default env (expandable segments, default torch threads) the runtime differs from the shipped profile, so kernels stays eager (3.4-6.6 ms, `speed_lvface.jsonl`).

## Not done

- zipdepth-base: kernels 2.735 ms vs compile 1.669 ms, not attempted.
- cfnet: kernels already beats compile.
