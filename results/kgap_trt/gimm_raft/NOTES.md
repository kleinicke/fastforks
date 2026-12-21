# gimm-vfi kernels: RAFT update loop on the RAFT kernels engine (O42, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, kernels mode, commit b25ea92ed + worktree (this change). Published libraries only
(`cutlass_conv@988138e042cb`, `raft_flow`, `cudnn_hacc`): no new binary. Switch: `RAFT_ENGINE` in
`src/fastforks/interpolation/models/gimm_vfi/model.py` (on).

## Change

GIMM-VFI's flow estimator is the princeton RAFT-large (same layout as torchvision `raft_large`). Its update loop
(2 x 20 steps at 1/8, ~240 ms of 1182 ms at 1080p, fp32-accumulate cuDNN convs) now runs the RAFT family's kernels
engine: fp16 NHWC, `cutlass_conv` implicit GEMM with fused GRU epilogues, `raft_flow` correlation / flow head /
convex upsampling. The engine moved from `flow/models/raft/kernels/engine.py` to `src/fastforks/shared/raft_engine.py`
(families do not import each other); `Engine(..., encoders=False)` skips the encoder weights and `Engine.refine(f1, f2,
ctx, iters)` runs the loop on features computed by gimm's own fnet / cnet (whose intermediate features the decoder
needs). `_engine_state` maps gimm's update-block names to the torchvision names. Inputs below 16 cells at 1/8 keep the
module path.

## Results (ab.log, `q129.sh`, `ab.py`; A B A B in one model instance)

| case | before ms | after ms | peak over resident MiB | max / mean diff |
|---|---|---|---|---|
| gimm-vfi-r 1080 x 1920 | 1121 | 984 | 3086 -> 3086 | 3.1e-3 / 1.05e-4 (frame in [0, 1]) |
| gimm-vfi-r 540 x 960 | 259.0 | 237.7 | 1373 -> 1372 | |

No TRT row for gimm-vfi. Goldens (`q129.sh` / `q130.sh`, golden.log): raft-large and raft-small pass unchanged (not
re-recorded); gimm-vfi-r and gimm-vfi-r-p re-recorded with cutlass_conv in `[validated]` and pass. CPU checks
(`cpu.sh`, cpu_tests.log): 5 failures, all pre-existing (test_contract mlx x2, `test_kernels_validated` isnet x2 and
sam-3d-body-dinov3-h).

## Next (not done)

- fnet (53 ms) and cnet (2 x 45.7 ms) on the engine encoders: the engine's encoder would have to return the
  intermediate NHWC features gimm's decoder consumes (`return_feature`).
- Halo shrink of the banded sr_conv convblock (O41, ~19 ms).
