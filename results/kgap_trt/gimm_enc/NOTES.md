# gimm-vfi kernels: RAFT encoders and latent encoders on cudnn_hacc (O43, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, kernels mode, commit 0fe8ea0e2 + worktree (this change). Published libraries only
(`cudnn_hacc`): no new binary, no switch (`ab.py` toggles the convs back to cuDNN for the A/B).

## Change

After O42 (prof_after.log, `q132.sh`): 983 ms at 1080 x 1920, of which RAFT fnet 53 ms, cnet 2 x 45.7 ms,
`cnn_encoder` 2 x 33 ms, `res_conv` 40 ms (fp32-accumulate cuDNN, NCHW, ~70 ms of layout transposes). `Kernels` now
turns these four modules channels-last and runs their zero-padded convs (44) as `_hacc_conv` (float16 accumulation,
bias in the plan), as the decoder already did; the two reflect-padded output convs stay on cuDNN.

## Results (ab.log, `q133.sh` / `q134.sh`, `ab.py`; base / cl / hacc twice in one model instance)

| input | before ms | channels-last only ms | after ms | peak over resident MiB | max / mean diff |
|---|---|---|---|---|---|
| gimm-vfi-r 1080 x 1920 | 984 | 987 | 942 | 3086 -> 3056 | 3.1e-3 / 1.1e-4 (frame in [0, 1]) |
| gimm-vfi-r 540 x 960 | 237.9 | 236.8 | 226.6 | 1372 -> 1365 | 2.1e-3 / 1.1e-4 |

Channels-last alone gains nothing; the float16 accumulation does. No TRT row for gimm-vfi. Kernels goldens of
gimm-vfi-r and gimm-vfi-r-p pass before and after re-recording (golden.log). CPU checks (`cpu.sh`, cpu_tests.log):
5 failures, all pre-existing (test_contract mlx x2, `test_kernels_validated` isnet x2 and sam-3d-body-dinov3-h).

## Next (not done)

- RAFT fnet / cnet on the engine's encoders (`cutlass_conv` fused instance norm): the engine would have to return the
  intermediate NHWC features gimm's decoder consumes.
- Halo shrink of the banded sr_conv convblock (O41, ~19 ms).
