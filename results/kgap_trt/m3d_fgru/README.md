# Metric3D: the ConvGRU steps as CUTLASS convs with the gate math in the epilogues (2026-12-04, opus)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode, batch 1. Capped units under gpulock-low (`q63.sh`, `q64.sh`).
`ab_proc.py H W` runs base (`_fused_levels` patched to return None = the previous path) and new in one process, A B A B,
median of 9 per block. The resident model is 803 MB.

| input | base ms | new ms | peak over resident, base MB | new MB | depth rel. diff, max | normal p99 deg |
|---|---|---|---|---|---|---|
| 994x1482 | 104.03 / 104.75 | 95.71 / 95.75 | 318 | 401 | 6.6e-5 | 0.028 |
| 1080x1920 | 104.46 / 105.12 | 96.04 / 96.43 | 318 | 400 | 1.1e-4 | 0.028 |

TRT (fp16, same input) is 91.42 ms. The gap goes from 13 ms to 4.3 ms.

What changed (`src/fastforks/depth/models/metric3d/model.py`)
- `_FusedGRU` runs each GRU level as two `cutlass_conv` launches, the same kernels IGEV / RAFT-Stereo use.
  - Mode 0 (z|r conv): `z = sigmoid(.)`, then `r*h` goes into the q conv's input buffer.
  - Mode 1 (q conv): `h += z(tanh(.) - h)`, in place, and also into the z|r conv's input buffer.
- The `[h | x]` input buffers live for the whole decode.
  - An x input is written only when it changes: the pool2x / interp kernels write both buffers in one pass.
  - The 3x `_pack` cats per step are gone, as are the sigmoid / tanh / mul elementwise passes.
- gru08's 6-channel depth / confidence / normal input is padded to 8 zero channels, in the weights and in the buffers.
- Memory:
  - The conv biases are added in place into the context terms, which are not used again.
  - One z|r scratch buffer is shared by the levels.
  - Peak over resident is still +83 MB: the persistent `[h|x]` / `[r*h|x]` buffers.
- Card: `uses` gains `cnn_kernels`; kernels mode declares `cutlass_conv` and `igev`. The golden was re-recorded with
  `--record` and passes (`golden.log`).
- Test: `tests/test_metric3d_fused_gru.py` compares `_FusedGRU` against upstream `ConvGRU` for all three level shapes
  (atol 0.01 fp16), gpu + slow (`tests_gpu.log`). CPU policy / contract / docs tests pass (`tests_cpu.log`).
  - The vendored `ConvLoRA.reset_parameters` leaves the weights uninitialized, so the test re-initializes them.

Notes
- One run of the unit test hung until the 175 s timeout (3 s CPU, test 1 of 3). The rerun right after passed in 14 s, as did
  two earlier runs. No cause was found. If it recurs, look at it first.
