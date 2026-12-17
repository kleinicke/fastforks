# GEM-X body on CUDA: GPU crop + GPU SOMA identity fit (2026-12-02)

GPU: RTX 5060 Ti 16 GB, torch 2.14.1+cu130. Commands: `./run.sh MODE DTYPE [--people N]` (bench.py: median of 20, warm-up, seeded; gpulock-low, 20 GB unit); standard protocol: `python tools/speed_check.py run --only gem-x-body@1 --modes portable kernels` (rows: speed_rows.jsonl, floor rows: floor_rows.jsonl, appended to docs/data/speed.jsonl). Commit base d117dc1fb + the GPU crop/fit change (see git log of dev/gemx-cuda).

Before (NumPy crop + NumPy fit), 1 person: kernels fp16 52.3 ms, portable fp16 67.9 ms, portable fp32 107.5 ms.

| mode | dtype | people | median ms | min ms | first call s | load s | peak alloc MiB | peak reserved MiB | keypoint dev mean/p99/max px |
|---|---|---|---|---|---|---|---|---|---|
| kernels | float16 | 1 | 21.0 | 21.0 | 0.42 | 4.9 | 1935 | 1990 | 0.023 / 0.083 / 0.111 |
| portable | float16 | 1 | 25.5 | 25.5 | 0.35 | 4.5 | 1935 | 2032 | 0.022 / 0.067 / 0.071 |
| portable | float32 | 1 | 79.8 | 79.6 | 0.43 | 4.6 | 3543 | 3624 | 0.006 / 0.018 / 0.019 |
| kernels | float16 | 4 | 49.2 | 49.0 | 0.44 | 4.6 | 1979 | 2134 | 0.041 / 0.098 / 0.102 |
| portable | float16 | 4 | 70.3 | 70.0 | 0.39 | 4.6 | 1978 | 2162 | 0.024 / 0.068 / 0.069 |

Golden tolerances (golden.toml, GPU): keypoints mean 0.05 px, p99 0.2 px: held in all rows.

Standard protocol rows (synthetic image, boxes one per 128 px of width; portable = fp32 default, kernels = fp16):

| mode | input | people | ms | peak alloc / reserved MB | noise |
|---|---|---|---|---|---|
| portable | 1080x1920 | 15 | 886.5 | 3879 / 3908 | 0.0002 |
| portable | 360x640 | 5 | 299.7 | 3603 / 3648 | 0.0022 |
| kernels | 1080x1920 | 15 | 155.1 | 2156 / 2268 | 0.0015 |
| kernels | 360x640 | 5 | 60.4 | 1986 / 2108 | 0.0006 |

GPU path equal to the NumPy path: gpu_equal.py (crop 0 diff on CPU, 7e-7 on GPU; fit rest shape 1.9e-6 m, bind 4.4e-6 m).

## After merging origin/dev/v0.4.1 (2026-12-02, RTX 5060 Ti, torch 2.14.1+cu130)

Merged the Mac agent's GEM-X work (NumPy host crop, MLX, golden from NVIDIA's code, `local_rotations` output) with the CUDA kernels mode and GPU crop/fit. Mac/CPU host path unchanged (CPU golden passes).
- `bench.py kernels float16`, 1 person: median 22.35 ms (21.0 ms before the merge; the pipeline now also returns `local_rotations`), peak 1935 / 1990 MiB, keypoint deviation 0.023 / 0.083 / 0.111 px.
- GPU golden (`pytest tests/test_golden.py -k gem-x --slow --record`, gpulock-low): CPU portable, GPU portable and GPU kernels pass; `[validated."gem-x-body@1"]` recorded (mean 0.0226 px, p99 0.0834 px).
- NVIDIA's golden npz (4193fed7...) is not on this machine. The run used a temporary reference: my earlier self-reference golden minus `joint_*`, plus `local_rotations` from the CPU host path (sha 673c72e8...). golden.toml keeps upstream's refs sha; the recorded [validated] block comes from that run.
- Rule tests (policy, contract, docs, testuser_fixes*, review*): 2905 passed.

## Post-merge follow-up (2026-12-02)
- Re-measured kernels fp16, 1 person (bench.py, gpulock-low): 22.46, 22.36, 22.35 ms; the pre-merge commit 46ce4cf25 measured now on the same GPU: 21.12 ms. So +1.3 ms (6 %) is real, not noise.
- Stages (stages2.py, ms): crop 1.04, network 13.36, SOMA body 7.32, camera/people 0.1. Returning `local_rotations` is not the cause: reusing the network's device tensors instead of a host copy changed nothing (22.33 / 22.37 ms, reverted). cProfile (prof.py) shows no single new hotspot; the cause is not found. The 15-person speed.jsonl rows are unchanged (a 6 % shift at 1 person is within what the protocol rows resolve poorly).
- test_kernels_validated[sam-3d-body-dinov3-h@1] fails because sam3dbody's golden.toml has no `[validated]` block (never recorded), with or without FASTFORKS_KERNEL_PATH; it needs a `--record` GPU golden run with the sam3dbody golden npz and gated weights, neither on this machine.
