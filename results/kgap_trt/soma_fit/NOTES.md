# gem-x-body SOMA fit: `soma_fit` (gated off, 2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux. Capped `gpulock-low` units. Code commit d1a7c2ef1.

New binary `soma_fit@d0352cc540af`:
- Built with `build.sh`, i.e. `tools/build_kernels.py soma_fit --cuda-home <pip nvidia/cu13, nvcc 13.0>`.
- Targets sm_80/86/89/90/100/120 + compute_80; 0.3 MB.
- Not published: `FAST_FIT = False` in `pose/models/gemx/cuda.py`. The kernels runner copies it to `GpuFitter.fast`,
  so portable mode never uses it.

## Why

Profile of gem-x-body kernels at 1080x1920 (15 people, 2 chunks; `gemx/stages.py`, `gemx/ops.py`):
- The backbone (vit_gemm + cutlass fc2, ~80 TFLOP/s) is near the fp16 peak. The site TRT row is backbone-only, so
  that gap is scope.
- The SOMA identity fit's `GpuFitter.rotations` took 8.1 ms per call, plus 8 ms in timer-synced runs:
  - a `[B*M, 4787, 3, 3]` float64 product (168 MB) for the covariances
  - cusolver `gesvdjBatched` on 3x3 matrices (7.1 ms of GPU time per call)
  - ~30 small ops

## What

- `cov`: one block per (joint, person). It gathers the joint's near vertices and subtracts the centre in float32,
  as the torch path does. It then sums target (x) origin in float64 with a warp/block reduction. No intermediate.
- `kabsch`: one thread per row, `cuda._best_rotation` after the sum:
  - plane-normal term
  - flatness ridge
  - one-sided (Hestenes) Jacobi SVD in float64
  - R = u1 v1^T + u2 v2^T + det(V) (u1 x u2) v3^T, which equals U diag(1, 1, det(U V^T)) V^T without u3
- The child-joint fit (second `_best_rotation`, <= a few pairs per row) uses `kabsch` with the sum in-thread.
- Not bit-equal: different summation order and an own SVD.

## Results

Command: `bash results/kgap_trt/ocr_v5rec/env.sh soma results/kgap_trt/gemx/rot_ab.py results/kgap_trt/gemx/rot_ab.jsonl`.
Protocol: speed_check boxes, first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Peak is
allocated over resident. Raw rows: `gemx/rot_ab.jsonl`.

`fit.rotations` alone, on the captured meshes of one call:

| input | rows | torch ms | kernels ms | torch peak MiB | kernels peak MiB | max abs diff |
|---|---:|---:|---:|---:|---:|---:|
| 360x640 | 305 | 5.906 | 0.915 | 176.5 | 13.4 | 3.6e-15 |
| 1080x1920 | 488 | 8.121 | 0.912 | 274.6 | 13.9 | 3.0e-15 |

Whole call (gem-x-body, kernels mode):

| input | people | gate off ms | gate on ms | peak MiB off -> on | first call ms off -> on |
|---|---:|---:|---:|---|---|
| 360x640 | 5 | 48.538 | 43.219 (-11.0 %) | 183.2 -> 74.9 | 48.92 -> 43.22 |
| 1080x1920 | 15 | 129.351 | 116.636 (-9.8 %) | 288.6 -> 123.3 | 128.50 -> 114.87 |

Outputs, gate on vs off:
- keypoints, keypoints_3d, local_rotations, translation, shape/scale params and boxes are bit-identical.
- Vertices are within 6e-8 m. Gate off vs gate off differs by 1.2e-7 m between calls already, from the skinning's
  own non-determinism.

## Tests

`tests/test_soma_fit.py`, 2 passed in 2.1 s (0.9 s is the first test's cusolver / module load):
- `first` vs `_best_rotation` within 1e-12, with ragged counts 1 / 2 / 3 / 37 / 150 / 299 / 300 and flat and
  collinear sets.
- `rotation` vs `_best_rotation` on padded child pairs.

Policy / declaration / contract tests: 2859 passed.

GPU golden (`gemx/fit_golden.py`, gate via FIT=0/1) could not be run with the gate on or off:
- `golden/gem-x-body@1.npz` does not match golden.toml's sha256 (LOG 438).
- With the sha check skipped (`NOSHA=1`), the file still has the old output names (`joint_coords`,
  `joint_rotations`).
- The owner must regenerate it. The A/B above shows the gated outputs equal the current ones, vertices up to their
  run-to-run noise.

## To publish

- Upload the binary.
- Add `soma_fit` to the card's `[modes.kernels] kernels`.
- Set `FAST_FIT = True`.
- Re-record the golden validation.
