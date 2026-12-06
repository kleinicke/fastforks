# sam-3d-body-dinov3-h: MHR pose correctives as nonzero blocks (2026-12-06, opus-kgap2)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130. Base commit 30b7293d4 (before worktree), capped units under gpulock-low.

## The layer

`MHR.correctives` ends with `hidden [B, 3000] @ dense.T`, where dense is `[3 x 18439, 3000]` fp32 (633 MiB resident on
the device, 97.6 % zeros). `dense_blocks.py`: the nonzeros are exactly whole (vertex, 24-hidden-unit block) blocks.
x, y and z share the blocks. There are 61833 used blocks (at most 15 per vertex, mean 3.35) and no zeros inside a
used block. `ops.py` / `ops.log`: the dense GEMV is 1.57 ms per full-mesh call, bandwidth-bound.

## Probes (one layer, random ReLU hidden; `csr_probe.py`, `blocks_probe.py`; ms, peak over resident)

| B | dense | torch CSR | pairs bmm | chunks of 64 + segment sum (chosen) | chunks 64 + padded gather-sum |
|---|---|---|---|---|---|
| 1 | 1.58 | 0.157 (non-deterministic) | 0.31 / 6.6 MiB | 0.218 / 1.5 MiB | 0.121 / 3.9 MiB |
| 2 | 1.93 | n/a | 0.54 / 12.9 MiB | 0.272 / 3.0 MiB | 0.181 / 7.8 MiB |
| 8 | 1.97 | 0.94 (non-deterministic) | 1.38 / 51.9 MiB | 0.335 / 11.8 MiB | 0.467 / 31.2 MiB |
| 15 | 2.02 | 0.95 (non-deterministic) | 2.36 / 95.5 MiB | 0.328 / 22.1 MiB | 0.483 / 58.5 MiB |

- Max diff vs dense: 3.6e-7 (B 1) to 1.4e-6 (B 15). All block forms are run-to-run deterministic (5 repeats).
- Weights: 17.7 MiB with chunks of 64, 18.5 MiB with 128, 20.2 MiB with 256; 95.6 MiB if each block is padded to
  the busiest one (2784 vertices).
- The 1404-vertex keypoint subset stays dense: 0.03 ms dense vs 0.12 ms as blocks.

## Whole call (`mhr_ab.py`, rows `mhr_ab.jsonl`)

| mode | input | ms before / after | resident MiB before / after | peak over resident | load s |
|---|---|---|---|---|---|
| kernels | camera 1 person (graphs forced) | 129.08 / 128.24 | 2723.1 / 2108.8 | 36.8 / 36.4 | 3.26 / 3.22 |
| kernels | speed_check 360x640, 5 people | 470.87 / 470.59 | 2723.1 / 2108.8 | 168.1 / 166.2 | |
| portable | camera 1 person | 884.77 / 886.75 | 4355.2 / 3740.5 | 111.4 / 109.5 | 4.03 / 4.15 |
| portable | speed_check 360x640, 5 people | 3715.0 / 3718.7 | 4355.2 / 3740.5 | 536.1 / 535.1 | |

Diffs vs before:
- kernels: vertices <= 3.6e-7, keypoints_3d <= 3e-8, everything else bit-identical.
- portable: keypoints <= 2.3e-4 px, vertices 7.8e-7 (golden bound: mean 0.15 / p99 0.6 px).

## The MLX runner's NumPy body model (`host._BlockLayer`; `host_probe.py`, `host_ab.py`)

The same blocks in NumPy: one GEMM per hidden block over the vertices that read it, then `np.add.reduceat` per
vertex. On the CPU here (OMP 4, real weights, random parameters):

| | before | after |
|---|---|---|
| full-mesh call, 1 person | 26.67 ms | 5.47 ms |
| full-mesh call, 3 people | 53.07 ms | 12.16 ms |
| correctives alone, 1 person | 22.69 ms | 2.06 ms |
| correctives alone, 3 people | 47.07 ms | 5.94 ms |
| build | 0.005 s | 0.25 s |
| layer memory | 633 MiB (views of the MLX buffers) | 17 MiB |

- The 1404-vertex subset stays dense and is bit-identical.
- Max diffs: correctives <= 1.9e-6, vertices <= 1.5e-5 cm.
- The synthetic probe at 1 / 2 / 8 people: dense 23.8 / 45.2 / 43.9 ms, per-block GEMMs 2.0 / 4.3 / 12.1 ms,
  per-pair matmul 4.1 / 10.6 / 24.4 ms.
- Not run on a Mac (no MLX here): the MLX path goes through the same NumPy code.
