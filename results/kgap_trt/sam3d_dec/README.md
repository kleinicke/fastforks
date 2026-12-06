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

## Decoder keypoint samples: channels as the batch (`net.sample`; `grid_probe.py`, rows `grid_ab.jsonl`)

Each decoder pass samples the [B, 1280, 32, 32] ray-conditioned features at the 70 keypoints 5 times. `F.grid_sample`
runs one thread per point that loops the 1280 channels (70 threads at one person: 0.22 ms, 2.9 ms a 1-person call).
With the channels as the batch (`features.view(1280, 1, 32, 32)`, the grid expanded with stride 0) it is one thread
per channel and point, bit-identical. Probe (contiguous features):

| B | plain ms | channels as batch ms | equal |
|---|---|---|---|
| 1 | 0.216 | 0.039 | yes |
| 5 | 0.230 | 0.065 | yes |
| 15 | 0.525 | 0.193 | yes |

CPU (OMP 4): B 1 0.217 -> 0.095 ms, B 5 1.38 -> 0.72 ms, bit-identical.

The real features are channels-last (`LayerNorm2d` returns a permuted view), so for B > 1 folding crops and channels
copies 5 MiB a crop: a first version did that and the 5-person call got 1.5 ms slower (`after`, `after_rep`). The
commit keeps the plain call for B > 1 (`after_b1`).

Whole call vs 4305a39fd (worktree), kernels (graphs forced as in the MHR rows):

| input | ms before / after | resident MiB | peak over resident MiB | diffs |
|---|---|---|---|---|
| camera 1 person | 128.04 / 125.33 | 2108.8 / 2108.8 | 36.4 / 36.4 | all outputs bit-identical |
| speed_check 360x640, 5 people | 470.74 / 471.16 | 2108.8 / 2108.8 | 166.2 / 166.2 | all outputs bit-identical |

Portable on CUDA: 886.46 / 885.96 ms (1 person), 3716.6 / 3719.4 ms (5 people); diffs vs before <= 2.4e-4 px, below
portable's own run-to-run noise (before vs before: keypoints 9e-3 px, `before_rep`).

Not done: `ln_pe_2(image_position)` is constant per layer, but caching it holds 60 MiB for ~0.45 ms; pass 4 could reuse
pass 1's image-side tensors (ray conv, ln2_2, K/V: ~1.3 ms a person), but the passes are separate CUDA graphs, so it
needs the K/V tensors (24 MiB a person) kept as graph inputs.
