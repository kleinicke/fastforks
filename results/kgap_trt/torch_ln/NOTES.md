# fp16 LayerNorm in one read, bit-equal to `F.layer_norm`: `torch_ln` (gated off, 2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, capped `gpulock-low` units, base HEAD 85b12b4fd. New binary
`torch_ln@14774effda82` (`tools/build_kernels.py torch_ln --cuda-home <pip nvidia/cu13, nvcc 13.0.88>`,
sm_80/86/89/90/100/120 + compute_80, 1 MB a target). Not published: `TORCH_LN = False` in
`promptable_segmentation/models/sam3/fast.py`, so nothing changes until it is uploaded.

What: PyTorch's vectorized fp16 LayerNorm runs one 128-thread block a row, reads the row twice and divides in every
Welford step (IEEE `1/count`: 29 MUFU.RCP + 24 slow-path CALLs in SASS); [5184, 1024] takes 37 us, 3.4x a copy. Here
one warp does a row: lane l plays PyTorch's threads l + 32 j (j < 4) with their Welford states side by side (same fold
order, same shuffle tree, same cross-warp merge, so the same bits), keeps the row in registers (one read) and, for
C % 128 == 0, has every count as a compile-time constant (all divisions fold; 1 RCP left). Other C % 4 == 0 up to 4096
run a variant with run-time counts. `torch_ln.norm` falls back to `F.layer_norm` for anything else (fp32, odd C,
unaligned, no affine).

Kernel alone (`ln_probe.py`, `ln_probe.txt`; CUDA events median of 3 x 200 calls, "graph" = 50 calls in one CUDA graph
= GPU time without the Python launch cost). Bit-equality sweep: C = 4..296 step 4 and 384..4096, 3 magnitudes, eps
1e-5 / 1e-6, 0 mismatches.

| rows x C | torch us | torch_ln us (graph) | copy us (graph) |
|---|---:|---:|---:|
| 5184 x 1024 | 37.7 | 12.1 | 10.9 |
| 5184 x 256 | 21.4 | 4.6 | 3.2 |
| 4096 x 768 | 26.6 | 8.5 | 6.9 |
| 16384 x 384 | 74.5 | 18.0 | 13.4 |
| 1369 x 1024 | 11.1 | 4.9 | 4.7 |
| 4096 x 1280 | 32.4 | 12.5 | 11.1 |
| 2048 x 1536 | 17.8 | 9.2 | 6.9 |
| 65536 x 256 | 292.9 | 173.4 | 173.0 |

sam3 1024 kernels whole call (`../sam3_gemm/ab.py`, rows `../sam3_gemm/ab.jsonl`, tags `ln_*`; first call, 3 warm-ups,
peak over resident, median of 3 rounds x median of 5; gate set by `TORCH_LN=1`): the trunk's 65 LayerNorms plus every
`nn.LayerNorm` of the heads (`fast.layer_norm_forward`; fp32 and non-contiguous ones fall back).

| gate | ms (runs) | peak over resident MiB | raw 200-query scores / boxes / mask logits vs gate off |
|---|---|---:|---|
| off | 98.01, 98.17, 98.17 | 226.5 | - |
| on, trunk only | 96.75, 96.74 | 226.5 | 0 / 0 / 0 |
| on, trunk + heads | 96.35, 96.46, 96.57 | 226.5 | 0 / 0 / 0 |

-1.6 ms (-1.7 %), outputs bit-identical, so the goldens stay as recorded. First call 0.27 s either way. Tests:
`tests/test_torch_ln.py` (bit-equal at 9 widths incl. run-time-count ones, fallbacks).

To enable (with the next kernel upload, user decides): set `fast.TORCH_LN = True`, add `torch_ln` to the sam3 card's
`[modes.kernels] kernels`, add `torch_ln@<id>:sm_120` to the sam3 graph pins. Any other kernels-mode fp16 path can call
`torch_ln.norm` (or `override` its `nn.LayerNorm`s as sam3's `Kernels` does) with no golden change.
