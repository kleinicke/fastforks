# LOG 206: ben2 decoder cross-attention on a d = 128 flash kernel with fp16-accumulate P V (gated library `attn128`)

RTX 5060 Ti, base b5406defd + change, 2026-12-07.

## Why
With swin_attn on (LOG 205), ben2's largest kernel was PyTorch's hd128 flash kernel (`ben2_glue/prof0.log`: 9.5 ms
over 16 calls at 1080x1920). The MCRM / MCLM decoder blocks run single-head `nn.MultiheadAttention(128, 1)`: per
image 8 calls of Lq 16384 x Lk 5376 (45 GFLOP each), 4 x 4096 x 1344, 4 x 1024 x 336, 4 x 256 x 64, 1 x 256 x 276
(census in `ben2_glue/prof0.log`). PyTorch's kernel runs at ~39 TFLOP/s with fp32 accumulation; on GeForce GPUs
fp16-accumulate mma runs at twice that rate.

## Change
`src/fastforks/kernels/attn128/` (build 2d2f24c4513e, local only; 168 regs, 64 B stack, 32 KiB static smem,
3 CTAs/SM):
- 4 warps x 16 query rows, 64-key tiles, Q fragments in registers, one K and one V tile in shared memory
  (V_j loads behind Q K_j^T, K_j+1 behind P_j V_j), zero-filled tails for any Lq / Lk.
- Scores in fp32 (mma f32), online softmax in fp32 (exp2), P in fp16; each tile's P V partial is an fp16 mma chain
  from zero (4 k16 steps), added into the fp32 output.
- Strided `[BH, L, 128]` views: k and v are read straight from the packed kv projection (PyTorch copies them).
- ben2 `Kernels`: when the card lists `attn128`, each single-head d = 128 MultiheadAttention gets a forward with
  PyTorch's projections (`_in_projection_packed` order, the output linear) around the kernel; weights requested,
  other dtypes or devices use the module's own forward.

## Microbench (mb0.log / mb1.log, us per call, randn q / k / v)
| shape | SDPA | all fp32 (same kernel) | kept (fp32 S, fp16 PV) | fp16 S per k32 / k128 |
|---|---|---|---|---|
| 16384 x 5376 | 1150 (39 TF) | 1106 | 783 (58 TF) | 737 / 686 |
| 16384 x 5376 B2 | 2325 | 2055 | 1446 (62 TF) | 1379 / 1307 |
| 4096 x 1344 | 79 | 81 | 57 | 54 / 50 |
| 1024 x 336, 256 x 64 / 276 | 28-34 | 25 | 25 | 25 |

Errors against fp32 SDPA (mag 3: max / mean): SDPA 4.1e-3 / 3.3e-4, kept 7.5e-3 / 3.6e-4, fp16 scores 6.6e-2 /
2.3e-3 (k32) and 0.19 / 6.2e-3 (k128): fp16 scores dropped (9-17x the mean error for 6-12 % more). Registers capped at
168 (3 CTAs/SM) beat 249 (2 CTAs/SM): 783 vs 819 us.

## Whole call (ab.log / ab.jsonl, ben2 1080x1920, kernels mode, protocol; before = card libs + swin_attn)
| | ms | rounds | peak over resident MiB | first call s |
|---|---|---|---|---|
| before | 61.775 | 61.598 / 61.775 / 61.791 | 742.8 | 0.333 |
| + attn128 | 58.689 (-5.0 %, TRT 58.2) | 58.605 / 58.689 / 58.696 | 742.8 | 0.289 |

21 attn128 calls per image. Not bit-equal: alpha vs before max 1.7e-2 / mean 2.0e-4 (bench input), 9.5e-3 / 1.6e-4
and 8.6e-3 / 1.9e-4 (random inputs).

## Exactness
ben2 GPU golden (golden.log, mean / p99): + swin_attn 1.5074e-5 / 1.5778e-4 -> + attn128 1.5204e-5 / 1.6191e-4
(bound 2.4e-5 / 2.6e-4). Fuzz `test_attn128` (9 seeds: Lk 1, partial tiles, batch 1-2, magnitudes 0.05-3) passes
(fuzz.log); CPU light (policy, contract, docs, kernels_structure, kernel_fuzz, cards) 2954 passed.

## Enabling
After publication add `attn128` (with `swin_attn`) to ben2's `[modes.kernels]`, then re-record the validated builds
and goldens. Other MultiheadAttention users in the repo have head dim 64 or several heads; not wired.
