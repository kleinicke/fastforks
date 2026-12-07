# LOG 205: Swin v1 window attention in one kernel (gated library `swin_attn`)

RTX 5060 Ti, base 5cdb5b9e3 + change, 2026-12-07.

## Why
`swin_v1.fast._attention` adds the `[nH, N, N]` relative position bias and the `[nW, N, N]` shift mask into a
materialised `[nW, nH, N, N]` fp16 mask and calls SDPA (efficient-attention backend, 144-token windows, head dim 32).
The mask add and the masked SDPA dominate ben2 / birefnet / rmbg-2.0 / inspyrenet's glue (census.log: 24-48 calls per
image). TRT fuses this.

## Change
`src/fastforks/kernels/swin_attn/` (build b555019b2ea8, local only; 72 regs, 0 spills, 28672 B static smem, 3 CTAs/SM):
- One CTA per (head, window), 9 warps x 16 query rows; cp.async loads of Q / K / V from the packed qkv views (no copies).
- QK and PV with mma.sync m16n8k16 (fp32 accumulation, P in fp16), online softmax over chunks of 6 n8 tiles.
- Bias read from the `[nH, 144, 144]` table (`__ldg` half2), the shift mask computed from the window's grid position
  (upstream's region labels), so the bias + mask sum never exists in memory.
- Output written as `[B, nW, N, nH, 32]`, the projection's input layout (no transpose).
- `swin_v1.fast(..., attn=)` takes the module; ben2, birefnet (+ rmbg-2.0) and inspyrenet pass it when the card lists
  `swin_attn` (no card lists it yet). Other shapes (birefnet-lite, window 7) fall back.

## Microbench (mb1.log, us per call; mb0.log: KC = 6 with 3 CTAs beat 2 CTAs and KC = 18 by 5-15 %)
| shape | shift | current | kernel |
|---|---|---|---|
| B5 3x3 nH16 | 0 / 6 | 242.6 / 307.7 | 63.4 / 63.0 |
| B5 11x11 nH4 | 0 / 6 | 811 / 974 | 227 / 229 |
| B1 22x22 nH6 | 0 / 6 | 978 / 1465 | 273.5 / 275.5 (~28 TFLOP/s, near DRAM bound) |
| B1 6x6 nH24 | 0 / 6 | 293 / 436 | 75 / 76 |

Errors against fp32 SDPA equal the current path's (max ~2e-3, mean ~1.1e-4).

## Whole call (ab.log / ab.jsonl, 1080x1920, kernels mode, protocol; before = card libs, after = + swin_attn)
| ref | before ms | after ms | gain | calls | peak over resident MiB | first call s |
|---|---|---|---|---|---|---|
| ben2 | 68.211 | 61.798 | -9.4 % (TRT 58.2) | 24 | 742.8 -> 742.8 | 0.340 -> 0.335 |
| birefnet | 81.602 | 71.035 | -12.9 % | 48 | 603.2 -> 601.3 | 0.326 -> 0.317 |
| rmbg-2.0 | 81.712 | 71.139 | -12.9 % | 48 | 603.2 -> 601.3 | |
| inspyrenet | 46.944 | 41.189 | -12.3 % | 24 | 869.2 -> 869.2 | |

## Exactness
Not bit-equal (different softmax order). Output vs before: ben2 max 0.084 / mean 1.3e-3, birefnet ~1e-7,
rmbg-2.0 ~1e-6, inspyrenet max 0.019 / mean ~1e-5. Goldens (golden.log, mean / p99, card libs -> + swin_attn):
| ref | card libs | + swin_attn | bound |
|---|---|---|---|
| ben2 | 1.433e-5 / 1.465e-4 | 1.507e-5 / 1.578e-4 | 2.4e-5 / 2.6e-4 |
| birefnet | 3.317e-6 / 2.56e-6 | 3.199e-6 / 2.32e-6 | |
| rmbg-2.0 | 8.498e-5 / 3.667e-4 | 8.421e-5 / 3.628e-4 | 1.3e-4 / 5.5e-4 |
| inspyrenet | 2.849e-5 / 6.98e-4 | 2.868e-5 / 7.16e-4 | 0.02 / 0.25 |
| inspyrenet-fast | 1.175e-5 | 1.2325e-5 | |
birefnet-lite unchanged (falls back). Fuzz `test_swin_attn` (9 seeds, shifts 0 / 6 / random, magnitudes 0.05-6) passes
(fuzz.log); CPU light (policy, contract, docs, kernels_structure, kernel_fuzz, cards) 2952 passed.

## Enabling
After publication add `swin_attn` to the four cards' `[modes.kernels]`, then re-record the validated builds and goldens.

## Side scans in this round
- flash_hh/mb0.log: flash64 hh runs at 72-77 TFLOP/s on the census shapes (SDPA 43-46), near this GPU's fp16 mma peak;
  deprioritized.
- gap7/prof1.log: per-kernel profile of the remaining kernels-vs-TRT gaps used to pick this target.
