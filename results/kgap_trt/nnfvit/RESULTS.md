# nnfoundation-vit kernels: attention on flash_hacc at head width 72, 2026-12-06

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1, code commit 475500809 (before: 167b3cdbe).
Input: `fastforks._core.bench.bench_inputs` at 192^3 (24^3 = 13824 tokens, 40 blocks, 16 heads x 66).
Gap at start: kernels 1532 ms vs compile 1440 ms (TRT 7024 ms).

## Profile (prof_kernels.log)

Attention ran on PyTorch flash SDPA at head width 96 (66 padded): 1027 of 1533 ms GPU time.

## Attention shape benchmark (attn_bench.py, attn_bench.log; 1 x 16 x 13824 x 66, float16, one layer)

| backend | head width | ms | max err vs fp32 |
|---|---|---|---|
| SDPA flash | 72 / 80 / 96 / 128 | 25.60 / 25.59 / 24.96 / 35.82 | 1.0e-3 |
| SDPA cuDNN | 72-128 | 34.3-34.4 | 1.0e-3 |
| SDPA efficient | 72-128 | 74.0-82.4 | 1.0e-3 |
| flash_hacc fp32 scores, tiles 1 / 2 | 72 | 16.29 / 15.80 | 1.3e-3 |
| flash_hacc fp16 scores, tiles 1 / 2 | 72 | 14.19 / 12.32 | 5.9e-3 (rejected: mean error 7x) |

## Change (475500809)

kernels tier: q and k already come 72 wide from `vol_norm.rotary_padded66`; v is padded to 72 and attention runs on the
published `flash_hacc` (scores fp32, each 64-key P V partial fp16, running max / sums / O fp32; scale 1/sqrt(66)).
`flash_hacc` declared on the card (`[modes.kernels]`). Portable unchanged.

## Results

A/B (rescan/ab.py, native allocator, same input; ab_flash.jsonl, ab_flash_exact.log):

| mode | before ms | after ms | first call s | peak over resident MiB | output vs before |
|---|---|---|---|---|---|
| kernels | 1527.0 | 1134.6 | 1.652 -> 1.264 | 482.4 -> 479.8 | max 2.2e-2, mean 2.4e-4, p99 9.8e-4 |

speed_check (after_sc.jsonl; first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5):
`OUT=results/kgap_trt/nnfvit/after_sc.jsonl MODES=kernels bash results/kgap_trt/volume/sc.sh nnfoundation-vit`

| mode | before ms | after ms | first call s | peak alloc MB | compile ms | TRT ms |
|---|---|---|---|---|---|---|
| kernels | 1532.3 | 1134.3 | 1.642 -> 1.248 | 1483 -> 1481 | 1440.3 | 7024 |

Feature parity vs portable float32 on 8 TotalSegmentator cases (centre 192^3 crop; featparity.py, featparity.jsonl):

| variant | cos min | rel L2 mean | rel L2 max |
|---|---|---|---|
| kernels before | 0.99938 | 0.02159 | 0.0352 |
| kernels after | 0.99937 | 0.02150 | 0.0355 |
| portable fp16 (scale) | 0.99948 | 0.01715 | 0.0323 |

Goldens nnfoundation-cnn and nnfoundation-vit (portable + kernels) pass; policy / contract / docs tests.

## Remaining (prof_kernels_flash.log, 1134.9 ms GPU)

flash72 627.9 ms (40 calls), cutlass GEMMs 214 ms, fp32 layer_norm 62.5 ms, copies ~125 ms, addcmul 38.4, gate mul
22.6, silu 15.0, rotary 13.6: ~290 ms elementwise / norm / copy is the next target.
