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

# Step 2: float16 LayerNorm and the SwiGLU epilogue, 2026-12-06

Code commits 0564d971a (LayerNorm) and ee838df13 (SwiGLU); before = 475500809. Same input, GPU, torch as above.

## Changes

- 0564d971a (all tiers, eager CUDA): LayerNorms of float16 activations (attention inner norm, MLP inner norm) run as
  one `F.layer_norm` on the float16 tensor with the float16 weights. PyTorch computes the statistics in float32 inside,
  so the output equals the previous `float()` -> layer_norm -> `half()` path bit for bit (ln_probe.py, ln_probe.log:
  width 1056 0.761 -> 0.154 ms, width 2816 2.034 -> 0.409 ms per call). Mixed float16 input / float32 weights is not
  supported by PyTorch on CUDA, hence the float16 weights.
- ee838df13 (kernels): the MLP gate / up projections are packed into one GEMM on the published `vit_gemm` with the
  SwiGLU epilogue (`silu(gate) * up`, rows in `vit_gemm.swiglu_rows` order); `vit_gemm` declared on the card. The
  packed weights are built from detached parameters (without `.detach()` the old fc1 parameters stayed alive through
  the autograd graph: resident 1079 -> 1560 MiB; with it 1086 MiB).

## Results

A/B (rescan/ab.py, same input; ab_ln16*.jsonl, ab_swiglu.jsonl, *_exact.log):

| change | mode | before ms | after ms | first call s | peak over resident MiB | output vs before |
|---|---|---|---|---|---|---|
| LayerNorm | kernels | 1134.1 | 1058.7 | 1.259 -> 1.184 | 479.8 -> 417.4 | bit-identical |
| LayerNorm | portable | 1801.6 | 1725.6 | 1.917 -> 1.846 | 509.4 -> 473.2 | bit-identical |
| SwiGLU | kernels | 1059.9 | 1011.1 | 1.184 -> 1.121 | 417.4 -> 417.5 (resident 1079 -> 1086) | bit-identical |

speed_check (after2_sc.jsonl, commit ee838df13; first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5):
`OUT=results/kgap_trt/nnfvit/after2_sc.jsonl MODES="kernels portable" bash results/kgap_trt/volume/sc.sh nnfoundation-vit`

| mode | before ms | after ms | first call s | peak alloc MB | compile ms | TRT ms |
|---|---|---|---|---|---|---|
| kernels | 1134.3 | 1010.6 | 1.248 -> 1.108 | 1481 -> 1418 | 1440.3 | 7024 |
| portable | 1801.6 (A/B) | 1725.5 | 1.825 | 1474 | | |

Goldens nnfoundation-cnn / nnfoundation-vit (portable + kernels) pass; tests/test_volume.py + test_usage_errors.py
(nnfoundation / volume: 72 passed); policy / contract / docs tests.

## Remaining (op_prof.py, op_prof_swiglu.log, kernels, CUDA self time)

flash72 ~628 ms, q / v / proj GEMMs 59.8, fc2 45.2, residual addcmul_ 38.3, chunked fp32 LayerNorm of the residual
(norm1 / norm2: layer_norm 20.5 + fp32 -> fp16 copies 49.8), k GEMM 18.3, MLP LayerNorm 14.7, rotary 13.7, v pad 11.0,
o reshape copy 6.0, attention LayerNorm 5.8 ms. Next: residual add + LayerNorm of the fp32 stream in one pass.

# Step 3: residual add + LayerNorm of the fp32 stream in one pass, 2026-12-06

Code commits aa4d8f8ef (kernel + wiring) and ead899918 (test_golden wrapper attribution); before = 21242825f.
Same input, GPU, torch as above.

## Change

New vol_norm kernel `vol_residual_ln_h` (one warp per row, 16 values per lane, width <= 2048): `x += gamma * branch`
(fp32 residual stream, in place), then LayerNorm(x) with fp32 statistics -> fp16, written over `branch` (no extra
activation; the first A/B with a new output buffer, ab_rln_newbuf*, cost +27.6 MiB peak). The ViT blocks use it for
norm1 / norm2 on CUDA fp16 (kernels tier only). vol_norm build b91bfc94b895 is local-only (upload at release); the
existing symbol hashes are unchanged.

Probe (rln_probe.py, rln_probe.log; 13824 rows): residual bit-identical to torch, y within 1 ulp (0.015 % of
elements differ); width 1056 with branch 0.902 -> 0.465 ms, without 0.530 -> 0.223 ms; width 2048 1.747 -> 0.895 ms.

## Results

A/B (rescan/ab.py, same input; ab_rln.jsonl, ab_rln_exact.log):

| mode | before ms | after ms | first call s | peak over resident MiB | output vs before |
|---|---|---|---|---|---|
| kernels | 1008.4 | 939.9 | 1.119 -> 1.064 | 417.5 -> 417.2 | max 2.1e-2, mean 2.3e-4, p99 9.8e-4 |

speed_check (after3_sc.jsonl; first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5):

| mode | before ms | after ms | first call s | peak alloc MB | compile ms | TRT ms |
|---|---|---|---|---|---|---|
| kernels | 1010.6 | 938.7 | 1.108 -> 1.05 | 1418 -> 1418 | 1440.3 | 7024 |

Feature parity vs portable float32 (featparity.jsonl, same ref dir for both rows):

| variant | cos min | rel L2 mean | rel L2 max |
|---|---|---|---|
| kernels before (21242825f) | 0.99937 | 0.02150 | 0.0355 |
| kernels after | 0.99941 | 0.02092 | 0.0343 |

stream=True equals the resident run bit for bit (stream_check.py, stream_check.log).

Tests: goldens nnfoundation-cnn / -vit (vit records re-recorded on vol_norm b91bfc94b895: mean 0.00665, p99 0.0305
px), tests/test_volume.py + usage (72 passed), policy / contract / docs (2 known unrelated failures).
test_kernels_validated first failed for every family calling vol_norm through wrappers (totalseg, nninteractive,
lineart: all symbols of the library counted as used). Root fix in tests/test_golden.py: `_used_symbols` attributes
symbols to the wrapper functions the family code names (`_wrapper_symbols`, test_wrapper_symbols); back to the 25
pre-existing failures of other agents' records (ben2, gmflow, moge, ppocr, sam-3d-body, segformer, triposr).

## Remaining (op_prof.py, op_prof_rln.log, kernels, CUDA self time)

flash72 628 ms of ~930 (67 %; already ~56 TFLOP/s), GEMMs ~250 ms (SwiGLU vit_gemm 78, fc2 45, q / v / proj 60,
k 18, others 63), vol_residual_ln_h 25.6, fp16 inner LayerNorms 35, rotary 13.7, gamma_2 addcmul_ 13.2, v pad / o
copies 17. Little elementwise left; further gains need a faster attention kernel.
