# CoTracker3 correlation windows: `cotracker_window` (gated off, 2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux, capped `gpulock-low` units, base HEAD 08904b5ce. New binary
`cotracker_window@7c14b876fede` (`tools/build_kernels.py cotracker_window --cuda-home <pip nvidia/cu13, nvcc
13.0.88>`, sm_80/86/89/90/100/120 + compute_80). Not published: `FAST_WINDOW = False` in
`tracking/models/cotracker/model.py`, so nothing changes until it is uploaded.

What: every refinement iteration gathers each track point's 8 x 8 feature window per frame and level (24 calls per
offline clip) with `cotracker_corr.gather`, one thread per fp16 element (26.8 ms of 148 ms in the profile). `gather8`
copies 8 channels (16 bytes) per thread with the same clamped indices: a plain copy, so bit-equal. Falls back to
`cotracker_corr` for channels not divisible by 8 or unaligned features.

Commands: microbench `win_bit.py` (old vs new, `torch.equal` + timings); in-model
`WIN={0,1} PARITY=1 XENV="WIN PARITY" bash results/kgap_trt/ocr_v5rec/env.sh U win_ab.py REF:480x854` (`win_ab.py`
sets the gate, then runs the scratch `force_ab.py`: first call, 3 warm-ups, peak reset, median of 3 x 5). Raw rows:
`ab_2026-12-06.jsonl`.

Microbench (n 292 points x 24 frames, 128 channels, bit-equal): level 0 (120x213) 1.234 -> 0.566 ms, level 3
(15x26) 1.009 -> 0.278 ms.

| ref | input | gate off ms | gate on ms | peak alloc MiB | reserved MiB | first call s |
|---|---|---:|---:|---|---|---|
| cotracker3-offline | 480x854 | 147.898 | 131.399 | 665.8 -> 665.8 | 1124 -> 1124 | 0.373 -> 0.363 |
| cotracker3-online | 480x854 | 169.361 | 150.515 | 665.7 -> 665.7 | 968 -> 968 | 0.378 -> 0.375 |

torch.compile reference for offline: 134.9 ms (now below it). Graph vs eager identical (offline). GPU goldens with the
gate on (`win_golden.py`: gate on, card launch-declaration check skipped since the library is not on the cards):
cotracker3-offline / -online kernels 4 passed. `tests/test_cotracker_window.py`: equal to `cotracker_corr.window`
(8 / 128 channels, clamped borders, negative frame indices), declines 12 channels; 3 passed in 0.7 s.

## Fused correlation: `correlate` (gated off, `FUSED_CORRELATION`)

Same binary, rebuilt as `cotracker_window@19c4673f25d4`. `correlate` runs window gather + support GEMM +
interpolation per track point in one block (4 warps; grid points x frame chunks): the 8 x 8 x 128 window goes to
shared memory, the 64 x 49 correlation runs on `mma.sync m16n8k16` (fp16 in, fp32 accumulate), is rounded to fp16
like the matmul output, then the `interpolate` lerp writes the MLP row. The 134 MB gathered windows and 51 MB
correlations per 8192-row chunk are never written. Not bit-equal: the torch matmul (magma) itself matches the
f64-exact product rounded to fp16 on only 99.85 % of the values; the fused rows equal the three-step rows on 99.96 %,
max |diff| 0.0156 (1 fp16 ulp at |value| ~ 16). `_correlate` is now a `Core` method (the three steps);
`_KernelCore` takes the fused pass when the gate is on, else falls back.

Microbench (`corr_fused.py`, 128 channels): 136 points x 60 frames, level 0 120x214 1.604 -> 0.422 ms, level 3
0.329 ms (was 1.310); 341 x 24 frames 1.607 -> 0.442 ms.

| ref | input | window gate only ms | + fused ms | peak alloc MiB | reserved MiB | first call s |
|---|---|---:|---:|---|---|---|
| cotracker3-offline | 480x854 | 131.250 | 106.271 | 665.8 -> 665.8 | 1124 -> 968 | 0.360 -> 0.336 |
| cotracker3-online | 480x854 | 150.360 | 121.747 | 665.7 -> 665.7 | 968 -> 968 | 0.357 -> 0.347 |

(`FC={0,1} XENV=FC bash results/kgap_trt/ocr_v5rec/env.sh U fc_ab.py REF:480x854`; both gates vs none: offline
147.90 -> 106.27 ms, -28 %, compile reference 134.9.) Peak is set elsewhere (unchanged).

GPU goldens with both gates (`fc_golden_q.py`, prints the error rows; bound mean 0.0027 / p99 0.014 px):

| ref | window only mean / p99 | + fused mean / p99 |
|---|---|---|
| cotracker3-offline | 0.00146 / 0.00792 | 0.00150 / 0.00673 |
| cotracker3-online | 0.00172 / 0.01147 | 0.00154 / 0.01228 |

Pass with both gates (4 passed); the online p99 moves 0.0115 -> 0.0123 of 0.014 (fp16 rounding noise; offline p99
and online mean improve). Gates off: portable + kernels goldens 4 passed (the `_correlate` refactor).
`tests/test_cotracker_window.py::test_correlate_matches_three_steps` (rtol 2e-3, atol 2e-2, >= 99 % equal): 4 passed
in 1.2 s.
