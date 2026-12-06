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

Next: the correlation `matmul` (magma, 14.0 ms) and `interpolate` (9.2 ms) still read the gathered windows back;
a fused gather + GEMM + interpolate kernel would skip the 115 MB window round trip per call but is not bit-exact.
