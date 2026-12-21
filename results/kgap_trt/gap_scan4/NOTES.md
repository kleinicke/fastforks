# Kernel-time scans of unclaimed kernels-mode refs (2026-12-04/05, Opus)

RTX 5060 Ti (sm_120), kernels mode, torch.profiler over 5 calls after 8+20 warm/timed calls
(`results/kgap_trt/gap_scan2/prof.py`). 1080p unless noted. Commits: gap_scan3 at e5475bcb1, gap_scan4 at 672db0146.
Commands: `q115.sh` (gap_scan3), `q119.sh` (gap_scan4), `../retinaface_leaky/q112-q114.sh`.

| ref | wall ms | GPU ms | launches | verdict |
|---|---|---|---|---|
| sea-raft-m-spring | 21.5 | 21.3 | 196 | convs already CUTLASS-fused; nothing cheap left |
| gmflow-scale1-things | 203.8 | 203.7 | 631 | fp32 global matching bound (below) |
| flowseek-t (after O38) | 161.5 | 162.4 | 865 | clamp 12.3 ms (86x), f16 copies 8.1, fp16 adds 6.9 (49x), indexed conv 18.6 |
| mvsplat-re10k 336x518 | 32.2 | 17.4 | 2047 | launch-bound; needs CUDA graphs, not kernels |
| realesr-general-x4v3 512 | 13.1 | 12.6 | 45 | stale TRT row; skipped |
| gem-x-body | 129.6 | 119.3 | 1556 | TRT row is backbone only; not comparable |
| sam3 1024 | 102.7 | 100.5 | 1810 | claimed elsewhere |
| retinaface-resnet50 | 11.1 | 10.7 | 150 | leaky epilogue needs fvm_r3 (Windows/compat manifest: off-limits) |
| retinaface-mobilenet0.25 | 3.6 | 1.5 | 161 | launch-bound; graph admission depends on the input signature |
| film | 200.1 | 200.4 | 446 | leaky epilogue gain < 2 %; skipped |

## gmflow-scale1 at 1080p: the next large item (not started)

Top kernels per call: flash attention (fp16 Transformer) 62.2 ms (24x), `expectation2` 34.7 ms (64x),
fp32 score GEMMs 45.3 ms (magma sgemm 25.5 + CUTLASS SIMT sgemm 19.8, 32x each), layer norm fp32 5.5, IN 5.4.

The global matching and the flow propagation (`model.py::_chunked`) are float32 by necessity: TF32 scores failed
6 of 9 goldens (LOG), and consumer Blackwell has no TF32 rate above plain fp32, so 3xTF32 does not help.
Each of the two `[32400 x 32400]` attentions writes its fp32 scores in 128 MiB chunks and `expectation2` reads them
back: about 4.2 GB written + 4.2 GB read per attention, ~17 GB per call, ~37 ms of DRAM at 448 GB/s.

Candidate (needs a new binary, gated): a flash-style fp32 kernel that computes a tile of scores (SIMT fp32 FMA,
C = 128 in registers/shared), keeps the running max / sum / two weighted sums per query row and never stores the
scores. The GEMM part is 2 x 268 GFLOP = 23 ms at the fp32 peak; at the current ~50 % SIMT efficiency it stays ~45 ms,
so the expected gain is the `expectation2` time plus the score writes: ~30-35 ms of 204 (15-17 %). Bit-exactness is not
possible (different summation order); the gate is the 9 gmflow/unimatch goldens and the float64 check in the
`_chunked` docstring (max error 5e-5 px). Done as O40 (gated `gmflow_match`, results/kgap_trt/gmflow_match/NOTES.md):
the attention alone 37.5 -> 23.7 ms, scale1 204.1 -> 171.5 ms.
