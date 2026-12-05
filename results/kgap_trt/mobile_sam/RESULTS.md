# mobile-sam / edgetam kernels: host gap (2026-12-05)

- Commit 85584bd33 (dev/v0.4.1), RTX 5060 Ti 16 GB, Linux, torch cu130, 1024x1024 bench input (one point prompt).
- Commands (capped unit + gpulock-low via `results/kgap_trt/ocr_v5rec/env.sh`):
  - `python results/kgap_trt/mobile_sam/graphon.py mobile-sam 1024 1024` (3 warm-ups, peak reset, median of 3 rounds x median of 5)
  - `python results/kgap_trt/mobile_sam/graphon.py edgetam 1024 1024`
  - `python results/kgap_trt/mobile_sam/cpuprof.py mobile-sam 1024 1024` (cProfile of 20 calls)
  - `python results/kgap_trt/mobile_sam/gaps.py mobile-sam 1024 1024` (profiler idle gaps)

## Finding

mobile-sam kernels is host-bound on Linux: wall 9.16-9.18 ms vs GPU kernel sum 6.56 ms. The encoder
(`SmallShapeGraphs`) and prompt-decode (`GraphCache`) graphs never replay on Linux because mobile-sam has no
`linux_graph_defaults.APPROVED` entry, so every call runs the TinyViT encoder and the mask decoder eagerly
(cProfile: encoder `eval_with_key` and the decoder transformer are most of the host time).

| model | 1024x1024 | ms | peak alloc MiB | peak reserved MiB | max abs diff |
|---|---|---|---|---|---|
| mobile-sam | default (Linux: eager) | 9.18 | 165.8 | 214.0 | |
| mobile-sam | graphs admitted (`allows` forced True) | 6.98 | 144.8 | 320.0 | 0.0 |
| edgetam | default (Linux: eager) | 6.76 | 171.0 | 244.0 | |
| edgetam | graphs admitted | 6.70 | 175.7 | 246.0 | 0.0 |

- mobile-sam: -24 % with bit-identical output, +106 MiB reserved (graph pools). TRT 4.99 ms (table_h).
- edgetam: no gain (its GPU time, fp32 fmha ~1.1 ms of 5.12 ms kernel sum, dominates); nothing to approve.
- No code changed: a new APPROVED graph entry is an owner decision.
