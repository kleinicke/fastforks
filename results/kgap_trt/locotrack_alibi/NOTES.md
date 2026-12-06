# locotrack ALiBi bias as a 16-aligned SDPA mask: rejected (2026-12-06)

Idea (open item from LOG 164): pass the cached `[heads, T, T]` ALiBi bias of the fused temporal transformer
(`tracking/models/locotrack/model.py`, kernels) through `_core.layout.sdpa_mask`. That way SDPA's memory-efficient
kernel would not pad it on every call (T = 24 frames, not a multiple of 16), as TinyViT does (LOG 164).

- Before: `git archive HEAD` (7a97db0d3). After: the one-line change. RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.
- Command: `run_ab.sh` (`lineart/ab.sh` with `PY=locotrack_alibi/ab_track.py`, capped units under `gpulock-low`).
  Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Bench input 480 x 854 (24 frames).
- Rows: `ab_alibi.jsonl`, `ab_alibi_rep.jsonl`. Exactness: `ab_alibi*_exact.log` (tracks + visibility).

| ref | before ms | after ms | peak over resident MiB | tracks |
|---|---|---|---|---|
| locotrack-b | 67.296 / 67.321 (repeat) | 67.343 / 67.321 | 251.4 -> 251.4 | bit-identical |
| locotrack-s | 50.103 | 50.084 | 251.4 -> 251.4 | bit-identical |

Result: no gain, within noise, so the change was reverted. Why no gain:
- The temporal transformer runs once per 64-query chunk over 4 layers.
- So the per-call pad saved is a handful of microseconds in a 67 ms call.
- The call is GPU-bound in the backbone and refinement (the locotrack-b profile in LOG.md Item 32: 72.4 ms GPU over 3108 launches), not host-bound.
