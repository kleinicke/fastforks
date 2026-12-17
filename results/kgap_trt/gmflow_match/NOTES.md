# gmflow_match: global matching + propagation in one float32 pass (O40, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, kernels mode, commit f3e5520b6 + worktree (this change). Gated: `FUSED_MATCH = False`
in `src/fastforks/flow/models/gmflow/model.py` until the `gmflow_match` binary is published.

## What

`src/fastforks/kernels/gmflow_match/match.cu` (`match_fused`): for 128-channel float32 queries / keys (channel-major,
keys pre-scaled by 1/sqrt(C)) and two-channel values it computes `softmax(q k^T) v` without storing the `[N, M]` scores.
A block keeps 128 query rows (64 KB) in shared memory and streams 128-key tiles 32 channels at a time (register-staged
double buffer, 96 KB smem total, 1 block/SM, 197 registers, no spills); each thread owns an 8 x 8 score tile and an
online softmax (max, sum, weighted x / y) per row over its columns; the 16 threads of a row merge by shuffles.
It replaces `_chunked`'s score GEMMs (cuBLAS fp32 SIMT/magma) + `expectation2` (scale 1) or softmax + bmm (scale 2) for
both global attentions: the match (value = pixel grid) and the global flow propagation (value = flow).

## Results (ab.log, ab_bk16.log, variants.log)

| case (1080x1920) | base ms | gmflow_match ms | peak over resident MB | max / mean flow diff px |
|---|---|---|---|---|
| one attention, 32640 x 32640 tokens | 37.5 | 23.7 (BK=16: 24.6) | - | 1.4e-4 |
| gmflow-scale1-things | 204.1 | 171.5 | 479 -> 479 | 1.2e-4 / 5.8e-6 |
| gmflow-scale2-things | 530.7 | 450.6 | 1186 -> 1186 | 8.3e-3 / 1.0e-3 |
| gmflow-scale2-regrefine6-things | 835.9 | 753.9 | 1185 -> 1185 | 0.17 / 2.0e-3 |

TRT (table_h 2026-12-04): gmflow-scale1 188.5 ms -> the kernels row now beats TRT (171.5). scale2 has no TRT row (Myelin).
The attention runs at ~11.5 TFLOPS (48 % of the fp32 peak), the same efficiency as cuBLAS' fp32 GEMM on this GPU; the
gain is the removed score traffic (~17 GB per call) and the `expectation2` / softmax passes.

## Accuracy

Not bit-equal (other summation order, online softmax). `tests/test_gmflow_match.py` (GPU): error vs a float64
reference is at most 2x the chunked path's (or 2e-4 px) for ragged N / M, batch 2, 1-row and peaky scores: 5 pass.
Kernels goldens of all 9 gmflow refs with the switch on: 9 pass (golden.log, `golden_var.py 1 REF`; the declared-library
check is relaxed for the unpublished lib there).

## To activate (owner, at release)

Publish `gmflow_match@988c3da8d740` (BK=32, the committed source and manifest; build.sh),
add `"gmflow_match"` to `[modes.kernels] kernels` in `src/fastforks/flow/models/gmflow/card.toml`, set `FUSED_MATCH = True`,
re-record the 9 kernels goldens (`--record`) and rerun the gmflow speed rows.

## Commands

`build.sh` (capped unit), `q121.sh` (unit test + first A/B, BK=16), `q122.sh "BK=32"` (variant microbench),
`q123.sh` (A/B of 3 refs + 9 goldens), `cpu.sh` (CPU tests: 4 pre-existing failures, flash80 x2 and test_contract mlx x2).
