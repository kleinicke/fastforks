# Mask2Former decoder masked cross-attention through SDPA (LOG 220)

2026-12-07, RTX 5060 Ti, base 75e951887 + diff. Ref mask2former-swinl-ade20k (the only variant), kernels mode, card
default libs. The general form of LOG 219 (fix generally): `_mask2former_predictor` returns one block mask
`[B, 1, Q, N]` for all heads (same values, no head repeat); transformers' decoder loop keeps its full-row check on it
(8x smaller now); the layers' `cross_attn` runs through `_mha_block_mask` (projections + SDPA with the inverted mask,
no score matrix, no attention weights). A/B through a temporary env switch FF_M2F_SDPA (removed before the commit).

| | before | after |
|---|---|---|
| 1080x1920 whole call | 53.00 ms | 52.25 ms (-1.4 %) |
| 480x640 | 40.99 ms | 40.03 ms (-2.3 %) |
| peak over resident 1080p / 480p | 407.1 / 314.5 MiB | unchanged |
| first call | 0.30 s | 0.30 s |
| labels vs before (bench + 2 random) | | 0 differing on all |
| golden logits mean / p99 | 1.64e-5 / 0.000241 | 1.23e-5 / 0.000215 (bound 0.001 / 0.01) |

Smaller than OneFormer's gain: 100 queries, the cross-attention was not the big item. Rows `ab.log` / `ab.jsonl`;
final goldens (both families, card default and SEGON=mask_up) `tests.log`; rules `rules.log` (28 known failures).
