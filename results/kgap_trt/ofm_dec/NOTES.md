# OneFormer decoder masked cross-attention through SDPA (LOG 219)

2026-12-07, RTX 5060 Ti, base fab4d5ceb + diff. Ref oneformer-swinl-ade20k (the only OneFormer variant), kernels mode.

Before: transformers' 9 decoder layers run `nn.MultiheadAttention` with a bool block mask `[8 heads, 250, N]`
(the per-query mask repeated over heads) and `need_weights=True` (config `output_attentions: true`): the full-row
check (`sum` of the bool mask as int64, 3 ms at 1080p), the bool -> float mask, fp16 `baddbmm` scores
`[8, 250, 11520]`, softmax, bmm and the head-averaged weights.

After (`src/fastforks/shared/maskformer/__init__.py`, kernels mode only, plain torch ops):
`_prediction_heads_keep` returns a keep mask `[B, 1, Q, N]` (`~(sigmoid < 0.5)`, the same mask, not repeated);
`_oneformer_layer_keep` unmasks full rows with `any` and runs the cross-attention as projections + SDPA with the keep
mask (fused kernel, fp32 softmax/sums), no attention weights (`None` in the attentions tuple).
A/B through a temporary env switch FF_DEC_SDPA (removed before the commit; `ab.py`, `q0.sh` need it to re-run).

| | before | after |
|---|---|---|
| 1080x1920 whole call (EXTRA=mask_up) | 71.78 ms | 64.07 ms (-10.7 %) |
| 480x640 | 49.28 ms | 43.59 ms (-11.5 %) |
| peak over resident 1080p / 480p | 592.5 / 447.4 MiB | 428.9 / 321.5 MiB |
| first call | 0.34 s | 0.35 s |
| labels vs before (bench + 2 random) | | 0 differing on all |
| golden logits mean / p99 | 2.83e-5 / 0.000905 | 4.29e-5 / 0.00117 (bound 0.001 / 0.01) |

Rows `ab.log` / `ab.jsonl` (2 alternating runs each, median of 3 rounds x median of 5; the first block of ab.log is
the guard that raised on `output_attentions`, fixed). Final goldens (switch removed; card default and SEGON=mask_up)
pass, `tests.log`; rules `rules.log`: 28 known `test_kernels_validated` failures, 3570 passed.
Not applied to portable mode (its goldens / MLX twin unchanged); a candidate after a portable A/B.
