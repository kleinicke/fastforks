# OneFormer query-transformer cross-attention in fp16 (LOG 218)

2026-12-07, RTX 5060 Ti, base 85ef5116f + diff (committed as the LOG 218 commit). Ref: oneformer-swinl-ade20k (the only
OneFormer variant), kernels mode.

Profile (`shp.py`, `shp.log`): the query transformer ran inside a float32 island; its 2 cross-attentions over the
1/4-scale memory (q 249, k/v 46080 tokens, 8 heads, d 32) took 8.2 ms of fp32 mem-efficient SDPA plus 2.1 ms of fp32
K/V projections at 1080x1920.

Change (`src/fastforks/shared/maskformer/__init__.py`, `_mha_cross_half`, kernels + fp16 only, plain torch ops so also
TRT-friendly): K/V projections with fp16 copies of the weights and SDPA in fp16 (the fused kernel keeps softmax and
sums in float32); Q and output projections stay float32. Masks / non-CUDA fall back to the float32 path.
A/B used a temporary env switch (FF_CROSS_HALF, removed before the commit; `ab.py`, `q1.sh` need it to re-run).

| | before | after |
|---|---|---|
| goldens (kernels, logits) mean / p99 | 3.65e-5 / 0.00197 | 2.83e-5 / 0.000905 (bound 0.001 / 0.01) |
| 1080x1920 whole call (EXTRA=mask_up) | 80.13 ms | 71.70 ms (-10.5 %) |
| 480x640 | 55.63 ms | 49.26 ms (-11.5 %) |
| peak over resident 1080p / 480p | 594.4 / 447.6 MiB | 592.5 / 447.4 MiB |
| first call | 0.35 s | 0.34 s |
| labels vs before (bench + 2 random) | | 0 differing on all |

Rows: `ab.log` / `ab.jsonl` (median of 3 rounds x median of 5, 2 alternating runs each). Final goldens (switch removed,
card default and SEGON=mask_up) pass identically, `tests.log`; CPU rule tests `rules.log`: 28 failed (the known
`test_kernels_validated` set), 3570 passed.

Next targets in the same profile (1080p): decoder masked attention `sum [8,250,11520]` 3.1 ms + baddbmm 1.4 ms +
masked_fill 0.9 ms, einsum post GEMM 6-7 ms, argmax 1.7 ms, direct_copy 4.2 ms (126 calls).
