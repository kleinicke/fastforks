# maskformer masked cross-attention split-KV (LOG 231, rejected, 2026-12-07)

Idea: the decoder's masked cross-attention (250 queries, 8 heads, d = 32, boolean keep mask) runs on the
memory-efficient kernel with one block per 64 queries and head (32 blocks on 36 SMs). Split the keys into 4 chunks run
as the batch of one `_scaled_dot_product_efficient_attention` call (strided views of k / v / the bias), merged by the
log-sum-exp in float32. Note: a query row with no kept key in a chunk returns output 0 AND lse 0 (not -inf), so the
merge must zero its weight from the mask (first microbench run without that: error ~2).

Microbench `mb0.py` / `mb0.log` (CUDA events, us): N = 11520: 622 -> 397-404 (S = 4..16), cuDNN 471; N = 2880: 194 vs
306 (split) / 185 (cuDNN); N = 720: 90 vs 313. Error vs float32 1.4-1.9e-4 (fused call 1.3e-4).

Whole call (`ab.py`, `q2.sh`, rows `ab.jsonl` / `ab.log`; split for N >= 8192), median ms before -> after:

| model, input | kernels card | +swin_attn | portable |
|---|---|---|---|
| oneformer 1080x1920 | 63.54 -> 62.88 | 57.87 -> 57.08 | 123.56 -> 123.61 |
| oneformer 480x640 | 39.90 -> 40.78 | 35.23 -> 35.90 | 82.66 -> 82.72 |
| mask2former 1080x1920 | 44.09 -> 44.02 | 38.31 -> 38.20 | 90.48 -> 90.48 |
| mask2former 480x640 | 36.62 -> 37.32 | 31.77 -> 32.76 | 66.82 -> 66.76 |

(480x640 inputs resize to 8640 level-0 keys and take the split path: slower; mask2former 1080p gains nothing; the
merge's extra launches eat the microbench gain.) Goldens passed (4 + 4) with the change. Rejected, source reverted.
