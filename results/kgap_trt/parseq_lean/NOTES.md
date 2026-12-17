# parseq / parseq-tiny: lean greedy decoding + residual add/LayerNorm on window_norm (O45, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, commit 1e5bbae5f + worktree (this change). Published libraries only (`window_norm@acfae19bd347`,
`pil_resample`): no new binary. This is the coordinator's "fused layer_norm + residual" candidate: the published
`window_norm.add_layer_norm` (window 0) already fuses the pair, so no new kernel was needed. Switch: `LEAN` in
`src/fastforks/ocr/models/parseq/model.py` (on).

## Change (`src/fastforks/ocr/models/parseq/lean.py`)

- AR step: the query stream of step i starts from the fixed `pos_queries[i]`, so norm_q, the self-attention query
  projection and `query + out_proj.bias` are tables. Each content row's K/V depends only on (position, token), so
  `in_proj(norm_c(content))` is one [26, 96, 2C] table (3.8 MB fp16 at C=384) and a step gathers its rows instead of
  re-embedding, normalising and projecting the whole context. No mask (the AR row is all visible), plain SDPA.
- Encoder blocks and the decoder layer: the residual add + following LayerNorm pairs go through `add_ln`: torch in
  `portable`, one `window_norm.add_layer_norm` pass in `kernels` (fp16).
- Used on CUDA by both paths: the eager early-stop call (`LeanDecoding.forward`, same refinement context
  `tgt[:, :steps run]` as `PARSeq.forward`) and the graphed path (`_graph_ar`, 25 steps).

## Results (ab.log `q142`, `ab.py`; graphenv protocol; A B A B in one model instance; 32x128 batch 1)

| model / mode | before ms | after ms | TRT ms | peak over resident MiB | IIIT5K (300 crops) |
|---|---|---|---|---|---|
| parseq kernels | 3.235 | 2.486 | 1.674 | 0.1 -> 0.1 | texts 0 diff, tokens 0 diff, score max diff 7.6e-4 |
| parseq-tiny kernels | 2.135 | 1.530 | 1.669 | 0.1 -> 0.1 | texts 0 diff, tokens 0 diff, score max diff 9.9e-4 |
| parseq portable | 11.976 | 8.147 | | 1.1 -> 1.1 | identical (scores bit-equal) |
| parseq-tiny portable | 11.064 | 7.569 | | 0.6 -> 0.6 | identical (scores bit-equal) |

Tokens are compared up to and including the first end token (after it they do not matter). TRT from
`../gap_table_final_2026-12-03.tsv`. parseq-tiny kernels is now faster than TRT.

Goldens (golden.log, `q143.sh`): parseq / parseq-tiny kernels re-recorded with `window_norm` in `[validated]` (card
kernels list extended), 4/4 pass. CPU checks (`cpu.sh`, cpu_tests.log): 5 failures, all pre-existing
(test_contract mlx x2, `test_kernels_validated` isnet x2 and sam-3d-body-dinov3-h).

## Next (not done)

- The remaining kernels gap to TRT on parseq (2.49 vs 1.67 ms) is the 12-block ViT encoder; the refinement pass could
  also use the K/V table idea for its content rows.
