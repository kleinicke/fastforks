# OneFormer query-transformer memory in fp16 (qmem) + pixel-decoder fc1 ReLU epilogue (relu)

Base 79326cb94, GPU RTX 5060 Ti 16 GB, 2026-12-07. Command: `systemd-run --user --wait -p MemoryMax=20G
results/kgap_trt/ofm_qmem/q0.sh` (`ab.py`, BEFORE = changes reverted by monkeypatch). Micro-benchmark: `../ofm_pdffn/mb0.log`.

- qmem (OneFormer, kernels fp16): the float32 query transformer's memory (the 1/4-scale position embedding) and memory
  positions (the projected mask features) feed only the fp16 key / value projections (`_mha_cross_half`), so they stay
  fp16: no fp32 casts, the `memory + pos` sums at half the bytes, no `.half()` per layer. Bit-identical (both inputs are
  fp16 values; an fp16 add is the rounded exact sum).
- relu (both, kernels): the pixel decoder's fc1 + ReLU as one cuBLASLt GEMM with the bias + ReLU epilogue
  (`torch._addmm_activation`, as track_on / rfdetr); mb0: 0.330 -> 0.178 ms per layer at 1080p (6 layers).
  fc2 / output_proj + residual on vit_gemm epilogues measured too (mb0: -0.010 / -0.013 ms per layer): not worth a
  layer rewrite, not done.

| model, input, libs | before both | relu only | qmem only | new (both) |
|---|---|---|---|---|
| oneformer 1080x1920 card | 68.92 | 68.06 | 67.55 | 66.79 |
| oneformer 1080x1920 +swin_attn | 63.27 | 62.46 | 61.90 | 60.98 |
| oneformer 480x640 card | 41.65 | 41.38 | 41.28 | 41.12 |
| oneformer 480x640 +swin_attn | 37.05 | 36.69 | 36.51 | 36.49 |
| mask2former 1080x1920 card | 48.06 | 47.20 | - | 47.21 |
| mask2former 1080x1920 +swin_attn | 42.34 | 41.44 | - | 41.42 |
| mask2former 480x640 card | 38.03 | 38.17 | - | 38.07 |
| mask2former 480x640 +swin_attn | 33.26 | 33.09 | - | 33.37 |

ms, median of 3 x median of 5 (mask2former 480p: within run noise, +-0.15 ms between identical configs). Labels 0
differing on 3 inputs for every run, peaks within +-1 MiB, first call unchanged. Goldens pass (SEGON '' and swin_attn).
