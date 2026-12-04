# triposr kernels: residuals, GELU and GEGLU in the GEMM epilogues (2026-12-04, opus-a3abd159)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode, one random 512x512 image (seed 0). Capped units under
gpulock-low. Base commit: `commit.txt`; the change: `change.diff`.

## Gap

The TRT row (43.6 ms) is the triplane network only (`module()`). Kernels' triplane was 50.2 ms here (the 2 MP
profile of LOG Item 30 had ~56.5 ms of GPU time with fused GEMMs 24.8, flash 13.0, the GEGLU `mul` 3.2 and `gelu` 2.1,
plus the separate residual adds).

## Change (kernels only)

- ViT layers (`_vit_layer_fused`): `intermediate.dense` with the exact-GELU epilogue (`vit_gemm gelu=True`), both
  residuals in the `dpt_fused` epilogue (`res=`).
- Backbone blocks (`_block_fused`): the GEGLU projection writes `h * gelu(gate)` in its epilogue (`vit_gemm
  geglu=True`, weight rows reordered once by `geglu_rows_`, as the SD2 UNet), the three residuals in the epilogue.

Portable is unchanged.

## A/B (`ab_proc.py`, `ab_proc.log`: one process, A B A B)

| | base | new | TRT |
|---|---|---|---|
| triplane ms | 50.05 / 50.36 | 44.58 / 44.96 | 43.6 |
| triplane peak over resident MB | 121 / 120 | 60 / 60 | |
| full call (256^3 mesh) ms | 111.08 / 111.16 | 105.09 / 105.39 | |
| full call peak MB | 2370 | 2370 | |
| resident MB | 820 | 821 | |

Triplane new vs base (fp16 roundings): mean abs diff 0.147 on values of mean abs 50.8 (0.3 %), p99 0.84.
The golden `tests/test_golden.py::test_gpu[triposr@1-kernels]` passes (`golden.log`).

## Tests

`tests/test_triposr_fused.py::test_fused_forward_matches_plain[vit_layer|block]` (gpu, slow: the first call loads the
kernel libraries) compares the fused forwards with the plain fp16 modules; `tests_gpu.log` (with `tests/test_vit_gemm.py`)
and `tests_cpu.log` (`tests/test_multiview_triposr.py`) pass.
