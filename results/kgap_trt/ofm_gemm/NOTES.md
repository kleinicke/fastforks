# maskformer Swin layers on vit_gemm epilogues + gated swin_attn (LOG 224 / 225)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, base 68d364295 + this diff, 2026-12-07. Protocol: first call, 3 warm-ups,
peak reset, median of 3 rounds x median of 5 (`ab.py`, `q2.sh`; rows `ab.jsonl` / `ab.log`).

Change (`shared/maskformer`, OneFormer + Mask2Former kernels mode):
- `vit_gemm` (published lib, now on both cards): Swin MLP as fc1 + exact GELU epilogue and fc2 + residual written
  into the layer's own sum (`_swin_mlp`); fp16 accumulation as the cuBLAS GEMMs here (`fp16_accumulate`).
- `swin_attn` (GATED, local only, LOG 205): 12 x 12 window attention with the bias and the shift mask in one
  kernel; the windows then go in row-major grid order (`_geom(grid=True)`, no border mask).

| model, input | card (before) | + vit_gemm (new card) | + vit_gemm + swin_attn (gated) |
|---|---|---|---|
| oneformer-swinl-ade20k 1080x1920 | 73.74 ms, 1180.6 MiB | 70.79 ms (-4.0 %), 1182.3 MiB | 65.12 ms (-11.7 %), 1176.9 MiB |
| oneformer-swinl-ade20k 480x640 | 44.64 ms, 322.3 MiB | 42.99 ms (-3.7 %), 320.5 MiB | 38.31 ms (-14.2 %), 315.7 MiB |
| mask2former-swinl-ade20k 1080x1920 | 51.60 ms, 406.5 MiB | 48.73 ms (-5.6 %), 407.0 MiB | 42.99 ms (-16.7 %), 400.6 MiB |
| mask2former-swinl-ade20k 480x640 | 39.63 ms, 314.4 MiB | 37.94 ms (-4.3 %), 314.5 MiB | 33.17 ms (-16.3 %), 309.0 MiB |

First call unchanged (0.30-0.36 s). Labels: 0 differing pixels on all 3 bench inputs, every config (mask_up off).

Tests (`tests.log`): goldens oneformer / mask2former kernels pass with SEGON="" (logits mean 2.96e-5 / 1.37e-5)
and SEGON=swin_attn (4.20e-5 / 1.82e-5), bound 1e-3; new `test_maskformer_swin_layer` (slow, 6 seeds: windows 12 / 7,
shift 0 / half, maps off the window grid, vs transformers float32 `SwinLayer`; max rel 6-7e-4, same as the plain
fvm_seg path) and `test_swin_attn` pass; rules tests stop at the known unrelated failure
`test_testuser_fixes_1::test_flipped_sam_box_raises` (promptable_segmentation, untouched).

Rejected (LOG 225, `mb0.py` / `mb0.log`, census `al.py` / `al.log`): the Swin-L GEMMs pick cutlass `align2`
h16816 kernels although all operands are 16-byte aligned; that is cuBLAS's heuristic choice. cuBLASLt
(`preferred_blas_library("cublaslt")`) picks the same kernels: 2.729 vs 2.731 ms for the shape set, bit-equal.
