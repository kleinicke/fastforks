# Swin v1 blocks: LayerNorm into windows + residual add inside norm2 on window_norm (O46, 2026-12-05, Opus)

RTX 5060 Ti (sm_120), torch cu130, kernels mode, commit 622c369e2 + worktree (this change). Published library only
(`window_norm@acfae19bd347`): no new binary. This is the coordinator's "fused layer_norm+residual" candidate for the
Swin decoder/backbone families; the published `add_layer_norm` already does it, so no new kernel was needed.

## Change

`src/fastforks/shared/swin_v1/fast.py`: `fast(..., norm=window_norm)` (optional; the families pass it in kernels mode,
fp16 CUDA). Per block (fp16, CUDA, contiguous, `window_norm.supported(C)`, affine LayerNorms):

- unshifted blocks: `norm1` + the window gather become one `layer_norm_windows` pass (zero-padded windows);
- after the attention projection: residual add + window un-partition + `norm2` become one `add_layer_norm` pass
  (`window=ws` for unshifted blocks reading the window-ordered output directly; shifted blocks gather first, window 0);
- MLP reads the fused norm output; `x + mlp(y)` / vit_gemm fc2 residual unchanged.

Wired in birefnet (birefnet@1, birefnet-lite@1, rmbg-2.0@1), ben2@1, inspyrenet (@1, -fast@1); `window_norm` added to
their card kernels lists, goldens re-recorded.

## Results (ab.log `q145b`; `q145.sh`, `ab.py`; base fused base fused in one model instance, batch 1)

| ref | size | before ms | after ms | peak over resident MiB | max / mean output diff |
|---|---|---|---|---|---|
| birefnet@1 | 1024x1024 | 83.19 | 81.56 | 517.4 -> 517.4 | 8.0e-8 / 6.5e-9 |
| birefnet-lite@1 | 1024x1024 | 36.77 | 35.48 | 439.4 -> 439.8 | 9.6e-8 / 3.8e-9 |
| ben2@1 | 1024x1024 | 70.14 | 68.18 | 687.0 -> 687.5 | 6.1e-2 / 1.2e-3 |
| inspyrenet-fast@1 | 1080x1920 | 11.03 | 10.85 | 10.9 -> 10.9 | 5.1e-3 / 6.6e-4 |
| inspyrenet@1 | 1024x1024 | 53.42 | 52.25 | 792.8 -> 792.8 | 1.2e-2 / 5.1e-6 |

Goldens (golden.log `q146`): all 12 (portable + kernels) pass before re-record with the fused path, re-recorded
(`window_norm` in `[validated]`), pass after. CPU checks (`cpu.sh`, cpu_tests.log): 6 failures, all pre-existing
(test_contract mlx x2, `test_kernels_validated` isnet x2 and sam-3d-body-dinov3-h, and
`test_matting_u2net::test_alpha_graph_fuses_decoder_skips`: imports `resize_cat`, moved by e2a43929c).
