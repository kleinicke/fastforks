# rt-monster-plusplus: fused softmax + convex upsampling, fp16 correlation GEMM (2026-12-04)

- Commit: cfa827e59 + working tree (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
- Command: `gpulock-low timeout 175 .venv/bin/python results/kgap_trt/rt_monster_up/ab_up.py rt-monster-plusplus-mix-all H W`
  (unit ff-q13, MemoryMax=20G). Kernels mode, bench inputs, median of 7 x 5 calls, two passes per variant (both shown
  in `rt_monster_up/ab_up.jsonl`). Peak: allocated above the model / reserved MB.
- Both sizes are above the 700k-px graph limit, so they run eagerly.

## Changes

1. `net/inference.py`: `_up4` and `_up2` now share `_spx_up(disp, logits, scale)`, which takes an `upsample=` hook
   (`forward_fast(..., upsample=)`).
   - Kernels mode passes `stereo_ops.spx_upsample`, the existing LAS2 kernel. It does the softmax over the 9 logits
     and the convex upsampling of `disp * scale` in one pass, without the fp32 logits and the unfolded disparity at
     the output size.
   - Portable mode keeps the torch softmax + `context_upsample`.
2. `net/geometry.py` `corr`: fp16 feature maps on CUDA use `torch.bmm(..., out_dtype=torch.float32)`. That is an fp16
   GEMM with fp32 sums and output, where the old path cast both maps to fp32 for an fp32 einsum. fp16 products are exact
   in fp32, so the result equals the fp32 einsum up to the summation order. This applies to portable and kernels.
   `Combined_Geo_Encoding_Volume` therefore no longer gets `.float()` copies of the match maps.

## A/B

| input | variant | ms | peak MB | max / mean diff vs base (px) |
|---|---|---|---|---|
| 994x1482 | base | 57.54 / 57.68 | 822 / 1100 | 0 |
| 994x1482 | spx kernel | 55.27 / 55.36 | 822 / 1096 | 0.0033 / 8.1e-5 |
| 994x1482 | spx + fp16 corr GEMM | **54.62 / 54.71** | 823 / 1104 | 0.0069 / 4.0e-4 |
| 1080x1920 | base | 86.81 / 86.93 | 1160 / 1502 | 0 |
| 1080x1920 | spx kernel | 83.62 / 83.68 | 1160 / 1520 | 0.0034 / 7.0e-5 |
| 1080x1920 | spx + fp16 corr GEMM | **82.54 / 82.47** | 1160 / 1518 | 0.0075 / 4.3e-4 |

Result: -5.1 % at both sizes (57.6 -> 54.7 ms and 86.9 -> 82.5 ms), with no change in peak memory. The TRT reference
for 994x1482 is 44.1 ms. Both changes are kept.

The card's kernels list gains `stereo_ops`. The golden was re-recorded (`--record`) with `FF_TEST_DEFAULT_CACHES=1`, see `rt_monster_up/q17_goldens.log` (q15 timed
out on per-test weight downloads); kernels and portable goldens pass.

## Possible rollout

The same softmax + `context_upsample` pattern is in the kernels paths of igev_stereo, great_igev, monster,
monster_plusplus, mocha_stereo, igev_plusplus, selective_igev, foundationstereo and c_foundationstereo (32 golden refs).
There it is a single upsample at the end of the forward, worth ~1-3 ms at 1080p. Not rolled out in this pass because
each family would need a golden re-record.
