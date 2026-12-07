# maskformer pixel decoder: channels-last GroupNorm (LOG 228)

All MaskFormer convolutions run channels_last; native `group_norm` copies its input to NCHW and the next cuDNN
convolution copies it back (copy census `ofm_prof2/prof.log`: ~1.3 ms per 1080p call in the 1/4-scale FPN alone).
Kernels mode with `group_silu` in the card (published lib, now listed on the oneformer and mask2former cards) patches
every affine GroupNorm inside a `Sequential` (input projections, lateral / output convs) to `_group_norm_cl`:
`group_silu.group_stats` (fp32 mean / rstd per sample and group), then native GroupNorm's fp32 per-channel affine
`x * (rstd w) + (b - mean rstd w)` as one `addcmul` into an fp16 channels-last output; the ReLU after the output conv's
norm is folded in (`relu_` on the fresh output, the module becomes Identity). Non-fp16 / non-CL maps: plain GroupNorm.

- Microbench `mb0.py` / `mb0.log` (FPN tail at 1080p, no fp16-accumulate): current 4.04 ms, NCHW conv weights 3.44,
  CL GroupNorm 2.94 (max |d| 1.2e-4); one GroupNorm 0.68 -> 0.37 ms (stats 0.044).
- Whole call `ab.py` (`q1.sh`, `q2.sh` with cached fp32 affine params; rows `ab.jsonl`, `ab.log`), BEFORE=gn drops the
  lib. 1080x1920: oneformer 66.87 -> 65.61 ms (+ swin_attn 61.12 -> 59.81), mask2former 47.19 -> 45.89 (41.45 ->
  40.20). 480x640: within noise (two alternating repeats, +-0.2 ms). Labels 0 differing on 3 inputs, peaks -0.5..+0.8
  MiB, first call unchanged.
- Goldens pass (SEGON '' and swin_attn, `tests.log`); fuzz `test_maskformer_group_norm_cl` (6 seeds, 0.7 s) and
  `test_maskformer_swin_layer` pass; rules: only the known test_flipped_sam_box_raises / test_fork_warning_once fail.
- Rejected: NCHW conv weights for the FPN (3.44 vs 2.94 ms in the microbench).
