# MLX improvements and where they carry over

One row per trick found while tuning a hand port. "Applied" is where it is in; "Candidates" is what is still to try
(a carry-over is worth trying even where the net is already faster than the graph). Measure with an in-process
interleaved hand/graph bench (min of N), not `mlx_core_ab.py quick`, which drifts by 15 %+.

| # | Improvement | Found on | Gain | Applied | Candidates / status |
|---|-------------|----------|------|---------|---------------------|
| 1 | Read weights at use in strip kernels instead of copying them into per-thread register arrays (large arrays spill) | segnext strips | 6-7x kernel, nets 0.78-0.88x | segnext | Checked all other Metal kernels: remaining per-thread arrays are 4-16 floats (blend weights, ransac solvers), too small to spill. Only recheck a kernel if a new one copies a big weight tensor. |
| 2 | Narrow layer norm through the shared `row_layer_norm` (`ops.auto_layer_norm`: rows <= `ROW_LN_MAX`, C not a multiple of 256, dtype matches) instead of `mx.fast.layer_norm` | segformer | b0 fp16 1.24x -> 0.96x | segformer, 86 hand-port `mlx_net.py` files, libnet `_norm` | davit_tiny fp16 1.13x -> 1.01x, davit_small 0.96x, clipseg 0.99x -> 0.75x, prompt-depth-s ~4 % |
| 3 | Same fix in `libnet.mlx_cnn._norm` (default path) | davit | see #2 | davit, swin, tinyvit, convnext, efficientformer, all libnet users | efficientformer_l1 0.88x, convnext_tiny 0.94x after |
| 4 | fp32 islands only where proven needed (channel-attention k^T v in fp32) | davit | correctness | davit | fp16 matmul tried: no speedup (kept fp32) |

## Checked, no action (in-process interleaved, hand/graph min)

prompt-depth-s fp16 1.01, loma-b64 fp32 0.86, recover-cx fp16 0.99, c-fast-foundationstereo fp16 ~0.97, rf-detr-m 1.00,
deit-base fp32 0.98, tiny_vit 0.96, realesrgan-anime 0.84, swin2sr-x2 0.74, swinir-m-x2 0.74, deeplabv3plus fp16 0.91.
shvit-s4 fp16 1.04: GroupNorm1 in fp32 on tiny maps, noise-level, accepted.

## Still to do

segformer-b0 fp32 transient 1.29x; totalsegmentator-total-3mm peak 1.64x vs MPS; heavier-peak group (lw-detr-large,
cas-gwcnet-gc, igev-stereo, owlv2, mobile-sam fp32, pspnet, unik3d, efficientvit-sam, rtmw-l, raft-stereo, retinaface,
any2full-l, deeplabv3, loma-b128); siglip2 (features task); defom, da3.
