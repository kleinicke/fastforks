# Jetson Orin Nano Super: deep profiles of popular models

25 W, clocks pinned, torch 2.11, CUDA 12.6, sm_87 (8 SMs). Per-kernel GPU times from `~/deep_prof.py REF HxW`
(torch profiler with CUPTI, needs sudo on the Jetson). Wall and GPU-busy times are for one warm forward pass.

Use cases covered: camera detection (640 / 720p), monocular depth, pose, promptable segmentation, image
embeddings, open-vocabulary detection.

## MobileSAM (1024x1024 image encoder)

- `kernels` mode now runs the encoder as hand-written kernel calls (`fast.KernelTrunk`): 49.0 -> 42.6 ms.
- GPU split (41.8 ms): addmm GEMMs 9.1, fmha 6.4, fused convs ~7, dwconv2 5.8, GELU 4.3 (14 calls), copies 3.9,
  LayerNorm 2.1, adds 1.7.
- Ruled out: the cuBLASLt GELU epilogue (tanh GELU, not upstream's erf; at the same time no faster at these
  shapes) and fvm_conv's fused GEMM epilogue (1.43 vs 0.70 ms for cuBLAS on MBConv conv1, even without the
  activation).
- Left: the window pad / partition copies (3.9 ms).

## Depth Anything V2-S (518x518, 1370 tokens)

- Wall 25.4 ms, GPU busy 23.6 ms: fused GEMMs 10.6, flash attention 4.6, LayerNorm 2.2. (An earlier 57 ms profile
  was taken while the graph batch shared the GPU.)
- The dpt_fused tile rule is within 2-5 % of the best tile at every ViT-S / ViT-B shape (257 ... 1370 tokens);
  no change. A profile taken while the graph batch ran showed a misleading 15 % gap.

## Grounding DINO tiny (800x1344, open-vocabulary detection)

- Before: wall 564 ms. `deform_sample` (msda) 132 ms over 12 calls, cuBLAS GEMM 132, mem-efficient attention
  95 + 19, elementwise 91 (237 calls), LayerNorm 76 (100), roll 21.
- `deform_sample8`: 8 channels per lane, one 16-byte load per bilinear corner, 32-bit indices, level shapes in
  registers. The per-channel operation order is the same, so outputs are bit-identical to `deform_sample`
  (A/B on the encoder layer: 26.4 -> 7.9 ms; decoder 1.09 -> 0.38 ms). 2 and 4 channels per lane were slower
  than 8, and so was 16.
- After: wall 433 ms (-23 %). deform_sample 33 ms. Left: GEMMs 94, encoder self-attention (fmha 32x128) 91,
  elementwise 48, LayerNorm 47, roll 12.
- Fusion cross-attention (`msda.fusion`, kernels mode): SDPA's fused kernel runs the 256-wide heads with few text
  tokens at a quarter of cuBLAS's rate. Now one fp16 logits GEMM (as upstream), `fusion_col_stats` (online max/sum
  per text column, image chunks of 256), `fusion_probs` (one warp per image row: the text-side probabilities and
  the row softmax in place), then two GEMMs. Batch > 1 runs per image. Per layer at 800x1344: nt 195 15.5 -> 7.5
  ms, nt 6 4.8 -> 3.8 ms; batch 2 29.1 -> 16.5 ms. Under 65536 image x text tokens SDPA stays (launch-bound).
- After: wall 388 ms (-31 % from 564); 480x640 317 ms. Left by op: FFN ReLU on [22223, 2048] 11.4 ms, residual
  adds 8.6, value masked_fill 8.1, Swin window copies and rolls ~20, LayerNorm 47.
- FFN ReLU in the cuBLASLt epilogue (`_addmm_activation`, encoder and decoder fc1): 388 -> 376 ms.
- `torch_ln` for every LayerNorm (same bits; one warp a row instead of a block): LayerNorm 47 -> 9 ms, 376 -> 350.
- Swin backbone through `maskformer.patch_swin` (one gather for pad / roll / partition and back, LayerNorm + gather
  and gather + residual + LayerNorm in `fvm_seg`): rolls and window copies gone, 350 -> 311 ms (-45 % from 564).
  Left: cuBLAS GEMMs 112 ms, deform_sample8 33, layout copies 29, adds 12, fusion_probs 10, Swin SDPA 9.

## Fused GEMM epilogues (all CUTLASS libraries)

- Nsight Compute, dpt_fused GEMM 4096x1536x384: ours 747 us vs stock CUTLASS 583 us at the same tile, grid,
  registers and occupancy, but 8.78M vs 5.34M instructions. The epilogue tested `bias` / `scale` / `res` / `res2`
  and switched on the activation per element, and computed the ReLU copy `o2` always.
- Each test now runs once per 8 channels and `o2` only when stored: 6.72M instructions, 600-617 us. Same per-element
  operation order, so bit-identical (842 dpt_fused / vit_gemm cases; pad_conv, seg_conv, hitnet_conv, ffs_cutlass
  bitwise equal on moge-2, segnext, hitnet-eth3d, fast-foundationstereo). Done in dpt_fused, vit_gemm, pad_conv,
  seg_conv, hitnet_conv, ffs_cutlass, fvm_conv.
- With the fixed epilogue the 128x128 tile wins every ViT shape (`_gemm.tile`: smaller tiles only when
  128x128 gives fewer tiles than SMs). We now beat cuBLAS at 1024x3072x768 (0.54 vs 0.79 ms) and trail it by 15-20 %
  at 4096x1536x384 and 16384x768x192.
- `lin` (fvm_conv token GEMMs) on the Orin: the per-shape timing now also tries three more tiles besides the shape
  rule's pick (`_TIMED_CFGS`).

## Attention: flash_hacc vs SDPA on the Orin

| Shape [B, H, N, d] | flash_hacc ms | SDPA ms |
|---|---|---|
| SAM 2 window 196 tokens, d 96 | 0.44 | 0.34 |
| SAM 2 global 1024, d 96 | 0.48 | 0.36 |
| SAM 2 global 4096, d 96 | 3.37 | 2.58 |
| ViTPose-B 192, d 64 | 0.14 | 0.10 |
| 1x12x1024, d 64 | 0.49 | 0.38 |
| 1x12x4096, d 64 | 7.11 | 5.54 |

SDPA wins from 128 keys at every head dim (and is the more accurate); flash_hacc wins only on 16-64-key windows.
SAM 2 runs SDPA from 128 keys on integrated GPUs. ViTPose's base-simple path already uses SDPA (no flash_hacc in
its card); switching the others measured no wall change.

## SAM 2.1 hiera-tiny (480x640)

- Wall 85.5 -> 78.6 ms (fused-GEMM epilogue + tile rule, SDPA for the 128+ key windows).
- Left: strided elementwise / copy kernels 6.7 ms, half-precision reductions 2.9 ms.

## ViTPose-B simple (1080x1920 image, 15 people: the speed survey's workload)

- Before: wall 104 ms, GPU 102: cuBLAS GEMMs 59.4, one NHWC bilinear upsample 14.8 (the simple decoder's 4x on
  768 channels), the 3x3 head conv 3.5, flash 6.0, GELU 5.5, residual adds 3.6.
- Simple decoder as GEMMs (`_simple_head`): upsample and conv are linear, so the conv's 9 taps run first as one
  1x1 GEMM on the 16x12 grid (768 -> 153 channels), then the upsample, tap shift and zero padding contract as two
  small matrices per axis. 16.7 -> 0.9 ms; the golden passes. 104 -> 87 ms.
- Token GEMMs on the fused kernel with the timed tile choice (qkv and proj on cfg 0, fc2 on 256x128): GELU and
  residual adds folded into the epilogues. 87 -> 80 ms (-23 % in all).
- At 256x192 (one crop) the network is launch-bound (25 ms wall, 10 ms GPU); CUDA graphs replay only approved
  exact workloads on Linux.

## XFeat (768x1024 pair, feature matching)

- The stored rows (kernels 79.5 vs portable 72.0 ms) are stale: now kernels 51.7, portable 54.5.
- Kernels mode runs IEEE FP32 (TF32 flips keypoints) with the wide 3x3 convs as im2col + sgemm: 14 calls 13.3 ms.
  Per layer on the Orin: 64 channels at 1/8 and 1/16 scale 1.56 / 0.42 ms unfolded vs 0.53 / 0.15 ms in cuDNN's
  FP32 Winograd (same error against FP64); 128 channels at 1/32 0.34 ms unfolded vs 2.67 ms (cuDNN picks FFT).
- Integrated GPUs unfold only from 128 channels: 51.7 -> 44.9 ms, golden passes. Left: cuDNN 5x5 / small convs
  9 ms, the descriptor sgemm 4.5, bn_relu 3.3.

## SegFormer-b0 ADE20K (720x1280 labels, 150 classes)

- 31.8 ms wall, 25.9 ms GPU; the fused upsample + argmax (`up_argmax_rh`) alone 11.0 ms: 150 classes x 4 taps per
  output pixel, ALU-bound on 8 SMs.
- Exact class pruning on integrated GPUs (`up_prune_*` + `up_argmax_c*`): per source cell, the classes whose
  window maximum reaches the best window minimum (less a 2e-4 relative margin for the fp32 rounding) are the only
  ones that can win anywhere in the cell; mostly 1-5 of 150. Labels bit-identical (0 pixels differ); cells with more
  than 15 candidates or non-finite scores take the full pass.
- 720p 11.0 -> 2.37 ms, 1080p 14.9 -> 3.59 ms. Worst case (random scores, every cell overflows) 13.3 / 26.3 ms.
  Segmentation goldens (kernels mode) 16 passed.

## NeuFlow v2 (1080x1920 pair, optical flow)

- 380 ms; the warp-per-pixel 9 x 9 lookup (`corr_lookup_c128_r4_l1`) 86 ms over 9 calls.
- The tensor-core tile lookup RAFT-large uses, instantiated for one level, C = 128, radius 4
  (`corr_tile_c128_r4_l1`): 378 -> 317 ms, goldens 3 passed. Needs a raft_flow manifest rebuild + `--record`.
- MegaFlow takes the same kernel: 540x960 pair 2795 -> 2727 ms (DINOv2-bound); its flow moves by mean 0.0002 /
  max 0.0034 px (no MegaFlow golden on the Jetson: the x86 `--record` run checks it). MegaFlow on the Orin
  intermittently dies on PyTorch's `NVML_SUCCESS == r` allocator assert (a failed cudaMalloc; NVML is absent on
  Jetson), old lookup and new alike.

## RetinaFace-ResNet50 (1080x1920, face detection)

- 79.8 ms, GPU 99 % busy. fvm_conv with fp32 accumulation (then from a reduction of 576)
  34.4 ms over 37 calls, fp16-accumulate fvm_conv 24.7 ms, cuBLAS h16816 GEMMs 7.4 ms, nearest upsample 3.3 ms.
- Tried and dropped: hybrid accumulation in the fp32 configs. Each 32-deep K-tile summed by fp16-accumulating
  mma.sync, and the tiles added in fp32 (a warp operator holding fp16 fragments, swapped into CUTLASS's multistage
  mainloop). The 128x128 configs took 20.2 -> 22.3 ms, 128x64 8.1 -> 8.6 ms and 64x128 6.2 -> 6.3 ms. The
  converts, adds and extra fragment registers cost more than the faster MMAs save. A variant that converted after
  every 16-deep step took 29.8 ms.

## Real-ESRGAN general x4v3 (512x512 -> 2048x2048, upscaling)

- 110.9 ms, GPU 100 % busy, 93 % of it in the 33 `sr_conv` 3x3 convs (64 -> 64 channels, fp16 accumulation),
  6.3 TFLOPS.
- Tile sweep of one 64 -> 64 conv at 512 x 512 (ms): cfg 4 (128x64, the RTX 5060 Ti pick) 3.05, cfg 9 2.68,
  cfg 7 (256x64, 64x32 warps, 3 stages) 2.55, cfg 5 2.99, cfg 6 3.44. The Orin now takes cfg 7 for 33 to 64
  output channels from 128 x 128 pixels (cfg 4 and 7 sum in the same order: bit-identical). Model 110.9 -> 97.4 ms.
- The 32-channel growth convs (RRDBNet) at 256 x 256: cfg 1 (K tile 64) 1.24 ms vs the picked cfg 2 1.40 ms at
  192 -> 32. Not switched: cfg 1 rounds differently from cfg 2, which the goldens were recorded with.
- Goldens (kernels: realesr, span, film, gimm, inspyrenet, compact) pass. `test_sr_conv_every_tile_matches_conv_leaky
  [256-128-0.2]` fails on the Orin before and after: cfg 8 (256 channels, untouched) is off by 0.0112 on 1 of 4.2 M
  elements against the test's 0.01 (fp16 accumulation).

## Anyline (1080x1920, edges + line art; also teed / pidinet / hed / lineart_anime inputs)

- 128.9 -> 77.2 ms wall. The two biggest costs were float64 and PyTorch's generic fp32 depthwise conv:
  - `cv_cubic` (the OpenCV-exact cubic resize to the detect size) summed in double: 43.7 ms. `cv_cubic_lv` sums in
    fp32 (error <= ~4e-4) and redoes the double sum only within 2e-3 of a .5 tie, so it rounds to the same level:
    9.0 ms, bit-identical on random and smooth inputs at 5 sizes (incl. exact 2x).
  - the line art's 17-tap Gaussian (`F.pad(reflect)` + depthwise `F.conv2d` per axis) - x, channel min, clamp:
    21.9 ms in 7 kernels. `cv_resample.blur_minus_min`: two kernels in PyTorch's fma order, 6.0 ms, bit-identical.
- Left: teed_head 13.5, bias_act 12.5 (x11), cuDNN fp16 fprop 8.6 (x7), dgrad (upsampling) 7.7.
- Goldens (kernels: anyline, lineart, teed, pidinet, hed, mlsd) pass on the Orin.

## Realistic Lineart (1080x1920 image, 512x896 network input)

- 82.5 -> 71.2 ms wall. The output layer (reflect pad 3 + Conv2d 64 -> 1, 7x7 + sigmoid) ran as a pad and cuDNN's
  fp16-accumulate fprop with a 128-wide output tile for one channel (zero-padded to 8): ~9.5 ms + pad + sigmoid.
  `cv_resample.conv7_to1_sigmoid`: one kernel, 8 lanes x 8 channels per 8-pixel row strip, weights in registers per
  kernel row, fp32 sums: 4.1 ms, and closer to an fp32 reference than cuDNN (max |diff| 3.4e-4 vs 3.7e-4).
- Left: CUTLASS fused 3x3 convs 20.3 (x8, the residual blocks), the 3 -> 64 7x7 input conv in cuDNN 6.5, the
  instance norms 9.4, dgrad (upsampling) 6.3 + a 3.3 ms layout fold.
- Goldens (kernels: lineart, lineart-coarse, lineart_anime, anyline) pass on the Orin.

## RT-DETRv2-S COCO (720x1280 image, 640x640 network input)

- 28.3 ms wall, GPU busy 18.2 ms (64 %): launch-bound. The "fp32-accumulate" `fused_conv_kernel<Fused<float>>`
  (5.15 ms over 23 convs) is cuDNN's runtime-fused conv; on the Orin fp32 accumulation runs at the fp16 rate
  (`cudnn_hacc._FP32_ARCH`), so it costs nothing over half accumulation.
- The default run measures the same 28.2 ms because no Orin graph entry is committed yet: graph replay is the gain
  here (as for D-FINE / RF-DETR / YOLOX), and it lands with the re-measured graph rows of the final pass.

## BiRefNet / BEN2 / InSPyReNet (1080x1920, background removal)

- BiRefNet 693.8 ms, GPU-bound (101 % busy): Swin-L window attention through SDPA's memory-efficient kernel
  (~95 ms) plus the materialised `[nW, nH, 144, 144]` bias + shift-mask sums (~22 ms), vit_gemm 138 ms, deform conv
  95 ms, layout copies ~27 ms.
- The gated `swin_attn` library (LOG 205: bias + shift mask inside one flash-style kernel) is now on in the three
  cards: BiRefNet 693.8 -> 590.3 ms (-14.9 %), BEN2 538.5 -> 476.8 ms (-11.5 %), peak reserved unchanged. Orin
  goldens pass (birefnet, ben2, inspyrenet); rmbg-2.0's weights are gated on Hugging Face, same network as birefnet.
- Second pass (2026-12-12), BiRefNet 562 -> 505 ms, all three same bits as before:
  - ASPP global pool: the 1x1 -> HxW `align_corners` upsample is a broadcast, materialised in the branch's layout so
    `torch.cat` keeps its batched path (562.3 -> 555.4 ms).
  - The Swin stage outputs stayed NCHW (`.permute(...).contiguous()`), so every multi-scale cat fed the CL convs
    an NCHW tensor and cuDNN copied it back (`[1,384,256,256]` 11.6 ms, `[1,768,128,128]` 6.9 ms, ...). Kernels mode
    now keeps them as channels-last views (555.4 -> 528.6 ms).
  - PyTorch's `upsample_bilinear2d_nhwc` moved ~6 GB/s (one thread per half): `[1,384,128,128]` -> 256² 9.6 ms.
    New `bilinear_cl` library (16-byte channel packs, same arithmetic, bit-equal in both `align_corners` modes):
    1.04 ms for that call, 28.7 ms -> ~5 ms over the 10 calls (528.6 -> 505.1 ms). Jetson build only so far.
  - Left: vit_gemm 137, cuBLAS 87, deform conv 68 ms (GEMM-bound); `cat` 20 ms (22 calls); per-conv bias `add_`s
    ~22 ms (cuDNN 9.3 has no conv + bias plans on the Orin; folding them needs our own conv epilogue).
- Orin lesson: torch's channels-last <-> NCHW copies run at ~10 GB/s here (CL -> NCHW `[1, 64, 1024, 1024]`: 24 ms,
  NCHW -> CL: 10.6 ms) and `upsample_bilinear2d_nhwc` at ~6 GB/s. A channels-last network should never touch NCHW.
- InSPyReNet 371 -> 307 ms (-17 %, goldens pass): Swin outputs as channels-last views (371 -> 354), `res` and the
  decoder resizes on `bilinear_cl`, SICA outputs left channels-last, and the SICA context GEMM (upstream views `x` in
  NCHW memory order as `[n, C]` rows) read straight from the channels-last rows: with `n = C * q` it is a sum of
  `q` `[C, C]` blocks, one batched GEMM + a float32 sum (`_context`; 354 -> 307).
- BEN2 478 -> 407 ms (-15 %, goldens pass): `bilinear_cl` for the decoder resizes (28 ms in 5 NHWC upsamples; 478 ->
  456), Swin outputs as views (-> 432), `patches2image` on channel runs instead of a transpose to NCHW (-> 422), MCRM
  writes its output channels-last (-> 407).

## Gated kernel libraries on the Orin (A/B, card list + one library)

| model, input | library | base | with library | output |
|---|---|---|---|---|
| hrnet-w32 1080x1920 | halo_conv | 66.8 ms | 60.1 ms (-10 %) | bit-equal |
| dfine-n-coco 800x1344 | dw_conv | 37.8 ms | 37.3 ms (-1.3 %) | bit-equal |
| convnext_tiny 224x224 | dw_conv | 11.0 ms | 10.7 ms | max diff 4.3e-3 |
| rtmpose-t 1080x1920 | dw_conv | 13.0 ms | 13.0 ms | bit-equal |
| ben2 1080x1920 (+ swin_attn) | attn128 | 476.3 ms | 480.9 ms | max diff 2.0e-2 |
| codeformer 512x512 | norm_act | 155.5 ms | 141.4 ms (-9 %) | same bits, golden passes |
| waft-stereo-s 480x640 | norm_act | 266.0 ms | 252.4 ms (-5 %) | goldens pass (s, b) |
| isnet-general-use 1080x1920 | torch_resize | 66.5 ms | 63.3 ms (-5 %) | goldens pass (isnet, general-use) |
| detr-r50-coco 720x1280 | torch_resize | 41.2 ms | 39.2 ms (-5 %) | goldens pass (r50, r101) |
| resnet50 720x1280 | torch_resize | 7.6 ms | 8.0 ms | not enabled |
| video-depth-anything-s 480x640 | frame_attn | 366 ms | 148 ms (-60 %) | goldens pass (4/4) |

- Switched on: halo_conv in the HRNet card, dw_conv in the D-FINE card (Orin GPU goldens pass for all 10
  variants). attn128 stays off: its desktop gain is GeForce's half-rate fp32-accumulate mma, which the Orin
  doesn't have. ConvNeXt / RTMPose: no worthwhile change.
- Bookkeeping: `test_kernels_validated` fails for the newly listed libraries until the x86 goldens are
  re-run with `--record` for birefnet, ben2, inspyrenet, hrnet and dfine.

## Video Depth Anything-S (480x640 video, 32-frame windows)

- Before: 366 ms per window, of which flash attention 106 ms. The temporal heads have head size 8 / 24 / 48
  over 32 frames. Flash pads 8 and 24 to 32 (70 ms in the two head-size-8 calls). On top of that come
  91 generic elementwise kernels (108 ms: layout copies, GEGLU, adds) and LayerNorm over 64 channels
  (32 ms in 3 calls).
- A one-warp-per-(position, head) attention kernel took it to 274 ms. The kgap gated `frame_attn` path
  (LOG 214/215) runs the whole motion module on NHWC rows (attention, LayerNorm + encoding, GEGLU) and
  reaches 148 ms. Enabled in the card (`3a50e7cb8`); the separate kernel was dropped.
- Left: fp32-accumulate FusedGemm 64x64 at 62 ms (96 calls), the motion modules' GEMMs.

## ALIKED + LightGlue (720x1280 pair) / YOLOX-S (720x1280)

- aliked-lightglue: 140 ms, GPU busy 80 %. The fp32 parts (bilinear upsample 11 ms, fp32 NHWC convs 11 ms,
  depthwise, max-pool) are the score head and descriptors. They stay fp32 on purpose: fp16 there costs
  1.3 AUC@5. The idle time is in the adaptive-depth matcher, whose shapes vary per pair, so no graph covers
  it. No change.
- yolox-s: eager 17.9 ms is launch-bound (GPU 10.7 ms); the admitted CUDA graph is 13.5 ms, output
  identical. Already covered.

## D-FINE-n COCO (800x1344, detection)

- 37.1 ms wall, GPU busy 9.7 ms (26 %), 429 kernels: launch-bound. The CUDA graph replay measures 10.1 ms
  (identical outputs) and goes into the Orin's graph entries.

## Typical Jetson workloads, survey 2 (eager, kernels mode, 2026-12-12)

| Model | Input | Wall ms | GPU busy ms | Top costs | Graph row (eager -> graph) |
|---|---|---|---|---|---|
| resnet50.tv2_in1k | 224x224 | 8.7 | 2.9 | fused convs (fp16 + fp32-accumulate) | none yet: add to the final pass |
| efficientnet_b0.tv_in1k | 224x224 | 15.8 | 2.4 | 136 launches, host-bound | 15.9 -> 3.4 |
| mobilenet_v3_large.tv2_in1k | 224x224 | 11.2 | 1.5 | 92 launches, host-bound | 11.2 -> 2.7 |
| rtmdet-tiny-coco | 720x1280 | 18.7 | 10.9 | fused convs 5.6, gconv 0.7, CSP cat copies 0.8 | 18.6 -> 14.9 (800x1344) |
| fast-acvnet-plus-kitti15 | 384x1248 | 105.8 | 105.7 | 3D convs 16.3, BN+act 14.0, legacy cuDNN 3D dgrad 10.9 (2 calls), `weighted` 9.9, sort 6.7 | |
| hitnet-eth3d | 480x640 | 50.4 | 47.2 | fused convs 25.6, `init_cost_f16` 6.3 (5 calls), `cat_cl` 3.0 | |
| raft-stereo-middlebury | 480x640 | 407.3 | 425.2 | GRU / encoder convs ~355 | |
| foundationstereo-vit-s | 480x640 | 2423.5 | 2407.3 | fused convs 1428 (640 calls), Fused3 186, mlp_gelu_res 125 | |

- The classifiers spend ~110 us of host time per launch on the Orin's CPU: graph replay is a 4-5x win there,
  far more than any kernel work.
- Fast-ACVNet top-24 attention candidates: `topk` over a last dim instead of a full sort (sort 9.0 -> 5.6 ms in a
  384x1248 microbench; the top-2 regression keeps its sort, `topk(2)` was slower: 1.4 vs 3.2 ms). Whole call
  fast-acvnet-plus-kitti15 105.4 -> 102.3 ms, generalization 104.3 -> 101.1 ms. Not bit-equal (max 0.03 / 0.05 px):
  probabilities that underflow to 0 tie at the top-24 boundary, and sort / topk break ties differently (upstream's
  unstable sort doesn't define the order either). Orin goldens: 16 passed (portable + kernels).
- Fast-ACVNet hourglass `conv1_up` (ConvTranspose3d 16 -> 1 channel, kernel 4, stride 2, input 24x48x156): cuDNN
  picks its legacy `convolveNd_dgrad_float_engine` for one output channel (5.4 ms a call, 2 calls). Kernels mode
  now runs it as one 3x3x3 conv to the 8 output phases + a shuffle (microbench 3.9 -> 0.5 ms). Whole call
  fast-acvnet-plus-kitti15 102.4 -> 92.2 ms, generalization 101.1 -> 97.7 ms; fp16 sum order differs (mean
  |diff| 2e-4 px, max 0.25 px). Orin kernels goldens: 8 passed. The only other one-channel 3D deconv in the
  stereo nets is AANet's `trans_conv5` (kernel 3), left as is.
- HitNet `init_cost`: each thread looped over D disparities reading 16 fp16 values per step from global memory at a
  128-byte stride. Now the block's right-row segment sits in bank-padded shared memory (16-byte loads, same fp32 sum
  order, bit-equal; matches the torch reference exactly on all levels). Block 64 / 128 / 256: 45.3 / 43.9 / 44.2 ms.
  hitnet-eth3d 480x640 49.2 -> 43.9 ms, 720x1280 139.0 -> 120.9 ms; hitnet-middlebury-d400 480x640 99.4 -> 85.1 ms.
  The kernel is a new symbol (`init_cost_smem_f16`): the x86 hitnet manifest needs a rebuild + `--record` (kernels
  mode there fails loudly on the missing symbol until then). Orin goldens: eth3d passes; middlebury-d400 misses
  (mean |diff| 0.190 > 0.15) with the old kernel too: an Orin golden miss, not this change.
- HitNet `upsample_hyp` (2x tile upsampling, six calls) was ~10 small torch kernels each (muls, adds, a permute
  copy, nearest interpolate, cat); now one kernel, bit-equal (no fma contraction). eth3d 480x640 43.9 -> 41.1 ms,
  middlebury-d400 85.1 -> 83.6 ms. A vectorized fp16 path in `cat_cl` gave nothing (the fp32 parts dominate): not kept.
- RAFT-Stereo middlebury 480x640 (409 ms): ~80% is cutlass / cuDNN implicit-GEMM convs (GRUs at 3 scales, 32
  iterations, ~4 TFLOP/s fp16 with fp32 accumulation). `flow_head_out_br` (the 256 -> 1 3x3 head, a warp per pixel,
  9 reads of each 512-byte fh pixel) was 19 ms: now a warp per 16-pixel row run (3 reads per pixel, same sum order,
  output bit-equal), 409.1 -> 399.6 ms; goldens 3 passed. Needs a raft manifest rebuild + `--record` on x86.
- Real-ESRGAN x4plus 256x256 (400 ms): the sr_conv trunk is 364 ms (~6 TFLOP/s). The full-resolution tail ran
  conv_hr's bias as a broadcast `add_` (3 ms per 464 x 1024 band) plus `leaky_relu_`: now cuDNN's bias plan or
  `sr_ops.bias_activation` as the conv epilogue, output bit-equal. x4plus 400.6 -> 393.8 ms, anime-6b 132.1 -> 125.3
  ms. Python only, no rebuild.
- RIFE 4.25 1080x1920 (163.5 ms, 720p 75.0): the encoder's 16 -> 4 ConvTranspose2d ran as cuDNN's dgrad plan, 11 ms
  per frame (a 128 x 32 tile for 4 output channels); now its 2x2 parity conv (`parity_weight`) + one strided add
  (the parities are linear offsets in a channels-last result), 13.6 -> 3.3 ms per call, same error against fp32.
  The IFBlock `lastconv` (transposed conv + PixelShuffle(2)) as one view of its parity conv, bit-equal to deconv +
  shuffle. `hitnet_conv` switched on in the card (desktop gain was 2 %, the Orin's 9-13 %). 1080p 163.5 -> 117.9 ms,
  720p 75.0 -> 53.9 ms; goldens 3 passed, rife tests 9 passed. Needs an x86 golden `--record` (hitnet_conv now
  listed). Tried, not kept: a channels-last block input (1080p 117.9 -> 120.5), the Head's 16-channel bias +
  LeakyReLU in the conv epilogue (117.5, noise). Left: fp32 warps (grid_sample 9.1 + addcdiv 3.8 ms), the
  full-resolution block input cast to channels-last 7.8 ms.
- EMA-VFI small 720x1280 (178.5 ms): on tune-all hosts a geometry where torch's conv beats the plan ran as
  PyTorch's cuDNN conv + its own bias `add_`, then the model's bias + PReLU epilogue got no bias and ran as
  `prelu` + `copy_` (12 ms for the 16-channel full-resolution ConvBlock). `cudnn_hacc.conv` now hands the bias to the
  epilogue for non-pointwise torch convs: 178.5 -> 165.1 ms; goldens of every epilogue user (ema-vfi, gimm-vfi,
  memfof, realesrgan, span) 16 passed. Left: 23 `cat`s 15 ms (U-Net skips, head inputs).
- ViTPose-B 1080x1920 (85.7 ms): 84 % fused GEMMs + flash attention, the deconv head 4 ms: left.
- SEA-RAFT-S 480x640 (73.8 ms): 81 % fused CUTLASS convs, `dwconv7_ln_384` 5.1, corr 3.5: clean, left.
- Big-LaMa 512x512 (224.4 ms, 1024x1024 870.3): 1421 kernels, a third elementwise around the 18 FFC ResNet blocks
  (tune-all plans leave the folded BatchNorm's shift as an `add_` per conv, the two branch convs summed by `add`,
  then `clamp_min_`). Now each block FFC's local and global outputs are one `hitnet_conv` launch each:
  `relu(conv(local) + bias + other branch)` (residual input = the global-to-local conv / the spectral transform),
  and the fold's all-zero biases are dropped. `hitnet_conv` gained a ReLU epilogue (act 1) and a
  `hitnet_conv_acts()` mask (older builds: a separate ReLU). 512x512 224.4 -> 204.0 ms, 1024x1024 870.3 -> 809.9;
  goldens big-lama, hitnet-eth3d, aanet, rife, ema-vfi passed (hitnet-middlebury-d400: the known miss). Needs the
  x86 / Windows hitnet_conv rebuild. Tried, not kept: the Fourier unit's 1x1 conv as one `addmm` on the NHWC
  spectrum (204.2 -> 211.6 ms: cuDNN's fp32 1x1 beats the sgemm). Left: cuFFT r2c / c2r 58 ms, fp32 1x1 sgemm 10.
- OWLv2-B16 960x960 (160.6 ms): flash 58 + fused GEMMs 72, the float32 heads' three `ampere_sgemm` 10 ms each. The
  heads now run TF32 GEMMs in kernels mode (float32 kept for the rest): 158.7 -> 151.6 ms, golden passed.
- GFPGAN-v1.4 512x512 (123.7 ms): PyTorch's channels-last `upsample_bilinear2d` was 41.4 ms (28 calls, 13.6 ms for
  one 128 x 256^2 map, about a tenth of the bandwidth). The 8 | C maps now go through `dpt_fused`'s NHWC bilinear
  kernel (same arithmetic): 123.7 -> 96.9 ms, golden passed. Left: about 29 ms of bias / noise adds after the
  modulated convs (fusable into the conv epilogue later).
- Depth Anything V2-S (robot depth): 518x518 21.5 ms, 1080x1920 41.8 ms, GPU 95-98 % busy. Token GEMMs 14.6 ms at
  ~7.2 TFLOPS and `flash64_r1_hh` 13.8 ms at ~8 TFLOPS (2442 tokens, 12 layers), against the ~9 TFLOPS the fused
  GEMMs reach on this board: near its ceiling. A CUDA graph gains nothing (21.5 -> 21.0 ms).
- D-FINE-S / -N 640x640 (detection): GPU busy only 15.0 / 8.8 ms of 43.8 / 37.4 ms wall (465 / 423 launches). The
  graph is there but Linux replays it only for measured (ref, input) pairs, and the Orin rows held dfine-n at
  800x1344 only. With the graph: S 43.8 -> 15.5 ms, N 37.9 -> 9.5 ms. D-FINE N/S/M at 480x640, 720x1280, 1080x1920
  and 800x1344 queued in `graphs.jsonl` for the Sunday emit. Any camera size outside the profiled set stays eager
  on Linux (2.8-4x slower here), which is worth a look in the admission policy.
- PP-OCRv5-mobile 1080x1920 (234 ms, GPU 91 % busy): `dw_nhwc5_f16` 43 ms (x31) was latency-bound on its global
  loads (ncu: long_scoreboard stalls, 33 % occupancy at 103 registers). Each input row is now loaded one row ahead and
  the index math is 32-bit: 6x240x12x673 2.28 -> 1.87 ms, bit-identical. The CTC classifier (18385 classes) is padded
  to 18392 with zero weights and a -inf bias, so cuBLAS takes its aligned fp16 GEMM (4.3 -> 2.5 ms per line batch).
  `rec_lines` (the recogniser batch: OpenCV linear resize + normalise) computed both OpenCV taps, in fp64, for each
  of its 3 x 48 x width outputs; one thread per column now takes its column taps once and the block's 48 row taps
  from shared memory: six 61x1900 -> 48x2700 lines 4.77 -> 0.27 ms (16.8 -> ~1 ms per page), bit-identical.
  Model 234 -> 205.6 ms, server 762 -> ~730 ms; goldens pass. Left: the SE `mul` / `avg_pool` elementwise (12.5 ms
  mobile, 52.5 ms server). The server's fp32-accumulating conv configs are not the cost they look like: fp16
  accumulation there gives 730.6 -> 701.8 ms only (Orin's tensor cores accumulate fp32 at nearly the fp16 rate),
  not worth the precision. x86 / Windows ocr_levels need a rebuild.
- SAM-ViT-B 1080x1920 (210.7 ms, GPU 99 % busy): fused GEMMs 76 (9 TFLOPS), global-block flash with relative
  positions 51 (4 TFLOPS), `sam_pack` 31.3 (8 windowed blocks). sam_pack ran the 12 x 28 relative dot products per
  token in 8-column chunks: 48 busy threads of 128, the rest idle in the same warps, and 32 KB of static shared
  memory (5 blocks per SM). Now one thread per dot product into shared memory, then the 16-byte stores; shared memory
  sized per call (8 KB here): 31.3 -> 9.9 ms, model 210.7 -> 189.5 ms. Same fp32 summation order (sam-vit-b golden
  passes; sam-hq-vit-b keeps its earlier 0.00370 miss).
- BiRefNet-lite 1024x1024 (309 ms): the deformable ASPP's `deform_conv_fwd` was 96 ms over 20 calls, 58 ms of it
  the 7x7 at 256^2 (64 -> 256 channels, 105 GFLOP, 1.8 TFLOPS). With 128 x 128 tiles every pixel was sampled twice
  (once per 128 output channels). New `deform_conv_fwd_n256` for O > 128: 64 x 256 tiles, 2 x 4 warps of 32 x 64
  (6 fragment loads per 8 MMAs, was 9): 96.3 -> 68.2 ms, model 309 -> 281 ms, output bit-identical, goldens
  birefnet / -lite / ben2 / aanet x2 / aliked x2 passed. Rejected: 128 x 256 tiles (spills, 51 ms for the 7x7);
  a register-prefetched two-stage pipeline in dynamic shared memory (158 registers, one block per SM, 64 ms).
  ncu after: tensor pipe 15 % active, stalls spread over global loads / barriers / fixed latency: the next step
  is an ldmatrix + mma.sync core (WMMA costs about 20 instructions per HMMA here).
- ViTMatte-S 1080x1920 (403 ms): the decoder's x2 bilinear upsamples ran PyTorch's channels-last interpolate, then
  a `cat` with the skip. They now go through `bilinear_cl.cat_resized`, written straight into the concatenation's
  channel slice (an output pixel stride): 403 -> 307 ms. Needs the x86 / Windows bilinear_cl rebuild.
- Big-LaMa 1080x1920 (object removal at camera size; 1456 ms): 1421 kernels, cuFFT plus ~40 % layout and
  elementwise traffic around it.
  1. `fft_layout`: Fourier units on NCHW planes, the spectral 1x1's real / imaginary interleave folded into a
     (1, 2)-stride kernel: 1456 -> 1021 ms.
  2. The spectral 1x1 as an fp16 GEMM (fp32 accumulation; spectra scaled by 1/16 into fp16 range, exact) between
     transposing layout passes; one-pass `reflect_pad_cl`; SpectralTransform's `x + fu(x)` in the last layout
     pass: -> ~875 ms.
  3. The two FFTs' "ortho" scaling folded into those passes; bias + ReLU of the first conv, the downsamplings and
     the decoder in one vectorised pass (`bias_relu_cl`: PyTorch's channels-last broadcast `add_` is unvectorised,
     13 ms at 64 x 1080p); the decoder deconvs on `cudnn_hacc` (torch's cuDNN deconv wraps NHWC layout passes:
     55 -> 17 ms for the last); the upstream `+ 0` of the absent global branch dropped; spectral conv1 through
     `torch._addmm_activation` (cuBLASLt ReLU epilogue, bit-equal): -> 735 ms.
  Same error against portable fp32 throughout (noise input max 0.051, mean 3.8e-4); goldens passed. Rejected: the
  deconvs as 2x2 phase convs (slower: 13 / 11 / 15 vs 17 / 9 / 8 ms). Left: the two 7x7 convs (first 4 -> 64 38 ms,
  last 64 -> 3 52 ms; cuDNN gains nothing from padded channels), cuFFT ~130 ms, the irfft clone 23 ms.
  Needs the x86 / Windows fft_layout rebuild.

## CoTracker3 / MatAnyone / ZoeDepth (480x640, first profiles, 2026-12-12)

| model | wall (ms) | GPU busy | top costs | lead |
|---|---|---|---|---|
| cotracker3-offline (8 frames) | 919.8 | 101 % | CUTLASS h1688 GEMM 64x64 99 (24 calls), `interpolate` 83, fused convs 82, cuBLAS 79, `gather8` 62, flash 60 | sm75 GEMM tile on sm87; correlation sampling |
| matanyone (8 frames) | 746.3 | 87 % | elementwise 112 (1074 calls), tf32 convs 50, cuDNN BN 38 (223 calls), grouped conv 38 | host-bound, BN not folded, tf32 convs |
| zoedepth-nk | 460.4 | 101 % | cuBLAS 68+33, elementwise 59, mem-eff attention 49, fp32 bilinear 41, index 35 | fp32 upsample, attention on mem-eff path |

Done (2026-12-13):

- CoTracker3: `FUSED_CORRELATION` on (window + support GEMM + interpolation in one `cotracker_window.correlate` pass;
  the sm75 64x64 GEMM, `interpolate` and `gather8` go). Offline 919.8 -> 739.6 ms, goldens pass. Rows: offline
  portable 1150.7 / kernels 740.4 ms, online 1311.7 / 857.9 ms.
- ZoeDepth: BEiT relative position bias cached per block (`midas_beit.cache_bias`; the index gather was ~1.5 ms per
  block) 460.4 -> 424.8 ms; the attractor/log-binomial embedding upsamples in fp16 instead of autocast's fp32 (two
  128-channel 384x512 maps at 20 ms each) 415.8 ms; those and the DPT fusion upsamples on `bilinear_cl` (PyTorch's
  fp16 NHWC kernel was 61 ms over 10 calls) 364.5 ms. Left: the attractor loop in fp32 (`b_prev` comes out of
  softplus as fp32; sub/addcmul/addcdiv 53 + 22 ms) and `probs * b_centers` 15 ms.
- ZoeDepth attractors (f2f514e6a): every attractor of a layer in one `zoe_attractor` pass (a thread per pixel, its
  attractors in registers, float32 in PyTorch's rounding order: 1 ulp from the loop). Per layer 1.6-3.5 ms -> 0.14-1.0
  ms; goldens pass; row: kernels 364.5 -> 332.3 ms. Jetson-only manifest for now: joins the x86/Windows `--record` rebuild list.
- MatAnyone (480x640, 11 steps): conv and linear weights stored fp16 (autocast re-cast every weight each step:
  ~1070 copies) 746.3 -> 663.0 ms wall; decoder res blocks without the separate bias/ReLU passes (conv1 on cuDNN's
  fused conv + bias + ReLU, conv2 + bias + residual in one `fvm_conv` pass from 32 output channels; the 16-channel
  full-size block stays on cuDNN, fvm_conv ran it 2x slower) and the 1 x 1 decoder feature transforms run once per
  image instead of per step: GPU busy 631 -> 538 ms. Left at 480x640: host-bound eager loop (wall ~650 ms, graphs
  off in the profile), the fp32 tf32 sensory GRU convs 50 ms, unfolded BN in both encoders 38 ms (223 calls), the
  grouped direct conv 38 ms.

## DEFOM-Stereo ViT-L (2026-12-13)

Out of memory in both modes before the RAFT-family window lookups (next section). At f2f514e6a, 994x1482: portable
7615.8 ms, kernels 4639.9 ms (bfloat16 weights 1.47 GB; 1080x1920 portable peak 3677 MB). No golden on the Jetson.

## C-FoundationStereo-S portable (2026-12-13)

Out of memory in DINOv2's eager attention (`q k^T` and its softmax at 994x1482); portable now switches it to SDPA
(`sdpa_attention`, as kernels and DEFOM already do). Peak 3194 MB; goldens pass. Row (7b4336d14): portable 28085.7 ms
(kernels 13333.9 ms).

## Gated DINOv3 models (2026-12-13)

The gated checkpoints were copied from the Ubuntu box into `~/gated` (`FASTFORKS_WEIGHTS_PATH`); every sha256 matches the
cards. Rows (7b4336d14):

| model | portable | kernels |
|---|---|---|
| dinov3-vits16 | 16.6 ms | 12.4 ms |
| dinov3-convnext-tiny | 13.9 ms | 9.7 ms |
| pointdit-b-512 (no golden) | 239.8 ms | 164.8 ms |
| insid3-vitl16 (d1afa3ad5) | 1492.3 ms | 1156.2 ms |

- insid3-vitl16 ran out of memory while loading. It moved the 1.2 GB checkpoint to the device, but the DINOv3 CUDA
  runners fold and pack on the host (`_state` copies it back), so on the Orin's shared memory that copy was dead weight
  through both encoder builds. The state now stays on the host on CUDA (free memory at the second upload: 1.1 -> 3.2
  GB), and both modes load.
- Its one-time SVD (1024 x 4096 features of a black image) then failed in `dlopen` like GeoCalib's (JetPack 6's
  cuSOLVER 11.6 lacks `cusolverDnXsyevBatched`; the pip 11.7 fails on sm_87, see below): on integrated CUDA it now
  runs on the host, as on MPS. Goldens pass in both modes (the golden file came from the Ubuntu box, hash as
  `golden.toml`).

## RAFT-family flow at 1080p without the all-pairs volume (portable, 2026-12-13)

- RAFT-large, SEA-RAFT-M, FlowSeek-T and MemFlow ran out of memory in portable at 1080x1920: the fp32 all-pairs
  pyramid is 5.6 GB (RAFT-large) on the 8 GB Orin. New `corr` option (default "auto"): when the pyramid won't fit
  in free memory, the coarse levels whose volume fits are built (coarsest first) and the rest are computed per
  lookup from the feature maps (`flow._raft.window_corr`): pooling or halving the volume over fmap2's pixels equals
  correlating with pooled or halved fmap2, and the 9 x 9 window points share one sub-pixel offset, so a window is
  the dot products at the 10 x 10 whole pixels under it blended with four weights (row gathers, 4x faster than
  grid_sample's taps). Same values as the volume (unit test: 1e-5). Goldens use the volume (it fits).
- 1080p, warm, peak: raft-large 3.06 s / 1.9 GB, sea-raft-m 1.60 s / 2.0 GB, flowseek-t 2.32 s / 2.1 GB, memflow
  7.98 s / 2.0 GB (all windows via grid_sample first: 23.8 / 4.6 / 6.9 / 33.9 s; with coarse volumes: 8.4 / 2.1 /
  3.1 / 14.6 s).
- Known flake: `test_flow_memflow.py::test_kernel_lookup_matches_portable[135-240-1]` failed once in the full flow
  test run and passes alone (the CorrBlock reference vs the raft_flow kernel; not touched here).

## Portable OOMs fixed by chunking only when it won't fit (2026-12-13)

All eager CUDA only, decided from free memory (`_core.memory.fits_free_memory`), the maths unchanged (CPU: diff 0):
- DRCT-x4 (512x512) and EMA-VFI (1080p): window attention in chunks of windows that never cross an image, so the
  shifted-window mask rows stay aligned (`_core.memory.window_chunks`). DRCT's autocast keeps four fp32
  `[1024 windows, 6 heads, 256, 256]` copies (1.6 GB each). Peaks now 1602 / 1653 MB.
- GMFlow-scale1 (1080p): the global matching's `[HW, HW]` scores in query rows (`_global_flow_in_rows`), and the
  swin SDPA chunked over queries on CUDA too (sm_87's fallback materialises the scores). Peak 4245 MB.
- FlowFormer-small (1080p, float32): portable defers the 4.2 GB volume to the memory-bound forms (`_defer_volume`,
  as MPS) when volume + embeddings won't fit; `corr_windows` gathers per 256 MB pixel chunk (was 3.3 GB at once);
  `mps.attention` (GMA) in query blocks on CUDA too when the scores won't fit. Peak 1680 MB.
- Goldens (36, portable + kernels: gmflow, flowformer, drct, ema-vfi) pass. Known, not from this:
  `test_flow_gmflow.py::test_cuda_single_head_attention_onnx` fails on the Jetson with HEAD's attention too (ONNX
  decomposition error of its exporter).

## GeoCalib / AnyCalib without cuSOLVER (2026-12-13)

- torch's linalg library asks cuSOLVER for `cusolverDnXsyevBatched` (missing in JetPack 6's cuSOLVER 11.6), so any
  `torch.linalg` call on CUDA failed in `dlopen`; the pip cuSOLVER 11.7 loads but its kernels fail on sm_87.
- The solves are tiny (3 x 3 to 5 x 5 per batch item): `_core.small_linalg` (closed-form 2 x 2 inverse, unrolled
  Cholesky solve, same failure flags; float64 CPU check 1e-13) and AnyCalib's existing elementwise solve
  (`solve_small_export`) now run on CUDA. Goldens and the calibration tests pass in both modes.
- geocalib-pinhole 325 / 379 ms (portable / kernels), anycalib-pinhole 231 / 226 ms.
- AnyCalib kernels missed its golden on the Orin (intrinsics mean 0.79 px, tolerance 0.094). Bisect: graphs and
  `cudnn_hacc` change nothing, the `dpt_fused` ViT GEMMs move it (0.19 without them). The Orin's name is not GeForce,
  so `dpt_fused` took the full-rate tanh GELU; with `ACT_GELU` (erf) the mean is 0.032 (portable 0.072). AnyCalib now
  takes erf on every card, as depth-pro and UniK3D (40974ae9d): golden passes, kernels 228 ms.
- Its 1080p call is ~64 ms network + ~165 ms camera fit, which is host-bound (3,300 launches, 76 ms GPU): the
  admitted graph replays it in 128 ms (224 eager, bit-identical; row added to `~/graphs.jsonl` for the `--emit`).

## EoMT-L kernels slower than portable (2026-12-13)

- kernels 340 vs portable 320 ms: the fused `seg_up` upsample + argmax took the integrated-GPU class pruning
  (top-k candidates per source cell, then their argmax) at a 4x upscale (512 x 1024 -> 1024 x 2048): 92 ms against
  20 ms for the full pass. The pruning pays per source cell, so it only wins at large upscales.
- Measured on EoMT-L scores of real ADE20K / KITTI photos average-pooled to the source size (labels identical in
  every case): 64x prune 6.7 vs full 15.2 ms, 16x 23.7 vs 17.4, 4x 91.9 vs 20.2. SegFormer-b0's peaked logits
  prune far better (480 x 640, 14x: 21.4 vs 27.0 ms end to end), so the pruning now needs an 8x upscale
  (2043ad324). EoMT-L kernels 267 ms (portable 320), golden passes.

## GIMM-VFI-R portable at 1080p (2026-12-13)

Portable ran out of memory four times in a row; each fix is decided from free memory, so small inputs (the goldens)
and desktop GPUs keep the old path:
- RAFT's all-pairs volume (135 x 240 tokens: 4.2 GB float32): `flow._raft.window_lookup(pool="avg")` when the
  pyramid won't fit (GIMM pools the volume 2 x 2 over f2's pixels, which is f1 against average-pooled f2); same
  window order, 1e-5 against `_VolumeCorr` on CPU. No coarse volumes: level 1's 1 GB passed `fits_free_memory` and
  then failed (the allocator's cached bytes are fragmented).
- The bidirectional pair was built before the flow decoder and kept 4.5 GB of float16 pyramids alive beside it: now
  built after it (same ops). It is sampled once, so when two pyramids won't fit its windows come from the features
  too (`_pair_wont_fit`); its volume's `/ sqrt(c)` is in place (was a second 2 GB copy).
- `res_conv` (5 convs) in `_banded` row bands when six full-size activations won't fit; `_banded` halves its bands
  while one band (about 8x its input) won't fit: the final decoder runs 256 K-pixel bands (1 M ran out with 4.4 GB
  free, cuDNN's workspace included).
- 1080x1920 portable peak 3514 MB. Unit tests and the 4 goldens pass. Rows (10e674a94): portable 34969 ms (was out
  of memory; the windows sample the features per iteration), kernels 6507 ms.

## YuNet / RTMO (720x1280, rejected tweaks)

- YuNet: the fused expand + depthwise `xdw_kernel` is 4.1 of 7.5 ms. Output tile sweep (default 8):
  yunet-n 7.58 (8) / 12.21 (4) / 8.56 (6) / 8.00 (12) / 7.66 ms (16); yunet-s 6.88 / 10.03 / 7.28 / 6.84 /
  6.49 ms. The default is best for -n; -s gains 0.4 ms at 16, not worth a per-model tile table.
- RTMO: the head on fused conv kernels rtmo-t 29.15 -> 29.94 ms, rtmo-s 25.92 -> 24.47 ms:
  mixed, left off then (on since v0.5.1). The grouped head convs (`[104, 13, 3, 3]`, cuDNN's `implicit_convolve_sgemm`, 1.2 ms over
  48 calls) and the float32 DCC GEMMs are small; both models are launch-bound, so the gain is graph replay.

## Golden misses on the Orin (same values on the old kernels, so not from this work)

xfeat portable (keypoint recall 0.9969 vs 0.999: TF32 cuDNN; kernels mode runs IEEE FP32 and passes),
depth-anything-v2-metric-hypersim-s (depth mean |diff| 0.00117 vs 0.0011), megaloc (descriptor 0.0219 vs 0.021),
sam-hq-vit-b (pred_masks 0.00370 vs 0.0036). Tolerances left unchanged.

All golden misses in the speed rows (latest row per model and mode, 2026-12-13), to triage on the Orin:
- Far over the bound (real differences to find): yolox-tiny kernels (boxes mean 0.27), lw-detr-tiny portable
  (boxes 0.24), owlv2-b16 kernels (boxes 0.17), nafnet-gopro kernels (image p99 0.90), hgnetv2_b0 portable and
  kernels (logits mean 0.061; the 5060 Ti's portable fp16 is 0.0053, so the Orin's fp16 path differs in both
  modes), rtmdet-tiny kernels (8 detections, golden 9).
- Near the bound: bootstapir, boq-dinov2, dedode-v2-b, efficientvit-sam-l0 portable, flowseek-t, loftr-outdoor,
  mobile-sam, retinaface-resnet50, rtmo-t (both modes), rtmpose-t, shvit_s1 (both modes), tapnext.
- Triage (2026-12-13): the Orin's venv had drifted to timm 1.0.32 and transformers 5.20.2 (the test pins are
  1.0.30 / 5.19.0); pinned back with `uv pip install`. timm 1.0.32 pads HGNetV2's stem max-pool with -inf instead
  of 0 (an upstream fix: the learnable affine can make the stem negative), which moves hgnetv2_b0's logits by 0.062
  on any device, CPU included. With the pins hgnetv2_b0 and owlv2-b16 pass in both modes. Users on timm >= 1.0.32
  get hgnetv2_b0 logits outside the golden tolerance: a pin or a regenerated golden is the maintainer's call.
  nafnet-gopro kernels stays at p99 1.0 (bound 0.88): the golden is a 101x151 synthetic image whose output
  saturates, so pixels flip whole between 0 and 1 at the clamp. 2.5% flip in kernels mode, 1.8% in portable, and
  p99 jumps to 1.0 once more than 1% flip. Neither fp32 accumulation (cudnn_hacc off: 58 vs 63 ms at 256x256, no
  gain) nor the GeForce `dpt_fused` path changes that. rtmo-t (scores p99 0.00496 vs 0.0048, boxes 0.00033 vs
  0.00031) and lw-detr-tiny portable (boxes 0.2376 vs 0.23) stay just over their bounds.
- Not numeric: sam2.1-hiera-tiny (`dlopen` of torch's linalg library: the cuSOLVER gap above),
  unidepth-v2-vitl14 (the allocator's NVML assert), track-on2 (gated DINOv3 weights not in the cache).

Final sweep at 1e0da7a0e (2026-12-13, 144 models, portable + kernels) and the follow-up:
- efficientvit-sam-l0 kernels had regressed since 958ee162b (iou_scores p99 0.0075 vs 0.007, the same on every
  run). Feeding the portable embedding to the kernels decoder gives identical outputs, so the encoder was the
  source. Neither the timed `lin` choice (cuBLAS off, fp32 epilogue, timing off) nor cudnn_hacc's torch-vs-plan
  timing changed it. fvm_conv's fp32-accumulating configs below 576 products fixed it: `ACC32_MIN = 1` (every
  reduction) passes, and 16 fvm_conv models remeasured within noise (evsam-l0 42.6 -> 44.9 ms, the rest +-4 %).
  144 passed too; 288 did not (mean 0.0047), so there is no clean size threshold.
- megaloc kernels: exact GELU in the fused ViT-B passes. On the Orin `DptFused.gelu` is the tanh form.
  Fused ViTs with tanh GELU that pass anyway: depth-anything-v2-s, any2full, prompt-depth-anything-s,
  video-depth-anything-s.
- boq-dinov2 kernels failed at every Jetson commit (descriptor mean 0.0292 vs 0.026). Exact GELU, fp32 cuBLAS
  accumulation and the untimed `lin` path each leave 0.0292 unchanged.
- track-on2 needs the gated DINOv3 ViT-S+ weights. A copy from the Ubuntu box goes in `FASTFORKS_WEIGHTS_PATH`.
- flowformer-small-chairs portable runs past the 900 s per-run limit.

## Other clean profiles (warm, kernels mode, CUDA graphs where approved)

| Model | Input | Wall ms | GPU busy ms | Top costs |
|---|---|---|---|---|
| yolox-tiny | 640x640 | 17.0 | 6.1 | fused convs; launch-bound |
| yolox-tiny | 480x640 | 16.3 | 5.8 | fused convs |
| vitpose-base-simple | 256x192 | 24.3 | 9.6 | cuBLAS 4.8, one bilinear upsample 0.9 (before `_simple_head`) |
| dinov2-vits14 | 224x224 | 14.2 | 4.2 | launch-bound |
| rtdetrv2-s-coco | 480x640 | 29.7 | 20.1 | fp32-accumulate fused convs 5.4 (23 calls) |
| rf-detr-n-coco | 480x640 | 42.4 | 11.7 | launch-bound (27 % busy) |
| clip-b16-openai | 224x224 | 20.2 | 7.5 | cuBLAS 4.8 |
| siglip2-b16-256 | 224x224 | 16.1 | 7.9 | GEMMs |
| sam2.1-hiera-tiny | 1024x1024 | 78.5 | 76.8 | fused GEMMs 32.1, flash 13.1 (7.8 of it the three global 4096-token layers), elementwise 6.6, window `amax` pools 2.5 |
| rtmpose-t | 1080x1920 | 16.7 | 11.7 | person crop + SimCC heads |
| rf-detr-s-coco | 720x1280 | 46.4 | 17.2 | launch-bound (37 % busy); cuBLAS 6.6, elementwise 1.7, flash 1.6 |
| clip-b16-openai | 480x640 (1200 tokens) | 38.4 | 37.4 | linears ~8 TFLOPS, flash ~7: at the board's ceiling |
| ppocrv5-server | 1080x1920 | 730 | | fused convs; residual adds on [6, 1024, 6, ~680] 19 ms per page, at bandwidth (fusing them post-ReLU into the `fvm_conv` epilogue would save ~12 ms: needs a residual-after-act mode and a residual stride) |

| sea-raft-s | 720x1280 pair | 161.5 | 161.2 | fused convs 127 for 783 GFLOP (~6.2 TFLOPS), `dwconv7_ln` 12.9, correlation 10.3: compute-bound |
| rtmpose-m | 720x1280 | 25.8 | 23.7 | fused convs 14 (9 of the 22 fp32-accumulating), depthwise 2.3 |

Graph profiles of popular camera workloads (eager -> graph ms, `~/graphs.jsonl`, 2026-12-12; they reach the
policy with the Sunday `--emit`):

| Model | 480x640 | 720x1280 |
|---|---|---|
| rf-detr-m-coco | 51.1 -> 22.2 | 49.8 -> 22.2 |
| rf-detr-seg-n-coco | 52.5 -> 16.2 | 52.1 -> 16.2 |
| rf-detr-seg-s-coco | 53.2 -> 21.4 | 55.3 -> 21.4 |
| rtdetrv4-s-coco | 41.4 -> 16.5 | 40.9 -> 15.8 |
| lw-detr-small-coco | 44.8 -> 19.6 | 42.2 -> 20.3 |
| rtmo-s | 29.6 -> 19.3 | 26.2 -> 16.4 |
| rtmdet-s-coco | 19.2 -> 14.1 | 19.3 -> 14.5 |
| retinaface-mobilenet0.25 | 14.5 -> 3.9 | 14.7 -> 8.1 |
| rtmpose-m / dwpose-m | 15.9 / 16.7 (graph -1 ms) | 25.7 / 27.9 (same) |
| vitpose-plus-small | 24.4 -> 22.6 | 37.6 -> 36.7 |
| yolox-m | 21.3 (same) | 22.1 (same) |
| ppocrv5-mobile | 106 (same) | 176 (same) |
| sea-raft-s | 73.9 (same) | 161.5 (same) |
| sam2.1-hiera-small | 88.8 (same) | 89.3 (same) |

The transformer detectors are launch-bound on the Orin (2.3-3.3x from the graph); the conv and ViT models
below them are GPU-bound.

Launch-bound rows (GPU busy well under wall) gain from CUDA graphs; graph rows for these models at 480x640,
720x1280 and 1080x1920 were measured on 2026-12-12 (`~/graph_typical.py`).

## CUDA graph admission on the Orin (2026-12-13)

Graphs replay only for measured workloads (`_core/_measured_graphs.APPROVED`, keyed by host runtime). The existing
entries are RTX 5060 Ti / torch 2.14, so nothing replayed on the Orin. `tools/graph_profile_device.py` over every
kernels row (275 workloads, the 178 measured with an older kernel build re-run): 115 winners (bit-identical, graph
held, >= 5 % faster), e.g. AnyCalib 1080p 224 -> 128 ms, D-FINE-n 39 -> 10 ms, LW-DETR-tiny 36.5 -> 16.6 ms.
Out of memory under capture: ema-vfi and film 1080x1920, loma-b 768x1024, unidepth-v2-vitl14 994x1482.

96f6afc37 admits 21 of them (the Orin at its own 7 GiB VRAM class). The other 94 pin the Jetson's `fvm_conv` /
`fvm_r3` builds, compiled from uncommitted sources (PP-LCNetV3's post-activation affine, exact GELU in `fvm_r3`);
instead the Jetson went back to the committed sources (`fvm_conv` rebuilt as d5dbf57f8: the aarch64 manifest
predated 0585e95cd) and the 158 affected rows are re-profiled.

- Graphs did not replay in the speed survey: `~/remeasure.sh` exported `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`,
  part of the host runtime key (the profiles record it unset). It now exports it empty (`host_runtime` reads `""` as
  unset; `speed_check`'s `setdefault` keeps it). Kernels rows with graphs (d94523ec3): anycalib-pinhole 1080p 225 ->
  128 ms, lw-detr-tiny 800x1344 35.4 -> 16.0, parseq 32x128 39.1 -> 7.6, dinov2-vits14 14.4 -> 4.7, gfpgan 96.6 -> 86.9.
- Ten rows were profiled before their card gained a kernel library (LW-DETR-tiny and RF-DETR keypoint: `torch_ln`;
  RIFE, big-lama, lineart): `--emit` now leaves such rows out and lists them as stale (`+lib` / `-lib`).
- Package drift refuses admission too: the 12-13 profile of FocalNet-T and CoAtNet-nano ran while the venv had timm
  1.0.32 (cards pin 1.0.30), so no graph was held. Re-profiled with the pins (21703cb6a): FocalNet-T 224 27.0 ->
  7.6 ms, CoAtNet-nano 21.4 -> 5.3 ms (both launch-bound, GPU busy ~25 %). MobileNetV2 224, DINOv2-S 480x640,
  V-JEPA 2-L 224 and SEA-RAFT-S 480x640 hold no graph or gain nothing (6.8, 19.1, 32.1, 74.0 ms either way).
- Lead, not shipped: BiSeNet kernels with the channels-last logits resized by `seg_up` (SegFormer's `fused`) instead
  of `.contiguous()` + same-size bilinear + float cast: 16.2 -> 14.2 ms eager at 512, goldens pass. Declaring
  `seg_up` changes the resource key, so the three sm_120 graph approvals (512 x 512 1.65x) would lapse; ship it
  together with a re-profile on the CUDA box (and the Orin's 512 x 512, 480 x 640, 720 x 1280).

## Kernels-mode fixes from the low-ratio list (2026-12-13)

- ALIKED + FlexGlue (aliked-flexglue, 1024x1024 pair): autocast ran the matcher's LayerNorms in fp32 over strided
  q/k (C = 64, 0.7 ms a call). The fp16 blocks with `torch_ln` take kernels from 815 to 658 ms (portable 870). The
  remaining cost is flash attention (132 ms) and GEMMs (115 ms); next lead is LN + rotary fused over the strided qkv.
  The card gained `torch_ln`, so the CUDA box needs a `--record` of FlexGlue's validated libraries.
- GeoCalib-pinhole: launch-bound (102 ms GPU gap) for lack of Orin graph approvals. Admitted at 480x640 and
  1080x1920: 318 -> 213 ms at 1080p.
- LoMa-B (768x1024 pair), kernels 1784 -> ~1590 ms:
  - the DaD detector's VGG11 convs through DeDoDe's `prepare` (fused fp16 conv + bias, as DeDoDe's kernels mode),
    no longer bf16 autocast with a separate bias add: -70 ms;
  - the DINOv2 position table computed once per size (the bicubic resize of `[1, 1024, 37, 37]` is 21 ms a call
    on the Orin): -30 ms;
  - the fp16 channels-last bilinear upsamples between decoder scales through `seg_up.up_add` onto zeros (ATen's
    NHWC kernel: 25 ms for 196 -> 392 at 256 channels; 137 -> 25 ms over the pair). The card gained `seg_up`.
  What is left is the ViT-L itself (GEMMs ~460 ms, flash attention 247 ms) and the descriptor convs (~470 ms).
- Dead ends: ViT GEMMs at 257 rows (CLS + 16 x 16) gain nothing from re-tiling, cuBLAS already picks the best
  128 x 128 tile. BoQ: the fp32 aggregator still misses at 0.0289, so the error comes from the FastViT backbone.

## SPAN with capped values (512x512, x2 and x4)

- The caps as separate passes cost 21 ms (45.5 -> 67.1 ms, x4 48.6 -> 70.3). Inside `sr_conv`'s gate: 46.4 and 49.6 ms, the
  same 202 MB. On ten hard textures (stripes, sand, noise, a zone plate) kernels have as many noisy pixels as fp32 on
  the CPU within 8 % (or 3 pixels); seven calls in a row give the same bits.
- What is left: 19 `sr_conv` convs of 48 -> 48 channels, 1.95 ms each and 2.38 with the gate, 40 of the 46 ms. Tile
  192 x 48 is the fastest of all 13; the next one takes 2.5 ms. The caps are 0.14 ms per gate.
- No gain: pixel shuffle and clamp of x4 (3.5 ms) as one planar copy or with the clamp first. Not tried: Winograd. Its
  separate passes move about 5 times the memory of the conv, and it rounds worse.
