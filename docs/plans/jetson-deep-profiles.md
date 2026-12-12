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

## Other clean profiles (warm, kernels mode, CUDA graphs where approved)

| Model | Input | Wall ms | GPU busy ms | Top costs |
|---|---|---|---|---|
| yolox-tiny | 640x640 | 17.0 | 6.1 | fused convs; launch-bound |
| yolox-tiny | 480x640 | 16.3 | 5.8 | fused convs |
| vitpose-base-simple | 256x192 | 26.1 | 9.9 | cuBLAS 4.8, one bilinear upsample 0.9 |
| dinov2-vits14 | 224x224 | 14.2 | 4.2 | launch-bound |
| rtdetrv2-s-coco | 480x640 | 29.7 | 20.1 | fp32-accumulate fused convs 5.4 (23 calls) |
| rf-detr-n-coco | 480x640 | 42.4 | 11.7 | launch-bound (27 % busy) |
| clip-b16-openai | 224x224 | 20.2 | 7.5 | cuBLAS 4.8 |
| siglip2-b16-256 | 224x224 | 16.1 | 7.9 | GEMMs |
| sam2.1-hiera-tiny | 1024x1024 | 94.7 | 92.8 | fused GEMMs ~43, flash 15.6, elementwise 6.6, fp32 antialiased upsample 2.2 |
| rtmpose-t | 1080x1920 | 16.7 | 11.7 | person crop + SimCC heads |

Launch-bound rows (GPU busy well under wall) gain from CUDA graphs; graph rows for these models at 480x640,
720x1280 and 1080x1920 were measured on 2026-12-12 (`~/graph_typical.py`).
