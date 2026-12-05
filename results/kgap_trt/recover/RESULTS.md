# ReCoVEr kernels: MobileNetV3 encoder on fvm_conv, NCHW mask GEMM (2026-12-05)

Commit 8129b4b03 (before: df096cb72). RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux. Protocol (`results/kgap_trt/waft/ab.py`):
first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; peak = max allocated over resident.
Command: `D=$PWD/results/kgap_trt/recover PY=results/kgap_trt/waft/ab.py TAG=mn_fvm2 bash results/kgap_trt/lineart/ab.sh recover-mn 1080 1920 recover-mn 544 960 recover-rn 1080 1920 recover-cx 1080 1920`
(rows: `ab_mn_fvm2.jsonl`, output diffs: `ab_mn_fvm2_exact.log`).

| model | input | before ms | after ms | first call s | peak MiB | max / mean diff vs before (px) |
|---|---|---|---|---|---|---|
| recover-mn | 1080x1920 | 28.11 | **22.68** | 0.274 -> 0.109 | 307.8 -> 239.6 | 1.5e-2 / 1.7e-3 |
| recover-mn | 544x960 | 8.93 | **6.96** | 0.541 -> 0.100 | 76.9 -> 65.9 | 1.3e-2 / 1.9e-3 |
| recover-rn | 1080x1920 | 36.88 | **35.90** | 0.103 -> 0.093 | 343.1 -> 343.1 | 3.8e-4 / 6e-7 |
| recover-cx | 1080x1920 | 55.40 | **54.49** | 0.120 -> 0.110 | 469.3 -> 469.3 | 8.5e-5 / 5e-7 |

TRT (table_i, 1080p): recover-mn 21.2 ms -> gap 1.32x -> 1.07x.
Golden (recover-mn kernels vs fp32 reference): mean 0.0079 -> 0.0066 px, p99 0.044 -> 0.020 px (fp32-accumulate depthwise).

## Changes
1. MobileNetV3 blocks (`_fvm_mobilenet`): every folded conv-BN-act with C % 8 == 0 runs on `fvm_conv`
   (`conv_fused` with hardswish / relu and the block residual in the epilogue; `dwconv` fp32-accumulate depthwise with the
   act fused). Profile (1080p): 314 -> 246 launches; hardswish (2.74 ms), half adds (1.69), clamps (0.71) gone.
2. SE (batch 1): the hard-sigmoid scale multiplies the 1x1 projection weight (`[O, C] * s[C]`) instead of the
   `[C, H, W]` activation: -1.29 ms (8 SE blocks). Batch > 1 keeps `x * s`.
3. Mask projection (all encoders): the 1x1 conv 256 -> 576 as a `dpt_fused` GEMM `W[576, 256] @ h[HW, 256]^T` per image,
   writing the NCHW layout `flow_upsample.convex` reads; the fp32 bias add is the float32 cast; 0.25 folded into W and b.
   Removes conv + 0.25 mul + float cast (0.30 ms) + NCHW transposing copy (0.98 ms). A cuBLAS `baddbmm` variant was as
   fast but added the 32 MiB cuBLAS workspace to rn / cx peaks (+32 MiB); the dpt_fused GEMM has none.
4. The seg_conv override of the one 1080p stride-2 depthwise (`_prepare_mn_depthwise`) is removed (fvm dwconv equal:
   182.8 vs 180.2 us).

## Rejected / measured (per-layer microbench, 1080p)
- Depthwise: fvm dwconv(+act) total 3036 us vs cuDNN conv + separate act 5396 us; best-of-three per layer 3017 us
  (cuDNN wins only the two k5 120-channel layers by 8 us each): keep fvm everywhere.
- seg_conv dwconv: relu only; not faster than fvm on any relu layer except the s2 64-channel one (2.6 us).
- Stem as an 8-channel zero-padded fvm `conv_fused` (stem_c8 path): 202 us vs cuDNN + hardswish 145 us, and the
  8-channel pair copy is slower than the 6-channel cat (513 vs 397 us): rejected.
- fp32-output cuBLAS mask GEMM: not allowed under `fp16_accumulate` (cuBLAS refuses half->float with fp16 accumulation).

## Remaining (1080p, recover-mn 22.7 ms, kernel sum 22.5 ms)
dwconv_tw 3.06 ms (15x), dwln7_8 2.70 (update block), fvm conv 2.74 + 1.34, fused_gemm 3.81, cuDNN 1.89 + 0.63,
pair cat 0.40 (fp32 images -> fp16 6-channel), SE means 0.60 (8x, near bandwidth).

# recover-rn: ResNet blocks on fvm_conv (commit a78fb0727, before = 31476079f), RTX 5060 Ti, 2026-12-05

Command: `D=$PWD/results/kgap_trt/recover PY=results/kgap_trt/waft/ab.py TAG=rn_fvm bash results/kgap_trt/lineart/ab.sh
recover-rn 1080 1920 recover-rn 544 960` (run twice, both rows in ab_rn_fvm.jsonl; first call, 3 warm-ups, peak reset,
median of 3 rounds x median of 5). Torch 2.14.1+cu130.

| model | input | ms before | ms after | first call s | peak over resident MiB | before vs after max / mean px |
|---|---|---|---|---|---|---|
| recover-rn | 1080x1920 | 35.72 / 35.81 | **30.82 / 30.84** | 0.093 -> 0.082 | 343.1 -> 343.1 | 1.1e-2 / 8.1e-4 |
| recover-rn | 544x960 | 7.94 / 7.96 | **7.85 / 7.84** | 0.078 -> 0.077 | 86.0 -> 86.0 | 8.3e-3 / 8.5e-4 |

TRT (table_i, 1080p): recover-rn 28.87 ms -> gap 1.24x -> 1.07x. Golden (kernels vs fp32 reference, re-recorded):
mean 0.00205 -> 0.00229 px, p99 0.00879 -> 0.00957 px (tolerance passes).

Change: `_basic_block` (rn only): conv1 and conv2 as `fvm_conv.conv_fused` with the ReLU in the epilogue; without a
projection the residual is one in-place add (the block input is a ReLU output, so `relu(x + y)` = `x + y`); with a
projection the 1x1 projection conv takes `y` as its residual and the ReLU (one kernel instead of conv + add + relu).
Profile 1080p: 223 -> 182 launches, clamps 5.50 -> 0.49 ms, half adds 2.97 -> 2.45 ms.

Microbench (mb_rn.py, us; hacc = cudnn_hacc conv with fused bias, the current path):

| conv | hacc | hacc + relu | fvm act 0 | fvm relu |
|---|---|---|---|---|
| 64->64 540x960 3x3 | 563 | 902 | 634 | 611 |
| 64->128 540x960 3x3 s2 | 289 | 441 | 293 | 303 |
| 128->128 270x480 3x3 | 486 | 640 | 497 | 482 |
| 128->256 270x480 3x3 s2 | 244 | 272 | 256 | 258 |
| 256->256 135x240 3x3 | 463 | 477 | 479 | 483 |

Whole stride-1 block (relu, relu, add, relu): 64 ch 2647 -> 1724 us, 128 ch 1659 -> 1210, 256 ch 1045 -> 1028
(hacc with a `bias_res_relu_` epilogue: 2306 / 1492 / 1006); outputs bit-equal to the hacc path in the microbench.

Rejected (mb_rn_stem.py, 7x7 s2 stem 6 -> 64 of the 1080p pair): hacc + relu 852 us, `torch.cudnn_convolution_relu`
799 us (-0.05 ms, not worth a code path), fvm on an 8-channel zero-padded pair 600 us but the 8-channel pair costs
677 us (cat with an expanded zero) vs 402 us (6 channels): no net gain.
Remaining residual adds (11x, 2.45 ms): `x + relu(conv2)` needs ReLU before the add, which `conv_fused`'s epilogue
(`act(conv + bias + res)`) cannot express.

## dpt_fused erf-GELU tile rule (recover-cx and every erf-GELU dpt_fused user; d99fe05aa)

RTX 5060 Ti (36 SMs), 2026-12-05. `DptFused.gemm_cfg` ran every erf-GELU GEMM on 128x64 tiles (cfg 2). On GeForce erf
GELU now follows the general rule (128x128 for >= 2 waves of such tiles, else narrower); full-rate cards keep 128x64
(their `f.gelu` is tanh; no measurements there).

Microbench (mb_cx_gemm.py, mb_gelu_rule.py: 7 x 30 sustained calls, us; c0 = 128x128, c2 = 128x64):

| GEMM (M x K -> N, erf GELU) | c2 | c0 |
|---|---|---|
| recover-cx 32400 x 768 -> 3072 | 2313 | 2146 |
| recover-cx 32400 x 384 -> 1536 | 728 | 640 |
| recover-cx 129600 x 96 -> 384 | 457 | 411 |

c0 / c2 over ViT-L (K 1024 -> 4096, M 1025 .. 37000), ViT-H (1280 -> 5120) and ConvNeXt shapes: 0.87 - 0.94 at >= 6
waves, 0.998 at 4.4 waves, 1.278 at 1.3 waves (M 197 x 768 -> 3072; the rule keeps c2 there). eq_gelu_cfg.py: cfgs 0, 2
and 3 give bit-identical outputs (GELU and residual epilogues).

A/B (ab_gelu_c0.jsonl; before 738cc5311, after = d99fe05aa; `D=... PY=results/kgap_trt/waft/ab.py TAG=gelu_c0 bash
results/kgap_trt/lineart/ab.sh REF H W ...`; first call, 3 warm-ups, median of 3 x median of 5):

| ref | input | ms before -> after | peak over resident MiB | output |
|---|---|---|---|---|
| recover-cx | 1080x1920 | 54.36 -> 52.18 | 469.3 (unchanged) | bit-equal |
| sam-vit-h | 1024x1024 | 124.63 -> 122.55 | 208.3 (unchanged) | bit-equal |
| sapiens-seg-1b-goliath | 1024x768 | 172.05 -> 168.90 | 614.5 (unchanged) | bit-equal |
| dinov3-vitl16 | 1024x1024 | 59.90 -> 58.81 | 125.1 (unchanged) | bit-equal |
| depth-anything-v2-l | 518x518 | 20.62 -> 20.21 | 144.2 (unchanged) | bit-equal |
| depth-anything-v2-s | 518x518 | 3.709 -> 3.692 | 39.9 (unchanged) | bit-equal |

First calls unchanged (within 0.01 s). Tests: test_kernel_fuzz -k dpt (--slow) pass; policy / contract / docs pass
except the 2 known test_contract failures.
