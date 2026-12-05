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
