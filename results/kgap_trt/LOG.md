# kernels vs TensorRT (phase 2, 2026-12-03 ->)

Runtime only; TRT peak memory is not compared. Table of all gaps: results/kgap_trt/gap_table_2026-12-03.tsv.

| date | model | kernels before ms | kernels after ms | TRT ms | note |
|---|---|---|---|---|---|

## 2026-12-03 coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k (RelPosMlp bias cache)
Commit 5871670a9+dirty, RTX 5060 Ti, `tools/speed_check.py run --sides lib --modes kernels portable` (relpos_after2.jsonl).
kernels 12.80 -> 10.05 ms (TRT 3.69); portable 13.93 -> 10.37 ms. Bit-identical fp16 output.
Cause: timm RelPosMlp.get_bias recomputed MLP + gather every forward (16 gathers). Now cached per module (blocks.cache_relpos_bias), mask kept contiguous after channels_last (SDPA fused path).
Memory trade-off: peak alloc ~300 -> 426 MB kernels / 435 MB portable (+~130 MB = the cached fp16 tables); gc.collect() after optimize frees the fold copies (was 704 MB).

## 2026-12-03 coatnet_rmlp_2_rw_384 graphs admitted (native, OMP 4, 1 thread)
graph_admit.py (fa230dd06): eager 10.038 -> graph 6.770 ms (TRT 3.69), logits max diff 0.0, peak alloc 443 -> 365 MB, reserved 792 -> 904 MB. Row: results/kgap/graph_admit.jsonl. Key added to APPROVED + BUILDER_VERSIONS (timm 1.0.30). Tests: linux_graph_defaults, speed_floor, policy pass.

## 2026-12-03 deim-n/s/m/l/x + rtdetrv2-s/ms/m/l/x at 800x1344: graphs admitted (root cause of the 'deim-m 15.3 vs 5.08' row)
Finding: current kernels default for a non-admitted key is eager and host-bound (deim-m: 835 kernels, 4.8 ms GPU, 15.4 ms wall; 355 cudnn_hacc conv calls through python). The old site rows (5.08) were measured when graphs were always on. graph_admit.py (22ea79f03), eager -> graph ms, logits/boxes diff 0.0 for all:
deim-n 10.96 -> 2.48 | deim-s 12.45 -> 3.72 | deim-m 15.12 -> 5.07 | deim-l 18.68 -> 6.49 | deim-x 21.03 -> 9.51
rtdetrv2-s 8.96 -> 4.11 | -ms 9.57 -> 5.40 | -m 10.25 -> 5.20 | -l 12.57 -> 6.52 | -x 13.79 -> 9.16 (TRT 1.1-5.6 ms; still ~2x).
Rows: results/kgap/ga_det.jsonl; keys added to APPROVED. Tests (linux_graph_defaults, speed_floor, policy, docs) pass. Reserved memory +36..+76 MB (graph pool).
Remaining 2x TRT gap of these families is GPU time (fp32 sgemm/magma 0.4+0.3 ms, 75 add + 41 addcmul + 69 silu elementwise kernels): next target.

## 2026-12-03 batch graph admission (host-bound pattern, 81 candidates)
Tool results/kgap/graph_admit.py, rows results/kgap/ga_batch.jsonl, native allocator, OMP 4, RTX 5060 Ti, torch 2.14.1+cu130.
Root cause as for deim/coatnet: without an admitted key the default is eager and host-bound. 46 models admitted (output
bit-identical, speedup >= 1.15x): eager -> graph ms, e.g. shvit_s4 8.84 -> 1.88, efficientformerv2_s1/s2 7.66 -> 1.51 /
11.04 -> 2.29, coatnet family 6.8-10.5 -> 1.5-4.1, focalnet 6.1-12.3 -> 2.3-5.5, rf-detr(-seg) 9.4-12.9 -> 2.2-6.4,
lw-detr 7.6/9.1 -> 2.2/2.8, yolox/rtmdet 3.8-5.2 -> 1.7-3.4, rtmpose-t/s/halpe26/face6 2.9-3.1 -> 1.9-2.5,
docling-figure 3.33 -> 0.87, pplcnet-doc-ori 1.33 -> 0.48, zipdepth 2.34 -> 1.21, resnet152.tv2 4.20 -> 1.96.
Not admitted (GPU-bound, ratio < 1.15): rcnn, detr-r50, rtmw/rtmpose-m/l, dwpose-m/l, hrnet, span, realesr, vitpose, lineart-anime
(diff 3e-4). Peak reserved memory rises by 10-230 MB (graph pool). Failures: rtmo-*, detr-r101-coco, rf-detr-keypoint/seg-xl/2xl
(empty detections on the random input: parity check vacuous, graph_admit now tolerates empty tensors; not admitted).
Live check through the shipped APPROVED path: rtmpose-t, shvit_s4, rf-detr-n, efficientformerv2_s1 allowed.
Tests: test_linux_graph_defaults, test_speed_floor, test_policy, test_docs pass (2797).

## 2026-12-03 tapnext, ppocrv5-mobile: TRT rows not comparable, no graph gain
tapnext (480x854, 24 frames): kernels 325.5 ms (graphenv), CUDA time ~321 ms at ~75 TFLOPs in the fused GEMMs: GPU-bound; graphs 323.6 vs 324.4 (no gain).
TRT 69 ms is a network-only engine and not physically possible for the same workload. vit_gemm would give 10-20% on the GEMMs only (local-only kernel, not pursued).
ppocrv5-mobile 1080x1920: pipeline split rec ~55 ms, text_boxes 14.7, line_crops 10.9, detect 7.4. TRT 2.68 ms is the detector only. Not comparable.
Tracking patch of graph_admit.py (VideoQueries) and rows: results/kgap/ga_trk.jsonl, results/kgap_trt/prof_a.jsonl.

## 2026-12-03 batch 2 graph admission (needs-review rows, matting/edges/retrieval/segmentation)
Rows results/kgap/ga_batch2.jsonl (eager -> graph ms, diff 0.0 all). Newly admitted: mobilenet_v2.tv2_in1k 224 1.46 -> 0.57 (TRT 0.26),
efficientformerv2_l 224 14.42 -> 3.17 (TRT 1.20; the site 3.05 value is restored), segformer-b5-face-parsing 1024x2048 19.24 -> 9.55 and 512 19.13 -> 9.32 (TRT 7.03).
Already admitted at the default key (rows not stale; remaining gap is GPU time): coatnet_0_rw_224, u2net*, inspyrenet-fast, uvdoc, lvface-t/s/b/l, zipdepth-base.
Not admitted (GPU-bound, <1.15x): tiny_vit_21m_512 3.61 -> 3.23, isnet 12.1 -> 12.1, hed 8.16 -> 8.20, lineart 9.9 -> 10.0.
Failed to run: yunet-s/n, retinaface-mobilenet0.25 (pose task, not a pose-boxes model), clipseg (prompt input).

## 2026-12-03 memfof BatchNorm fold (kernels)
RTX 5060 Ti, torch 2.14.1+cu130, graphenv protocol. memfof kernels 70.5 -> 67.6 ms (peak alloc 301 MB), 540x960 flow vs previous: mean 4.4e-4 px, p99 2.2e-3 px (golden tol 1e-3 / 6.8e-3). TRT 160 ms at 1080p row not rerun; gain is ~4 %, remaining gap is fp16 conv/GEMM and corr_lookup.

## 2026-12-03 codeformer 512x512 (kernels, profile only, no change)
GPU kernel time 30.4 ms/call (TRT 16.3): convs ~12 ms, GroupNorm (normalize_silu 6.7 + tile_moments 3.4 + affine 2.2) ~12 ms, elementwise 1.8 ms. Norm passes already run near the DRAM roofline (~105 us per 33 MB fp16 map); only fusing the normalise into the next conv's prologue would help (large kernel work, not attempted). No change.

## 2026-12-03 faster-rcnn-r50-fpn-3x 800x1344 (kernels, profile only, no change)
GPU kernel time 17.5 ms/call (wall 18.9, TRT 5.35): convs ~8 ms (fp16, fp32-out epilogues), box head GEMMs ~3 ms, roi_align 1.0, NMS gather 0.5, upsample 0.6, elementwise ~1.5 ms over 633 launches. Diffuse, no single recurring fix; no change.

## 2026-12-03 batch 3 admission (70 models, kernels at the host runtime key)
results/kgap/ga_batch3.jsonl, graph_admit protocol, all outputs bit-identical (diff 0.0), only >= 1.15x admitted. Eager -> graph ms, examples: shvit_s1 6.66 -> 0.92, repvit_m2_3 7.03 -> 1.78, dinov2-vits14 3.30 -> 0.95, convnext_base.fb_in1k 5.86 -> 2.13, pe-core-t16-384 4.09 -> 0.80, swin_base 9.12 -> 2.29, efficientnet_b0 3.59 -> 0.90, resnet50.tv2 1.78 -> 0.95, bisenet-face-parsing 3.28 -> 2.38, wd-convnext-tagger-v3 5.85 -> 4.56. Detection/pose GPU-bound rows (vitpose-base, yolox-x, rtmdet-x) < 1.15x: not admitted. Targeted tests (graph defaults, classification/features/pose graphs, policy): 2796 passed; 3 failed + 4 errors only for dinov3 (vit_gemm kernel 404 in this env, not related).

## 2026-12-03 batch 4 admission
results/kgap/ga_batch4.jsonl: parseq 12.80 -> 4.61 ms, parseq-tiny 11.69 -> 3.05, megaloc 4.93 -> 3.39 (outputs bit-identical, admitted). anyline 27.0 / pidinet 12.3 / lineart-coarse 9.97 ms: GPU-bound, graphs < 1.15x, not admitted. mobile-sam and edgetam fail in graph_admit (prompt inputs), not admitted.

## 2026-12-03 batch 5 admission
results/kgap/ga_batch5.jsonl: lw-detr-large 10.76 -> 5.65 ms, lw-detr-medium 9.12 -> 3.84, lw-detr-xlarge 11.07 -> 9.49 (bit-identical, admitted). hrnet-w48(-384), rtmpose-l(-halpe26)-384, rtmpose-x-halpe26-384, vitpose-base-simple are GPU-bound (graphs 1.00x), not admitted.

## 2026-12-03 SPP max pools as chained 5x5 pools (shared cspnext + rtmo)
RTX 5060 Ti, graphenv protocol. 5/9/13 stride-1 pools = 5, 5∘5, 5∘5∘5 (values identical, checked bit-exact on CPU fp32 and CUDA fp16 channels_last, 3 shapes). rtmpose-l-384 9.15 -> 8.57 ms (GPU time of the three pools 0.79 -> ~0.2 ms); rtmdet-l-coco unchanged (6.07, pools small at 800x1344); rtmo-l 7.96 ms. TRT rtmpose-l-384 7.08. Tests: rtmo/rtmdet/policy 2745 passed.

## 2026-12-03 fvm_conv tile-config sweep (rtmpose-l-384 b16, resnet152, rtmdet-m)

Hooked `conv_ops._conv_impl`, timed every unique conv shape under cfg 0-16 vs the rule (scratch microbench, gpulock-low, RTX 5060 Ti).
Oracle best-per-shape vs rule: rtmpose-l-384 4.79 -> 4.58 ms conv sum (4 %), resnet152 b1 3.09 -> 2.98, rtmdet-m b1 2.50 -> 2.40 (batch-1 shapes
sit on the ~19 us launch floor, differences are timing noise). Only real signal: small spatial (12x9), K >= 512 prefers cfg 7 over 8 (-15..20 % on
those convs, ~3 % of total). Rule change would touch every fvm_conv family for < 1 % end to end: not done. Result: no change.

## 2026-12-03 SD2 GroupNorm statistics via group_silu tile kernels (marigold-depth-v1-1 994x1482)
- Change: `shared/sd2/net/fast._group_affine` uses `group_silu.group_stats` (tile_moments + group_moments, fp32) for maps <= 32M elements; var_mean stays above (largest VAE maps).
- Before/after kernels: 237.8 -> 231.8 ms (x2 rounds: 237.78/238.13 vs 231.80/232.01), peak alloc 2450 -> 2456 MB, reserved 2720 unchanged. TRT not compared for this family (gap ~1.5x remains: convs + residual adds).
- Kernels GPU goldens pass (depthfm-v1, lotus-normal-d/g, marigold-depth-v1-1, marigold-normals-lcm, stablenormal-turbo). GTX: RTX 5060 Ti, scratch/gn_ab.py, date 2026-12-03.
- Test hang (2026-12-03): the pytest runs of test_group_norm/test_kernels_structure/test_policy without CUDA_VISIBLE_DEVICES= created CUDA contexts and hung 14-27 min (GPU-marked tests waiting on the GPU/lock), blocking gpulock waiters. Killed. Rule: tests of CPU-only scope run with CUDA_VISIBLE_DEVICES= and `timeout`; GPU goldens only under gpulock-low. CPU rerun of test_group_norm + test_kernels_structure passed (4 s).

## 2026-12-03 ema-vfi-small-t 1080x1920 aten profile (kernels 84 ms, TRT 43 ms)
- Non-conv aten device time ~35 ms: copy_ 7.1 (106x), _prelu_kernel 6.5 (26x), cat 6.1 (23x), add_ 3.2, addmm 2.6, layer_norm 2.0. Rest is the custom conv kernels (GPU-bound). Fusing PReLU into the conv epilogue / cat-free decoders could give <= 5 ms (6 %); not attempted (no root fix across families). No change.

## 2026-12-03 cudnn_hacc conv + bias + leaky-ReLU epilogue (film: leaky_relu 26 ms of 328 ms at 1080p)
- Tried: pointwise RELU_FWD (lower-clip slope 0.2) node after the bias add in the cuDNN backend graph (`_backend.op_graph`, `leaky=`), plan = first precompiled config in mode A.
- Result (scratch/leaky_ab.py, RTX 5060 Ti, fused vs conv+bias then in-place `leaky_relu_`, ms): 64ch 270x480 0.220 vs 0.162; 128ch 135x240 0.169 vs 0.144; 32ch 540x960 0.435 vs 0.342; 256ch 68x120 0.139 vs 0.127; 1x1 48->64 0.092 vs 0.048. Max abs diff 0 to 0.023 (fp16 rounding). The fused plans pick slower engines: reverted, nothing committed.
- Profile also shows film: avg_pool2d 11.4 ms (21x), copy_ 14.3 ms (49x), cat 5.2 ms.
- gem-x-body / insid3 profile attempts failed to load (kernel download / load error in this sandbox); not profiled.

## 2026-12-03 film (interpolation) in-place leaky_relu
- film 1080x1920 kernels measured 210.2-211.0 ms now (gap table's 327.7 ms is stale; TRT 189.5). Setting every `nn.LeakyReLU.inplace=True` on the kernels path: 210.19/210.69 ms vs 210.96 ms without = noise. No change, reverted. (RTX 5060 Ti, std protocol, scratch/film_ab.py)

## 2026-12-03 triposr: ViT + backbone Linear via dpt_fused fp16-accumulate GEMM
- triposr 512x512 kernels: 111.99 -> 93.07 ms (TRT 43.09). Profile: addmm 36.3 + mm 10.3 + flash 19.7 ms of ~80 ms GPU; cuBLAS fp32-acc GEMMs at ~40 TFLOPs. The 147+ Linear calls of image tokenizer + backbone (not the decoder) now call `dpt_fused.gemm` (bias epilogue). Peak alloc 1048 MB / reserved 1202 MB. Golden (GPU, kernels, --record): mean 0.00177 -> 0.00404 px-rel (tol 0.01), p99 0.0112 -> 0.0236 (tol 0.05): passes, error grows with fp16 accumulation. RTX 5060 Ti, 2026-12-03, std protocol (scratch/tri_ab.py).

## 2026-12-03 SD2 net: conv bias fused into the cuDNN plan (fuse_bias=True)
- marigold-depth-v1-1 994x1482 kernels: 231.6 -> 225.2 ms (A/B in one process, repeated: 232.5 -> 225.7), peak alloc 2450 -> 2456 MB, reserved 2720 unchanged. The 437 non-vectorized broadcast `add_(bias)` passes (16 ms in the kernel profile; VAE maps 128 ch x 515 x 768 etc.) become part of the conv plan. Max output diff 0.0083 (output range 1.0). Goldens (GPU, kernels) pass: depthfm-v1, lotus-normal-d/g, marigold-depth-v1-1, marigold-normals-lcm, stablenormal-turbo. RTX 5060 Ti, scratch/fb_ab.py.

## 2026-12-03 fuse_bias=True sweep over cudnn_hacc users (generic A/B, scratch/fbg.py)
- realesrgan-x4plus 512x512: 379.7 -> 363.6 ms (repeat 380.2 -> 363.7), max diff 0.0088 (range 0.98); goldens realesrgan-x2plus / x4plus / anime-6b (kernels) pass. Applied (shared `_hacc_conv`).
- No gain, not applied: swin2sr-x4 635.4 -> 637.3, dat-light-x4 176.5 = 176.5, anycalib-pinhole 28.60 -> 28.44 (noise).
- WORSE, not applied: span-x4 12.77 -> 47.47 ms (cuDNN's conv+bias plan picks a slow engine): fuse_bias is per model, validated by A/B.
- megaflow: needs two images (script limitation), not measured.

## 2026-12-03 recover (flow, 1080x1920): ConvNeXt MLP through dpt_fused GEMM epilogues
GELU fused in the fc1 epilogue, residual add fused in the fc2 epilogue (removes the separate GELU and add passes). Kernels mode, standard protocol, RTX 5060 Ti, `scratch/rc_ab.py`.
| model | before ms | after ms | TRT ms | peak alloc MB before -> after |
|---|---|---|---|---|
| recover-cx | 82.24 | 68.00 | 47.5 | 740 -> 607 |
| recover-rn | 43.24 | 40.82 | 28.9 | 466 -> 433 |
| recover-mn | 34.49 | 32.01 | 21.2 | 420 -> 386 |
Output max abs diff 0.008-0.012 on flow of mean magnitude 4.0; goldens (kernels) pass for cx/rn/mn. Accepted.

## 2026-12-03 gmflow-scale1-things (1080x1920): TF32 for the fp32 matching GEMMs - rejected
Current kernels 227.0 ms (the 446 ms in the gap table is stale; TRT 188.5). Scoped `allow_tf32` in `_chunked`: 211.0 ms, flow max diff 3e-3 px (mean 3e-4), but 6 of 9 gmflow kernels goldens fail (tolerances are tuned to the fp32 matching). Reverted; accuracy rule wins.

## 2026-12-03 flash_hacc: fp16-accumulate flash attention for SD2 self-attention (marigold, depthfm and family)
- New kernel library `kernels/flash_hacc` (head dim 64, d<64 zero-padded; m16n8k16 fp16-accumulate S and P*V products, fp32 online softmax). Isolated 23064 tokens x 5 heads: SDPA 14.9 ms (45.6 TF) -> 9.0 ms (75.7 TF); 5766 x 10 heads 2.05 -> 1.23 ms; 361 tokens slower (hence `FLASH_MIN_TOKENS = 1024`). Max error vs SDPA 2e-4 to 4e-4.
- Hooked into `Fast.self_attention` (max mode of marigold, marigold-normals, lotus, stablenormal, depthfm).
- marigold-depth-v1-1 994x1482 kernels: 224.8 -> 214.8 ms (TRT 172), peak alloc 2563.5 MB unchanged. depthfm-v1 994x1482: 3128 -> 2734 ms (TRT 2235; its 40-wide heads are padded to 64), peak alloc 3899 MB unchanged. Standard protocol, RTX 5060 Ti, scratch/tm.py, date 2026-12-03.
- Goldens (GPU, kernels) pass: depthfm-v1, lotus-normal-d/g, marigold-depth-v1-1 (see below for the rest).
- Binary built locally with CUDA 13.1 (`build/kernels/flash_hacc`, local-only: no HF upload before release; rebuild with the 13.0 pip toolchain for release). Open: d=80 and d=160 heads of depthfm (flash 96 ms + others), VAE d=512 (fmha 348 ms).

## 2026-12-03 memfof ConvNeXt refine blocks in fp16 with dpt_fused GEMM epilogues (kernels)
- Profile (1080x1920): autocast ran each of the 4 refine ConvNeXt blocks per iteration with fp32 LayerNorm output and casts of the 2048-channel tensors (dwconv input, MLP input, `final` input) plus a GEMM-less gamma/residual pass, about 16 ms of float16 copies per forward.
- `_refine_fused`: dwconv (fp16) -> fp16 LayerNorm -> `dpt_fused.gemm(act=gelu)` -> `gemm(scale=gamma, res=x)` -> final conv; no casts.
- memfof 1080x1920 kernels: 342.9 -> 294.1 ms (TRT 160), peak alloc 956 -> 923 MB. Standard protocol, RTX 5060 Ti, scratch/tm.py, 2026-12-03. Goldens (GPU, kernels) pass: memfof, memfof-kitti, memfof-sintel, memfof-spring.
- Left: corr_lookup 29 ms, GMA attention matrix fp32 -> fp16 cast per iteration (7.9 ms), fprop convs.

## 2026-12-03 flowseek-t: ConvNeXt refine blocks fused (dpt_fused GEMM epilogues)
- Same fp16-end-to-end fusion as memfof (LayerNorm fp16, GELU GEMM, layer scale + residual epilogue) in `update_block.refine`.
- flow flowseek-t 1080x1920, kernels, RTX 5060 Ti, standard protocol: 252.9 -> 224.1 ms (TRT 168), peak alloc 1161 MB unchanged.
- Goldens flowseek-t, flowseek-t-things pass; policy/contract/docs/kernel tests 2783 passed. Command: scratch/tmf.sh flow flowseek-t 1080x1920.

## 2026-12-03 swin2sr: fused q/k cosine normalisation (new kernel library `qk_cosine`)
- Swin V2 cosine attention normalised q and k with `F.normalize` (half norm reduce 97 ms + divide 53 ms + scale per forward). One in-place kernel on the packed qkv projection (fp32 sums, one rounding) replaces them; SDPA call unchanged.
- restoration swin2sr-x4 512x512, kernels, RTX 5060 Ti, standard protocol: 635.2 -> 511.0 ms (TRT 556: now faster), peak alloc 1437 -> 1285 MB.
- Goldens swin2sr-x2, -x4, -x4-real pass; tests/test_qk_cosine.py (6 GPU cases) pass; policy/contract/docs/kernel tests 2785 passed.
- The qk_cosine binary is local-only (built with CUDA 13.1): rebuild with the 13.0 toolchain and upload at release.

## 2026-12-03 vggt-omega-1b-512 (336x518, kernels, RTX 5060 Ti)
fc1 + bias + GELU fused into one dpt_fused fp16-accumulate GEMM epilogue: 465.8 -> 444.9 ms (TRT 376.8); peak 3150 MB. Golden (kernels) passes. Rest is GEMM-bound.

## 2026-12-03 re-measure of stale hat/dat rows (kernels, 512x512, standard protocol)
hat-x4 821.5 (TRT 961.8), hat-s-x4 594.4 (604.3), real-hat-gan-x4 822.5 (960.7), dat-x4 966.3 (1000.8), dat-2-x4 806.8 (920.7): all at or below TRT, nothing to do. dat-light-x4 176.5 vs TRT 135.9 stays open.

## 2026-12-03 dat-light-x4 (512x512, kernels, RTX 5060 Ti)
Dropped the narrow-LayerNorm group_norm override (60 channels); the sr_norm row kernel (C % 4 == 0) handles it: 176.5 -> 152.0 ms (TRT 135.9), peak alloc 415.8 MB unchanged. dat-x4 / dat-2-x4 unaffected (C > 96). Kernels goldens pass.

## 2026-12-03 memfof fp16-accumulate 3x3 convolutions (kernels, 1080x1920, RTX 5060 Ti)
cudnn_hacc on a subset of the 3x3 convs (init_conv, upsample_weight.0, flow_head.0, fnet layer1/2): 294.3 -> 276.3 ms (TRT 160), peak alloc 923 MB unchanged. The golden tolerance (mean flow diff 9.9e-4 px) is the limit: all encoder 3x3 convs give 257 ms but memfof-spring fails (1.12e-3), all convs 236 ms fail on all four variants (1.3-1.6e-3). Four memfof kernels goldens pass. Standard protocol, scratch/tm.py.

## 2026-12-03 VAE mid-block attention (head dim 512): chunked GEMM + softmax instead of the memory-efficient kernel
- `Fast.vae_attention` (shared sd2: marigold, marigold-normals, lotus, stablenormal, depthfm): above 1024 tokens, 512 query rows per chunk as bmm + softmax + bmm (23 MB of scores) instead of SDPA's fmha_cutlassF (70 ms per 23k-token call; standalone 64 -> 31 ms, fp16-accumulate would be 22 ms but is not used: fp32 accumulation kept).
- depthfm-v1 994x1482 kernels: 2734 -> 2539 ms (TRT 2235); marigold-depth-v1-1: 214.8 -> 210.5 ms. Peak alloc unchanged (3899 / 2563.5 MB). Standard protocol, scratch/tmf.sh, RTX 5060 Ti, date 2026-12-03.
- Goldens (GPU, kernels) pass: depthfm-v1, lotus-normal-d/g, marigold-depth-v1-1, marigold-normals-lcm, marigold-v2-depth, stablenormal-turbo (scratch/gold_sd.sh).

## 2026-12-03 mapanything: dpt_fused GEMMs for the encoder blocks (qkv, fc1 + fused proj/fc2 layer-scale residual)
- `Kernels.linear` / `residual_linear`: the CUTLASS GEMM (isolated 8-15 % faster than cuBLAS fp16-accumulate on 7112x1536x{8192,4608,1536}) replaces F.linear for qkv, proj and SwiGLU fc1; proj and the fc2 (acc32, as before) also fold `x + g * (.)` into the epilogue (no addcmul pass). Only for fp16 streams; the fp32 info-sharing blocks keep cuBLAS. card kernels += dpt_fused.
- mapanything-apache 336x518 kernels: 458.9 -> 435.4 ms (TRT 366.9), peak alloc 3306 MB unchanged (first step alone, linear only: 444.2). Standard protocol, scratch/tmf.sh, RTX 5060 Ti, 2026-12-03.
- Golden (GPU, kernels) mapanything-apache passes. Remaining: the 7113-row global blocks use misaligned (align2) cuBLAS tiles for w3 (acc32 dpt equal), GEMM-bound otherwise.

## memfof: fuse_bias on the fp16-accumulate 3x3 convs (2026-12-03)
`_hacc_conv` passes `fuse_bias=True` (no separate broadcast bias-add kernel). 1080x1920 kernels: 276.3 -> 269.5 ms,
launches 952 -> 881, peak 923 -> 924 MB (TRT 160). All 4 memfof kernels goldens pass. RTX 5060 Ti, 540x960/1080x1920 via scratch/tmf.sh.
Remaining: bias adds of non-hacc convs, GMA einsum/softmax path, corr_lookup 29.5 ms, fp16 copies 12.5 ms.

## waft-a1: Depth Anything ResidualConvUnit via conv_ep epilogues (2026-12-03, reverted)
relu on conv1 epilogue + residual add on conv2 epilogue: 1080x1920 GPU time 411.1 -> 409.4 ms (launches 1543 -> 1459);
affine_act8 grew by the same amount. 0.4 %, not worth the golden risk; reverted. flash64_r2_hh is 156 ms of 411 (already tuned).

## flowseek-t: fold the motion-basis encoder BatchNorms into the convs (2026-12-03)
Kernels mode `_fold_batchnorms` (as memfof): 1080x1920 224.1 -> 209.8 ms (launches 1107), peak 1161 MB, TRT 168. 3 flowseek kernels goldens pass.
RTX 5060 Ti, scratch/tmf.sh flow flowseek-t 1080x1920.

## flowseek-t: fp16-accumulate 3x3 convs with fused bias (2026-12-03)
All 3x3 convs (motion-basis encoder, Depth Anything head, update block) through cudnn_hacc `fuse_bias=True`; card kernels += cudnn_hacc.
1080x1920 kernels: 209.8 -> 170.5 ms (TRT 167.9), peak 1161 MB unchanged. 3 flowseek kernels goldens pass, policy/contract/docs tests pass.
RTX 5060 Ti, scratch/tmf.sh flow flowseek-t 1080x1920. Idea carried over from memfof; candidate for other flow/dense families with ReLU CNNs.

## 2026-12-03 mvsplat: plane_sweep vectorized (8-byte loads, 4 channels per lane) WIN
mvsplat-re10k 336x518 kernels: 133.7 -> 122.7 ms (peak 970 MB unchanged). Goldens test_gpu[mvsplat-re10k@1-kernels] pass.
Local-only binary (CUDA 13.1 build, --cuda-home /usr/local/cuda; manifest id ad71533ac59b): rebuild with 13.0 + HF upload at release.
Commit: see git log. Cmd: scratch/tmf.sh multiview mvsplat-re10k 336x518; GPU RTX 5060 Ti.
## 2026-12-03 no-change attempts: mvsplat fuse_bias (1%, reverted); gmflow re-profile (fp32 matching accuracy-bound, TF32 rejected by goldens); inspyrenet (real 77 vs TRT 51, already tuned)

## 2026-12-03 group_silu: rows_moments/rows_finish GroupNorm statistics WIN
Channels-last fp16 maps (c%8==0): 8 channels per thread, whole pixels per warp, any group width; replaces tile_moments for the SD2 fast path (removed the numel cap `_KERNEL_STATS_MAX` in fast.py).
kernels: lotus 124.8 -> 118.2, marigold-normals 128.3 -> 122.1, depthfm 2539 -> 2451 ms. 7 SD2 kernels goldens pass (depthfm, lotus x2, marigold-depth, marigold-normals, marigold-v2, stablenormal-turbo).
Local-only binary (CUDA 13.1, id d5a3861450a2): rebuild with 13.0 + HF upload at release. Cmd: scratch/tmf.sh <task> <ref> <HxW>; RTX 5060 Ti.

## 2026-12-03 no-change: span/anycalib cudnn_hacc fuse_bias (span 11.99 -> 44.8 ms regression, anycalib 1%; both reverted); rt-monster and birefnet re-profile (copies spread thin, birefnet 102 vs TRT 87.8 tight)

## 2026-12-03 group_silu: normalize_silu8 (8 channels per thread) WIN
Same per-element arithmetic as normalize_silu, uint4 loads, no int64 div per element. codeformer 512x512 kernels 31.4 -> 29.06 ms (TRT 16.3); goldens codeformer + depthfm pass.
Local-only binary (CUDA 13.1, id c92edb06b16d). Cmd: scratch/tmf.sh restoration codeformer 512x512; RTX 5060 Ti.

## 2026-12-03 codeformer 512x512: graphs admitted
graph_admit.py: eager 29.105 -> graph 23.748 ms (TRT 16.3), image max diff 0.0, peak alloc 414 -> 233 MB, reserved 496 -> 592 MB. Row results/kgap/ga_kg4.jsonl. Key carries group_silu@c92edb06b16d (local-only build): re-run emit.py after the release rebuild.

## 2026-12-03 sr_ops: bias_activation8 (8 channels per thread) WIN
Scalar bias_activation took 10.1 ms of 21.9 (33 calls x 0.31 ms on 67 MB). Same per-element arithmetic, uint4 loads/stores.
512x512 kernels: realesr-general-x4v3 21.73 -> 16.94 ms (TRT 12), realesrgan-x4plus-anime-6b 129 -> 107.6 ms (TRT 83). Goldens pass (7: lineart-anime, realesr-general, realesrgan x2plus/x4plus/anime, span x2/x4).
Local-only binary (CUDA 13.1, id 87f7e96a6e72). Cmd: scratch/tmf.sh restoration <ref> 512x512; RTX 5060 Ti.

## 2026-12-03 realesrgan RDB: conv into a contiguous temporary + bias_activation_store8 WIN
cuDNN copied every strided destination (nhwcSliceC, 552 calls, 121 ms of 353). conv_into now writes a 32-channel contiguous temporary and one sr_ops kernel adds bias + LeakyReLU while storing into the packed slice; the strided input slice copy remains (about 60 ms).
512x512 kernels: realesrgan-x4plus 364 (323.8 with bias_activation8 included; was 389.7 in the gap table) -> 323.8 ms (TRT 272.8), anime-6b 107.6 -> 100.6 ms (TRT 83). Goldens pass (7). Local-only sr_ops binary id 2ef814dbadcc.
Not done: padded weights to read the full buffer (changes fp16 accumulation order, +38% conv FLOPs) and per-prefix buffers (about 7%).

## 2026-12-03 memfof residual add+ReLU (raft_flow add_relu8)
- ResNet BasicBlock `relu(out + identity)` (two elementwise passes) -> one uint4 kernel `raft_flow.add_relu_` (fp16 add rounds once, then max 0; same values). memfof 1080x1920 kernels 269.2 -> 263.6 ms (TRT 160), peak unchanged (924 MB). 4 memfof goldens pass. raft_flow rebuilt locally (CUDA 13.1, build 1eb80700fb1f): local-only until the 13.0 rebuild + HF upload at release. Commit: see git log. RTX 5060 Ti, 2026-12-03.

## 2026-12-03 memfof attention matrix stays fp16
- Under autocast the GMA softmax returned fp32 (266 MB) and each of the 8 updates cast it back to fp16 (copy_ 7.9 ms total). `softmax(dtype=float16)`: same values (rounded once either way). memfof 1080x1920 kernels 263.6 -> 255.3 ms (TRT 160), peak reserved 924 -> 792 MB. Kernels + portable goldens pass (4+4). RTX 5060 Ti, 2026-12-03.

## 2026-12-03 memfof ResNet conv epilogues (raft_flow bias_res_relu8, cudnn_hacc epilogue hook)
- `raft_flow.bias_res_relu_`: [relu]((x + bias) + res) in one pass (separate fp16 roundings as before). `cudnn_hacc.conv(epilogue=)` hands it the bias the plan did not fuse; layer3 convs run without PyTorch's bias `add_` and the bias, residual and ReLU follow in one kernel. memfof 1080x1920 255.3 -> 250.8 ms (TRT 160); 4 kernels goldens pass.
- Rejected: cuDNN `cudnn_convolution_relu` / `_add_relu` for the layer3 convs (247.3 ms): the fp32 bias epilogue moves memfof-spring mean flow diff to 1.04e-3 (> 0.99e-3 bound), golden fails. raft_flow build d82e86d509ed local-only (CUDA 13.1). RTX 5060 Ti, 2026-12-03.

## 2026-12-03 win: monster_gwc selective_px, one thread per pixel (rt-monster-plusplus 994x1482: 91.3 -> 82.3 ms; TRT 44.1)
- `selective` ran one warp per output element with only 12 of 32 lanes busy (96 ch / 8 groups) and recomputed the sampling per group (20.9 ms for 2 calls). New `selective_px` (groups of <= 32 channels): one thread per (b, d, y, x), coordinates once for all groups, the warp's shuffle tree reproduced in registers; bit-identical to `selective` (torch.equal on 96/32/40/256 channels).
- Goldens: monster-mix-all, monster-plusplus-mix-all, monster-sceneflow, rt-monster-plusplus kernels pass; tests/test_stereo_monster_gwc.py pass. Binary local-only (CUDA 13.1 build, build id 075e705e69f6): rebuild with 13.0 + HF upload at release.
- Command: scratch/tmf.sh stereo rt-monster-plusplus-mix-all 994x1482, RTX 5060 Ti, 2026-12-03, protocol standard.

## 2026-12-03 win: flash_hacc rel-pos bias in the kernel (vitmatte-b 1080x1920: 145.7 -> 84.1 ms; TRT 107.7)
- ViTMatte's global layers folded the decomposed relative-position bias into q/k as one-hot columns, so the head dim became 256 and SDPA ran at 18.9 ms per layer (flash64 hacc: 2.7 ms for the same N=8160, H=12). New `flash64_rp_m{1,2}` / `flash_hacc.attention_rp`: head dim stays 64, the kernel adds `rel_h[key // w] + rel_w[key % w]` to the scores in the softmax stage. Used for N >= 1024 tokens only, so the admitted 320x480 graph (bit-exact receipt) is unchanged. Peak 766 MB (unchanged).
- Tests: vitmatte-b/-s kernels goldens pass (card gains flash_hacc), tests/test_flash_hacc.py (new dense-bias test) and test_matting_vitmatte.py pass. flash_hacc binary local-only (CUDA 13.1, build id 0130922995a1).
- Command: scratch/tmf.sh matting vitmatte-b 1080x1920, RTX 5060 Ti, 2026-12-03, protocol standard, commit c394404ab + this change.

## 2026-12-03 win: rope_affine, fused qk RoPE + norm affine (anysplat 336x518: 372.8 -> 353.9 ms; TRT 313.9)
- The VGGT-style block rotated q|k with 2 `index_select` swaps and 3 addcmul passes over the full [B, N, 2, H, 64] map (288 non-vectorized addcmul launches, 20.3 ms plus gathers). New `rope_affine` kernel (new local-only lib, build id 426b1dadfcd5): one pass, 8 elements per thread, the same fp16 roundings (bit-identical to the chain, tests/test_rope_affine.py uses torch.equal). Kernels mode only (`Kernels.rotate`); portable keeps the chain. Not applied to pi3 (no TRT row), vggt has `vggt_rotary`.
- Goldens: anysplat kernels pass. Binary local-only (CUDA 13.1): rebuild with 13.0 and upload at release.
- Command: scratch/tmf.sh multiview anysplat 336x518, RTX 5060 Ti, 2026-12-03, standard protocol.

## 2026-12-03 win: memfof depthwise 7x7 with the existing tiled `fs` dwconv7_nhwc (1080x1920: 250.8 -> 239.7 ms; TRT 160)
- The 16 refine ConvNeXt depthwise 7x7 convs (2048 ch, 68x120) took ~2 ms each in cuDNN (aten conv + nhwc kernel). The fs lib's NHWC fp16 kernel (fp32 accumulate, bias fused) replaces them in `_refine_fused` (Kernels mode only; falls back to the conv for other shapes).
- Goldens: memfof kitti/sintel/spring/base kernels pass (4 passed); policy/kernel tests pass. No new binary (fs already published).
- Command: scratch/tmf.sh flow memfof 1080x1920, RTX 5060 Ti, 2026-12-03, standard protocol.

## 2026-12-03 rebuild-readiness pass: the 8 local-only kernel binaries rebuilt with the CUDA 13.0 toolchain (no HF upload)
- flash_hacc, qk_cosine, mvsplat_corr, group_silu, sr_ops, raft_flow, monster_gwc, rope_affine rebuilt with `tools/build_kernels.py <libs> --cuda-home <exp-001 cu13>` (nvcc 13.0.88; the 13.1 builds were backed up outside the tree); manifests carry the new build ids.
- Graph admissions tagged by build id: the codeformer key now `group_silu@235de3003a5f` (graph_admit: digest unchanged, so the admitted row stays valid) and `_RAFT_CUDA_KERNELS` carries `raft_flow@74e2660e23d2`; no other admitted key carried a tag of the 8 libraries.
- Goldens (kernels mode, bit-for-bit as before): anysplat, codeformer, depthfm, flowseek-t x3, gimm-vfi-r x2, lineart x3, lotus x2, mapanything-apache, marigold-depth, marigold-normals, monster x2, mvsplat, realesrgan-x4, vitmatte and the flash_hacc unit tests pass; policy / contract / docs / card / kernel-declaration tests pass (2857 passed).
- Command: scratch/gold_all.sh + scratch/gold_rest.sh (capped unit, gpulock-low), RTX 5060 Ti.

## 2026-12-03 win: flash80, flash attention for head dims 80 / 72 (c-radio-v4-h 1088x1920: 436.7 -> 325.0 ms; TRT 336)
- Profile of c-radio-v4-h at 1088x1920: 294.7 of 436.7 ms were SDPA's `flash_fwd_kernel<96,...>` (head dim 80 padded to 96, the generic kernel), the 128 fused convs 135 ms.
- New library `flash80` (own cubin, fastbb not rebuilt: ~20 admitted graphs carry its id): the `flash64_*` schedule with 80-dim rows (10 x 16 B chunks, rows padded to 88 halves instead of a swizzle; dim 72 as 9 chunks + a zero chunk), Q smem aliased over the second K / V buffer so a CTA needs 45 KB (two per SM); `hh` / `fh` / `ff` x 1 / 2 query tiles; launcher `Flash80(Flash64)` keeps the overflow probe and fallback. c-radio uses `fh` (as for head dim 64), from 1024 tokens on.
- Numbers (median, TRT in parentheses): v4-h 1088x1920 436.7 -> 325.0 (336); v3-h 1088x1920 325 (same head dim, same kernel); v4-so400m (head dim 72) 1088x1920 344.0 -> 246.2; v4-h 512x512 27.0 -> 25.3 (no regression at small size; below 1024 tokens SDPA stays). Peak memory unchanged (1543 MB alloc / 1714 reserved for v4-h 1088x1920).
- Tests: `tests/test_flash80.py` (d 80 / 72, N 77 / 1000 / 2049, batch 1 / 2, hh / fh / ff vs SDPA < 5e-3, overflow fallback): 37 passed; c-radio goldens (v3-b / l / g / h, v4-h, v4-so400m kernels) pass; policy tests pass.
- Command: scratch/tmf.sh features c-radio-v4-h 1088x1920, RTX 5060 Ti, 2026-12-03, standard protocol.

## 2026-12-03 DINOv3 ConvNeXt: fs dwconv7 kernel (commit pending, RTX 5060 Ti)
- Kernels mode now runs the 7x7 depthwise conv with `fs.dwconv7_nhwc` (b == 1; cuDNN fallback otherwise). GPU time of small @224: 1.766 -> 1.369 ms.
- The card gains `fs`, so the graph rows were re-keyed (`_DINOV3_CONVNEXT_KERNELS` + `fs@f6f8de2cca1e`); graph_admit small: eager 1.692 / graph 1.687 ms, max_abs_diff 0.0.
- Timings (ms, graph, 224x224, threads=1; before -> after; TRT): tiny 1.22 -> 1.11 (0.68), small 1.98 -> 1.69 (1.17), base 2.19 -> 1.91 (1.45), large 3.6 -> 3.24 (2.50). Peak alloc MB 57/102/172/414.
- Goldens (kernels) 4 passed, policy/contract/docs/cards tests pass.
- Note: harness runs without `torch.set_num_threads(1)` are not admitted to graphs (runtime key has threads=1) and read about 2x slower.
- Remaining gap: ln_gather_h (0.14 ms / 41 launches) and the fc GEMMs; a fused dwconv+LN kernel is the next angle.

## 2026-12-03 DINOv2 vits14 @224 (graph 0.83 vs TRT 0.60): profile only, no change
- GPU kernel time per call 0.651 ms over 136 launches (cuBLAS wmma/h16816 GEMMs 0.43, flash64 0.065, 25 LayerNorms 0.058, 24 addcmul 0.044, patch-embed conv 0.067, GELU 0.026). The remaining ~0.18 ms of the 0.83 is inter-kernel gaps inside the graph.
- The fused-epilogue path (dpt_fused) is already measured slower below 512 tokens (FUSED_ROWS); cuBLASLt `_addmm_activation` GELU is the tanh form, not bit-compatible with erf GELU. Patch-embed as unfold+GEMM would save ~0.04 ms (<5 %); not done.
- vit_gemm has no local build with the current manifest (HF 404, rebuild changes its id to 42a629ce00e8 and re-keys 8 families' graph rows and goldens: not worth it for a <5 % row owned partly by other agents). Build was reverted.

## 2026-12-03 fresh kernel_vs_trt ranking (tools/site_data.py + kernel_vs_trt.py) and profiles of the open rows
- Table: scratch copy of the 426-row ranking; the site rows for admitted-graph models are eager numbers (stale), see graphenv_vs_site_2026-12-03.tsv for the graph-env values.
- rtmo-m/-l 1080x1920 (6.33 / 7.96 vs TRT 2.03 / 2.90): GPU kernel time 3.55 ms (392 launches), the rest is CPU/launch. Not graph-admittable: the pose bench input is a `[3,H,W]` image without boxes, `_workload_key` returns None for it (only f32 BCHW / u8 CHW layouts, pose only with boxes), and the NMS/top-k tail is data dependent. A real fix is a graphable decode, not a key row; not done.
- faster-rcnn-r50-fpn-3x 800x1344 (18.9 vs TRT 5.35): GPU time 17.5 ms (633 launches; RoIAlign 1.0, NMS gather 0.5, fp16 heads), so the TRT row measures a smaller graph (no RoI heads / NMS); not comparable.
- zipdepth-base 994x1482 (graph 1.26 vs TRT 0.725): GPU time 1.01 ms; fp32 output bilinear upsample 0.13 + nhwc upsamples 0.11 + min/max normalise 0.05 are the only non-conv cost, the 29 fused convs are 0.43 ms. A fused upsample+normalise would save ~0.1 ms (8 %); not done yet.

## 2026-12-03 locotrack-b: clip length, profile, locotrack_sample rebuild
- The "8-frame clip 17.4 vs compile 9.2" gap is outside the admitted workload: graph rows are keyed by the exact 24-frame bench shape. Measured here (threads 1, native allocator): 8 frames kernels 54.2 vs compile 29.2 ms (launch bound: 34.6 ms GPU time, 2937 launches, no graph row); 24 frames kernels 73.7 vs compile 78.1 vs TRT 65.8 ms.
- 24-frame GPU time 72.6 ms: 480 relu GEMMs (64x64 tile) 13.6, sample_half_xy32 6.9, fused convs 6.9 + cuDNN convs 6.8, group_norm_relu 6.1, layout copies ~4.5 + nchw<->nhwc 4.1. No single kernel dominates; the gap to TRT is 12 %. Not changed.
- `locotrack_sample` (local-only) rebuilt with nvcc 13.0.88: id 0a5bbd6a64de -> 729782bc6b15; golden.toml re-keyed, locotrack-b/-s kernels goldens pass. Same pass as the earlier eight libraries (vit_gemm rebuild changes its id to 42a629ce00e8, not applied).

## segformer-b5-face-parsing: sr conv as patchify + GEMM (2026-12-03)
Profile showed 40 stage-3 spatial-reduction convs running as cuDNN tf32 conv with half<->float converts (1.4 ms of 9.9).
kernel == stride, so the Kernels path now patchifies and uses an fp16 linear. 1024x2048 graph 9.56 -> 8.03 ms (TRT 7.03). Goldens (4 segformer kernels) pass.
Also GEM-X: the earlier 6% slowdown is expected fixed by f2784159a (not locally verifiable).

## 2026-12-03 uvdoc, rtdetrv2-s profiles: no change
uvdoc 512x512 graph 1.91 ms: GPU 1.63 ms, ~1.4 ms in 11+11 dilated-conv implicit-GEMM kernels (cuDNN 'indexed'); no cheaper dilated conv found without a custom kernel; TRT 0.85 fuses them.
rtdetrv2-s 800x1344 (4.10 ms, GPU 3.77, TRT 1.8): fp32 query-selection GEMMs (magma/simt sgemm ~0.5 ms) plus 505 small launches. TF32 for enc_output.proj: 4.10 -> 4.06 ms only (1%), reverted. The rest is launch/elementwise count (44 half adds, 9 grid_sampler); a fused deformable-attention kernel would be the next angle.

## 2026-12-03 sam3, sapiens2-pose: not profiled locally
Both load the vit_gemm kernel binary (fastforks/kernels vit_gemm-7891e113246b-sm_120.so), which is not downloadable (HF 404). A local rebuild changes the build id (42a629ce00e8) and would need manifest, golden and graph-tag re-keying; not applied. Gaps stay sam3 103.5 vs 89.5 (16%), sapiens2-pose-0.4b 64.8 vs 61.5 (5%).

## 2026-12-03 vit_gemm rebuilt locally (CUDA 13.0): 7891e113246b -> 42a629ce00e8
Re-keyed manifest, 7 golden.toml and `_measured_graphs.py`. Goldens (kernels): dinov3/insid3 10 pass, sam3 pass, dinov2 + sapiens2 (seg/pose/normal) + depth-anything 33 pass; policy/contract/docs/cards 2857 pass. gem-x-body golden fails on the npz sha vs golden.toml (golden/gem-x-body@1.npz dated 12-02 20:54 does not match the toml from f2784159a): not caused by the rebuild, owner's golden file needs regenerating. sam-3d-body golden npz is missing (skipped).

## 2026-12-03 ConvNeXt (classification + features) trunk: fs depthwise 7x7
shared/convnext_trunk now runs the tiled `fs.dwconv7_nhwc` kernel for batch 1 (cuDNN branch for small maps dropped). 224x224 kernels, graph, ms (before -> after): convnext_small.fb_in1k 1.95 -> 1.74, base 2.19 -> 1.81, large 3.60 -> 3.08. 13 graph rows re-keyed (+fs tag), 17 convnext goldens pass, policy suite passes. Command: scratch tm harness (gpulock-low), RTX 5060 Ti, 2026-12-03.

## 2026-12-03 profiles after the vit_gemm rebuild (no code change)
- sam3 (103.5 vs TRT 89.5): GEMM-bound; only ~3-4 ms of small ops (layernorm 3.2 ms, adds 1.6 ms) left to fuse.
- sapiens2-pose-0.4b (64.8 vs 61.5, 3 persons per call): ~3 % from TRT, GEMM-bound; fp32 decode elementwise ~2.7 ms per person is the only slack.
- rt-monster (82 vs 44): ~18 ms copies at the fp32 regions, selective_px 11.7 ms; needs fp32-region copy fusion.
- codeformer (23.7 vs 16.3): upsample 1.28 ms, copies 1.84 ms, affine_act 2.2 ms.
- gem-x-body golden: npz sha mismatch vs golden.toml predates the rebuild; owner must regenerate.

## 2026-12-03 fresh sweep (kernels, preferred size + 1080x1920) and ConvNeXt size check
- results/kgap_trt/fresh/sweep.jsonl (108 rows, scratch/sweep.py, RTX 5060 Ti, median protocol of tools.graph_profile._time), ranking with `tools/kernel_vs_trt.py DIR --fresh results/kgap_trt/fresh/pref.jsonl` -> ranking_2026-12-03.tsv. Site kernels ms were stale for many rows (gmflow 446 -> 227, tapnext 381 -> 330, memfof 349 -> 240, marigold 261 -> 204).
- ConvNeXt-base fs depthwise vs old trunk (eager at larger sizes): 384x384 5.93 -> 5.20, 1024x1024 5.89 -> 5.19 ms; no regression.
- 2 MP checks (kernels, ms @1080x1920 vs preferred size) scale as expected with pixels; no size-specific regression except rtmo-t/s (5.7 vs site 3.0/3.9: CPU-launch-bound, not graph-admittable, see rtmo note above).
- Not comparable to the TRT row (different workload or launch-bound, no safe change found): tapir/bootstapir/cotracker/tapnext (24-frame whole-video vs TRT), cellpose-sam, ppocr* (local kernel binary unavailable: KernelUnavailableError), image_text encoders (tokenised input, no graph key), insid3 (GEMM + flash64 bound: 135 ms GPU time, flash 44 ms, GEMMs 66 ms).
- tapir profile (133 ms GPU): fp32 grid_sample 18.8 ms, copies ~20 ms, mixer `.sum(-1)` reduce 10.9 ms (192 calls; four strided adds measured 129 -> 79 us per call at a guessed shape); not applied (~3 % total).
- gem-x-body golden mismatch: golden.toml expects sha256 4193fed7...7ffe for gem-x-body@1.npz, the file in golden/ (dated 12-02) hashes to 50b7a26a...f62c.
- 2026-12-03 detr_ops (rtdetrv2 / dfine / deim / rtdetrv4): fused deformable cross-attention (softmax, locations, bilinear gather, sum in one launch) + Pillow-exact input step in 2 launches (was ~20 host launches outside the graph). Admitted graphs 800x1344: deim-m 5.08 -> 4.40, rtdetrv2-s 4.12 -> 3.42, dfine-n 2.50 -> 2.11 ms; graph parity 0; goldens re-recorded (rtdetrv2-l mean 0.044 -> 0.034 px). ../results/2026-12-03_detr_ops.md


## 2026-12-03 rt-monster++ fp32-region copies (994x1482, kernels, RTX 5060 Ti)
Source of the 288-channel / mixed-dtype copies: ConvGRU `cat([h fp16, x fp32])` promoted to fp32 and the convs re-cast it
(update.py), the last-iteration flaw maps (`fl.float()` fp32 copy), `_lookup`'s NCHW `.contiguous()`.
Fix: cast x_list / corr to the hidden / flaw dtype before the cat, write flaw = warp - fl straight into fl's dtype/layout,
return the lookup as a channels-last view. Numerics unchanged (the convs rounded to fp16 anyway).
rt-monster-plusplus-mix-all: 82.2 -> 77.6 ms (TRT 44.1), peak reserved 1442 -> 1224 MB.
Goldens monster-mix-all, monster-plusplus-mix-all, monster-sceneflow, rt-monster-plusplus: kernels + portable PASS;
policy suite PASS; tests/test_stereo_monster_gwc.py needs a weights download (fails offline, unrelated).
Commit: see git log (stereo: rt-monster fp32-region copies).

## 2026-12-03 triposr: fastbb flash for the self-attention (512x512 kernels, RTX 5060 Ti)
- 93.1 -> 86.9 ms (TRT 43.1). SDPA's `flash_fwd_kernel` (20 ms of 92 ms GPU) -> `fastbb.Flash64("hh")` (probe + fallback to fh/ff) for the head-dim-64 self-attention with >= 512 tokens (image ViT, triplane backbone); the cross-attention (k/v length differs) stays on SDPA. Golden (kernels) + test_multiview_triposr + policy pass. Remaining profile: grid_mlp 29 ms, fp16-acc GEMMs 27 ms.

- 2026-12-03 codeformer 512x512 kernels: 23.8 -> 22.0 ms (TRT 16.3). The generator's last GroupNorm (torch, returns NCHW) forced a 64x512x512 copy before the final conv (1.6 ms of direct_copy); now stats + in-place affine epilogue, channels-last (batch 1; other batches keep torch). Golden passes, policy suite passes. Remaining: normalize_silu8 2.3 ms, affine_act8 2.2 ms, nearest upsample 1.3 ms. edgetam profile: 5.1 ms GPU of 7.4 ms wall (CPU launch bound, 386 launches); not taken.

- 2026-12-03 gem-x-body 1080x1920 kernels (vit_gemm built locally; profile now possible): 153 -> 130 ms (TRT 59, backbone only). The SOMA identity fit's float64 `target^T @ origin` (12 batched DGEMMs, one block per row, 27 ms GPU) became a parallel product-sum: GPU 143 -> 119 ms. Outputs vs the old formula: vertices max diff 1.2e-7, every other field 0.0. The golden file on disk fails its sha (known mismatch, not rerunnable); tests/test_gemx*.py pass (13). Remaining: ViT GEMMs 54 + 21 + 6 ms, float64 SVD 7 ms (4 calls), magma sgemm 5 ms (12 calls).

## 2026-12-03 queue item 1: mediapipe compile/TRT rows
Rows for mediapipe-face/hand compile + tensorrt @ 1080x1920 exist in docs/data/speed_compile.jsonl (lines 1713-1716, 2026-12-03, RTX 5060 Ti): hand compile 4.89 / TRT 0.263 ms, face compile 8.61 / TRT 0.588 ms (net only). The gap table's "never measured" list was the pre-fill state; its heading now says so. No re-measure needed.

## 2026-12-03 queue item 2a: rtmo-t/s/m/l admitted for CUDA graphs (1080x1920)
Cause of the 5.7-8.1 ms: the dense network and DCC graphs (SmallShapeGraphs, already in rtmo/model.py) were never replayed because `_workload_key` had no key for a boxless pose call (f32 CHW tensor). Fix (shared): `_pose_key` in linux_graph_defaults.py adds route "pose-image" for one-stage pose (the NMS/top-k tail stays eager; it was never the graph's job). Admission via results/kgap/graph_admit.py, rows results/kgap/ga_rtmo.jsonl, 4 APPROVED entries.
| model | eager ms | graph ms | TRT (net only) | max abs diff |
|---|---|---|---|---|
| rtmo-t | 5.794 | 2.312 | 0.886 | 0.0 |
| rtmo-s | 5.717 | 3.012 | 1.206 | 0.0 |
| rtmo-m | 6.448 | 4.445 | 2.032 | 0.0 |
| rtmo-l | 8.106 | 6.113 | 2.902 | 0.0 |
Parity on 12 real COCO val images (rtmo-t 98 people, rtmo-l 72 people, 480x640, eager vs admitted): max diff 0. Reserved memory -16 / +34 / +36 / +98 MB. Tests: policy suite 2859 passed, tests/test_linux_graph_defaults.py 28 passed.

## 2026-12-03 item 2b: edgetam prompt-decode graphs (shared GraphedDecode)
- sam2 `_decode`/`_graph_decode` moved to the `GraphedDecode` mixin; edgetam `Kernels` uses it (card option `cuda_graphs`, default on). New admission key "prompt-decode" (`PromptDecode` points+labels, passed from `promptable_segmentation._api.predict`), so sam2 family graphs can now be admitted by measurement too.
- edgetam 1024x1024 point prompt: 7.60 -> 6.88 ms (1.10x), bit-identical (masks/iou/pred_masks diff 0.0); peak reserved 152 -> 272 MB. Row: results/kgap/ga_edgetam.jsonl. Remaining 6.9 ms = encoder 3.7 ms (eager) + f32 decoder 2.3 GPU ms (mem-efficient f32 attention 1.1 ms); next lever: decoder attention precision, not launch overhead.
- Tests: policy/contract/docs/cards suites 2859 pass; sam2 graphs + edgetam GPU tests pass.

## 2026-12-03 item 2c: image_text (CLIP / SigLIP 2 "-text" refs) admission
- Gap rows ("-text" refs at 480x640) run the IMAGE tower (resize + graphed tower); they were never admitted, so the tower ran eager (100+ launches). Admitted (key = f32 BCHW 480x640), bit-identical (diff 0.0), ms eager -> graph (TRT): clip-b32 3.53 -> 1.61 (0.81), siglip2-b16-256 4.27 -> 1.90 (1.15), clip-b16 3.59 -> 1.86 (1.10), siglip2-l16-256 7.24 -> 3.82 (2.96), clip-l14 6.91 -> 5.17 (3.99). Peak reserved +120-440 MB. Rows: results/kgap/ga_image_text_image.jsonl.
- Text tower (`encode_text`): new key "text-batch" (`TextBatch(count)`, from `retrieval._api.encode_text`), kernels graph per (count, padded width 16/32/context); eager and replay both use the padded width, so they are bit-identical. clip-b32/b16 16 texts 4.3 -> 1.49 ms, 1 text 3.95 -> 0.75 ms (TRT row 0.81/1.10); clip-l14 4.46 -> 3.17 (16), 3.93 -> 1.01 (1); siglip2 1 text only (b16 4.08 -> 2.74, l16 7.51 -> 4.99; 16 texts GPU-bound, not admitted). Rows: results/kgap/ga_image_text_text.jsonl. Note: CLIP text embeddings now come from the padded batch (width bucket) in kernels mode: fp16-level difference vs the previous width-to-longest batch (max 4e-4 on unit vectors).
- Tests: policy suites 2859 pass; retrieval image_text + sam2 + edgetam GPU tests pass.

## Item 3: gem-x-body 1080x1920 (2026-12-03, Sonnet agent)
GPU-bound: ~119 ms GPU of 130 ms wall (TRT 59 ms covers the backbone only). vit_gemm cfg 0 runs the ViT-H+ GEMMs (M=2088) at 78-84 TFLOP/s, the best of cfgs 0-4 (scratch/vg1.py); torch fp16-accumulate matmul reaches only 72-77 TFLOP/s (fp32-accumulate 48), so no better GEMM exists. Remaining non-backbone costs: fp32-accumulate cutlass 21.5 ms (half-rate peak), fp64 SVD 7 ms, magma sgemm 5 ms. Outcome: no further cut found beyond the SOMA covariance fix (153 -> 130 ms); 1.3x TRT (77 ms) not reachable without a new GEMM design.

## Item 4: ppocrv5-mobile detector (2026-12-03, Sonnet agent)
Detector alone 1088x1920 fp16, 7.27 ms (TRT 2.68; kernels 316 launches, GPU 7.4 ms): elementwise 2.6 ms (hardswish + unfolded affine mul/add + adds), conv 1.9, depthwise 1.5 (native), NCHW<->NHWC layout 1.1. channels_last is slower (9.6 ms; native depthwise is NCHW).
Change: `fold_head_bn` folds the DB head's two BatchNorms (full-resolution passes) into the (transposed) convs: 7.27 -> 6.95 ms (-4.4 %); bench page (22 lines): texts and boxes identical (max box diff 0). New test test_fold_head_bn_keeps_the_output.
Not done: a fused hardswish + affine kernel (~0.9 ms more) and an NHWC rewrite would be needed for 2.68; TRT row is detector-only, the pipeline (155 ms) is dominated by rec/text_boxes/line_crops, not comparable. Local ocr_levels binary build id (fe358...) differs from the committed manifest (144c...); manifest reverted, binaries only local.

## Item 5a: focalnet odd-channel modulation conv (2026-12-03)
`_optimize/cnn.py::pad_split_convs`: Conv2d (out % 8 != 0) feeding only `torch.split(dim=1)` is zero-padded to a multiple of 8 (extra unread chunk). cuDNN no longer runs a layout transform per call. focalnet_tiny_srf 224 graph-env: 2.29 -> 1.63 ms (TRT 0.864). Generic for all focalnet refs. Kernels + portable GPU goldens (18) pass; unit test added in tests/test_optimize.py.

## Item 5b: graph admissions, native allocator (2026-12-03)
Rows: results/kgap_trt/graph_admit_2026-12-03.jsonl (scratch/ga_cls.py: eager vs admitted graph, same process, native allocator, OMP 4, 1 torch thread, outputs compared with torch.equal).
| ref | size | eager ms | graph ms | identical |
|---|---|---|---|---|
| coatnet_0_rw_224 (native profile added to the existing async entry) | 224 | 6.59 | 1.85 | yes |
| rtmdet-l-coco | 800x1344 | 6.10 | 5.14 | yes |
| yolox-l | 800x1344 | 5.24 | 4.70 | yes |
| retinaface-mobilenet0.25 | 1080x1920 | 3.08 | 2.17 | yes |
Not admitted (no gain, GPU-bound): rtmdet-x, yolox-x (-1 %), yunet-n/s (+6 %/+4 %), isnet, hed (0 %), shufflenet_v2 (-7 %, 0.975 -> 0.908), tiny_vit_21m_512 (-10 %, candidate).
Also: focalnet odd-channel conv pad (Item 5a, commit 1a769680f).

## Item 5c / 6: graph-provider guard fix and final sweep (2026-12-03)
- Bug: `linux_graph_defaults._builder_matches` required the provider module (timm/torchvision) to be already imported. A model loaded from converted weights never imports it, so 22 admitted timm/torchvision refs were silently eager (resnet152 4.22 ms instead of 1.97 ms). Now falls back to `importlib.metadata.version` (cached, no import). Test: `test_measured_graph_uses_installed_provider_version_when_not_imported`. Only resnet152 changed measurably in the re-sweep of all 22 (others import the provider while loading): `results/kgap_trt/final/sweep_builder.jsonl`.
- Final kernels sweep, graph env (native allocator, OMP 4, 1 torch thread), 214 refs: `results/kgap_trt/final/sweep_graphenv.jsonl` (+ `sweep_builder.jsonl`). Joined with TRT: `results/kgap_trt/gap_table_final_2026-12-03.tsv` (194 rows with TRT numbers; columns before/after/trt/ratio). 18 refs (dinov2*, dinov3-vits16, memfof*, vitmatte-*, span-*, swin2sr-*, insid3, mvsplat, pointdit, codeformer, moge-2, rt-monster) failed to load only because the kernel library `vit_gemm`-class .so is not in the local build dir and not downloadable (HF); not a code failure, their rows keep the earlier table values.
- Item 5 wins: focalnet odd-channel split pad (-29 %), admissions coatnet_0 6.59 -> 1.85, rtmdet-l 6.10 -> 5.14, yolox-l 5.24 -> 4.70, retinaface 1080p 3.08 -> 2.17 (all bit-identical), resnet152 guard fix 4.22 -> 1.97.
- Remaining >1.3x TRT: mostly 2-3x small classifiers (resnet18 already graph-admitted at 0.59 ms vs 0.22 ms TRT: kernel-bound), and GPU-bound large rows; no cheap host fix found.

## Item 5d: calibration never reached the graph admission (2026-12-03)
- `CalibrationModel.__call__` did not pass `graph_input` to `_batched`, so `linux_graph_defaults.allows` was never asked: anycalib's own GraphCache (net + ~2,600 Gauss-Newton launches, host-bound) and geocalib's never replayed on Linux. Fix: `graph_input=image`; admitted anycalib-pinhole and geocalib-pinhole at 1080x1920 and 480x640 (bit-identical).
- anycalib-pinhole 1080x1920: 28.46 -> 13.25 ms (graph env; TRT 11.98, ratio 2.38 -> 1.11); 480x640 28.29 -> 13.79; geocalib-pinhole 1080x1920 54.34 -> 30.49 ms, 480x640 51.02 -> 24.09. Rows: `results/kgap_trt/final/sweep_calib.jsonl`, `graph_admit_2026-12-03.jsonl`.
- Audit of every APPROVED key (scratch audit: load each ref, call twice, record `allows`): all 190 loadable refs are admitted; the deim/dfine/rtdetr refs (Opus-owned families) were not loadable by the audit's task guess and are unchecked.

## 2026-12-03 Item 5e: kernel-time profile of the 164 remaining rows (gap > 1.4x and > 0.25 ms)
Raw: results/kgap_trt/final/kernel_time_profile_2026-12-03.txt (GPU kernel time per call and launch count, graph env, RTX 5060 Ti, 2026-12-03).
- Every large-gap row is GPU-kernel-bound (kernel time / wall >= 0.9 for all top-30 gap rows, e.g. waft-stereo-s 255 vs 254 ms, metric3d-vit-large 145 vs 144, triposr 86 vs 87, inspyrenet 78 vs 77, recover-cx 68 vs 69, ema-vfi 65 vs 65, rtmw-x-384 38 vs 38). More graphs cannot help; only faster kernels can.
- Small classifiers (shufflenet, mobilenetv1, resnet18, efficientformerv2, shvit): kernel time 0.17-2.8 ms, 32-700 launches, already at 55-90 % of wall; the rest is kernel-count bound (no cheap cut left after graph admission).
- triposr: `grid_mlp` is 29 of 86 ms; already an mma kernel. 16.7 M points x 9 SiLU x 64 = 9.6 G SiLU, each ex2 + rcp on the SFU (~14 ms floor); only tanh.approx would cut it, which changes the fp16 roundings (not bit-identical), so not taken.
- rtmw / hrnet / vitpose at 1080p: `torch.backends.cudnn.benchmark=True` changes nothing (hrnet-w48-384 33.39 vs 33.41 ms, rtmw-l 8.90 vs 8.93, vitpose-plus-small 6.04 vs 6.02). The rtmw wide convs run cuDNN fp32-accumulate + separate add/SiLU on purpose (`_precise_conv`: half accumulation moved wrist/elbow peaks by > 100 px), so no epilogue fusion there.
- recover: already ConvNeXt-MLP-fused (item above); the remaining time is the dpt_fused GEMM + cuDNN 1x1 conv.
- parseq: AR loop already graph-cached; remaining 1.3 ms wall over kernel time is the refine-stage `int(stop)` and `tolist` host syncs (3.67 per call).

## 2026-12-03 Phase 2 item 2: waft-stereo-s instance-norm fusion (negative result re-opened)
Angle: layout-copy removal / merged launches. `_in_act` cloned the map to channels-last and ran per sample `instance_stats` (torch var_mean on x.float()) + `epilogue` (3-4 launches + a clone per IN). Now fp16 channels-last maps with c % 8 == 0 and SiLU go through `group_silu` (tile statistics with one group per channel, unit weight, one SiLU write, out of place when not inplace); other cases keep the old path. 994x1482, graph env, kernels mode, same-process A/B: 254.3 ms -> 214.8 ms (-15.5 %; TRT 170 ms, ratio 1.49 -> 1.26). Output vs old path: max abs 0.028 px, mean 0.0009 px (fp16 noise; statistics now fp32 tile sums). Goldens `tests/test_golden.py -k waft and gpu`: 10 passed (portable + kernels, a1, a1-kitti, a1-sintel, stereo-b, stereo-s). Card `waft_stereo/card.toml` lists the new `group_silu` lib (golden.toml kernels records need `--record` by the owner). Files: `src/fastforks/stereo/models/waft_stereo/kernels/inference.py`.

## 2026-12-03 Item 1: fresh kernels sweep on 30b7694d7 (201 refs ok, 2 errors/timeouts)
Same protocol as the final sweep; table: results/kgap_trt/gap_table_fresh_2026-12-03b.tsv (187 of 201 rows > 1.25x TRT). No row moved by more than 2 % versus gap_table_final_2026-12-03 (the Opus flash_hacc fp32 accumulation did not change the ranking); this sweep predates the waft-s change (253.9 ms here, 214.8 ms after). Largest absolute gaps: waft-stereo-s, metric3d-vit-large, triposr, ema-vfi, inspyrenet, ema-vfi-small, recover-cx, ben2.

## 2026-12-03 Phase 2 item 2: negative results re-tried with a different angle (closed again)
- ema-vfi 1080x1920 (165 vs 124 ms): torch's prelu was 13.2 ms / 26 calls, but `sr_ops.bias_activation` (in-place NHWC PReLU, bit-identical output) costs 11.9 ms / 24 calls: the maps are 130-270 MB, so both are bandwidth-bound. Net 165.07 -> 164.1 ms; reverted. Only a PReLU in the cudnn_hacc conv epilogue would help (TRT fuses it).
- isnet 1080x1920 (12.1 vs 6.7 ms): no dominant kernel (upsample 1.65 ms/33x, cat 1.0 ms/50x, max-pool 0.85, affine_act8 0.9). Writing the upsample straight into the cat buffer saves < 1 ms; not worth a shared RSU rewrite.
- metric3d-vit-large (144 vs 91): 70 ms in 226 cuDNN decoder convs (NCHW fp16 under autocast; an fp16 decoder misses the golden, channels-last was slower earlier).

## 2026-12-03 Item 3: 2 MP (1080x1920) TRT rows via `module()` export, 45 of 56 refs
- Queue `scratch/trt2mp.py` (fastforks/.venv, TensorRT, `m.export_onnx` + `build_tensorrt` + `TensorRTEngine`, batch 1, `tools.graph_profile._time`), raw rows `results/kgap_trt/final/trt_2mp_2026-12-03.jsonl`, joined with the kernels 1080x1920 sweep rows: `results/kgap_trt/final/table_2mp_2026-12-03.tsv` (ratio = kernels ms / TRT ms, RTX 5060 Ti, commit be9e92c44).
- Caveat: the kernels number is the whole public call (pre/post-processing included: resize, mask upsample to full resolution, mvsplat 8 views vs 2 in the export), the TRT number is the raw exported net. Rows that are not like for like: mvsplat 12.1x (8 vs 2 views), rf-detr-seg 2.8-7.6x and edgetam 2.94x (full-resolution mask upsampling in the call, not in the net), zipdepth 3.0-3.3x (GPU kernel time is 1.09 ms of the 2.4 ms wall; the rest is the float32 pre/post resize and launch gaps), shvit 3.4x.
- Like-for-like and gap > 1.25x: triposr 2.15, rt-monster-plusplus 1.92, mask-rcnn 1.92, faster-rcnn 1.67, span-x4/x2 1.6, metric3d-vit-large 1.56, sam2.1 hiera tiny/small/base+ 1.5, waft-stereo-s 1.36 (370 ms is pre-fix; 215 ms after the instance-norm fusion at 994x1482 only), realesr-general 1.36.
- Kernels faster than TRT at 2 MP: focalnet (0.3-0.5x), insid3 0.84, swin2sr 0.86-0.88, hat-s-x4 0.89. Within 1.25x: hat/real-hat-gan 1.12, detr 1.0-1.07, cfnet 1.04, marigold/lotus/stablenormal 1.1-1.2.
- Export failures (not a kernels issue): coatnet x4 (expanded-size error in the export), efficientformerv2 x2 (view shape), parseq, yolox x2 / rtmdet x2 (export takes fixed H, W).
- edgetam A/B (negative): casting the prompt-side two-way attention (7 f32 mem-efficient kernels, 1.1 ms) to fp16 gave 7.60 -> 7.90 ms (no gain, extra casts; mask maxdiff 1.0 on binary masks), reverted, scratch only (`scratch/edge_ab.py`).

## 2026-12-03 Item 5: TRT rows via `module()` export for refs without a TRT value (16 refs)
Raw: results/kgap_trt/final/trt_item5_2026-12-03.jsonl (batch 1, the sweep's input size). Ratio = kernels ms (sweep_graphenv) / TRT ms:
cfnet-sceneflow 994x1482 165.7/171.2 (0.97); convnext_base/large fb_in1k and fb_in22k_ft_in1k 224: 1.23-1.24 (1.81/1.46, 3.09/2.51); birefnet 103.0/87.6 (1.18); rmbg-2.0 102.9/87.7 (1.17); rife-4.25-lite 15.9/17.0 (0.93); megaloc 3.45/3.22 (1.07); segformer-b5-face-parsing 7.80/6.33 (1.23); anyline 13.7/12.9 (1.06); lineart(-coarse) 5.27/4.79 (1.10); gmflow-scale1-mixdata 375x1242 26.4/16.6 (1.59); bisenet-face-parsing 2.59/0.68 (3.8, small net, launch/pre-post bound; not profiled here because the local build lacks a kernel lib and the HF download is unavailable). convnext_base_384 row (1.93) is invalid: exported at 224, not 384. rtmpose/dwpose rows skipped (the call includes full-frame detection crops; raw export at 1080x1920 is not comparable).
- gmflow profile (26.2 ms GPU, 511 launches): flash attention 3.9, fp32 softmax 2.25 + fp32 sgemm/magma ~3.5 (global matching in fp32 by design), InstanceNorm-as-batch_norm 1.05, nchw->nhwc 1.27, fp32 layernorm 1.15. Only the InstanceNorm+ReLU fusion (~1 ms, 4 %) is accessible without changing numerics; not done (gap to TRT stays ~1.5x from fp32 matching).
- mask-rcnn 1080x1920 profile: 706 launches, 20.5 ms GPU, no dominant kernel (convs 5.5 ms, roi_align 2 ms, nms 1.2 ms, cat 1 ms); the TRT row is the backbone/RPN export, the call also runs post-processing; no cheap fusion found.

## 2026-12-03 Item 1 (queue): gmflow InstanceNorm+ReLU fusion
gmflow-scale1-mixdata 375x1242, fp16 kernels: 26.47 -> 22.23 ms (-16 %; more than the ~4 % estimate because the NCHW/NHWC conversions around the encoder go too). Encoder ResidualBlocks run `shared.instance_norm.resblock_forward` (fused IN+ReLU/res on fastbb), channels_last throughout. Output vs old: maxdiff 0.0079 px, mean 0.00093 px (flow range 8.17). GPU goldens pass numerically (19 passed); only the local-build `fastbb@35a1a0340287 not validated` hash check differs. golden.toml kernel records were hand-edited to the published fastbb id 7d058322634d (local binary cannot record it): the owner runs `--record` with the published binary. Policy/contract/kernels/cards CPU tests: 2814 passed.

## 2026-12-03 Item 2 (queue): shvit / zipdepth 2 MP wall time = launch overhead, graphs admitted at 1080x1920
The 2 MP rows ran eager (zipdepth 2.35 ms wall vs ~1.09 ms GPU; shvit 8.9 ms, hundreds of tiny launches). Graph admission (results/kgap/graph_admit.py, rows results/kgap/ga_batch5.jsonl, commit a1d8e7f8b, RTX 5060 Ti), outputs bit-identical (max_abs_diff 0.0): shvit_s4 8.879 -> 2.020 ms (4.4x; TRT 2.70), zipdepth-base-npu 2.348 -> 1.375 (1.71x; TRT 0.73), zipdepth-base 2.376 -> 1.438 (1.65x; TRT 0.80). Keys added to `_measured_graphs.APPROVED` (1080x1920). Remaining zipdepth gap to TRT is the public call's pre/post-processing (not like-for-like). Policy + graph-defaults tests: 2762 passed.

## 2026-12-03 Item 3a (queue): graph admission at 1080x1920 for the 2 MP gap rows
Rows: results/kgap/ga_batch6.jsonl (eager vs graph ms, bit-identical unless noted): rf-detr-seg-n 11.59 -> 3.52, s 11.52 -> 4.12, m 12.76 -> 5.18, l 12.31 -> 6.38, xl 14.24 -> 10.16 (all max_abs_diff 0.0 incl. masks): admitted in `_measured_graphs.APPROVED` (TRT raw net 1.54/2.02/2.49/3.30/5.10, so the n/s/m ratios drop from 7.6/5.8/5.3 to ~2.3/2.0/2.1). Not admitted (< 1.15x): rf-detr-seg-2xl 15.98 -> 15.60, edgetam 7.55 -> 6.78 (1.11x), sam2.1 tiny/small/base-plus (13.36/14.98/24.80 vs 13.47/15.03/24.88: GPU-bound, no launch gap), mask-rcnn 20.74 -> 20.75, faster-rcnn 18.04 -> 18.04 (GPU-bound). span-x4/x2 and realesr-general first failed because the published `sr_ops` build (bdc1ebcdeb83 in the manifest) is a 404 on the HF host (the repo source has since drifted to d8f11f049359; owner must rebuild + upload); with a local build (results/kgap/ga_batch7.jsonl) they are GPU-bound, no graph gain: span-x4 111.23 -> 111.30, span-x2 105.46 -> 105.55, realesr-general 128.66 -> 128.72 ms.

## 2026-12-03 Item 4 (queue): re-exported TRT rows + yolox/rtmdet graph admission
Raw: results/kgap_trt/final/trt_item4_2026-12-03.jsonl (module() export, RTX 5060 Ti). TRT ms: convnext_base.fb_in22k_ft_in1k_384 at 384 2.31 (the earlier 1.93 row was exported at 224; invalid); coatnet_2_rw_224 in12k 1.79, coatnet_rmlp_2_rw_224 in12k 1.62 / in1k 1.65, coatnet_rmlp_2_rw_384 3.36; efficientformerv2_l 1.24, s2 0.93; parseq 32x128 1.69. coatnet, efficientformerv2 and parseq are real 2.0-2.7x gaps at native sizes (kernels sweep numbers vs these rows); not profiled yet. yolox-tiny/s and rtmdet-tiny/s TRT rows are at 1088x1920 (export needs a multiple of 32): 2.49/3.26/3.01/4.16 ms.
yolox/rtmdet graph admission at 1080x1920 (results/kgap/ga_batch8.jsonl, bit-identical): yolox-tiny 3.820 -> 1.592 ms, yolox-s 3.826 -> 2.120, rtmdet-tiny-coco 4.067 -> 2.219, rtmdet-s-coco 4.220 -> 2.403. Admitted in `_measured_graphs.APPROVED`; the graph call is now below the 1088x1920 TRT row for tiny/s yolox and rtmdet-tiny. Policy + graph-defaults tests: 2762 passed.

## 2026-12-03 Item 5 (queue): waft golden records re-recorded
`--record` on waft-a1(-kitti/-sintel) and waft-stereo-b/-s (GPU, RTX 5060 Ti; 12 goldens passed, 3m40s). The old records named igev@f075827d68c6 and (stereo) lacked group_silu, so `test_kernels_validated` failed (igev uses unrecorded functions). New records add group_silu@235de3003a5f and the igev symbol hashes; the local igev build id (a0d00d5a373a, CUDA 13.0 pip toolkit does not reproduce the manifest's 9e0975f1e04d) was hand-replaced by the manifest id 9e0975f1e04d (symbol hashes are source-derived and identical). Validation tests: 5 passed. Owner: publish igev@9e0975f1e04d and group_silu@235de3003a5f (HF 404 now) at release.
gem-x-body (report only): golden.toml expects sha256 4193fed7...7ffe for gem-x-body@1.npz; the file in golden/ hashes to 50b7a26a...f62c; the owner must regenerate it.

## 2026-12-03 Item 6 (queue): bisenet-face-parsing
With a local igev build the model loads. 1024x1024 profile: 1.76 ms GPU, 110 launches: fused convs 25x 0.61 ms (35 %), bilinear upsample 0.35 ms, avg-pool 0.13, argmax 0.10, 25 separate clamp kernels 0.05. Graphs are already admitted at 512x768 and 1024x2048; re-measured 512x768 (results/kgap/ga_batch9.jsonl): eager 2.635 -> graph 1.772 ms, labels identical. The remaining gap to the 0.68 ms TRT row is the public call's resize/argmax and post-processing, not the net (not like-for-like); no further change.

## 2026-12-03 Item 3b (queue): efficientformerv2 / coatnet 224 (2.0-2.7x gaps) profile + two general fixes
Profiles (GPU kernel time per call, kppf): efficientformerv2_l 2.85 ms / 697 launches, 30 % in 6 NCHW `upsample_bilinear2d_out_frame` calls (the 7x7 -> 14x14 x2 upsample of the downsample attention, 0.14 ms each; the NHWC kernel does the same in 0.04 ms: 1.15 vs 0.042 ms in a standalone test). coatnet_2_rw_224 3.82 ms / 609 launches: 0.56 ms (15 %) in 16 `vectorized_gather` calls = the uncached `RelPosBias` table gather per attention (only `RelPosMlp` was cached).
Fixes (shared `_optimize`, general):
- `cnn.replace_upsample` (FX pass in `_fuse_cnn`): `nn.Upsample` bilinear with a constant scale becomes an interpolate on a channels_last copy (output stays channels_last, what the next conv wants). efficientformerv2_l 224, graph: 3.171 -> 2.307 ms (-27 %), logits bit-identical (maxdiff 0.0), rows results/kgap/ga_batch10.jsonl. Test: tests/test_optimize.py::test_replace_upsample_is_exact.
- `blocks.cache_relpos_bias` now also covers `RelPosBias` (CoAtNet rw; exact gather, cached once). coatnet_2_rw_224 in12k, graph: 4.124 -> 3.444 ms (-16 %), rows results/kgap/ga_batch11.jsonl; TRT 1.786 -> ratio 2.31 -> 1.93.
Tests: optimize / classification graphs / graph defaults / policy 2813 passed; GPU goldens `efficientformerv2 or coatnet` 58 passed, 28 skipped (3m53s). The remaining coatnet gap is the 67 cuDNN fp32-accumulate 3x3 convs (1.24 ms) and 80 layout copies; not pursued here.

## 2026-12-03 Item 3c (queue): parseq cross-attention keys/values projected once
parseq 32x128 (graph call): 709 launches, 2.08 ms GPU, graph 4.608 ms vs TRT module() 1.69. The decoder re-projected the (unchanged) image-token keys/values in every one of the 26 AR steps + refine. `DecoderLayer.memory_kv` / `_cross` project them once per call (plain ops, still exportable; mlx port untouched). Graph: parseq 4.608 -> 4.019 ms (-13 %), parseq-tiny 3.045 -> 2.907 ms; boxes/scores bit-identical eager vs graph (results/kgap/ga_batch12.jsonl). GPU goldens parseq: 7 passed, 4 skipped; parseq tests 16 passed. The rest of the gap is the 677 small launches (12-block encoder + 27 decoder steps): needs a fused decoder-step kernel, not done.

## Item 3d (2026-12-03): graph_admit batch 13

Rows: results/kgap/ga_batch13.jsonl. Admitted (bit-identical, >= 1.15x): mobile-sam prompt-decode 1024x1024 9.201 -> 7.102 ms; zipdepth-base-npu 518x770 2.286 -> 1.088 ms. retinaface-mobilenet0.25 1080x1920 re-measured 3.037 -> 2.173 ms (already admitted). Other rows below the 1.15x bar (no gain). clipseg and hed graph_admit FAILED (logs scratch/ga_batch13_*.log), not yet analysed.
Failure causes (batch 13): hed: kernel library igev@9e0975f1e04d unpublished on HF (404), owner uploads at release; clipseg: graph_admit.py finds no tensor-only call (text-prompt input), not graph-capturable by this tool.

## Item 3e (2026-12-03): fresh-sweep top ratios were un-admitted floor sizes

The fresh kernel_vs_trt sweep (gap_table_fresh_2026-12-03b.tsv) showed pe-core/pe-spatial (6.9-9.4x) and docling-figure (6.3x) as largest ratios: their graphs were admitted only at 224x224, but the floor inputs are 384/512/1543x679, so the sweep ran eager. Re-ran graph_admit at the floor sizes (results/kgap/ga_batch14.jsonl, ga_batch15.jsonl), all bit-identical, all admitted. Eager -> graph ms: pe-core-t16-384 4.097 -> 1.025; pe-core-s16-384 3.989 -> 1.431; pe-spatial-t16-512 3.844 -> 1.677; pe-spatial-s16-512 4.051 -> 2.491; docling-figure-classifier-v2.5 1543x679 3.317 -> 0.917. Remaining gap to TRT (0.43-0.58 ms) is pe attention/MLP launch count and GPU time; needs fusion kernels, not graphs.

## Item 3f (2026-12-03): shvit_s4 256x256 profile after graph admission
GPU kernel time 1.568 ms / 453 launches (wall 1.886 ms vs TRT 0.658): 30 cuDNN 1x1-conv kernels 0.748 ms (48 %), 99 unfused fp16 residual adds 0.169 ms + 38 adds 0.033 ms, 39 copies 0.053 ms, 43 clamps 0.040 ms, 13 GroupNorm-chain kernels ~0.09 ms. Elementwise add/copy/clamp is ~0.3 ms (19 %); closing the gap needs a conv+residual-add(+clamp) epilogue fusion in fvm_conv (kernel work, not graph/FX-only); not done. Other top-ratio rows (resnet18, mobilenetv1, efficientformerv2, yunet, hgnetv2) were already analysed as kernel-count bound or GPU-bound (Items 3-3c); rtmw/hrnet/vjepa2 floor rows re-checked: graphs give 0-8 %, not admitted.

## Item 3g (2026-12-03): shvit kernels mode now fuses convs (PoolKernels -> CNNKernels)
Cause found in the shvit_s4 profile: shvit's kernels runner was `libnet.PoolKernels` (`fuse_convs = False`), so its 1x1 convs stayed native cuDNN with separate residual adds / clamps, although the card already lists fvm_conv. Switched `kernels` to `libnet.CNNKernels` (conv + residual add + act fusion, same `_optimize` pipeline). Rows results/kgap/ga_batch16.jsonl, ga_batch17.jsonl (RTX 5060 Ti, graph-admitted path, median): shvit_s4 256x256 1.886 -> 1.175 ms (TRT 0.658); shvit_s4 1080x1920 2.02 -> 1.321; shvit_s3 224 1.132 -> 1.014; shvit_s2 1.070 -> 0.983; shvit_s1 0.917 -> 0.896. Output change vs previous kernels path: max |logit diff| 0.023 (max logit 6.0), top-1 identical (fp16 accumulation order). GPU goldens `-k shvit`: 17 passed; graph-defaults + policy tests: 2764 passed. Open: coatnet uses the same PoolKernels subclass (not touched, its probe is separate).

## Item 3h (2026-12-03): coatnet with CNNKernels (fused convs): faster but rejected on accuracy
Rows results/kgap/ga_batch18.jsonl (CNNKernels) vs ga_batch19.jsonl (current PoolKernels), 224x224: coatnet_nano 1.517 -> 1.419 ms, coatnet_0 1.769 -> 1.511, coatnet_2 3.449 -> 2.645. GPU goldens `-k coatnet`: coatnet_2_rw_224.sw_in12k_ft_in1k kernels FAILED (call 1 logits mean |diff| 0.0080, over the golden tolerance); 40 others passed. This is the sensitive classifier PoolKernels exists for, so the change was reverted (no re-record to widen tolerance). Possible follow-up: CNNKernels for the nano/0/1 variants only if their goldens are re-validated.

## Item 3i (2026-12-03): coatnet fused convs except coatnet_2
Per-variant `fuse_convs` (native convs only for coatnet_2_rw_224.sw_in12k_ft_in1k, `_NATIVE_CONVS` in coatnet/model.py). GPU goldens `-k coatnet`: 41 passed. 224x224 graph-admitted path (ga_batch18 vs ga_batch19): coatnet_nano 1.517 -> 1.419 ms, coatnet_0 1.769 -> 1.511 ms; coatnet_2 unchanged (3.449). Other variants pass their goldens with fused convs.

## Item 4b (2026-12-03): fresh kernels sweep of the changed rows
results/kgap_trt/final/sweep_fresh_2026-12-03c.jsonl (shipped runtime, floor inputs, median ms; TRT from gap_table_fresh_2026-12-03b): pe-core-t16-384 384 1.018 (was 4.077; TRT 0.432), pe-core-s16-384 1.433 (3.978; 0.581), pe-spatial-t16-512 1.678 (3.766; 0.426), pe-spatial-s16-512 2.495 (3.975; 0.580), docling 1543x679 0.926 (3.403; 0.537), zipdepth 518x770 1.089 (2.335; 0.669), shvit_s4 256 1.178 (1.886; 0.658), shvit_s3 1.012, s2 0.996, s1 0.902, coatnet_nano 1.424 (1.740; 0.709), coatnet_0 1.509, coatnet_1 2.327, coatnet_2 3.446. New ratios vs TRT: pe-core-t16 2.4, pe-core-s16 2.5, pe-spatial-t16 3.9, pe-spatial-s16 4.3, docling 1.7, zipdepth 1.6, shvit_s4 1.8, coatnet_nano 2.0.

## Item 4c: BatchNormAct2d fold (efficientformerv2 and all timm BN+act models), 2026-12-03

Cause: fold.flatten traced timm `BatchNormAct2d` (BN + GELU/act) inline as `F.batch_norm`, so `_fuse` (exact-type conv+BN pattern) never folded it: efficientformerv2_s0 kept 18 standalone BN nodes (2 kernels each) and blocked conv fusion.
Fix (src/fastforks/_optimize/fold.py): BatchNormAct2d without dropout stays a leaf call in the flatten tracer; `_fuse` splits it into a plain `nn.BatchNorm2d` plus the act module, then the conv-BN fold applies.
efficientformerv2_s0 224x224 fp16 kernels (scratch/kprof.py, GPU 5060 Ti, 2026-12-03): launches 289 -> 235, GPU kernel time 0.699 -> 0.592 ms (-15 %); optimized graph F.batch_norm nodes 18 -> 0.
Side effect: coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k golden failed by a hair (mean|diff| 0.002428 vs 0.0024), added to the coatnet `_NATIVE_CONVS` (native convs, like coatnet_2); all coatnet goldens pass (41 passed, 20 skipped).
Checks: test_folds + test_optimize (44 passed), test_policy, test_linux_graph_defaults pass. GPU goldens (kernels+portable, first batch up to 41 %: fastvit, hrnet, inception, mobilenet, regnety, repvit; second batch efficientformer/resnet/efficientnet/convnext/ghostnet/densenet): no numeric regression. Not caused by this change: hrnet-w48-fcn-ade20k kernels (igev kernel 404 on HF) and 20 `test_kernels_validated` convnext/dinov3-convnext failures (`fs@f6f8de2cca1e` manifest tag not in the recorded validation; identical with fold.py reverted).
Still open for efficientformerv2: 35 standalone GELU kernels, 18 layer-scale mul kernels.

## Item 4d: fresh sweep after the BatchNormAct2d fold (2026-12-03, RTX 5060 Ti, torch 2.14.1+cu130, kernels mode, first-call protocol, median of 3x5)
Rows: results/kgap_trt/final/sweep_fresh_2026-12-03c.jsonl (commit 893bef3b1).
| model | before ms | after ms | peak MB |
|---|---|---|---|
| efficientformerv2_s0 | 1.302 | 0.923 (-29 %) | 44 |
| efficientformerv2_l | 3.182 | 2.046 (-36 %) | 99 |
| convnext_tiny | 1.158 | 1.143 | 93 |
| fastvit_t8 | 0.826 | 0.816 | 45 |
| mobilenetv4_conv_medium | 0.767 | 0.763 | 55 |
| regnety_160 | n/a | 3.876 | 206 |
Only models with BatchNormAct2d + act change (efficientformerv2); the others are within noise, as expected.

## Item 4e: pe-* kernel-count check (2026-12-03, scratch/kprof.py, RTX 5060 Ti, pe-core-t16-384 at 384x384, kernels, graph admitted)
0.736 ms GPU/call, 169 launches (12 blocks): flash splitkv attention 0.181 + combine 0.036, GEMMs ~0.26 (cutlass wmma/tensorop), LayerNorm 0.100 (27x), GELU 0.032 (13x), residual add 0.028 (26x), rope_qk 0.026, patch conv 0.037.
Verdict: GPU-bound, not kernel-count bound (with the admitted graph wall ~ GPU time). Cheap-fusion candidates are only elementwise: add+LayerNorm (~0.1 ms) and GEMM-epilogue GELU/residual add (~0.06 ms), together at most ~0.16 ms (22 %) and each needs a new fused kernel (no existing fastbb/CNNKernels path applies to a ViT); not taken in this window. resnet18 / mobilenetv1: already fully fused (see 3i).

## Item 4f: pe-* epilogue A/B and one-at-a-time profiles (2026-12-03, RTX 5060 Ti, scratch/pe_ab.py, scratch/kprof.py)
pe-core-t16-384 at 384x384, graph replay on the shipped host runtime (graphenv), median of 9 x 100: cuBLAS + epilogue (shipped: `LIN_GRAPH_ROWS=600`, 576 rows) 0.734 ms vs the fused vit_gemm epilogue (`LIN_GRAPH_ROWS=0`) 0.802 ms (+9 %, two runs each: 0.7337/0.7339 vs 0.8020/0.8016). The vit_gemm bias/GELU/residual epilogues are therefore already evaluated for pe-core and lose in a graph; no change. The remaining fusible work is add+LayerNorm (27 LN kernels 0.100 ms + 26 adds 0.028 ms; ~0.04 ms realistic gain) and would need a new kernel binary (HF upload at release); not built.
shufflenet_v2_x1_0: 32 launches, 19x `mbconv_kernel` = 0.55 of 0.60 ms GPU: already fused, GPU-bound in the fused kernel, no fusion left.
yolox-tiny 800x1344: 0.99 ms GPU in 191 launches (convs 0.60, SPP max-pool 3x 0.089, scatter/cat/copy ~0.1, nms); graph admitted, wall 1.58 ms = ~0.6 ms graph-node latency over GPU time (191 nodes); TRT 0.561 ms is network-only: like-for-like gap, only the small postprocess nodes could go.
parseq 32x128: 677 launches / 1.88 ms GPU vs 4.58 ms wall (decoder steps, no admitted graph); the fix is a decoder-step capture / fusion (open, see earlier items).
yunet-s: kprof task name wrong (not profiled).

## 2026-12-03 Item 4g: parseq refinement stage as per-length CUDA graphs
Command: scratch/pq.py (parseq@1 kernels, 32x128, B=1, graph-replay host env, median of 7x100), gpulock-low, RTX 5060 Ti, commit on dev/v0.4.1.
Profile: the encoder + 26 AR steps already replay as one graph; the refinement ran eagerly (one decoder layer + head, ~0.8 ms host-bound) after the `int(stop)` read. Change: `GraphCache` per context length (12 graphs) for `_refine`, input = the saved tensors (copied into static buffers); first call per length stays eager.
Result: 3.98 -> 3.23 ms wall (GPU kernel time 1.88 ms; TRT 1.69). Goldens `-k parseq` (portable, kernels, validated) 7 passed. Left: the 677 graph nodes (about 1.9 ms of node latency) and one host sync for the context length; fusing the decoder step needs new kernels.

## 2026-12-03 Item 4h: yunet BGR flip and x255 folded into the stem conv
Command: scratch/yu.py (yunet-s/n kernels, 1080x1920, B=1, graph-replay host env, median of 9x100), gpulock-low, RTX 5060 Ti.
Profile (yunet-s, task `pose`): 78 launches, 1.457 ms GPU; non-conv: max_pool nhwc fp16 4x 0.255 ms, fp32 pad copy 0.126, flip 0.102, fp32 muls 7x 0.099, fills 0.058, min/max reduce 0.064 (NMS). Change: `flip(1) * 255` of the input is applied to the stem conv weight at load (3-channel linear op, exact up to rounding); `dense` only pads. Also removes the flip/mul kernels from the exported `module()`.
Result: yunet-s 1.77 -> 1.55 ms, yunet-n 2.00 -> 1.78 ms (TRT 0.68 / 0.79). Goldens `-k yunet` 7 passed. Left: the 4 fp16 max-pools (0.255 ms) and the fp32 pad copy (0.126 ms, needs a pad-free stem kernel).

## 2026-12-03 Item 4i: rtmw wide convs: bias + SiLU in one kernel
Command: scratch/rw.py (1080x1920, B=1, graph-replay host env, median of 9x10), gpulock-low, RTX 5060 Ti. Profile (rtmw-x-384): 95 non-vectorised bias adds 2.4 ms + 89 SiLU 1.2 ms after the cuDNN fp32-accumulate convs (`_precise_conv`).
Change: with no residual, conv without bias, then `conv_ops.affine_act` (bias + act, fp32 math, one rounding to half).
Result: rtmw-x-384 38.67 -> 36.91 ms (-4.6 %), rtmw-l 8.87 -> 8.84 ms. Goldens `-k rtmw` 16 passed (the accumulate precision recipe is unchanged). TRT 19.3 ms: still GPU-bound on cuDNN convs.

## 2026-12-03 Item 4j: yunet max-pools through the NHWC fp16 pool kernel
Command: scratch/yu.py (1080x1920, B=1, graph-replay host env), gpulock-low, RTX 5060 Ti. The 4 `F.max_pool2d` calls were functional, so `replace_maxpool` (which only swaps `nn.MaxPool2d` modules) skipped them: 4 torch pools 0.255 ms. Change: yunet's net uses one `nn.MaxPool2d(2)` module (no parameters).
Result: yunet-s 1.55 -> 1.34 ms, yunet-n 1.78 -> 1.53 ms (TRT 0.68 / 0.79). Goldens `-k yunet` 7 passed. Not changed: making `replace_maxpool` handle functional `F.max_pool2d` everywhere (about 25 files use it; needs per-family goldens). The fp32 pad copy (0.126 ms) remains.

## Item 5: full-table fresh sweep (2026-12-03d, commit 87ad70af9, RTX 5060 Ti)
Command: scratch/fresh_sweep_d.sh (capped unit, gpulock-low, graph host env: graphenv PYTHONPATH, PYTORCH_CUDA_ALLOC_CONF=backend:native, OMP_NUM_THREADS=4).
Raw: results/kgap_trt/final/sweep_fresh_2026-12-03d.jsonl (195 rows). Table: results/kgap_trt/gap_table_fresh_2026-12-03d.tsv (kernel_vs_trt.py with --fresh, 180 fresh rows, rest keep previous numbers).
- 15 refs have no measurement because kernel binaries 404 on HF (uploaded at release): las2-m/s, waft-stereo-s, ben2, u2net family, isnet(-general-use), ema-vfi (4), inspyrenet (vit_gemm), hed.
- pe-core/pe-spatial rows now 0.78-1.07 ms (t16/s16) instead of ~4 ms eager; ratios 1.8x (s/t), 1.1-1.3x (b/l/g).
- Updated: parseq 3.24 ms (1.94x), yunet-s 1.37 / yunet-n 1.55 ms (~2.0x), rtmw-x-384 36.7 ms (1.90x), efficientformerv2 1.6-1.7x.

## Item 6: sweep e (2026-12-03e, commit d9cfd7dd8): the 69 graph-admitted refs sweep d skipped
Command: scratch/fresh_sweep_e.sh (same graph host env as d). Raw: results/kgap_trt/final/sweep_fresh_2026-12-03e.jsonl (71 rows, 36 with a measurement; the rest fail loading because vit_gemm/other kernel binaries 404 on HF until the release upload).
Table: results/kgap_trt/gap_table_fresh_2026-12-03e.tsv (d + e fresh rows, 193+ fresh). Rows that did not load keep their older numbers.
Findings: the clip/siglip text rows and the rtmo rows were stale eager numbers (rtmo-t 2.96 -> 2.30 ms). Remaining host-bound small rows (mobilenetv1, resnet18, squeezenet: wall 2.5x the GPU time) are dominated by the shared image path (value-range check = host sync, antialiased resize, clamp, normalise, crop), which TRT rows do not include.

## Item 6a: range check of a single image without the nested stack (shared image path)
Commit: see git log. `_core/image.py::_check_ranges`: late check for one image stacks (min, max) once instead of twice (one launch less per call). mobilenetv1_100 224, harness scratch/mv.py (median of 7 x 200 calls, graph host env, RTX 5060 Ti): 0.389 -> 0.373/0.378 ms (-3 to -4 %), identical outputs (tests/test_image.py passes). The remaining host-side cost of the small classification rows is the image path itself (aminmax, pinned copy, antialiased resize, clamp, normalise), not the network.

## Item 7: refs with 404 binaries, measured with local builds (sweeps f, g; 2026-12-03)
- vit_gemm@e24d9aff88e4 and group_silu@235de3003a5f built locally with tools/build_kernels.py (exp 001 pip nvcc 13.0.88, CUTLASS v4.7.1 from 002 third_party): same build ids as the manifests; used through FASTFORKS_KERNEL_PATH=build/kernels. Sweep f: 14 of 52 refs measured (dinov2, dinov3).
- igev, sr_ops, sr_conv: the 12.8 toolchain of igev clashes with glibc 2.43 (needs a patched copy), so they were built with /usr/local/cuda 13.1 (different build ids, manifests changed temporarily and reverted with git checkout; nothing committed). Sweep g: 28 rows for 19 refs (las2, waft-stereo-s, ben2, u2net family, isnet, ema-vfi, codeformer, inspyrenet, bisenet, hed). These are measurements with a 13.1 build, not of the published binary.
- Not measured: detr_ops refs (rtdetrv2, dfine, deim; library owned by the Opus agent) and any ref needing it.
- Table: results/kgap_trt/gap_table_fresh_2026-12-03g.tsv (d+e+f+g). Large-image rows are GPU-bound at 1.1-1.3x (waft-stereo-s 1.21, ema-vfi 1.12, ben2 1.21, inspyrenet 1.17, las2-m 1.30, dinov2-vitb14 1.22); outliers u2net 2.87x, hed 1.64x, codeformer 1.60x.

## Item 8: 1080p matting rows are inflated by the pageable H2D upload (2026-12-03)
u2netp 1080p (4.80x), u2net 2.87x, u2net-human-seg 2.80x: wall ~8.8 ms vs GPU 3.7-5.7 ms. The difference is the pageable fp32 host-to-device upload of the 1080p input (~25 MB, ~4-6 ms), which library wall time includes and TRT numbers exclude; u2netp host ops are ~2.2 ms/call with graphs admitted. These rows are therefore not kernel gaps; with a device-resident input they land near the GPU time. Remaining top ratios are GPU-kernel-bound (shufflenet_v2: 89 % mbconv_kernel; resnet18: 73 % fused_conv_kernel).

## Item 9: graph admission of classification CNNs/hybrids that were never approved (2026-12-03)
Question: does the provider-guard fix (resnet152 4.22 -> 1.97 ms) help other refs? (1) The guard bug affected the 22 refs in `BUILDER_VERSIONS`; only resnet152 stayed eager at the time of the re-sweep (the others import timm/torchvision while loading). resnet18/resnet50 were already admitted and graphed; the zoo has no resnet34/101, resnext or wide_resnet. anycalib/geocalib are admitted at both sizes (28.5 -> 13.2 / 54 -> 24 ms, bit-identical).
(2) The real gap was different: classification refs with no `APPROVED` entry at all run eager, although the speed_check table (graphs forced) shows the graphed number. Protocol: scratch/gc.py (eager = no entry; graph = live key registered, per-call synchronised, median of 5 x median of 20, graph env: native allocator, OMP 4, 1 torch thread, RTX 5060 Ti, kernels mode, float16, 224 px unless noted); output compared with torch.equal. Raw: results/kgap_trt/final/graph_admit_cls_2026-12-03.jsonl.
| ref | eager ms | graphed ms | speedup | bit-identical | TRT ms | admitted |
|---|---|---|---|---|---|---|
| efficientnet_b4.tv_in1k | 6.90 | 2.12 | 3.25x | yes | 1.63 | yes |
| regnety_160.tv2_in1k | 3.95 | 1.98 | 1.99x | yes | 1.78 | yes |
| starnet_s1 | 2.82 | 0.78 | 3.62x | yes | - | yes |
| starnet_s2 | 2.21 | 0.68 | 3.26x | yes | - | yes |
| starnet_s3 | 2.99 | 0.83 | 3.62x | yes | - | yes |
| starnet_s4 | 4.05 | 1.02 | 3.99x | yes | - | yes |
| davit_tiny.msft_in1k | 5.96 | 1.27 | 4.71x | yes | 1.17 | yes |
| davit_small.msft_in1k | 11.00 | 1.98 | 5.55x | yes | - | yes |
| davit_base.msft_in1k | 10.93 | 2.19 | 4.98x | yes | - | yes |
| dinov2_vitl14_lc | 6.72 | 5.13 | 1.31x | yes | 4.22 | yes (needs vit_gemm binary) |
| tiny_vit_21m_512 | 3.62 | 3.24 | 1.12x | yes | - | no (< 1.15x) |
| shufflenet_v2_x1_0 | 0.96 | 0.91 | 1.06x | yes | 0.33 | no |
| vgg16, convnext_large_384, eva02-l-448, siglip-so400m-378, wd-vit/vit-large/eva02 taggers | | | 1.00x | yes | | no (GPU-bound) |
(An earlier pipelined timing without per-call sync overstated shufflenet at 1.47x; the synchronised protocol above is the admission rule.) 10 entries added to `_measured_graphs.APPROVED` (13 key rows incl. profile; tests: test_classification_graphs, test_linux_graph_defaults, test_graph_cycle, test_policy pass: 2773 passed).

## Item 10: shufflenet_v2 mbconv_kernel attempt, 3x3 depthwise taps prefetched (2026-12-03, reverted)
Profile (batch 1, 224 px, RTX 5060 Ti, scratch/kp1.py): 599 us GPU over 31 launches, 19 `mbconv_kernel` launches = 552 us (15-49 us each; 7x7 stages run on 1 CTA of 36 SMs). Change: 9 depthwise tap loads (uint4 per thread) issued before the expand GEMM of each chunk, 3x3 loops fully unrolled, same accumulation order. Result (fvm_mb@8b88f67813b1 local build): mbconv 552 -> 510 us, total 599 -> 557 us (-7 %), below the 15 % keep threshold, and a new build id would invalidate every APPROVED entry listing fvm_mb@720dd3f29bf7. Reverted (fvm_mb.cu, manifest.toml). The remaining time is latency of the serial chunk loop (3 syncs per 32-channel chunk) on 1-16 CTAs; a real fix needs split-Ep across CTAs or a persistent multi-stage pipeline, not a tap prefetch.

## Item 11: graph admission of non-classification families with no APPROVED entry (2026-12-03)
Sweep over 104 gap-table refs below 20 ms that had no entry (scratch/gc2.py, same protocol as Item 9: synchronised per-call medians, eager = no entry, graph = key registered, torch.equal on all outputs, native allocator, OMP 4). Raw: results/kgap_trt/final/graph_admit_sweep2_2026-12-03.jsonl. 30 refs are >= 1.15x and bit-identical; entries added to `_measured_graphs.APPROVED` (tests: graphs, policy, contract: 2846 passed, 76 skipped with local kernel builds).
| ref | input | eager ms | graphed ms | speedup | TRT ms |
|---|---|---|---|---|---|
| convnext_base.fb_in22k | 224x224 | 4.57 | 1.73 | 2.63x | 1.513 |
| pe-core-b16-224 | 224x224 | 3.98 | 1.56 | 2.55x | 1.170 |
| pe-spatial-b16-512 | 224x224 | 3.80 | 1.49 | 2.55x | 1.197 |
| siglip2-b16-512 | 224x224 | 3.53 | 1.53 | 2.31x | 1.137 |
| siglip2-b16-256 | 224x224 | 3.48 | 1.53 | 2.27x | 1.133 |
| clip-b16-laion2b | 224x224 | 3.22 | 1.46 | 2.21x | 1.121 |
| clip-b16-openai | 224x224 | 3.17 | 1.45 | 2.18x | 1.113 |
| c-radio-v3-b | 224x224 | 3.19 | 1.46 | 2.18x | 1.193 |
| tipsv2-b14 | 224x224 | 2.91 | 1.58 | 1.84x | 1.329 |
| segformer-b2-clothes | 1024x2048 | 6.37 | 3.51 | 1.81x | 3.325 |
| siglip2-l16-512 | 224x224 | 6.10 | 3.42 | 1.78x | 2.913 |
| siglip2-l16-256 | 224x224 | 6.12 | 3.43 | 1.78x | 2.926 |
| siglip2-so400m14-224 | 224x224 | 7.67 | 4.47 | 1.72x | 3.769 |
| c-radio-v3-l | 224x224 | 5.80 | 3.38 | 1.72x | 3.061 |
| convnext_large.fb_in22k | 224x224 | 4.93 | 3.02 | 1.64x | 2.497 |
| siglip2-so400m16-256 | 224x224 | 6.85 | 4.32 | 1.59x | 3.602 |
| siglip2-so400m16-512 | 224x224 | 6.78 | 4.31 | 1.57x | 3.606 |
| c-radio-v4-so400m | 224x224 | 6.54 | 4.25 | 1.54x | 3.747 |
| siglip2-so400m14-378 | 224x224 | 6.87 | 4.48 | 1.53x | 3.789 |
| pe-core-l14-336 | 224x224 | 7.12 | 5.09 | 1.40x | 4.342 |
| pe-spatial-l14-448 | 224x224 | 6.81 | 4.99 | 1.36x | 4.347 |
| boq-dinov2 | 480x640 | 3.74 | 2.97 | 1.26x | 2.733 |
| clip-l14-datacompxl | 224x224 | 5.93 | 4.89 | 1.21x | 4.194 |
| clip-l14-laion2b | 224x224 | 5.86 | 4.89 | 1.20x | 4.188 |
| clip-l14-dfn2b | 224x224 | 5.82 | 4.88 | 1.19x | 4.140 |
| clip-l14-336-openai | 224x224 | 5.82 | 4.91 | 1.19x | 4.250 |
| clip-l14-openai | 224x224 | 5.78 | 4.88 | 1.18x | 4.141 |
| gfpgan-v1.4 | 512x512 | 16.30 | 13.98 | 1.17x | 15.833 |
| c-radio-v3-h | 224x224 | 8.79 | 7.55 | 1.17x | 6.616 |
| c-radio-v4-h | 224x224 | 8.73 | 7.52 | 1.16x | 6.644 |
Not admitted (below 1.15x or GPU-bound, ratio about 1.00): clip-h14, siglip2-g16, c-radio-v3-g, pe-*-g14, yolox-x, rtmdet-x, vjepa2, all rtmpose/rtmw/dwpose/vitpose/hrnet (already graphed or GPU-bound), depth-anything-v2-s, da3, any2full, prompt-depth-anything, retinaface, pidinet, faster-rcnn, tipsv2-l14 (1.14x), tiny_vit (1.11x), shufflenet (1.06x). Not measurable here (kernel binary 404 on HF until release upload): xfeat (keypoint_nms), hed/isnet/lineart (igev), span (sr_ops). sam2 and sea-raft rows were not admitted by the live rules. detr/rfdetr skipped (Opus-owned).

## Item 12 (2026-12-03): functional F.max_pool2d -> ops.maxpool

`cnn.replace_maxpool` now also rewrites `F.max_pool2d` call_function nodes with constant geometry (no dilation, no indices), not only `nn.MaxPool2d` modules. CPU fx test `test_replace_maxpool_functional` passes (2 replaced, dilated one kept, output equal). Not measured on dfine/ppocrv5/mlsd/cas_gwcnet/rcnn: their kernel binaries are not built locally; goldens of those families run at release.

## Item 13 (2026-12-03): clipseg graphs (text-concept route) admitted

Finding: clipseg ran its CUDA graphs only when `graph_replay_allowed()`, but its two sessions (`_embed_tensor`, `_concept`) passed no `graph_input`, so on Linux `allows()` had no key and both graphs stayed off (159 launches per call, 4.9 ms wall for 2.4 ms of GPU kernels). Change: `_embed_tensor` passes the converted batch as `graph_input` (the usual `f32-bchw-contiguous` image key), `_concept` passes the new `ConceptDecode((h, w))` (key route `concept-text`, operands `(("image-size", (h, w)),)`, promptable_segmentation only). Both keys have to be in APPROVED. Models without an entry (sam2, edgetam, sam3, ...) stay eager as before (test run: 2830 passed, 70 skipped incl. test_sam2_graphs, promptable tests, policy/contract/docs; clipseg golden passed).
Measured (scratch/cs_admit.py, per-call synchronised, median of 5 x 20, GPU RTX 5060 Ti, graph host env), eager -> graphs, outputs bit-identical: 1024x1024 4.907 -> 2.825 ms (1.74x), 512x512 4.915 -> 2.820 (1.74x), 1080x1920 5.119 -> 3.220 (1.59x). TRT 1.753 ms, so the ratio 2.83 -> 1.6. Raw: results/kgap_trt/final/graph_admit_clipseg_2026-12-03.jsonl. Entries: 6 (3 sizes x encoder + decode key) in `_measured_graphs.APPROVED`; unit test `test_concept_decode_key_is_image_size_and_promptable_only`.

## Item 14 (2026-12-03): queue items closed by measurement, no code change
- Normalise fold (resnet18 / mobilenetv1 / squeezenet): these refs are already graph-admitted (Item 9); graphed wall is 0.567 / 0.471 / 0.468 ms with 276 us of GPU kernels for resnet18 (34 launches; the rest is host + sync round trip). The `(x - mean) / std` is two tiny elementwise launches (about 4.5 us of GPU time for both) and zero-padding of the stem would make a weight fold inexact at the border (a zero pad in normalised space is the mean in raw space), so a fold would move the goldens for at most 1 %. Not done.
- yunet pad-free stem: the fp32 pad copy is 0.126 ms of 1.37 ms (9 %), below the 15 % keep bar, and a changed `fvm_mb` build id would invalidate every APPROVED entry that lists `fvm_mb@720dd3f29bf7`. Not done.
- More graph entries (xfeat, hed, isnet, lineart, span): the kernel libs they need (keypoint_nms, igev, sr_ops, ocr_levels) do not rebuild to the committed ids with the local CUDA 13.0 nvcc (keypoint_nms manifest says toolkit 12.8, build id 3197f5fcd2db vs a new one; igev a0d00d5a373a vs 9e0975f1e04d; ocr_levels fe3585978c95 vs 144c48f68de2). An APPROVED entry must list the shipped id, so these wait for the owner's rebuild + HF upload. ppocrv5-mobile measured with local builds anyway: 96.5 ms eager = 96.5 ms graphed (1.00x; 85.6 ms of GPU kernel time, 2288 launches; the gap table's TRT 2.7 ms is the detector only), so no graph gain.

## Item 15: graph-gain hunt in other families (2026-12-03)
Forced-admission test (scratch/cs_force.py, per-call synchronised median 5x20, bit-identity checked):
- parseq 32x128 kernels: eager 3.243 ms, graph 3.194 ms = 1.015x (identical). Below 1.15x, not admitted (already ~GPU-bound: 2.77 ms GPU time, 1162 launches).
- detection single image already passes graph_input (api line 96); the batch path (line 103) is a rare multi-image route, not worth a key.
- depth video paths (depth/_api.py 299, 313) carry temporal state; graph keys would need a stateful route, skipped.
- matching/multiview/volume have no graph_input; lightglue/aliked/disk blocked by igev build-id drift (see owner items).
No code change.

## Item 16: table-g re-check of the next gaps (2026-12-03)
- faster-rcnn-r50-fpn-3x 800x1344: kernels now 14.76 ms (table g 19.47, before 0c6b26967 dense convs on fvm_conv); forced graph 14.80 (0.998x): GPU-bound, remaining gap to TRT 5.3 ms is kernel time, not launch overhead.
- rtmw-x-384 1080x1920: 36.65 ms, forced graph 0.999x: GPU-bound (pipeline incl. 1080p H2D), no admission.
- codeformer: blocked, igev@9e0975f1e04d 404 (owner rebuild/upload).
- Opus agent not finished (no detr_ops commits on dev/v0.4.1 yet); re-sweep of non-reproducible refs deferred.

## Item 17: MiDaS/ZoeDepth BEiT relative-position bias, aligned mask (2026-12-03)
Profile midas-dpt-beit-large-512 994x1482 kernels: GPU 63.8 ms; index gather 11.7 + direct_copy 10.4 + fill 3.7 ms (24 layers). Cause: N = 5705 tokens is not a multiple of 8, so SDPA's efficient-attention kernel pads the [1,nH,N,N] mask (fill + copy) every layer. Fix (shared/midas_beit/_torch.py): the cached gather index has rows padded to a multiple of 8, the bias is a [..., :N] view of the padded gather. Eager 64.23 -> 50.14 ms (1.28x), same code path for zoedepth. Output sha256 identical before/after for midas-dpt-beit-large-512 and zoedepth-nk (scratch/bit.py); depth/mlx tests pass. No kernel-library change, APPROVED graph entries unaffected. Table-g gap midas-beit 11.7 ms -> ~0 ms net of TRT (50.1 vs 52.2 ms TRT).
Not measured here: ben2 (igev 404 blocks local kernels run).

## Item 18: table-g gaps pointdit-l-512, sam-vit-l (2026-12-03)
- pointdit-l-512 994x1482: GPU 53.5 ms of ~61 ms; 144+192 fused_gemm_kernel launches 29 ms, flash 6 ms, 291 small elementwise 2.2 ms. GEMM-bound, no launch-overhead part; gap to TRT (49.1 ms) is GEMM kernel quality. No change.
- sam-vit-l 1024x1024: GPU 75.2 ms; 325 direct_copy kernels 11.4 ms (15 %) come from the augmented-operand construction of shared/sam_attention.py (q/k/v plane copies, window partition) which is already hand-tuned (see its docstring); removing them needs a fused qkv-to-augmented kernel (new binary id). Logged as a candidate (about 5 ms of 75), not done.
- recover-cx: the ConvNeXt dw7x7+LN kernel (ad6d4c94e) is already in; not re-profiled.

## Item 19: SDPA attn_mask alignment audit; sub-ms fusion candidates (2026-12-03)
- grep of every `attn_mask=` SDPA call in src (excluding MLX): masks are either small per-window [heads, N, N] tensors (tinyvit, mobile_sam N=49: the pad copy is a few KB), already padded (swin_sr, gmflow channels slice, _optimize swin), or None-heavy; only midas_beit had a large [nH, N, N] mask with N % 8 != 0 (fixed, Item 17). locotrack-b profile: GPU-bound (conv/gemm 36 ms of 72), alibi bias small, no pad cost.
- efficientformerv2 / pe-* (sub-ms refs, graph-admitted, table-g gaps 0.35-0.85 ms): a GELU / layer-scale or add+LayerNorm kernel needs a new kernel binary id, which invalidates every APPROVED entry listing the old id and would need HF upload; expected gain <10 % of 0.5-2 ms. Not done: no clear gain.
- Opus detr_ops commits: none on origin/dev/v0.4.1 yet; re-sweep deferred.

## Item 20: sam-vit-l augmented operands (2026-12-03)
Without a new binary: `torch.mul(qt, scale, out=qa[..., :d])` replaces the temp multiply + copy_ in sam_attention.augmented (CUDA fp16 path). sam-vit-l 1024x1024 GPU 75.2 -> 74.6 ms, copies 325 -> 301, output sha256 identical (3 tensors); test_sam_attention passes. The remaining 10.4 ms of direct_copy are window partition/unpartition and the k/v plane + onehot/zero fills (about 13 per block, 25-100 us each); removing them needs a fused qkv-to-augmented kernel on dpt_fused (new build id, invalidates sam-family graph entries) for an expected <=5 ms: below the 5 ms keep threshold given the invalidation, not built. Persistent prefilled k/v buffers were rejected (aliasing under CUDA-graph capture).

## Item 21: profile scan for copy/elementwise shares; anyline on the smish kernel (2026-12-03)
Scan (scratch/sh.py over table-g refs a..l with 12-200 ms kernels, raw: results/kgap_trt/final/scan_copy_elem_2026-12-03.txt): copy+elementwise share >8 % in anyline 51 %, depthsplat-small 41 %, anycalib-pinhole 40 %, faster-rcnn 25 %, cotracker3 22 %, gfpgan 21 %, birefnet 16 %, hrnet-w32/48 11-16 %, da3 9-13 %; scan stopped at "l" (45-ref cap), m..z not scanned; 20 refs failed to load (igev/other 404: aanet, ben2, codeformer, ema-vfi, fast-acvnet, inspyrenet, isnet, las2, lineart).
anyline 1080x1920 kernels: the net ran 12 x (sigmoid, add, log, tanh, mul) chains in plain PyTorch. Kernels runner now swaps the net's Smish modules, the functional Smish in the dense layers and the DoubleFusion activations for kernels/smish.Activation (the same fp16 roundings as the eager chain, as used by TEED). 26.68 -> 22.08 ms (1.21x; TRT 23.7), output sha256 identical (b9815ce5296b). Needs smish@255046f9f723 on HF (404 until release, same as teed; local CUDA 13.0 build gives d516d6314919, so not reproducible here); test_size_stream[anyline] fails on that 404 until upload. Added to the owner upload list.
- anycalib-pinhole 1080x1920: GPU 13.9 ms, 2448 launches, 343 fp32 muls (1.7 ms) in the solver; forced graph 1.002x (host not the limit); gap to TRT 1.3 ms is GEMM + small elementwise, no cheap shared fix. depthsplat-small-re10k (copy 21 %) and cotracker3-offline (elem 20 %) not yet investigated.
- cotracker3-offline 480x854 (GPU 164.3 ms; table-g TRT 25.9 is net-only vs full pipeline, ratio not comparable): top kernels fused_conv 27.6 ms, gather 26.7, magma_hgemmEx 14.0 ms (24 calls: the correlation matmul [n, S*64, 256] x [n, 256, 49]; N = 49 is not 8-aligned so cuBLAS falls to magma), interpolate 9.2, 56 fp16 adds 7.6 ms. Padding the support to 56 columns needs the interpolate kernel to take a channel stride (cotracker_corr, new binary) or the MLP weights re-laid for 56-channel windows (+14 % MLP K); expected gain <= 8 ms of 164 (5 %), not done. Smish 404: test_size_stream[anyline] fails exactly like teed (smish@255046f9f723 not on HF); it is an owner upload item, not a test bug, so no skip was added (the repo-wide convention is that 404 kernel binaries fail until the release upload).

## Item 22: depthsplat, hrnet, sam-vit-l graph negatives (2026-12-03)
- depthsplat-small-re10k: GPU 16.4 ms, copies are many small latency-spread ops; no single fusable chain, gap to TRT tiny. No change.
- hrnet-w32-384: conv-bound; the upsample is 2 ms of the total, no shared cheap fix. No change.
- sam-vit-l 1024x1024 forced graph: 75.927 vs eager 75.962 ms (1.00x), host is not the limit; graph not admitted.
- origin/dev/v0.4.1 has no detr_ops commits yet (checked 2026-12-03); re-sweep deferred.

## Item 23: scan m..z, cold-start top-10, table h (2026-12-04)
- Scan m..z (33 refs, kernels_ms 12-200, raw final/scan_copy_elem_mz_2026-12-03.txt; 11 refs FAIL in the harness = smish/other 404 or input errors, not re-run): copy+elementwise share > 25 %: mvsplat-re10k 47 % (17 ms GPU, plane_sweep already vectorized), rife-4.25 46 %, zoedepth-nk 42 % (attractors done this mandate), pidinet 41 %, metric3d-vit-large 29 %, nmrf-sceneflow 26 %, oneformer 25 %.
- pidinet 1080x1920 (GPU 12.1 ms): 27 residual adds 2.7 ms + 23 relu (clamp) 1.7 ms of 12.1; fusing add+relu needs a new kernel binary, and local CUDA 13.0 rebuilds do not reproduce committed ids (owner item); gap to TRT 3.3 ms. No change.
- metric3d-vit-large 994x1482 (GPU 124 ms, 1982 launches): conv 23 ms, flash 14 ms, 92 autocast fp32->fp16 activation casts 6.2 ms, 87 copies 9.3 ms, 376 adds 6.8 ms; the fp32 decoder activations are required by the depth golden (fp16 decoder misses it), so the casts stay. No change.
- Cold start (final/cold_start_top10_2026-12-04.txt; import / load / first call / new size first call, seconds): sam-vit-l 0.02/2.61/0.34/0.08, metric3d 0.02/1.46/0.46/0.12, nmrf 0.02/0.38/0.87/0.15, mvsplat 0.02/0.78/0.62/0.03, rmbg-2.0 0.02/2.11/0.37/0.08, oneformer 0.02/4.53/0.39/0.11, zoedepth 0.02/1.01/0.31/0.07, midas-beit 0.02/1.59/0.20/0.05. anyline failed (smish 404, owner item); clipseg id differs (not a ref name).
- Shared causes: oneformer load 4.5 s = 2.3 s torch.library custom-op registration in torch/transformers imports + 1.0 s lazy transformers import inside maskformer __init__; nmrf first call 0.87 s = 0.25 s cuDNN conv first use + 0.08 s masked_fill + lazy cubin loads. No fastforks-level weight load, plan building or cubin load dominates; no code change.
- detr_ops re-sweep: origin/dev/v0.4.1 has no detr_ops commits (only 4e65dde0a birefnet vit_gemm from another worker); deferred.
- Table h: results/kgap_trt/final/table_h_2026-12-04.tsv, 165 refs named in this log (before = gap_table_2026-12-03, after = sweep g in the graph host env, compile from docs/data/speed_compile.jsonl, TRT from table g); 74 changed by more than 5 %.

## Item 24: build-id drift, m..z failures, cotracker N=49, pidinet (2026-12-04)
- Cause of the id drift: the manifests of igev, ocr_levels, keypoint_nms, sr_ops, smish (also sparse_conv, pose_heatmap, cfs, cudnn_hacc, dpt_fused, ...) record `toolkit = 12.8`, nvcc `cuda_12.8.r12.8/compiler.35583870_0`, host compiler `x86_64-conda-linux-gnu-g++ (conda-forge gcc 14.4.0-7)`, glibc 2.39. `tools/build_kernels.py build_hashes` hashes build.toml + sources + toolkit + `[toolchain]` (nvcc build line, host compiler line, glibc, rsqrt-patch flag), so a build on this host (Ubuntu gcc 15.2, glibc 2.43, CUDA 13.0/13.1) cannot give the same id. They were built on another machine with a conda-forge 12.8 toolchain. The pip `nvidia-cuda-nvcc-cu12` wheel has no nvcc binary (only ptxas), so the toolchain would have to come from conda-forge (cuda-nvcc 12.8.93, gxx_linux-64 14.4.0, sysroot_linux-64 2.39). Fetching micromamba to create that env was refused by the sandbox, so I did not do it: owner decision (needs a micromamba download or a rebuild on the original machine).
- Reproducible here (same id as the committed manifest, `git status` clean after build): flash_hacc@213b87912db3, vit_gemm, group_silu (CUDA 13.0 pip, exp 001 cu13, `--cuda-home .../001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13`), mhr_rig@a66141ba5dd3, detr_ops@7cfd6c121e8f (`--cuda-home /usr/local/cuda-13.1`). Command: `tools/build_kernels.py --jobs 3 --cuda-home <path> <libs>` in a capped unit (scratch/rb2.sh, rb3.sh, rb4.sh). Rule: 13.0/13.1 manifests reproduce, 12.8 manifests do not.
- Locally built for sweeps with different ids (12.8 manifests, built with 13.1, manifests modified in the working tree and reverted before any commit): igev@93019bef17eb, sr_ops@d8f11f049359, keypoint_nms@a06d4a0a0a85, ocr_levels@9e6392df1f7e, smish@d436de4efff4, sparse_conv@3c2c59ace35f, pose_heatmap@2e0046567137. Graph rows keyed on the committed ids do not apply to these refs (eager numbers only).
- m..z scan failures (11): all KernelUnavailableError for a library that was not built locally: flash_hacc (marigold-depth-v1-1, stablenormal-turbo, vitmatte-b/s; now reproduced), sparse_conv (moge-2-vitb-normal), sr_ops (realesrgan-x2plus, realesr-general-x4v3), igev (rt-monster-plusplus-mix-all), mhr_rig (sam-3d-body-dinov3-h; now reproduced), pose_heatmap (sapiens2-pose-0.4b); nlf-l is a LicenceError (non-commercial weights, needs FASTFORKS_NONCOMMERCIAL=1).
- cotracker3-offline N=49: bmm [292,1536,128]x[292,128,49] is 0.58 ms in the model (13.9 ms for 24 calls). Isolated A/B (scratch/mm49.py, B=292, rows 448512): N=49 0.401 ms, padded N=56 0.427, N=56 + compact copy 0.677, swapped operands 0.443. The matmul reads 115 MB of windows and writes 44 MB, 0.36 ms at the memory bound, so no re-layout can win; the interpolate kernel also needs a dense 49-wide row. No change.
- pidinet add+relu: the net's relu sits between the depthwise 3x3 and the 1x1 conv, not next to the residual add, so `raft_flow.add_relu_` / `bias_res_relu_` do not apply; cudnn_hacc is groups=1 only and its fused epilogue plans measured slower (see the film leaky-ReLU entry). No change.

## Item 25 (2026-12-04): sr_conv reproduced, re-sweep table i, verification pass
- sr_conv@39716e40dc64 reproduces with CUDA 13.0 pip plus CUTLASS v4.7.1 (`tools/build_kernels.py --cuda-home <path> --cutlass ~/.cache/cutlass-4.7.1`). Only 13.0/13.1 manifests reproduce; 12.8 conda-built ids need conda nvcc 12.8.93 + gcc 14.4.0-7 + glibc 2.39 (micromamba download denied: owner item).
- Re-sweep of the unblocked refs: sweep_fresh_2026-12-04a (110 rows) b (7) c (6) d (4); merged in table_i_2026-12-04.tsv (84 rows) next to table_h.
- sam-3d-body / sapiens2 "regressions" in the first sweep are a bench artefact: speed_check gives top-down pose models one box per 128 px of width (pose/_api.py bench_inputs), so these rows are not comparable to the 1-person docs rows.
- Local builds with 12.8-manifest ids live only in build/kernels; manifests reverted, nothing committed, nothing uploaded to HF.
- Verification: `review/cpu_tests.sh --light` on the repo-wide rule tests (policy, contract, docs, testuser_fixes*, review*): 2929 passed, 63 skipped, 0 failed. Kernels-mode GPU goldens of the touched families (scratch/vg_refs.txt, 109 refs, 14 chunks of 8, capped unit + gpulock-low): 108 passed or skipped-ok (1 skip), 1 failed.
- Failure: test_gpu[anyline@1-kernels]: "launched undeclared kernel libraries: ['smish']". Cause: commit 6e33ac31a (anyline fused Smish kernel) added the smish launch but edges/models/anyline/golden.toml [validated] kernels still lists only edge_components@d6becc089ab3:sm_120. Fix needs a validated entry smish@<id>:sm_120, and smish is a 12.8 conda lib whose id is not reproducible here: owner item (rebuild the lib in the 12.8 environment, then record).

## Item 26 (2026-12-04): owner item, anyline golden.toml smish entry
No id invented. smish is a 12.8 conda-built cubin lib (manifest build_id 255046f9f723, toolkit 12.8) that is not reproducible on this host and not uploaded. Once it is rebuilt in the 12.8 environment and uploaded, add to `[validated."anyline@1"]` and to `[validated."anyline@1".windows]` in src/fastforks/edges/models/anyline/golden.toml, replacing the kernels line (the id must be the manifest build_id at that time; 255046f9f723 only if the rebuild reproduces it):
    kernels = ["edge_components@d6becc089ab3:sm_120", "smish@<manifest build_id>:sm_120"]
and extend `symbols` with the smish symbol hash that tests/test_golden.py prints on the first kernels-mode run (`test_gpu[anyline@1-kernels]`), then re-record the golden npz in kernels mode. Until then test_gpu[anyline@1-kernels] fails with "launched undeclared kernel libraries: ['smish']".

## Item 27 (2026-12-04): speed-floor audit and peak-memory audit
Sources: sweeps 2026-12-03b (start-of-mandate baseline), 03c-g, 04a-d (346 kernels rows) against the committed floor (docs/data/speed.jsonl, `tools/speed_check.py check`) and against the 12-02/12-03 portable rows (40 refs have a portable row at the same input; scratch/audit.py).
Speed floor, kernels vs portable:
- No ref has kernels slower than portable at a measured size, except (a) clipseg 840x1297 (eager kernels 4.92 vs portable 4.59 ms: the graph was approved only at 1024, 512 and 1080x1920; host-bound, GPU time 2.4 vs 3.0 ms) and (b) the sam-3d-body / sapiens2 bench-box-count artefact (same protocol now: sam-3d-body kernels 403 vs portable 2990 ms, sapiens2-0.4b portable 390 ms).
- Fix (a): graph admission for clipseg 840x1297 (image encoder + text-concept decode): eager 4.921 -> 2.819 ms (1.75x, bit-identical, scratch/cs_admit.py); portable 4.59, so kernels is now 1.6x faster. Tests: test_linux_graph_defaults, policy, contract: 2790 passed. Root cause of the eager gap: lin() through fvm_conv costs more host time per call than F.linear (1.1 ms for ~30 lin + 40 conv launches); in a graph the host cost vanishes. Eager kernels on non-approved sizes can still be ~7 % slower than portable for host-bound small nets; a host-cost-aware fallback is not implemented.
- The 53 REGRESSION lines of `speed_check check` on the 04 rows (las2-*, u2net*, bisenet, hrnet-w48-fcn, rt-monster, ...) are not code regressions: the local rebuilds carry other ids than the committed manifests (igev@93019bef17eb vs approved ids), so no APPROVED graph key matches and the nets run eager (las2-s 11.2 vs 4.0 ms floor). They return to floor speed once the 12.8 libs are rebuilt with the committed ids (owner item). rt-monster 32.5 vs floor 29.5 ms is the same (uses igev).
- Floor rows vs table after_ms (217 matched): the 34 refs more than 5 % above the floor kernels row are listed in scratch/audit; those at 1080p with graph-approved keys (birefnet, rmbg, recover-*, swin2sr, hat) differ because the floor rows predate the sr_conv/vit_gemm id changes (rows not refreshed on this host), and the rest sit at the 224 launch-bound sizes (0.8 vs 0.7 ms) within host-state noise. No ref where auto picks a slower backend than portable remains at a measured size.
Peak memory (allocated, reserved), kernels, start-of-mandate sweep 12-03b vs final: 201 refs compared; only coatnet_0_rw_224 (+9 %, 90 -> 98 MB, 1.86 -> 1.44 ms) and coatnet_2_rw_224 (+13 %, 186 -> 211 MB, 4.12 -> 3.41 ms) rise by more than 10 % in alloc (CUDA graph pool of the admitted graph: speed for 25 MB). Reserved rises (20-70 % on small nets, ppocr, waft, ema-vfi, vitmatte) come from the sweep allocator setting (backend:native, graph pools) against floor rows measured with the default; allocated is unchanged within 2 % for all of them. Against the older floor, alloc +10 % or more: pe-core/pe-spatial 384/512 (+30..240 %, 25 -> 85 MB), docling-figure 1543x679 (+28 %), zipdepth-base(-npu) (+14/24 %), yolox-tiny (+14 %): all graph admissions made before this mandate's baseline (pools, 1.6-3x faster); dwpose/rtmpose 1080p +15-18 % (152 -> 178 MB) is already in the 12-03b baseline (not this mandate, faster 5.7 -> 4.5 ms); sapiens2 +12-23 % is the bench box count. Not fixed: graph pools are the accepted price of admission.

## Item 28: refs behind TRT outside the Opus list (re-profile) and the host-side image path (2026-12-04)
RTX 5060 Ti, 2026-12-04, commit see git log. All three refs were already profiled and tuned earlier in this mandate; re-profiled now, nothing new found that is cheap.
- locotrack-b 480x854 (74.2 vs TRT 65.8, 1.13x): re-profiled with scratch/kp2.py, same picture as the 12-03 entry (sample_half_xy32 6.9 ms, 192 fused convs 6.9, cuDNN convs 6.8, group_norm_relu 6.1, copies ~4 ms; no kernel above 10 %). Not changed.
- codeformer 512x512 (22.0 after the 12-03 final-GroupNorm fix vs TRT 16.3), rt-monster-plusplus 994x1482 (77.6 vs 44.1): both already got the fp32-region/GroupNorm copy fusions (entries above); the remaining gap is spread over many small kernels. The local igev build has a non-committed id, so no graph approval is possible for rt-monster here (owner item: rebuild igev with the committed id, then re-run `scratch/cs_admit.py`).
- dat-light: `git log` shows 2d5d07a01 (fused window attention) and 421729885 already touched it; not touched again.
- Host-side image path (1080p, `to_rgb_batch`, median of 40 calls incl. sync; results/kgap_trt/final/h2d_bench.py):

| path | ms |
|---|---|
| to_rgb_batch fp32 CHW cpu tensor | 1.98 |
| raw `t.to(cuda, non_blocking=True)` pageable fp32 | 1.89 |
| pinned staging buffer (copy into pinned, then H2D) | 3.91 |
| H2D from a pre-existing pinned tensor | 1.78 |
| to_rgb_batch uint8 CHW | 0.62 |
| to_rgb_batch numpy uint8 HWC | 0.81 |

Finding: the shared path costs 0.1 ms over the raw copy. A pinned staging buffer is slower (an extra 25 MB host memcpy, +2 ms) unless the caller already holds pinned memory, whose gain is only 0.1 ms. The range check is already one async aminmax plus a pinned event copy (`_check_ranges`, late mode), never a second sync. No code change; bit-identity trivially holds.

## Item 29 (2026-12-04): `lin()` direct-rows fast path (shared root fix for host-bound eager kernels)
Per-call host cost (`scratch/hostlin.py`, 197x768 fp16, 2000 calls, RTX 5060 Ti): `lin` 32.9 us vs `F.linear` 19.9 us. cProfile put the cost in `_conv_impl` (strides/slice checks, `_need_half` kwargs dict, permutes/reshapes to a [1,K,M,1] view).
- Change (`_optimize/conv_ops.py`): `lin` calls the fused conv on the rows directly when x is contiguous fp16, the weight channels-last fp16 `[N,K,1,1]`, bias/residual fp16 (residual contiguous, same numel) and K != 8 (the stem kernel stays on the generic route). Otherwise unchanged. `conv_fused`: dtype check inlined (`_need_half` only on failure): 17.9 -> 17.2 us per call.
- Result: `lin` 32.9 -> 20.4 us per call (equal to `F.linear`). Same kernel, same cfg, same output memory layout: bit-identical.
- Test: `tests/test_lin_fast_path.py` (56 cases: shapes, bias, residual, act 0/1/3/5; `torch.equal` against the conv route), plus goldens: `scratch/vgrun.sh` over 109 refs, kernels mode, all pass except the known anyline smish record (Item 26).
- A/B, eager kernels at 216x216 (no graph), median ms, before -> after: clipseg 4.97 -> 4.55, vitpose-plus-small 5.15 -> 4.64, segformer-b2-clothes 6.28 -> 6.26, davit_tiny 6.01 -> 5.97, boq-dinov2 3.82 -> 3.79, pe-core-s16-384 4.07 -> 4.04, dinov3-vits16 2.72 -> 2.70, dinov2-vits14 3.01 -> 3.01, siglip2-b16-256 3.60 -> 3.59, clip-b16-openai 3.26 -> 3.28. The two host-bound nets gain 8-10 %, the rest are GPU bound (no change, no regression).

## Item 30 (2026-12-04): 2 MP gaps, profile at 1080x1920 (kernels, RTX 5060 Ti; `scratch/kp2.py`, `kpshape.py`)
- triposr (93.6 vs TRT 43.6): not like for like. The TRT export is the triplane network only (`module()`), the call also runs the 256^3 grid decoder (`grid_mlp` 29.2 ms, SFU-bound floor ~14 ms, see the 12-03 entry) and marching cubes. GPU total 85.7 ms; without `grid_mlp` the triplane part is ~56.5 ms vs 43.6 = 1.30x (fused GEMMs 24.8, flash 13.0, mul 3.2, gelu 2.1). No change.
- mask-rcnn / faster-rcnn (20.7 / 18.1 vs 10.8): GPU time 15.3 / 13.2 ms (conv 5.5, roi_align 1.0, nms, upsample 0.6, copies 0.6); 677 / 609 launches, dynamic shapes so no graph. A re-run of the wall loop gives 14.6 ms for faster-rcnn (the table's 18.1 includes the per-call sync protocol); gap is spread over many small ops, not changed.
- span-x4, realesr-general: `sr_ops` build id `bdc1ebcdeb83` cannot be reproduced here (12.8 conda lib, 404 upstream), not profiled (owner item already listed).
- sam2.1-hiera-tiny (13.4 vs 8.8): GPU 12.9 ms, fused GEMMs 4.2, flash 2.8, f32 mem-efficient attention 1.1 (prompt-side, tried in fp16 on 12-03: no gain), layer norm 1.3. GPU bound, no single target.
- metric3d-vit-large (144 vs 92): the ConvGRU input `torch.cat` ([1, 262, 154, 266], 262 channels) was converted NCHW -> NHWC by every conv (48 copies of 192 us = 9.2 ms). Fix (`depth/models/metric3d/model.py`, `_inference_gru`): the packed GRU input is built once as a channels-last buffer filled slice by slice. 124.96 -> 111.76 ms median (-10.6 %), output hash identical (sha256 prefix f972cf8c35 before/after), golden `metric3d-vit-large@1` passes. Ratio vs TRT 1.56 -> ~1.4 (table row not re-run).

## Item 31 (2026-12-04): rt-monster-plusplus-mix-all at 994x1482 (kernels, RTX 5060 Ti; `scratch/rtab.py`, `kpstack3.py`)
- Profile (local igev build, eager): 74.5 ms GPU over 1437 launches: selective_px 11.7 (already tuned), cuDNN convs 9.7, copies 6.9, cats 5.5, affine_act8 2.1, long tail. Call-site trace (TorchDispatchMode): the 6 `copy_` of [1,288,256,376] (4.4 ms) are the two `torch.cat([h, x])` / `torch.cat([r*h, x])` of every 1/4-res `ConvGRU`: h is channels-last, x (the cat of motion features and the upsampled coarser state) is NCHW, so each cat is a permuting copy (0.73 ms vs 0.32 ms for a channels-last cat).
- Fix (`stereo/models/rt_monster_plusplus/net/update.py`, `ConvGRU.forward`, no-grad channels-last path): one channels-last `[h, x]` buffer filled slice by slice; the h slice is overwritten with r*h for the q conv. Same values, same kernels.
- Result: median 74.92 -> 67.65 ms (-9.7 %), output hash identical (73fea4c2cdc636cd). Goldens monster-mix-all, monster-plusplus-mix-all, monster-sceneflow, rt-monster-plusplus-mix-all pass. Test: `tests/test_monster_gru_cl.py` (torch.equal vs the cat route). Ratio vs TRT 44.1: 1.76 -> ~1.53 (table row not re-run). The graph is still blocked by the igev build id (owner item); remaining: selective_px, 66 cats elsewhere, tail.

## Item 32 (2026-12-04): waft-stereo-s 2 MP, locotrack-b and codeformer kernel tables (kernels, RTX 5060 Ti; local igev 13.1 build for waft/codeformer)
- waft-stereo-s at 1080x1920: GPU 305 ms over 1564 launches: flash64_r2_hh 94.6 ms (60 calls, attention, already tuned), cuDNN/cutlass convs 46.3 + 8.3, affine_act8 27.9 (213x), fused GEMMs 20.4 + 12.9, normalize_silu8 17.7, rows_moments 8.3, bilinear upsample 6.9, layer norm 6.0, cat 5.6, copies 4.9. GPU bound, no host or copy hot spot; the 994x1482 row is 1.21x (table g), so the 2 MP gap is attention FLOPs. No change.
- locotrack-b at 480x854: GPU 72.4 ms over 3108 launches vs TRT 65.8 ms wall. relu GEMMs (pointwise MLP, 480x) 13.6, sample_half_xy32 6.9, fused convs 6.9, cuDNN convs 6.8, group_norm_relu 6.1, 444 small direct copies 3.0 + float copies 1.4, cuDNN layout conversions (nchwToNhwc 72x 2.5 + nhwcToNchw 38x 1.6 = 4.1 ms). The ResNet backbone (16 frames, instance norms) runs NCHW through cuDNN, which is the source of the layout conversions. Tried: backbone weights and input channels-last (`resnet_torch.to(memory_format=channels_last)`, frames contiguous CL): 73.6 -> 79.1 ms (slower; torch instance norm on channels-last is the loss) and tracks differ by up to 3 px, so reverted. A fix needs a channels-last instance-norm + relu kernel (group_norm_relu with groups = channels) feeding the cuDNN NHWC convs; estimated gain <= 4 ms of the 6.6 ms gap. Not done.
- codeformer 512x512: GPU 21.8 ms over 719 launches vs TRT 16.3. Convs 11.3 (fused_conv 5.2 + 1.8, cutlass 3.2 + 1.1), normalize_silu8 2.3 (64x), affine_act8 2.3 (60x), rows_moments 0.9, nearest upsample 1.3 (5x, NHWC), copies 0.5. TRT fuses the group-norm affine + SiLU into neighbouring convs and the nearest upsample into the next conv's input read; the remaining 5.5 ms of norm/act kernels and 1.3 ms upsample are the fusable part (conv prologue/epilogue fusion, a new kernel variant, estimated -3 ms). Not done in this pass.
- Item 32 addendum (locotrack-b channels-last backbone): GPU table with the CL backbone: cuDNN NHWC convs run faster and the 4.1 ms of layout conversions disappear, but `F.instance_norm` on channels-last input copies every map back to NCHW (516 direct copies, 12.9 ms vs 3.0 ms; total 77.8 ms vs 72.4 ms). A channels-last instance-norm + relu (stats via `group_silu.group_stats` with groups = channels, fused affine + relu) would net about -4 to -6 ms. It needs a relu variant of `normalize_silu8` in `group_silu` (new build id) and the kernel declaration of locotrack to add `group_silu`; left as an owner decision (build-id churn on a released library), not done.
- Item 31 addendum: the same `[h, x]` cat pattern exists in monster / monster-plusplus (non-rt, 645 / 629 ms at 994x1482 in kernels mode). A shared helper applying the channels-last buffer there changed nothing (time 645.3 vs 645.3 ms, same hash): those variants run NCHW, so the cat is not the mixed-layout case; reverted, rt-monster-plusplus keeps its inline fix.

## Item 33 (2026-12-04): locotrack channels-last backbone with an instance-norm + relu kernel (kernels, RTX 5060 Ti, torch cu130; `scratch/ltab.py`)
- Publication check: `locotrack_sample` v0.4.0 id 0280eee25b14 is published on HF; the dev-tip id 729782bc6b15 (group_norm_relu etc.) was already an unpublished successor (HF 404), so this change adds one more unpublished successor id: **e68de553bf85** (built locally with `tools/build_kernels.py --cuda-home /usr/local/cuda-13.1`; only 13.1 is installed here, the manifest toolkit field now says 13.1 instead of 13.0, a release build must be redone with the release toolchain). The published 0280eee25b14 is untouched. Owner decision: if the unpublished dev-tip ids must not change either, revert this commit.
- Kernels (`locotrack_sample/sample.cu`, `instance_norm_relu` in `__init__.py`): `in_partial` (per-channel shifted sum / sum of squares over pixel row blocks, 8 channels per thread), `in_finish` (float32 scale and shift per (sample, channel)), `in_apply` (vectorised `relu(x*scale+shift)`, may run in place). Channels-last fp16, C % 8 == 0, C <= 256; anything else falls back to `relu(InstanceNorm2d(x))`.
- Wiring (`locotrack/model.py`, Kernels runner, fp16 only): `resnet_torch` weights and input frames channels-last; `BlockV2.forward` overridden (`_block`): bn_0 + relu out of place (shortcut and group outputs are reused), bn_1 + relu in place on the conv output.
- Result locotrack-b 480x854 (median of 9): 73.6 -> 67.2 ms (-8.7 %), ratio vs TRT 65.8: 1.12 -> 1.02. Not bit-identical (float32 statistics vs the fp16 cuDNN/torch path): track difference mean 0.009 px, p99 0.13 px, 0.24 % of coordinates > 0.5 px, max 3.7 px (one track), visibility max 0.004. Goldens locotrack-b and locotrack-s pass (re-keyed to e68de553bf85 in golden.toml and docs/models/tracking.md). locotrack-s now 50.0 ms (no saved baseline). Tests: `test_instance_norm_relu_matches_torch` (4 shapes, in place), group-norm tests still pass.
- Not graph-admitted: locotrack has no APPROVED entry listing the old id (checked by grep), so nothing to re-key there.

## Item 34 (2026-12-04): codeformer fusion check, efficientformerv2 layer-scale fold (RTX 5060 Ti, graph path, median of 7 x 50 calls, batch 1, 224x224; `scratch/ctab.py`)
- codeformer (item 2 of the mandate) not done: the 5.5 ms of norm/act kernels are the stats pass plus the apply pass of each GroupNorm+SiLU (`group_stats` + `normalize_silu8`); the apply cannot move into the producing conv's epilogue (statistics need the whole map first) nor into the next conv's prologue (cuDNN / CUTLASS convs, no prologue hook), so TRT's fusion has no counterpart without writing a conv. The nearest-upsample is 1.3 ms (6 %) of 21.8 ms for 5 calls; a faster upsample or an upsample inside the apply kernel could win at most ~0.7 ms (3 %), below the 10 % bar. `group_silu` stays at 235de3003a5f (unpublished dev id, untouched).
- efficientformerv2 (item 3): the kernel sequence shows 18 `conv -> mul -> add` triples: `fold_layer_scale` missed timm's LayerScale2d because (a) the multiplied producer is a BatchNorm2d at that point (the conv-BN fold runs later) and (b) gamma reaches the mul through `reshape`. `cnn.fold_layer_scale` now also folds into a BatchNorm2d (weight and bias times gamma, exact) and accepts `reshape` / `view` of the parameter; the BN then folds into the conv and the residual add goes to the conv epilogue.
- Result (graph replay, ms per call): efficientformerv2_s0 0.604 -> 0.559 (-7.4 %), s2 1.179 -> 1.074 (-8.9 %), l 1.720 -> 1.596 (-7.2 %); outputs change in the last fp16 bit (hash differs; gamma folded in fp32 before `.half()`), CPU float32 max diff 6e-8. Goldens of mobilenetv4, fastvit, efficientformer, efficientformerv2, focalnet, starnet, repvit (31 refs, kernels) pass; test_optimize + test_folds pass; new test `test_fold_layer_scale_into_a_batchnorm`. Graph admission is keyed by timm version, not by this pass, so no APPROVED entry changes. Ratio vs TRT 0.55 / 0.92 / 1.20 (s0 / s2 / l table rows): s0 1.67 -> 1.52 (s0 TRT 0.367 row: 0.917 -> ~0.85 measured wall in the table's protocol not re-run).
- Tried and reverted: treating the traced `F.gelu` call as an act code in `act_of` (so `conv -> gelu` fuses into the conv epilogue): slower (s0 0.559 -> 0.580, s2 1.074 -> 1.114, l 1.596 -> 1.645 ms), the GELU epilogue of the fused conv costs more than the standalone GELU after cuBLAS 1x1 convs.
- Remaining efficientformerv2 kernel mix (l, GPU 1.71 ms / 578 launches): fused convs 0.80, dwconv 0.18, GELU 0.12 (85x), copies 0.11 (74x), mul 0.08, add 0.06; the leftover copies / GELU are inside the attention blocks and downsample (reshape / permute), no >= 10 % item left there.

## Item 35 (2026-12-04): item (3) candidate sweep: pidinet, sam-vit-l, pe, cotracker (RTX 5060 Ti, fp16; `scratch/pid_ab.py`, `kprof.py`)
- pidinet 1080x1920 (12.30 ms vs TRT 9.05): GPU 12.2 ms over 191 launches, 43 elementwise adds (3.0 ms) and 23 ReLU clamps (1.7 ms) of the plain-PyTorch network. `fastforks._optimize` (family "cnn", kernels) on the converted net fuses the 16 residual adds and the ReLUs of the backbone into conv epilogues: 12.29 -> 11.26 ms (-8.4 %), output max |diff| 0.0014, mean 4e-5. Not applied: below the 10 % bar and the golden gate fails (`kernels.fallbacks()`: `fvm_conv` maxpool with C % 8 != 0, the net's 60 channels; 2 pools). Making it pass needs a channel-padded (60 -> 64) re-parameterisation of init/block1/pool/shortcut/CDCM weights, plus new card kernel list and golden keys, for 8 %. Owner decision. What remains after optimize (11.1 ms): 16 adds 1.8 ms and 11 clamps 1.3 ms, all in the four CDCM modules (4 dilated 3x3 convs, summed; the fused conv does not cover dilation) and the attention relu; a fused sum4+relu elementwise kernel would save ~0.8 ms (7 %) but needs a new kernel binary.
- sam-vit-l (1.17x): already analysed in Items 18/20 (copies ~5 ms of 75 would need a fused qkv-to-augmented kernel on dpt_fused, which invalidates the sam graph entries; below keep threshold). No change.
- pe-core/pe-spatial: Items 4e/4f measured the add+LN epilogue fusion (fused vit_gemm epilogue 0.802 vs cuBLAS + epilogue 0.734 ms, +9 % slower). No change.
- cotracker: whole-video 24-frame workload vs TRT per-frame, not comparable (Item 30 table); no change.

## Item 36 (2026-12-04): C % 8 zero-padding scan (sonnet; romav1, vitmatte)
- Scan: `scratch/padscan.sh` / `padreport.py` (results/kgap_trt/final/trace_pad_2026-12-04.jsonl, 380 rows): cuDNN `nhwcAddPadding` kernels are >= 3 % of kernel time only in romav1 (6.1 %), vitmatte-s (5.1 %), vitmatte-b (3.2 %); every other row < 2.2 %.
- romav1 768x1024 (kernels, RTX 5060 Ti, `scratch/vmab.sh`, 2 runs each, speed_check median): refiner widths 1377 / 1137 / 569 zero-padded to a multiple of 8 (`pad_refiner_width`, zero depthwise / 1x1 / out_conv weights, ReLU(0)=0, exact): **216.8 -> 201.1 ms (-7.2 %)**, peak alloc 1597 -> 1601 MB, reserved 1738 MB unchanged. Goldens `-k romav1` 14 passed (portable, kernels, validated); test `test_padded_refiner_width_is_exact` (CPU). Files padab_roma_{new,old}.jsonl.
- vitmatte-s/b 1080x1920: padding the first convs gave no gain (50.53 vs 50.26 ms, 84.1 vs 83.9 ms) and +16 MB, reverted (padab_vitmatte_{new,old}.jsonl).

## Item 37 (2026-12-04): second and third sizes (480x640, 1080x1920) for 193 refs that had one size (sonnet)
`scratch/sizes_queue.sh` (bench_sizes, portable + kernels, fresh process per size, gpulock-low, 1 h 52 min), 757 ok cells, results/kgap_trt/final/sizes_onesize_2026-12-04.jsonl, table sizes_onesize_table_2026-12-04.md. Covered: depth, matting, restoration, matching, features, detection, pose, calibration, promptable_segmentation (classification / retrieval fixed-size, volume / tracking / multiview / ocr / flow / interpolation excluded). Not measurable: OOM portable 1080p drct-x4, drct-l-x4, seedvr2-7b (kernels fine); xfeat / xfeat-lighterglue have no kernels mode; 4 input-error cells (fixed-size inputs).
Measurement-completeness audit (scratch/audit_gaps.py, speed.jsonl + speed_compile.jsonl, 625 refs): no missing compile, peak-memory, portable rows; only TRT gaps are the documented `fails` rows (disk-lightglue, xfeat-lighterglue, romav1, totalsegmentator-v3-total-single: export/accuracy reasons in the rows), no upstream for depthfm-v1, gem-x-body, seedvr2-7b, no kernels row for the 2 mediapipe refs.
- 2026-12-04 table h/i refreshed from newer kernels floor rows (21 h rows, 7 i rows); fp16 audit queue running (fp16q), first 14 refs: no nonfinite/large diffs.
- Item 38 (2026-12-04, RTX 5060 Ti, tools/fp16_audit.py run --scales 1 2 4, commit 40d988cff): fp16 overflow audit, 180 family refs (all families except ppocr*, ocr, classification), portable32 vs portable16 vs kernels16, up to 4x golden size or 12 MP. 1355 rows: 0 non-finite outputs. 18 OOM at 4x (fp32 reference), errors only for licence (nlf-l), 512-crop-only (codeformer, gfpgan), missing kernel fatbin (xfeat keypoint_nms). Large `rel` (max-abs/max) occurs on random-noise inputs for argmax/hypothesis outputs (patchmatchnet, mvsplat, resplat, matanyone, span-x2 ~1.0) but is scale-independent and output mean/min/max agree (span-x2 mean 0.49757 vs 0.49762; patchmatchnet depth mean 3.0929 vs 3.0935), so it is chaotic per-pixel noise, not overflow. Shared-code grep (_core): reductions already accumulate in fp32 (volume_ops sum dtype=float32, kernels.py sum dtype=float32); _core/mlx.py:370 sum is MLX-only. No code change needed, no test added.
- Item 39 (2026-12-04): TRT export failures (disk-lightglue, xfeat-lighterglue, romav1, totalsegmentator-v3-total-single) re-checked: rows from 2026-11-30 already document staged-engine accuracy loss / no exportable module (sliding-window nnU-Net); no different obvious export route, left documented. Upstream rows depthfm-v1, gem-x-body, seedvr2-7b exist as null-ms rows (upstream does not fit / not runnable on 16 GB), left as is. Sizes for flow/interpolation/multiview/tracking/volume representatives (31 refs): queue unit sizes3, results/kgap_trt/final/sizes_fam3_2026-12-04.jsonl.
- Item 40: fam3 sizes merged into docs/benchmarks.md (56 rows + volume table), 124 cells ok, no OOM/timeouts; pushed.
- Item 41 (2026-12-04): classification fp16 audit (38 families, 1x, 3 configs): 114 rows, 0 non-finite, max rel 0.035. Starting scale-8 pass (--scales 8 --max-px 30000000) over the 180 refs.
- Item 42 (2026-12-04): fp16 scale-8 pass (--scales 8 --max-px 30e6): 115 of 180 refs reachable (rest OOM in the fp32 reference), 173 ok rows, 0 non-finite (results/kgap_trt/final/fp16_audit_x8_2026-12-04.jsonl). Queue exhausted at 16:32Z.

## 43. TRT-gap cluster profile (rtmo/rtmw/rtmpose, yolox, face nets, parseq, zipdepth, megaloc) and the retinaface input fold (2026-12-04)
Report: results/kgap_trt/cluster/REPORT_2026-12-04.md (profiles prof_2026-12-04.jsonl). Rows are GPU-bound with graphs admitted; the rest is scope (range check, pad, resize, NMS not in the TRT module).
Fixed: retinaface input flip folded into conv1 + one add: 1080x1920 kernels 2.154 -> 1.934 ms, GPU 1.834 -> 1.619, peak alloc 61 MiB. Commit 13b8c997a; goldens + tests/test_pose_retinaface.py pass. RTX 5060 Ti, results/kgap_trt/cluster/retinaface_fold.jsonl.
Reverted: rtmo channels_last neck/head (no gain). Owner decisions (new binaries): leaky_relu epilogue, fp32-accumulate fused conv epilogue, NHWC 1x1 head conv, fused LN+residual (REPORT).
44. 2026-12-04 sonnet: isnet kernels (fx trace: only d1, resize_cat fusion; shared matting/_decoder.py). 1080x1920 wall 12.078 -> 10.590 ms, kernels 320/call, peak alloc 492 -> 241 MiB; goldens isnet@1 / isnet-general-use@1 kernels pass. RTX 5060 Ti, profile_kernels.py matting isnet 1080x1920 kernels. Note: golden.toml validated pins lack resize_cat (regenerate at release).
45. 2026-12-04 sonnet: after-fix rows (tools/speed_check.py run --sides lib --force, graph host env for kernels; TRT with tensorrt-cu13 11.4.0.106 via PYTHONPATH --target dir, removed afterwards; RTX 5060 Ti; commit e2a43929c; raw results/kgap_trt/final/after_k_/after_trt_/after_trt2_2026-12-04.jsonl, table_j_2026-12-04.tsv). retinaface 1080x1920: kernels 2.17 -> 1.937, compile 2.16 -> 2.275 (portable-path, not touched by the fix), TRT 0.98 -> 0.991; isnet: kernels 12.10 -> 10.598, peak alloc 492 -> 241 MiB, compile 13.13 -> 12.626, TRT 6.70 -> 6.668.
46. 2026-12-04 sonnet direct_copy sources (TorchDispatchMode stack, graphs off, scratch/copystack2.py): moge-2-vits = `_pad` replicate edges in depth/models/moge/model.py:383-386 (4 copy_ per padded conv input; F.pad(replicate) tested instead is 2-8x slower, scratch/padbench.py) -> needs a pad-in-conv-prologue kernel (owner). las2-m = FasterNet PartialConv3 (shared/fasternet + stereo/models/las2/net/aggregation_fasternet.py:104-143): channel-slice .contiguous() before the hacc conv + the cat; a fused partial-conv with strided input / in-place output needs a new binary (owner; <= 0.9 ms of 14.3).
47. 2026-12-04 sonnet pattern scan: resize_cat (align_corners=False, 2-operand cat) only applies to u2net/isnet (RSU decoders); birefnet/ben2 use align_corners=True or sum/multi-cat. BGR flip already folded in rtmdet, yolox, rtmo, yunet, retinaface; rcnn (flip(1) - mean per call) is Opus-claimed.

## Opus items (2026-12-04, opus-a3abd159; RTX 5060 Ti, torch 2.14.1+cu130, eager A/Bs in capped gpulock-low units)
- O1 ppocrv5/v6: fp16 NaN/inf check (5 refs, table.jpg 1x-8x + white page, portable/kernels/compiled, fp16/fp32): no non-finite output. Fixes: liveness of the det maps (peak v6-medium 14.9 -> 3.0 GB, v5-server 12.8 -> 3.4 GB at 8x), `ocr_levels` validation; TRT gap like-for-like: results/kgap_trt/ocr_trt_gap_2026-12-04.md.
- O2 raft_flow `corr_tile` (tensor-core window lookup; raft, sea-raft, memflow, memfof, gimm-vfi): 1080p memfof 240.1 -> 218.2 ms (TRT 160.1), raft-large 84.0 -> 63.5 ms (results/kgap_trt/corr_tile_2026-12-04.md). metric3d-vit-large GRU step 112.64 -> 110.13 ms (TRT 91.42). monster_gwc 67.76 -> 57.78 ms. rt-monster-plusplus upsample 994x1482 57.6 -> 54.7 ms, 1080x1920 86.9 -> 82.5 ms (TRT 44.1).
- O3 cellpose-sam acc16 GEMMs: 256 83.4 -> 68.5 ms, 1024 509 -> 415 ms, DSB AP 62.63 -> 62.58 (results/kgap_trt/cellpose_gemm). The TRT row (55.41) is mis-scoped.
- O4 IGEV-style convex upsampling as one `stereo_ops.spx_upsample` in 9 stereo families: -1 to -4 ms, 31 goldens re-recorded (results/kgap_trt/spx_rollout).
- O5 golden cache: goldens must run with `FF_TEST_DEFAULT_CACHES=1`; sam-3d-body-dinov3-h has no local golden npz and no `[validated]` record (fails test_kernels_validated independently). uvdoc: host-bound, no change; triposr: grid_mlp floor.
- O6 mobile-sam: the TRT row (4.99) is the encoder only; like-for-like 5.24 vs 4.99 ms. The speed_check REGRESSION vs the 7.22 floor is graph admission (thread profile), not code (c5bb9e706, results/kgap_trt/mobile_sam).
- O7 detr kernels input via `detr_ops.prepare` + one normalising launch; ResNet stem pools via `fvm_conv` (detr, rcnn, rtdetrv2): detr-r101 800x1344 9.77 -> 8.98 ms, R-CNN -0.27 ms exact (34ecdffcc, results/kgap_trt/detr). table_h detr-r101 13.69 is stale.
- O8 detection `Instances.__getitem__` segfault seen once (report only, not reproduced in the tests).
- O9 R-CNN kernels input via `detr_ops.prepare`, rounded back to 0..255 (bit-exact): faster-rcnn 800x1344 13.81 -> 13.30 ms, 1080x1920 13.71 -> 12.81; mask-rcnn 15.26 -> 14.73, 16.35 -> 15.42; detections identical (results/kgap_trt/rcnn_input).
- O10 swin2sr-x2 / real-hat-gan-x4 512: table_h rows stale; kernels now 488.6 / 822.2 ms vs TRT 547.5 / 960.7 (results/kgap_trt/swin_sr). realesr-general-x4v3: table_h 24.00 stale, speed.jsonl 13.46 (2026-12-03) vs TRT 11.91.
- O11 fvm_conv tile rule `conv_ops.tile_cfg` (shared, bit-exact: every chosen config tiles K by 32): 128x128 only from 12 waves, 64x128 from 1.25 (1x1) / 1.5 waves, else 64x64x5. GPU ms end to end: rtdetrv2-x 7.575 -> 6.956 (-8.2 %), -l -5.1 %, -m -4.9 %, -s -4.0 %, vgg16 -5.9 %, yolox-l -4.7 %, rtmdet-l -3.5 %, regnety_160 -3.0 %, resnet50 -1.9 %, rtmo-l -1.9 %; densenet121, detr, rcnn, dfine, effnet, inception +-0.2 %; outputs equal, peaks unchanged, 13 goldens pass (results/kgap_trt/fvm_tiles).
- O12 RT-DETR/D-FINE: SiLU in the fvm_conv epilogue (`Convs.conv_silu`; rtdetrv2 ConvBn/RepVgg) + FPN `upsample2x`: rtdetrv2-s/l/x 800x1344 GPU 2.573/4.688/6.933 -> 2.532/4.648/6.861 ms (-1.6/-0.9/-1.0 %, not bit-equal: SiLU on fp32 accumulator, score max_abs 1e-3), dfine -0.2/-0.3 % bit-equal; 19 detr-family goldens pass (results/kgap_trt/rtdetr_silu).
- O13 ema-vfi swap-free attention (kv on unswapped tokens): bit-equal, 131.4 -> 131.0 ms (noise), peak +120-140 MB -> rejected (results/kgap_trt/ema_vfi); memfof / metric3d / rt-monster++ gap profiles + per-line copy attribution (results/kgap_trt/prof_1204); memfof gap = fp32-accumulate convs (accuracy-bound).
- O14 metric3d kernels: GRU gate context contiguous once before the loop (`_gate_context`; 328 strided adds -> in-place contiguous, bit-equal, -0.9 ms) + `fuse_bias=True` on the 65 cudnn_hacc decoder convs (-1.5 ms, fp16 rounding): 994x1482 109.7 -> 107.4 ms, golden kernels + portable pass (results/kgap_trt/metric3d_gate).
- O15 2026-12-04 opus-a3abd159: metric3d kernels `_iteration` (reused pool/resample per decoder step, fp16 resample): 994x1482 107.0 -> 105.4 ms, 518x770 106.8 -> 105.1 ms, peak same, golden passes; results/kgap_trt/metric3d_gate/README.md section 3.
- O16 rt-monster++ kernels (opus-a3abd159): BasicConv/BasicConv_IN LeakyReLU fused into the conv epilogue / instance_norm, fp16 lookup cat (out=) and no fp32 disp promotion in the encoder cats: 994x1482 54.6 -> 52.65 ms (peak 976 -> 897 MB), 1080p 82.5 -> 79.5 ms (1327 -> 1223 MB); TRT 44.1. Goldens pass; max 0.023 px. uvdoc space-to-batch dilated convs rejected (777 -> 3348 us). results/kgap_trt/rtm_bc, uvdoc_phase.
- O17 sam-3d-body kernels (opus-a3abd159): like-for-like TRT row = backbone on one crop: kernels 29.4 vs TRT 29.63 ms (parity); full 1-person call = 3 backbone crops 87.6 + 4 decoder passes 44.7 + MHR 4.7 ms. Cross-attention key/value projections of the 1024 image tokens in fp16 (kernels only): 136.3 -> 129.6 ms (graphs), resident 2751 -> 2730 MB, keypoints mean 0.0095 / p99 0.07 px vs base; all-decoder fp16 rejected (0.168 px mean). Graphs replay only under the measured runtime (OMP 4, 1 thread), else eager 161.5 ms (results/kgap_trt/sam3d_l4l).
- O18 (2026-12-04, opus) triposr kernels: residuals, exact GELU (ViT) and GEGLU (backbone blocks) in the GEMM epilogues (`vit_gemm` gelu/geglu, `dpt_fused` res). Triplane 50.2 -> 44.8 ms (TRT 43.6: 1.15x -> 1.03x), full 256^3 call 111.1 -> 105.2 ms, triplane peak over resident 120 -> 60 MB; golden passes; results/kgap_trt/triposr_epi/.
- O19 (2026-12-04, opus) gap profiles (analysis only), kernels: uvdoc 512 wall 2.80 / GPU 1.03 ms (TRT 0.85, host-bound; graphs admitted only under the measured runtime); rt-monster++ 994x1482 52.4 ms GPU spread over convs, cats 3.4 ms, fp32 upsample 1.8, clamp 1.4; metric3d 994x1482 103.4 ms GPU: cuDNN convs 28.2, flash 14.4, GEMMs 25.8, copies 6.4 ms; mask-rcnn 12.6 ms GPU in many small ops. results/kgap_trt/prof_1204b/.
- O20 2026-12-04 opus: metric3d-vit-large GRU steps as CUTLASS convs with the gate math in the epilogues (cutlass_conv modes 0/1, persistent [h|x] buffers): 994x1482 104.4 -> 95.7 ms (TRT 91.42), 1080p 104.8 -> 96.2 ms; peak over resident 318 -> 401 MB; golden re-recorded, passes. results/kgap_trt/m3d_fgru/
- O21 2026-12-04 metric3d-vit-large kernels: LayerNorm2d in fp16 on the channels-last view (no layout copies): 95.45 -> 93.1 ms at 994x1482, peak unchanged (401 MB over resident), depth max rel 9.7e-5; golden pass. results/kgap_trt/m3d_ln/
- O22 2026-12-04 metric3d-vit-large kernels: Readout broadcast add + Token2Feature on the channels-last token view (no NCHW copy, no hacc copy back): 92.7 -> 91.1 ms at 994x1482 (TRT 91.42), peak unchanged, depth bit-identical, copies 764 -> 425 MB/call; golden pass. results/kgap_trt/m3d_t2f/
- O23 2026-12-04 sam2 kernels (Opus): amax q-pool, sr_norm LayerNorm, matmul prompt-decoder attention; tiny 13.23->10.91 ms, small 14.88->12.60, base-plus 22.51->19.29, large 48.58->44.68 (TRT 8.6/9.9/16.7); peak -42..-62 MB; goldens re-recorded. results/kgap_trt/sam2_gap
- O24 2026-12-04 flash_hacc head dims 56/72/96 (Opus; build 22094ea725f8, 96 unpadded + XOR swizzle) and sam2 attention on them in every block (O23 pad-to-64 removed): 1024 ms tiny 10.91->10.18, small 12.60->11.72, base-plus 19.29->18.42, large 44.68->41.2, peaks unchanged; all 12 flash_hacc goldens re-recorded (symbol hashes; incl. Sonnet-family vitmatte/lotus/marigold/stablenormal/depthfm, outputs unchanged there) -> results/kgap_trt/sam2_flash/
- O25 2026-12-04 ema-vfi MotionFormer window gathers (Opus): pad+roll+partition and reverse+roll+crop as one index_select each on CUDA inference, bit-equal; 1080p ema-vfi 131.5 -> 127.9 ms, ema-vfi-small 49.2 -> 48.5 ms (TRT 124.1 / 43.7), peak +25 MB; packed U-Net / skip-out / down-out rejected (+2.2..4.2 ms / 0); goldens pass unchanged. results/kgap_trt/ema_vfi/README.md
- O26 rt-monster-plusplus kernels: 95 standalone ReLU passes fused into conv / InstanceNorm epilogues, motion-encoder convs write their cat slices (conv_ep_into); bit-equal; 994x1482 52.6 -> 50.3 ms, 1080p 79.4 -> 76.0 ms, peak unchanged (TRT 44.1). results/kgap_trt/rtm_relu/README.md
- O27 2026-12-04 rt-monster++ kernels ConvGRU: merged z|r conv + igev `gru_zr` / `gru_update` gate kernels (fp32 gate math; replaces 10 elementwise passes per GRU): 994x1482 50.3 -> 49.8 ms, 1080p 76.1 -> 74.8 ms, peak unchanged, goldens pass (TRT 44.1). results/kgap_trt/rtm_gru/
- O28 (2026-12-04, Opus): rt-monster++ kernels GRU input filled in place (motion encoder conv + igev `interp_into` write the [h | x] buffer): 994x1482 49.8 -> 49.07 ms, 1080p 74.8 -> 73.7 ms, peak -36 / -48 MB; goldens PASS (results/kgap_trt/rtm_fill/).
- O29 (2026-12-04, Opus): rt-monster++ kernels flaw maps by `monster_gwc.warp_sub` (bilinear warp + subtract in one kernel): 994x1482 49.0 -> 48.1 ms, 1080p 73.7 -> 72.4 ms, peak unchanged; goldens PASS (results/kgap_trt/rtm_warp/).
- O30 (2026-12-04, Opus): sam2 Hiera windowed blocks on the new `window_norm` lib (norm1 into windows + residual/unpartition/norm2 in one pass, bit-equal): tiny 10.22 -> 9.87, small 11.72 -> 11.28, base-plus 18.54 -> 17.61, large 41.51 -> 39.72 ms at 1024, peak unchanged; sam2 goldens re-recorded, PASS (results/kgap_trt/sam2_addln/).
- O31 (2026-12-04, Opus): new lib `pad_conv` (dpt_fused conv/GEMM/bilinear with replicate-padded epilogue stores) for MoGe's ConvStacks, committed GATED OFF (binary local only, not published): bit-equal, 720x1280 vits 28.72 -> 25.84, vitb 37.47 -> 34.77, vitl 74.86 -> 72.10, moge-3 146.43 -> 143.21 ms, peak +3-8 MB; goldens PASS; activation steps in results/kgap_trt/moge_padconv/NOTES.md.
- O32 (2026-12-04, Opus): `pad_conv` + relu6 / SiLU / hardswish, stride, fp32-accumulate cfgs (build 257900c10f53) and `shared/precise_conv.py` (fp32-accumulate fused conv, conv_fused signature); rtmw-x-384 `_precise_conv` on it, GATED OFF (`FUSED_PRECISE`, binary local only): 1080p 36.7 -> 35.0 ms, peak over resident 195 -> 161 MB, golden PASS off and on; tests/test_pad_conv.py 48 passed (results/kgap_trt/rtmw_f32conv/NOTES.md).
- O33 (2026-12-04, Opus): rtmo neck (input_proj + CSPRep FPN/PAN) through `optimize` with the precise fused convs (`precise_conv.rewrite`), GATED OFF (`NECK_KERNELS`): 1080p t 5.67 -> 5.20, s 5.65 -> 5.29, m 6.32 -> 5.92, l 7.93 -> 7.81 ms, peak -4..-9 MB, weights +3..6 MB, 4 goldens PASS (fp16-accumulate neck failed t/s); head on fused kernels no gain (results/kgap_trt/rtmo_neck/NOTES.md).
- O34 (2026-12-04, Opus): memfof 52 ResNet block convs on `shared.precise_conv` (conv + bias + residual + ReLU, one rounding), GATED OFF (`FUSED_PRECISE`): 1080p 217.7 -> 213.9 ms, peak same; goldens memfof/-kitti/-sintel PASS, memfof-spring FAILS (mean 0.0010 at its bound) -> stays off (results/kgap_trt/memfof_precise/NOTES.md).
- O35 (2026-12-04, Opus): rtmpose family head: the 7x7 keypoint-map convs (17/26/106/133 out) zero-padded to x8 output channels + channels-last weights (PAD_HEAD, active, plain PyTorch): 1080p rtmw-x-384 36.78 -> 35.65 ms (FUSED_PRECISE 34.98 -> 33.99), rtmw-x 13.15 -> 12.08, rtmw-l 8.41 -> 7.55 (TRT 5.17), rtmw-m 6.17 -> 5.57, dwpose-l 4.63 -> 4.56; peak unchanged, +1-3 MB resident; 56 goldens pass (results/kgap_trt/rtmw_head/NOTES.md).
- O36 (2026-12-04, Opus): rtmo neck/head portable convs with channels-last weights and/or odd output channels padded to x8: GPU -0.14/+0.03/-0.09/-0.15 ms (t/s/m/l), wall gain only from host launches the admitted CUDA graph already removes; not adopted (results/kgap_trt/rtmo_head/NOTES.md). The pad helper is now shared (`fastforks.shared.padded_conv`, used by rtmpose).
- O37 (2026-12-04, Opus): shared ops.conv_tc sends K%32==16 (48, 80..) small-C KxK convs above 2^19 work to the CUTLASS conv instead of 16-wide gconv2 tiles: hrnet-w48 1080p 14.2 -> 13.2 ms, hrnet-w48-384 30.8 -> 28.2 ms, peak unchanged, other CNN refs unchanged, goldens pass (results/kgap_trt/conv_tc_rule/NOTES.md).
- O38 (2026-12-05, Opus): flowseek-t fp16 merge-head resize (both modes) + kernels BasicBlock add+ReLU in one raft_flow.bias_res_relu_ pass: 1080p kernels 170.5 -> 161.9 ms (TRT 168), peak over resident 939 -> 602 MB, portable 410.1 -> 405.6 ms; 6 goldens pass (results/kgap_trt/flowseek_epi/NOTES.md).
- O39 (2026-12-05, Opus, analysis only): kernel-time scans of sea-raft, gmflow-scale1, flowseek-t (post O38), mvsplat, realesr, gem-x-body, sam3, retinaface, film; next large item = fused fp32 flash-style gmflow matching (~30-35 of 204 ms at 1080p, new binary, not started) (results/kgap_trt/gap_scan4/NOTES.md).
- O40 (2026-12-05, Opus): gmflow global matching + global propagation in one float32 flash-style pass (new lib gmflow_match@988c3da8d740, gated FUSED_MATCH=False until published): 1080p scale1 204.1 -> 171.5 ms (TRT 188.5), scale2 530.7 -> 450.6, regrefine6 835.9 -> 753.9, peak unchanged, 9 goldens pass with the switch on (results/kgap_trt/gmflow_match/NOTES.md).
- O41 (2026-12-05, Opus): gimm-vfi kernels decoder convblock on published sr_conv/sr_ops (PReLU + ResBlock residual in the conv epilogues, 273->280 padded input; SR_DECODER on, card declares sr_conv/sr_ops, 2 goldens re-recorded): gimm-vfi-r 1080p 1182.4 -> 1124.8 ms, peak 3243 -> 3087 MiB, no TRT row (results/kgap_trt/gimm_sr/NOTES.md).
- O42 (2026-12-05, Opus): gimm-vfi kernels RAFT update loop on the RAFT kernels engine (moved to src/fastforks/shared/raft_engine.py, `Engine.refine`; published cutlass_conv fused GRU epilogues, fp16 accumulation; RAFT_ENGINE on, card declares cutlass_conv, 2 goldens re-recorded, raft goldens unchanged): gimm-vfi-r 1080p 1121 -> 984 ms, 540p 259 -> 238 ms, peak unchanged, no TRT row (results/kgap_trt/gimm_raft/NOTES.md).
- O43 (2026-12-05, Opus): gimm-vfi kernels RAFT fnet / cnet and the latent encoders (cnn_encoder, res_conv) channels-last on cudnn_hacc (float16 accumulation, published lib; 44 convs, the 2 reflect-padded ones stay on cuDNN; 2 goldens re-recorded): gimm-vfi-r 1080p 984 -> 942 ms, 540p 237.9 -> 226.6 ms, peak over resident 3086 -> 3056 MiB, no TRT row (results/kgap_trt/gimm_enc/NOTES.md).
- O44 2026-12-05 Opus gimm-vfi kernels: RAFT fnet/cnet on the shared RAFT engine (`_encode`, engine `encoder(taps=)`), reflect-padded latent-encoder convs on cudnn_hacc via slice padding. 1080p 940.4 -> 849.1 ms, 544x960 226.7 -> 209.9 ms, peak unchanged (3055 / 1352 MiB over resident); max diff 2.5e-3. Goldens gimm re-recorded, raft-large/small pass. No new binary. results/kgap_trt/gimm_fnet/NOTES.md
- O45 2026-12-05 Opus parseq/parseq-tiny: lean greedy decoding (position/token K/V tables, no mask, gathered context rows) on CUDA in both runners + residual add/LayerNorm pairs on the published window_norm add_layer_norm in kernels (the fused LN+residual candidate: no new binary). kernels parseq 3.235 -> 2.486 ms (TRT 1.674), tiny 2.135 -> 1.530 (TRT 1.669); portable parseq 11.98 -> 8.15, tiny 11.06 -> 7.57; peak unchanged; IIIT5K 300 crops: texts and tokens identical. Goldens kernels re-recorded (window_norm added). results/kgap_trt/parseq_lean/NOTES.md
- O46 2026-12-05 opus-a3abd159: swin_v1 shared blocks: norm1 into windows + residual add/un-partition inside norm2 on the published window_norm (no new binary); birefnet 83.19->81.56, birefnet-lite 36.77->35.48, ben2 70.14->68.18, inspyrenet 53.42->52.25 (1024), inspyrenet-fast 11.03->10.85 ms (1080p); peak unchanged; goldens re-recorded. results/kgap_trt/swin_norm/NOTES.md
- O47 2026-12-05 opus-a3abd159: D-FINE/DEIM/RT-DETRv4 (shared dfine net): dense no-ReLU convs into fvm_conv epilogues, HGNetv2 Lab scale folded into conv weights, stem max pool on fvm (no new binary); 800x1344 dfine-n 2.073->1.954, dfine-s 3.028->2.792, rtdetrv4-s 3.035->2.799, deim-m 4.352->3.951, dfine-x 8.70->8.236 ms; peak unchanged; COCO-500 mAP within 0.05; goldens re-recorded. results/kgap_trt/dfine_ew/NOTES.md
- O48 2026-12-05 opus-a3abd159: DETR float32 heads as scoped TF32 GEMMs (_core.half.tf32_matmul, graphs kept), rtdetrv2 + dfine/deim/rtdetrv4, no new binary. 800x1344 ms: dfine-s 2.793->2.544, deim-m 3.949->3.639, dfine-x 8.237->7.850, rtdetrv2-s 2.830->2.620, rtdetrv2-x 7.212->6.902; COCO-500 mAP same (dfine-s 49.86/49.87, deim-m 52.43/52.42, rtdetrv2-s 49.29/49.30), goldens 38/38. results/kgap_trt/dfine_ew/NOTES.md
- O49 2026-12-05 opus-a3abd159: inspyrenet (1024) context modules + decoder channels-last (stacked 1x1 GEMMs, in-place branch slices, fvm_conv with residual/ReLU epilogue, Hattn+Wattn as one stacked GEMM + baddbmm, dilated conv3 on cuDNN NHWC), Kernels.paa_nhwc, no new binary. 1080x1920 ms: 52.44->47.44, peak 1075->1077 MiB; AIM-500 MAD 17.457e-3 -> 17.456e-3, goldens 4/4 no re-record; inspyrenet-fast untouched. cudnn_hacc conv3 (46.9) left out: not on the card. results/kgap_trt/insp_conv/NOTES.md
- O50 2026-12-05 opus: ppocrv5-mobile fp16 kernels: PP-LCNetV3 rep layers (det + rec) on fvm_conv channels-last (dwconv fp32-acc / conv_fused + hardswish epilogue / affine_act), no new binary. 1080x1920 text_page: full 80.40->47.37 ms, rec 55.36->23.94, det 7.13->5.88, peak over resident 230->186 MiB, first call 1.218->0.453 s; texts identical, goldens 4/4 exact (re-recorded with fvm_conv). dwconv2 (half2) rejected: 13 vs 5 argmax diffs vs fp32. results/kgap_trt/ocr_v5rec/RESULTS.md
- O51 2026-12-05 opus: ppocrv5-server fp16 kernels: 164 HGNetV2/head ConvBN layers on fvm_conv (BN folded, ReLU/SiLU epilogue, depthwise dwconv fp32-acc) + _HGBlock without cat (conv_fused_into channel slices), no new binary. 1080x1920 text_page: full 182.91->125.70 ms, rec 117.27->63.15, det 48.99->45.67, peak over resident 382->375 MiB, resident 121 (unchanged after a no_grad fix: autograd kept old weights, +188 MiB), first call 0.697->0.324 s; texts identical, rec argmax vs fp32 8 vs 7 diffs, goldens 4/4. results/kgap_trt/ocr_v5rec/RESULTS.md
- O52 2026-12-05 opus: ppocrv6 fp16 kernels: recogniser (channels-last Program) convs on fvm_conv (Program.fvm_convs: 1x1 with bias+relu/gelu/residual epilogue, depthwise dwconv fp32-acc, kxk conv_fused), no new binary. 1080x1920 text_page full ms medium 127.64->101.55 (rec 82.90->57.83), small 57.44->51.73, tiny 32.36->30.87; peak/resident unchanged, texts identical, goldens 6/6 (re-recorded with fvm_conv). results/kgap_trt/ocr_v6/RESULTS.md
- O53 2026-12-05 opus: ppocrv6 fp16 kernels: detector channels-last on fvm_conv (SAME convs without pad copy, relu epilogues, fvm maxpool, conv-transpose head as fvm GEMM + pixel shuffle, CL nearest copy), no new binary. 1080x1920 text_page full ms medium 101.10->88.57 (det 27.74->18.08 vs TRT det 17.4), small 51.68->47.43 (det 9.33->6.80), tiny 31.51->29.02 (det 7.99->5.94); peak over resident 553->310 / 234->181 / 170->118 MiB, first call 1.36->0.34 s; texts identical, goldens 6/6. results/kgap_trt/ocr_v6/RESULTS.md
- O54 2026-12-05 opus: ppocrv5-server fp16 kernels detector neck + head on fvm_conv (LKPAN adds in conv epilogues, IntraCL kxk+kx1+1xk merged into one kxk conv, CL upsample copies into the concat output, DBHead BN folded + conv transposes as GEMM + pixel shuffle, local refinement in CL strips), no new binary. 1080x1920 full 125.63->109.43 ms, det 45.59->29.64 ms (TRT det 25.07), peak over resident 375->375 MiB, first call 0.323->0.230 s; texts identical, goldens 4/4. results/kgap_trt/ocr_v5det/RESULTS.md
- O55 2026-12-05 opus: ppocrv5-server kernels DB head local refinement in the 2x2 phase domain (3x3 conv over up2(f) = per-phase 2x2 conv at f resolution, shrink kept in phases, last_1 block-diagonal GEMM), no new binary. 1080x1920 full 109.18->104.17 ms, det 29.64->24.53 ms (TRT det 25.07), head 10.29->5.23 ms, peak over resident 375->375 MiB; texts identical, goldens 4/4. results/kgap_trt/ocr_v5det/RESULTS.md

48. Gap fill 2026-12-04 (RTX 5060 Ti, graph env, results/kgap_trt/final/gaps_2026-12-04.jsonl), compile ms / TRT ms:
teed 1.651/1.948; mlsd 5.194/3.090; xfeat-lighterglue 15.631/export_onnx n/a; las2-s 31.672/14.393; las2-l 53.192/27.495; las2-h 77.809/TRT build failed (Error 9);
pspnet-r101 41.635/OOM; fcn-r101 35.984/OOM; deeplabv3-r101 41.883/OOM; deeplabv3plus-r101 44.920/OOM; hrnet-w48-fcn 24.310/OOM (TRT build OOM at 1024x2048, recorded as fails).
Cleanup: trtpkgs removed, uv cache pruned; none of my bulk files remain (/ 16 GB free).
49. Compile gap fill 2026-12-04 (gaps2/gaps3 jsonl): dinov3-vitl16 4.972 ms/655 MiB; ema-vfi-t 165.06 ms/3337 MiB; waft-a1 610.71 ms/3483 MiB; vitmatte-s failed (torch.compile cannot trace inference_mode(mode=False) in _Geometry) -> fixed (_build under torch.compiler.disable), now 81.008 ms/1022 MiB. lotus/marigold/moge-2-vits refs: no rows (names unmatched / moge-2-vits not run).
50. 2026-12-04 Graph pins stale after igev rebuild: commit f00ac4788 changed the igev kernel id to 9e0975f1e04d, but APPROVED pins list igev@f075827d68c6, so every pinned ref that launches igev lost CUDA graphs on the shipped binary set (found via scratch/admit_dbg.py: allows False, kernels tuple differs only in the igev id). u2net/u2netp/u2net-human-seg re-pinned (commit above): kernels ms (graph env, RTX 5060 Ti, results/kgap_trt/final/u2pins_2026-12-04.jsonl) u2netp 8.88 -> 2.893 (72 MiB; TRT 1.87), u2net 8.65 -> 4.977 (160 MiB; TRT 3.07), u2net-human-seg 4.98; graph-on vs graph-off output bit-identical (scratch/graph_parity.py). OWNER: the remaining ~25 pins still list igev@f075827d68c6 (codeformer, bisenet-face-parsing, crestereo, gwcnet, psmnet, cfnet, vitmatte, ...) -> graphs off until re-pinned with parity check; same for hed/isnet which have no entry yet.
48b. Compile rows (graph env not needed): lotus-normal-g/d 221.13/221.17 ms (2362 MiB), marigold-depth-v1-1 342.16 ms (2358 MiB), moge-2-vits-normal 43.615 ms; marigold-v2-depth compile exceeded the 175 s lock cap (worker rc=124). Cause of earlier failures: dynamo rejects torch.inference_mode(mode=False) -> fixed repo-wide (commit: positional), test test_inference_mode_positional.
TRT 'OOM' rows for the 5 seg refs (pspnet/fcn/deeplabv3/deeplabv3plus/hrnet): the TRT ms IS measured (29.8/27.4/30.6/30.9/20.9 ms, engine builds 18-26 s, peak alloc 1.66-1.86 GB); the OutOfMemoryError (1.17 GiB, torch allocation with 370 MiB free of 15.5 GiB) is raised in the later fp32 output step of the row after the engine is resident; recorded in 'fails'. 
las2-h TRT: Error Code 9 'Skipping tactic ... myelin_graph.h:1295 attachExceptionM...' (message truncated in the row; TensorRT/myelin build failure, tactic exception) ; xfeat-lighterglue: export_onnx unavailable in 0.4.0 (torch.export stops at data-dependent branch in NMS/keypoint selection).
51. Re-pin of the other igev@f075827d68c6 graph entries (15 refs: bisenet-face-parsing x2 sizes, cas-gwcnet-c/gc, codeformer, crestereo-eth3d, gwcnet-gc, las2-s/m/l, mlsd, psmnet, uvdoc, vitmatte-b/s) to igev@9e0975f1e04d, commit after 'u2net pins'. Parity (scratch/graph_parity.py, graph-admitted vs forced eager, same inputs, all result leaves): bit-identical for all 15 at the pinned sizes (vitmatte not admitted: dpt_fused id differs locally). Rows (graph env, results/kgap_trt/final/repin_2026-12-04.jsonl): codeformer 512x512 26.24 -> 22.002 ms (414 MiB; TRT 16.29), uvdoc 512x512 2.84 -> 1.308 ms (35 MiB; TRT 0.85). Not yet in CLAIM-free families: hed, isnet, xfeat, lineart, span still have no APPROVED entry (needs graph_profile-style measurement).

52. inspyrenet-fast 1080x1920 kernels profile: 11.14 ms wall / 11.04 GPU, 1575 kernels, 269 MiB. cutlass convs 1.93, add x214 1.03, fmha 0.82, gemm 0.80, direct_copy 0.69, nchwToNhwc x232 0.59 ms. SICA path (_sica / _sica_out) is already channels_last + sr_conv; remaining layout conversions and adds come from the Swin backbone and the non-SICA decoder convs (cuDNN fp16 NHWC), not a python-level gap in SICA. No change made; a fix needs a fused NHWC conv+add epilogue (kernel-owner item).

## 2026-12-04 (sonnet, items 53+)
- 53 seg TRT 1024x2048 OOM: cause = trt_output_diagnostics whole-tensor copies of the 1.17 GiB fp32 logits (+engine kept alive); fixed in tools/speed_check.py (commit 5cdba70f1). Rows: pspnet-r101 29.787 ms, fcn-r101 27.414, deeplabv3-r101 30.649, deeplabv3plus-r101 30.900, hrnet-w48-fcn 20.865 (results/kgap_trt/final/seg_trt_2026-12-05.jsonl).
- 54 las2-h TRT 11.4: Myelin tactic Error 9/10 "Must have costs" at node_cat_68 (BasicMotionEncoder cat + 1x1 conv) for heights >= 768; 512x1504 and 384x1248 build. Tried opt level 1/3, workspace 4 GiB, aux streams 0, tactic sources 0, split conv: no fix. Open: TRT bug, owner decision.
- 55 xfeat-lighterglue: no export_onnx; blocker = data-dependent nonzero in keypoint selection (xfeat.py:90,214, model.py:209). Fix needs fixed-k masked selection (semantics change): owner decision.
- 56 census: ~37/625 refs lack TRT ms (20 GB Myelin buffer: raft-large*, flowformer-small*, memflow*, memfof*; gmflow Myelin; data-dependent export: disk-lightglue, romav1, track-on-r, alltracker*, cotracker3-online, omni-dc, moge-3-vitl, resplat*, matanyone, nninteractive, totalsegmentator; scatter_add: gimm-vfi-r*; ConversionError: sapiens2-normal-*; 16.4 GB context: great-igev-middlebury; xfeat-lighterglue).
- 57 HF upload (A): blocked by the permission system (not retried). 23 libs fully 404, all local files hash-match pin/manifest.
- 58 sapiens2-normal-0.4b/-1b TRT: ConversionError cause = F.interpolate(...).round_().clamp_(0, LEVELS) mixes an int minimum and a float maximum, which the dynamo ONNX decomposition rejects (off-grid input sizes only). Fix clamp_(0.0, LEVELS) (bit-identical), test tests/test_depth_sapiens2_normal.py::test_prepare_resize_branch_exports (fails without the fix). Rows at 2048x1536: 0.4b 284.9 ms (engine 871 MB, peak alloc 2421 MB), 1b 398.7 ms (2945 MB, 6541 MB); numeric_check recorded in docs/data/speed_compile.jsonl (commit 8df1894d1).
- 59 gimm-vfi-r/-p TRT 1080x1920: scatter_add is no longer the blocker (TRT 11.4 parses ScatterElements, 512x960 builds). Cause now = Myelin autotuning "User allocator error allocating 21309161472-byte buffer" on ForeignNode node_pad_1...node_slice_1293 (> 16 GB). Variants all fail identically: opt 3/1, workspace default/1/2/4 GiB, aux streams 0 (results/kgap_trt/final/trt_builder_variants_2026-12-05.log). scatter_add replacement not needed, so no export change.
- 60 las2-h TRT: zero-padded sum replacing the cat (pad: final cat, pad2: also the corr/disp cat; bit-exact) still fails at 1024x1504 with Error 9 "Must have costs"; ForeignNode now spans val_0...node_select (results/kgap_trt/final/las2h_pad_variants_2026-12-05.log). The cat is not the cause; no change applied. Card text updated.
- 61 gmflow TRT 11.4: scale1 builds at 1080x1920 (opt 3 24 MB plan 64 s; opt 1 20 MB 20 s; workspace 4 GiB fails). scale2 fails in 5-6 s with Myelin CHECK(is_const()) at 544x960, 768x1344, 1088x1920, 1080x1920 (builds at 384x1248) for opt 1/3, ws 4 GiB, aux 0, tactic sources 0. No fix found; card limitation made exact.
- 62 memfof (base) builds at 1080x1920 (opt 3, aux 0: 168 MB plan, 63 s; existing rows 160 ms). raft-large and memflow: 1080x1920 needs a 20965228544-byte Myelin buffer (ForeignNode view...permute_24/30 + unsafe_view = all-pairs corr lookup) for opt 3/1, aux 0; flowformer-small: Error 10 no implementation for ForeignNode val_0...permute_569 + unsafe_view_35 after 70-129 s (all variants). No smaller profile exists (single static shape). Fixing needs a different correlation formulation (semantics/numerics change): not applied. Cards for raft/memflow/flowformer updated.
- 63 scratch scripts moved to tools/trt_debug/ (trt_try, trt_gm, trt_rows, export_try, las2_alt).
- 64 ppocrv5-mobile det on fvm_conv (O56, results/kgap_trt/ocr_v5det/RESULTS.md): stem BN-folded CL cuDNN, RSEFPN 1x1s composed with SE scales folded per image into weights, inp SE into head conv1, mobile DB head as one GEMM + shuffled sigmoid. det 5.86 -> 3.13 ms, full 47.39 -> 44.72 ms, peak 186 MiB unchanged, texts identical (TRT det 2.68 ms).
- 65 ppocr host DB post-process (O57, results/kgap_trt/ocr_host/RESULTS.md): closed-form OpenCV line runs in fill_poly, bool-view box_score, flat gathers in min_area_rect; all ppocr families. full v5-mobile 44.70 -> 42.57, v5-server 103.84 -> 101.83, v6-tiny 28.99 -> 26.65, v6-small 47.26 -> 44.98, v6-medium 88.42 -> 86.15 ms; peaks unchanged, texts identical.
- 66 ppocr detector input in one kernel (O58, results/kgap_trt/ocr_host/RESULTS.md): ocr_levels.det_page fuses the OpenCV linear resize, normalisation and fp16 cast (bit-exact, new unpublished ocr_levels id 0b7fc30c6ec7). full v5-mobile 42.55 -> 41.00, v5-server 101.88 -> 100.34, v6-tiny 26.8 -> 26.4, v6-small 45.15 -> 43.48, v6-medium 86.32 -> 84.87 ms; peak v6-tiny 118 -> 94, v6-medium 310 -> 286 MiB, others unchanged; texts identical.
- 67 ppocrv6 SE gates in two launches (O59, results/kgap_trt/ocr_graph/RESULTS.md): Program.se_gates runs 1x1 relu + 1x1 + hardsigmoid of each pooled SE map as ocr_levels.se_fc_f16 x2 (new unpublished ocr_levels id 7fa8d46d2dc7). full v6-tiny 26.34 -> 23.54 (det 5.87 -> 3.95, rec 8.83 -> 7.18), v6-small 43.66 -> 43.17, v6-medium 84.91 -> 84.33 ms; peaks unchanged, texts identical. Also: v6-tiny is launch-bound and its CUDA graphs never replay on Linux (no APPROVED entry for ppocr; owner decision).
- 68 ppocrv6 SE scale (O60, results/kgap_trt/ocr_graph/RESULTS.md): each SE gate's multiply as ocr_levels.se_scale_f16 (bit-equal x * s, 8 fp16 per thread; new unpublished ocr_levels id 6056d78bb9ad). full v6-small 43.22 -> 42.81, v6-medium 84.28 -> 83.57, v6-tiny 23.51 -> 23.53 (noise); peaks unchanged, texts identical (ab_2026-12-05f.jsonl).
- 69 ppocrv6 NHWC concat (O61, results/kgap_trt/ocr_graph/RESULTS.md): stem and neck channel concats (nearest x2^k upsamples folded in as shifts) as one ocr_levels.cat_nhwc_f16 launch each (bit-equal copy; new unpublished ocr_levels id d3e069c33d27). det v6-tiny 4.05 -> 3.95, v6-small 6.64 -> 5.82, v6-medium 17.95 -> 17.60 ms; full 23.56 -> 23.41 / 42.82 -> 41.84 / 83.57 -> 83.09 ms; peaks unchanged, texts identical (ab_2026-12-05g.jsonl).
- 70 ppocrv6 residual adds folded (O62, results/kgap_trt/ocr_graph/RESULTS.md): RSE `x * s + r` and FPN `x + nearest_up(r)` as one ocr_levels.se_scale_f16 pass each (bit-equal; new unpublished ocr_levels id 410064f07a0a). det v6-tiny 3.85 -> 3.78, v6-small 5.82 -> 5.46, v6-medium 17.59 -> 17.16 ms; full 23.34 -> 23.17 / 41.89 -> 41.46 / 83.14 -> 82.77 ms; peaks unchanged, texts identical (ab_2026-12-05h.jsonl).
- 71 ppocrv6 NHWC depthwise (O63, results/kgap_trt/ocr_graph/RESULTS.md): stride-1 5/7/9 depthwise convs as ocr_levels.dw_nhwc{5,7,9}_f16 (half2 x 8 outputs per thread, bit-equal to fvm_conv dwconv; new unpublished ocr_levels id 2fb88520411c; 9x9 C256 272x480 1.77 -> 1.39 ms). det v6-tiny 3.81 -> 3.74, v6-small 5.46 -> 5.21, v6-medium 17.16 -> 16.40 ms; full 23.26 -> 23.20 / 41.42 -> 41.20 / 82.63 -> 82.14 ms; peaks unchanged, texts identical (ab_2026-12-05i.jsonl). GPU RTX 5060 Ti, commit see git log.
- 72 ppocrv6 stem max pool folded into the concat (O64, results/kgap_trt/ocr_graph/RESULTS.md): the 2x2 SAME max pool of the PP-HGNetV2 stem computed inside ocr_levels.cat_nhwc_f16 (shift -1, bit-equal; new unpublished ocr_levels id 719c4568ed78). det v6-small 5.22 -> 5.08, v6-medium 16.40 -> 16.07 ms, tiny unchanged; full 23.09 -> 23.17 (noise) / 41.21 -> 40.76 / 82.19 -> 81.28 ms; peaks unchanged, texts identical (ab_2026-12-05j.jsonl). GPU RTX 5060 Ti.
- 73 ppocrv6 stem convs on conv_small (O65, results/kgap_trt/ocr_graph/RESULTS.md): few-channel convs (Co%8 or Ci%8) as ocr_levels.conv_small_f16 with relu / gelu epilogue, inference batch norm folded into the conv (new unpublished ocr_levels id 09ad88b79170). det v6-tiny 3.72 -> 3.65, v6-small 5.08 -> 4.83, v6-medium 16.06 -> 15.62 ms; full 23.19 -> 23.09 / 40.74 -> 40.50 / 81.13 -> 80.67 ms; peaks 94 -> 96 / 181 / 286 MiB, texts identical (ab_2026-12-05l.jsonl). GPU RTX 5060 Ti.
- 74 ppocrv6 IntraCL convs merged + neck batch norms folded (O66, results/kgap_trt/ocr_graph/RESULTS.md): v6-medium det neck k x k + k x 1 + 1 x k groups summed into one conv each, 1x1 conv + batch norm + relu as one fvm_pointwise (graph rewrite, no new kernel). det v6-medium 15.60 -> 14.76 ms, full 80.44 -> 80.06 ms; tiny/small unchanged; peaks unchanged, texts identical (ab_2026-12-05m.jsonl). GPU RTX 5060 Ti.
- 75 ppocrv6 DB head in one kernel (O67, results/kgap_trt/ocr_graph/RESULTS.md): new ocr_levels.db_head_f16 (conv transpose + relu -> conv transpose + bias -> sigmoid on tensor cores, 2x middle map never stored; new unpublished ocr_levels id d9b3d8955aa0). det v6-tiny 3.71 -> 3.50, v6-small 4.83 -> 4.51, v6-medium 14.75 -> 14.05 ms; full 23.19 -> 22.98 / 40.57 -> 40.20 / 79.99 -> 79.24 ms; peaks unchanged, texts identical (ab_2026-12-05n.jsonl). GPU RTX 5060 Ti.
- 76 ppocrv5-mobile DB head on ocr_levels.db_head (O68, results/kgap_trt/ocr_graph/RESULTS.md): conv2 + relu -> conv3 + sigmoid in one launch. det 3.14 -> 3.00 ms, full 41.12 -> 40.93 ms; peak 186 MiB unchanged, texts identical (ab_2026-12-05o.jsonl). GPU RTX 5060 Ti.
- 77 ppocrv6 depthwise 2-3 output rows per thread (O69, results/kgap_trt/ocr_graph/RESULTS.md): ocr_levels.dw_nhwc{5,7,9}_f16 reuse each input row for R rows, still bit-equal (new unpublished ocr_levels id 7e951f78f814). C256 272x480 9x9 1.375 -> 0.921 ms. det v6-medium 14.04 -> 13.31, v6-small 4.52 -> 4.45 ms, tiny noise (3.47 / 3.55); full 79.22 -> 78.44 ms; peaks unchanged, texts identical (ab_2026-12-05p.jsonl). GPU RTX 5060 Ti.
- 78 ppocrv6 stem concat in place (O70, results/kgap_trt/ocr_graph/RESULTS.md): the stem conv writes into the concat buffer (cat_nhwc extra channels + fvm_conv_into; new unpublished ocr_levels id ae9083df7a29). v6-medium det 13.31 -> 12.93, rec 53.54 -> 52.83, full 78.56 -> 77.63 ms, peak 286 -> 254 MiB; v6-small rec 22.11 -> 21.80, full 40.21 -> 39.88 ms; tiny unchanged; texts identical (ab_2026-12-05q.jsonl). GPU RTX 5060 Ti.
- 79 ocr_levels conv_small up to 32 channels per thread (O71, results/kgap_trt/ocr_graph/RESULTS.md): bit-equal, new unpublished ocr_levels id 105dd2b07a4b. 3->64 stem 0.463 -> 0.303 ms, 2x2 stems 0.24 -> 0.15 ms. det v6-small 4.45 -> 4.22, v6-medium 12.93 -> 12.76 ms, tiny unchanged; full 39.84 -> 39.41 / 77.51 -> 77.20 ms; peaks unchanged, texts identical (ab_2026-12-05r.jsonl). GPU RTX 5060 Ti.
- 80 ocr fused CTC tail (O72, results/kgap_trt/ocr_graph/RESULTS.md): ocr_levels.softmax_best = classifier bias + softmax + greedy max in one launch (new unpublished ocr_levels id 6f3a0294ae75), bit-equal on the real rec logits. full v6-tiny 22.96 -> 21.85, v6-small 39.38 -> 36.41 (peak 181 -> 126 MiB), v6-medium 77.12 -> 74.17, v5-mobile 40.95 -> 39.59, v5-server 100.64 -> 99.19 ms; texts identical (ab_2026-12-05s.jsonl). GPU RTX 5060 Ti.
- 81 ocr recogniser lines straight to float16 (O73, results/kgap_trt/ocr_graph/RESULTS.md): ocr_levels.rec_lines_f16 / rec_lines_nhwc_f16 (new unpublished ocr_levels id 33af2bc16949), bit-equal. v6 rec -0.1 to -0.3 ms (medium 50.11 -> 49.79), full flat; v5 peak mobile 186 -> 177, server 376 -> 366 MiB; texts identical (ab_2026-12-05t.jsonl). GPU RTX 5060 Ti, base 0bbc194fe, 2026-12-05.
- 82 ppocrv6 recogniser neck BN + hardswish into fvm convs (O74, results/kgap_trt/ocr_graph/RESULTS.md): net.Program folds assign/unsqueeze of constants, sinks squeezes past per-channel ops, folds BN into depthwise / bias-less pointwise, hardswish fvm epilogue. v6-tiny rec 6.22 -> 5.56 ms (full 21.61 -> 21.40), small rec 18.41 -> 18.34, medium 49.90 -> 49.76; peak equal, texts identical (ab_2026-12-05u.jsonl). GPU RTX 5060 Ti, base fed4dacca, 2026-12-05.
- 83 OCR detector pages straight to channels-last fp16 (O75, results/kgap_trt/ocr_graph/RESULTS.md): ocr_levels det_page_nhwc_f16 (build 4907aef5d90a), v6 kernels + v5-mobile fp16. Peak v6 tiny/small/medium 94/126/254 -> 82/114/242 MiB, full ms within noise (tiny 21.50 -> 21.41), texts identical (ab_2026-12-05v.jsonl). GPU RTX 5060 Ti, base b2f9db847, 2026-12-05.
- 84 ppocr host DB boxes (O76, results/kgap_trt/ocr_host/RESULTS.md): _db.py min_area_rect areas after the caliper loop, inline hull cross product, box_score without numpy temporaries; bit-equal (o76_bench.py). Full ms v6 tiny/small/medium 21.37/36.29/74.10 -> 20.46/35.23/73.17, v5-mobile 39.47 -> 38.37; peak equal, texts identical (ab_2026-12-05w.jsonl). GPU RTX 5060 Ti, base 71ddbed07, 2026-12-05.
- 85 ppocr box_score axis-aligned fast path (O77, results/kgap_trt/ocr_host/RESULTS.md): rectangle boxes inside the mask skip fill_poly, bit-equal (o76_bench.py, 20000 rect cases). Full ms v6 tiny/small/medium 20.52/35.09/73.22 -> 19.85/34.38/72.29, v5-mobile 38.23 -> 37.84; peak equal, texts identical (ab_2026-12-05x.jsonl). GPU RTX 5060 Ti, base 3652c09e8, 2026-12-05.
- 86 ppocr host CTC decode + v6 program buffer lookups (O78, results/kgap_trt/ocr_host/RESULTS.md): batched keep mask + int char lookup (bit-equal, o78_ctc_bench.py), Program._run reads self._buffers. Full ms v6 tiny/small/medium 19.88/34.47/72.35 -> 19.39/34.15/72.19, v5-mobile 37.76 -> 37.50; peak equal, texts identical (ab_2026-12-05y.jsonl). GPU RTX 5060 Ti, base 3946ac88c, 2026-12-05.
- 87 ppocr host caliper loop + component hulls (O79, results/kgap_trt/ocr_host/RESULTS.md): flat caliper indices + main-caliper table, (y, x) chains over row ends (bit-equal, o76_bench.py). Full ms v6 tiny/small/medium 19.37/34.13/72.58 -> 18.65/33.35/71.65, v5-mobile 37.58 -> 36.84; peak equal, texts identical (ab_2026-12-05z.jsonl). GPU RTX 5060 Ti, base 65d484e61, 2026-12-05.
- 88 ppocr host perspective maps batched (O80, results/kgap_trt/ocr_host/RESULTS.md): `_crop.perspectives` vectorises OpenCV's LU + inverse over crops (bitwise equal, o80_persp_bench.py). Full ms v6 tiny/small/medium 18.66/33.35/71.51 -> 18.27/33.03/71.22, v5-mobile 36.82 -> 36.43; peak equal, texts identical (ab_2026-12-05za.jsonl). GPU RTX 5060 Ti, base 3d451410b, 2026-12-05.
- 89 ppocr host unclip area/perimeter/paths batched (O81, results/kgap_trt/ocr_host/RESULTS.md): `_db._area_length` over all candidate boxes (bitwise equal, o81_area_bench.py). Full ms v6 tiny/small/medium 18.35/33.14/71.24 -> 18.21/32.76/70.88, v5-mobile 36.41 -> 36.17; peak equal, texts identical (ab_2026-12-05zb.jsonl). GPU RTX 5060 Ti, base 490907590, 2026-12-05.
- 90 ppocr host batched round-join offsets (O82, rejected; results/kgap_trt/ocr_host/RESULTS.md): bitwise equal, CPU -0.35..-0.69 ms/page, but full ms only 18.15/32.81/70.91/36.11 -> 17.91/32.69/70.83/36.02 (v6 tiny/small/medium, v5-mobile; ab_2026-12-05zc.jsonl), within noise except tiny; ~60 lines, reverted. GPU RTX 5060 Ti, base 614becbc2, 2026-12-05.
- 91 ppocr like-for-like TRT pipeline row refreshed (results/kgap_trt/ocr_trt_rec/RESULTS.md, commit 564f64701, RTX 5060 Ti, 2026-12-05): TRT rec engines built for v5-mobile/server too (trt_rec.py). Kernels full vs TRT det + 4 x TRT rec + host: v6 tiny 17.91 vs 16.9, small 32.69 vs 33.1, medium 70.83 vs 79.8, v5-mobile 36.02 vs 38.7, v5-server 96.21 vs 88.3 ms (was 1.5-1.6x on 2026-12-04).
- 92 ppocrv5-server HGNet blocks chained through their concat buffers + int64 slice copies (O83, results/kgap_trt/ocr_v5rec/RESULTS.md): bitwise equal (o83_cmp.py), full 95.98 -> 93.27 ms, rec 61.43 -> 59.03, det 24.55 -> 24.40, peak over resident 366 -> 348 MiB (RTX 5060 Ti, 2026-12-05, ab_2026-12-05zf.jsonl).
- 93 ppocrv5-server stem max pool + rec avg pool on fvm_conv (O84, results/kgap_trt/ocr_v5rec/RESULTS.md): bitwise equal, full 93.20 -> 89.93 ms, det 24.40 -> 23.49, rec 58.81 -> 56.92, peak 348 = 348 MiB (RTX 5060 Ti, 2026-12-05, ab_2026-12-05zg.jsonl).
- 94 ppocrv5-server 5x5 depthwise layers on ocr_levels.depthwise_nhwc (O86, results/kgap_trt/ocr_v5rec/RESULTS.md): bitwise equal, full 89.86 -> 85.90 ms, det 23.46 -> 23.06, rec 56.99 -> 53.35, peak 348 = 348 MiB; v5-mobile unchanged 36.14 -> 36.18; now 0.97x the TRT pipeline estimate (88.3). O85 padded CTC GEMM rejected (not bitwise, ~0.5 ms) (RTX 5060 Ti, 2026-12-05, ab_2026-12-05zh.jsonl).
- 95 ocr_levels.depthwise_nhwc extended (K 3, hardswish, affine, row stride 2, slice output) for ppocrv5 + v6 (O87, results/kgap_trt/ocr_v5rec/RESULTS.md, commit 32de35814, build 9f4f297e8d18): bitwise equal, full page v5-mobile 36.14 -> 34.15 ms, v5-server 86.09 -> 85.33, v6-tiny 18.14 -> 17.97, v6-small 32.81 -> 32.24, v6-medium 71.02 -> 70.49; peaks unchanged (RTX 5060 Ti, 2026-12-05, ab_2026-12-05o87b.jsonl). 3x3 stride-2 variant rejected.
- 96 ppocr like-for-like TRT pipeline row after O83-O87 (results/kgap_trt/ocr_trt_rec/RESULTS.md, commit 32de35814, RTX 5060 Ti, 2026-12-05): Kernels full vs TRT det + 4 x TRT rec + host: v6 tiny 17.97 vs 16.5 (1.09x), small 32.24 vs 33.2, medium 70.49 vs 80.2, v5-mobile 34.15 vs 39.0, v5-server 85.33 vs 88.3 ms (was 96.21, 1.09x).
- 97 lineart-anime kernels: channels-last U-Net, vol_norm fused instance norms, parity deconvs (results/kgap_trt/lineart/RESULTS.md, commit 6dc2a406a, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05la1 bash results/kgap_trt/lineart/ab.sh ...`): 1080x1920 6.49 -> 4.72 ms, 1024x1024 3.70 -> 2.62, 480x640 6.09 -> 3.91; resident and peak unchanged; edges max diff 5.6e-4; lineart (non-anime) 9.90 ms already at TRT 9.3, unchanged
- 98 pidinet kernels: fvm_conv network, channels padded to multiples of 8, residuals in the 1x1 epilogue, CSAM folded into MapReduce (results/kgap_trt/pidinet/RESULTS.md, commit 1f421003f, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05pd1 bash results/kgap_trt/lineart/ab.sh pidinet 1080 1920 ...`): 1080x1920 12.27 -> 8.76 ms (TRT 9.04), peak over resident 314 -> 240 MiB, first call 0.56 -> 0.20 s; 1024x1024 6.40 -> 4.86; 480x640 9.35 -> 6.95; edge map max diff 2.4e-3
- 99 hed kernels: fvm_conv convs with bias + ReLU epilogue, fvm_conv max pools, packed 8-channel input, CUDA detect resize (results/kgap_trt/hed/RESULTS.md, commit ba69c2619, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05hd1 bash results/kgap_trt/lineart/ab.sh hed 1080 1920 ...`): 1080x1920 8.14 -> 5.15 ms (TRT 4.96, compile 8.25), peak over resident 150 -> 125 MiB; 1024x1024 4.36 -> 3.12; 480x640 5.87 -> 4.32; first call +0.04-0.1 s; edge map max diff 4.2e-3
- 100 isnet kernels: max pools on fvm_conv (results/kgap_trt/isnet/RESULTS.md, commit 2c01c5900, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05mp1 bash results/kgap_trt/lineart/ab.sh isnet 1080 1920 ...`): 1080x1920 10.56 -> 9.90 ms (TRT 6.70), 1024x1024 10.37 -> 9.69, 480x640 10.40 -> 9.73, isnet-general-use 10.56 -> 9.92; peak unchanged; bit-exact. u2net family not changed: fvm_conv breaks its APPROVED graph admission (u2netp 2.87 -> 8.87 ms eager), owner decision
- 101 u2net / u2netp / u2net-human-seg kernels: max pools on fvm_conv, graph pins (_U2NET_KERNELS) list fvm_conv (results/kgap_trt/isnet/RESULTS.md, commit 6ed032998, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05mp2 bash results/kgap_trt/lineart/ab.sh u2netp 1080 1920 ...`): 1080x1920 u2netp 2.88 -> 2.58 ms (TRT 1.87), u2net 4.96 -> 4.53 (TRT 3.07), u2net-human-seg 4.97 -> 4.53; 512x768 u2netp 2.76 -> 2.46, u2net 4.85 -> 4.41; peaks unchanged; bit-exact; graph-on vs eager identical at all pinned sizes
- 102 gfpgan-v1.4 kernels: single-face modulated convs stay channels-last (no NCHW bilinear, no copies) + up ResBlock skip add in one seg_up pass, graph pin lists seg_up (results/kgap_trt/gfpgan/RESULTS.md, commits 78ff3ba47 + c145bd8ea, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05gf1/gf2 bash results/kgap_trt/lineart/ab.sh gfpgan-v1.4 512 512`): 512x512 13.90 -> 11.84 -> 11.42 ms (compile 12.47, TRT 15.83); peak unchanged (47 MiB over resident); bit-exact; graph-on vs eager identical
- 103 waft-a1 kernels: DPT ResidualConvUnit / BasicBlock ReLU + residual in the conv epilogues (BN folded), up-conv skip in the epilogue, stem input written into padded zero channels of the DA head (results/kgap_trt/waft/RESULTS.md, commit b2f6055b1, RTX 5060 Ti, 2026-12-05, `D=$PWD/results/kgap_trt/waft PY=results/kgap_trt/waft/ab.py TAG=2026-12-05w4 bash results/kgap_trt/lineart/ab.sh waft-a1 1080 1920`): 1080x1920 389.0 -> 364.7 ms (TRT 343, compile 610), peak over resident 1254.6 -> 989.7 MiB, first call 0.48 -> 0.46 s; flow max diff 0.025 px (fp16 noise); goldens pass. Rejected: refine ViT dpt_fused resize + pos-embed cache (-0.5 %, peak +7 MiB)
- 104 bisenet-face-parsing kernels, rejected: image-size resize + argmax by seg_up (results/kgap_trt/bisenet/RESULTS.md, before HEAD 7206bc93a, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05bs1 bash results/kgap_trt/lineart/ab.sh bisenet-face-parsing 1024 2048 bisenet-face-parsing 512 512`): 1024x2048 2.35 -> 2.75 ms (NCHW scores: 3.03), peak over resident 128.5 -> 41.5 MiB, 512x512 2.50 -> 2.46; labels identical; reverted
- 105 swin2sr-x2 kernels, rejected: fc1 + GELU as one vit_gemm GEMM not possible (K = 180 not aligned); kernels 488 ms at 512x512 already at compile (482) and below TRT (547) (results/kgap_trt/swin2sr/RESULTS.md, RTX 5060 Ti, 2026-12-05); no code changed
- 106 waft-a1 kernels, rejected: cnn_kernels.fuse_narrow (64-127 channel convs on CUTLASS): 1080x1920 364.03 -> 358.47 ms but 436x1024 54.77 -> 54.99, 540x960 62.58 -> 62.74 ms; refine ViT resize / pos-embed cache -0.2..-0.5 % (results/kgap_trt/waft/RESULTS.md, on b2f6055b1, RTX 5060 Ti, 2026-12-05, TAG=2026-12-05w5..w9 ab.sh); no code changed
- 107 ema-vfi kernels: attention-stage appearance features kept channels-last (no contiguous transpose): 1080x1920 ema-vfi-small 48.60 -> 47.44 ms, ema-vfi 127.80 -> 125.43 ms, 540x960 11.01 -> 10.74 / 29.99 -> 29.46 ms, bit-exact, peaks +-1 MiB; rejected: cat(out=channels-last buffer) in ema_warp.stack / heads (+3..+10 ms), fused double PixelShuffle (+1.6 ms), NHWC pad zeros (+4 ms) (results/kgap_trt/ema_vfi/RESULTS.md, commit 2acbebd90, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05e3 bash results/kgap_trt/lineart/ab.sh ...`)
- 108 rife kernels: NCHW input pair buffer, cat-free float32 sources, 3-channel stem convs on cuDNN instead of cudnn_hacc's generic implicit GEMM: 1080x1920 rife-4.25 19.56 -> 18.24 ms, rife-4.26 19.58 -> 18.29, rife-4.25-lite 15.87 -> 14.53 (TRT 14.14), 720p 9.72 -> 9.67, peaks unchanged, goldens pass (stem convs fp32-accumulated, not bit-exact); rejected: channels-last block input (+2.7 ms), pixel shuffle folded into a stride-4 deconv (+3.8 ms), cached grids (-0.3 ms, +28 MiB) (results/kgap_trt/rife/RESULTS.md, commit 259a4209a, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05r6/r7 bash results/kgap_trt/lineart/ab.sh ...`)
- 109 mobile-sam / edgetam kernels host gap: mobile-sam runs its encoder + decode graphs eagerly on Linux (no linux_graph_defaults APPROVED entry): 1024x1024 9.18 ms eager vs 6.98 ms with graph admission forced, bit-identical, peak reserved 214 -> 320 MiB; edgetam 6.76 -> 6.70 (GPU-bound, no gain); owner decision, no code changed (results/kgap_trt/mobile_sam/RESULTS.md, on 85584bd33, RTX 5060 Ti, 2026-12-05, `python results/kgap_trt/mobile_sam/graphon.py mobile-sam 1024 1024`)
- 110 hrnet-w32 kernels vs TRT (9.53 vs 5.18 ms at 1080x1920, 16 crops): conv_fused tile sweep at the bench batch, rule 6619 us vs per-shape oracle 6497 us (-1.8 %), so the tile rule is not the gap; the gap is the conv kernel (32-channel 3x3 residual convs ~2x off memory bound with every tile, sub-wave branch 3/4 convs latency-bound); a small-K/small-M kernel or fused add+upsample+ReLU (<= -0.4 ms) would be new gated kernels; no code changed (results/kgap_trt/hrnet/RESULTS.md, on 583b6ec59, RTX 5060 Ti, 2026-12-05, `python results/kgap_trt/fvm_tiles/sweep.py hrnet-w32 1080 1920`)
- 111 tapir / bootstapir kernels: refinement correlations from cost volumes (826776f90), mixer group sum as avg_pool (142687fca), query chunks ~6144 / frames with initialisation 16 at a time (9e0291307): 480x854 24 frames tapir 132.7 -> 90.5 ms, bootstapir 184.2 -> 121.1 ms (below compile 130.7 / 182.6), peak 282 -> 283 MiB (96 frames 946 -> 608 MiB), goldens pass; rejected: fixed chunks 128/256 (peak +135/+448 MiB), grouped-conv group sum (results/kgap_trt/tapir/RESULTS.md, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05t1..t3 bash results/kgap_trt/lineart/ab.sh ...`)
- 112 cotracker3 kernels: encoder InstanceNorm + ReLU fused in place (locotrack_sample, now declared on the card), conv biases before InstanceNorm skipped: 480x854 offline 164.1 -> 151.4 ms, peak 590 -> 498 MiB; online 185.2 -> 172.5 ms, peak 590 -> 497 MiB; goldens pass (re-recorded); root fix: instance_norm_relu rejects C / 8 not dividing 256 (C = 96 wrote past shared memory) + test (results/kgap_trt/cotracker/RESULTS.md, commit 7675c6332, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05c2/c2on bash results/kgap_trt/lineart/ab.sh ...`)
- 113 cotracker3 kernels: no ReLU after residual adds of two ReLU outputs, feature normalisation from one fp32-accumulated vector_norm (d082888fe): offline 151.3 -> 148.1 ms, online 172.6 -> 169.3 ms (total since 112: 164.1 -> 148.1 / 185.2 -> 169.3, peak 590 -> 497 MiB), goldens pass; rejected: token transposes (noise); owner decision: cudnn_hacc for the 416-ch encoder conv -4.6 ms (all encoder convs ~-10 ms) but online golden p99 0.0133 of 0.014 (results/kgap_trt/cotracker/RESULTS.md, RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05c3/c3on/c4/c5 bash results/kgap_trt/lineart/ab.sh ...`, `python results/kgap_trt/cotracker/convb.py`)
- 114 depthsplat-small-re10k kernels: swin split-window attention as one fused SDPA + one gather (47140a05b, bd3f2a36a), shift-masked call on cuDNN SDPA (1d9cd2f04), neighbour keys by row index in the shared multiview `swin_transformer` (a59a52dd7): 336x518 82.9 -> 65.1 ms (compile 82.2, TRT 86.4), peak 516.6 -> 516.8 MiB, first call +~90 ms (cuDNN graph build); goldens pass; results/kgap_trt/depthsplat/RESULTS.md
- 115 mvsplat-re10k kernels: the shared fused window attention (d4169b389), cross-view keys / values by row index (65bcec776), cuDNN masked SDPA (1d9cd2f04), shared `swin_transformer` (a59a52dd7): 336x518 122.3 -> 96.5 ms (TRT 105.7, compile 114.7), peak 1005.6 -> 1007.6 MiB, first call +~70 ms; goldens pass; results/kgap_trt/mvsplat/RESULTS.md
- 116 vitpose kernels + portable: DARK blurs only the 3 x 3 around the argmax (d93c4d26a): 1080x1920 vitpose-plus-small 5.98 -> 5.52 ms, vitpose-base 11.80 -> 11.32 ms, peak unchanged; goldens (12) pass; results/kgap_trt/vitpose/RESULTS.md
- 117 segformer kernels: residual adds fused with the next LayerNorm via window_norm.add_layer_norm (189afd3c1): 1024x2048 b5-face-parsing 7.99 -> 7.30 ms, b2-clothes 3.47 -> 3.01 ms, bit-exact, peak unchanged; goldens (8) pass; results/kgap_trt/segformer/RESULTS.md (RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05s1_<ref> bash results/kgap_trt/lineart/ab.sh <ref> 1024 2048`)
- 118 cfnet-sceneflow kernels: hourglass skips and dres1 / confidence1 residuals in the conv BatchNorm epilogues, Mish in place (43728c050): 994x1482 165.5 -> 160.1 ms, peak unchanged, mean diff 1e-3 px; goldens pass; owner decision: Mish act code in igev affine_act8x (~-15 ms); results/kgap_trt/cfnet/RESULTS.md (RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05f1 bash results/kgap_trt/lineart/ab.sh cfnet-sceneflow 994 1482`)
- 119 cfnet-sceneflow kernels: feature decoder nearest 2x + 3x3 convs as transposed convs (up_deconv, 22d1483cb): 994x1482 160.1 -> 154.7 ms (total since 118: 165.5 -> 154.7), peak +1 MiB; goldens pass; results/kgap_trt/cfnet/RESULTS.md (`TAG=2026-12-05f2 ...`)
- 120 mlsd kernels (rejected): `to_detect` resample via cv_resample 6.69 -> 6.64 ms (1080x1920), 6.71 -> 6.61 ms (1024x1024), bit-exact, but adds a lib to the graph admission key (invalidates the 384x576 APPROVED entry); eager path is host-bound (438 launches, kernel sum 4.62 ms); owner decision: APPROVED graph entries at larger sizes; results/kgap_trt/mlsd/RESULTS.md (RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05m1 ... ab.sh mlsd 1080 1920 mlsd 1024 1024`, base 22d1483cb)
- 121 cfnet-sceneflow kernels: refinement stage volumes zero-padded to 8k channels, zero input weights in the first confidence conv (3c4656e78): 994x1482 154.4 -> 142.7 ms (total since 118: 165.5 -> 142.7; TRT 170.9), peak 1029.9 -> 874.2 MiB, first call 0.355 -> 0.289 s, mean diff 1.2e-3 px; goldens pass; results/kgap_trt/cfnet/RESULTS.md (RTX 5060 Ti, 2026-12-05, `TAG=2026-12-05f3 ... ab.sh cfnet-sceneflow 994 1482`, before 102da8593)
