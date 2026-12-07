# Claims (one line per model/family before optimizing; skip what the other agent claimed)

CLAIM opus-a3abd159 ppocrv5/ppocrv6 (TRT-gap analysis + fixes, ocr pipeline) 2026-12-04
CLAIM sonnet romav1,vitmatte-s (C%8 pad scan, other families) 2026-12-04
CLAIM sonnet measurement-completeness (no_trt refs, export failures), pad scan beyond romav1/vitmatte 2026-12-04
CLAIM opus-a3abd159 sam-3d-body, cellpose-sam, faster/mask-rcnn, uvdoc (TRT-gap analysis: pipeline vs kernel gap) 2026-12-04
CLAIM sonnet fp16-overflow-audit (all families except ppocr), sizes merge, upstream rows 2026-12-04
CLAIM opus-a3abd159 memfof, metric3d-vit-large, rt-monster-plusplus (TRT-gap profile + kernel fixes) 2026-12-04
CLAIM sonnet rtmo/rtmw/rtmpose/dwpose, yolox, rtmdet, lvface/retinaface/yunet, parseq, zipdepth, codeformer, recover, ben2, lotus/marigold/stablenormal, megaloc, las2, moge (TRT-gap analysis, graph admission, python-level fixes) 2026-12-04
CLAIM sonnet u2net/u2netp/isnet/hed/inspyrenet (TRT-gap analysis; rerun slower than before) 2026-12-04
sonnet las2/moge direct_copy source, retinaface/isnet TRT+compile rows, matting decoders (u2net/modnet/rmbg/birefnet), detection+pose unused-outputs/BGR-fold  2026-12-04 (21:15Z)
sonnet compile+TRT rows for deeplabv3/deeplabv3plus/fcn/pspnet/hrnet-w48-fcn, mlsd, teed, las2-s/l/h, xfeat-lighterglue  2026-12-04 (measurement-completeness)
CLAIM opus-a3abd159 detr/rcnn/rtdetrv2 input step + ResNet stem pool (detection, kernels) 2026-12-04
CLAIM opus-a3abd159 swin2sr, hat (swin_sr shared: TRT/compile-gap profile + kernel fixes) 2026-12-04
CLAIM opus-a3abd159 fvm_conv tile rule (shared conv_ops, bit-exact) + rtdetr/dfine SiLU epilogue 2026-12-04
sonnet compile rows lotus-normal-g/d, marigold-depth-v1-1, marigold-v2-depth, moge-2-vits-normal; TRT retry seg refs (workspace); moge _pad python alternative  2026-12-04
sonnet las2-h/xfeat TRT cause, 3 more families TRT-gap profile  2026-12-04
sonnet u2netp(u2net re-profile), sapiens2-pose-0.4b TRT-gap profile  2026-12-04
CLAIM 2026-12-04T20:57:49Z sonnet: TRT failures B (pspnet/fcn/deeplab/hrnet later-step OOM, las2-h Error 9, xfeat-lighterglue export_onnx), export_onnx coverage census
CLAIM opus-a3abd159 new kernel: fused residual add + LayerNorm with window gather/scatter (sr_norm `sr_addnorm*`; sam2 Hiera blocks, post-norm decoders) 2026-12-04
CLAIM opus-a3abd159 new kernel lib `pad_conv` (dpt_fused conv/GEMM/bilinear with replicate-padded outputs: MoGe ConvStack `_pad` copies removed) + moge kernels wiring 2026-12-04
CLAIM opus-a3abd159 rtmo neck (input_proj + CSPRep FPN/PAN) and head conv stacks on the fused cnn kernels via `optimize` (pose, kernels mode) 2026-12-04
CLAIM opus-a3abd159 rtmw-x-384 fp32-accumulate fused conv (pad_conv cfg 6/7 with bias + SiLU/hardswish epilogue, stride 2; replaces cuDNN conv + affine_act in _precise_conv) 2026-12-04
CLAIM opus-a3abd159 memfof fp32-accumulate convs + bias/residual/ReLU on pad_conv's precise fused conv (shared.precise_conv; replaces cuDNN conv + raft_flow.bias_res_relu_, gated off until pad_conv is published) 2026-12-04
CLAIM sonnet-trt TensorRT build causes + tooling: gimm-vfi-r / gmflow / memfof / raft-large / flowformer Myelin builds (builder-config variants only), sapiens2-normal export clamp fix, las2-h reproducer; scratch/ scripts -> tools/trt_debug 2026-12-04
CLAIM opus-a3abd159 rtmpose/dwpose/rtmw SimCC head 7x7 convs (out channels 17/26/106/133 zero-padded to x8, channels-last weights; the head-conv candidate of the coordinator list) 2026-12-04
CLAIM sonnet-trt 2026-12-04: gmflow/memfof TRT builder variants (unit trtq, gpulock-low)
CLAIM opus-a3abd159 rtmo neck/head portable fp16 convs: channels-last weights + odd output channels (1/4/17/vec) zero-padded to x8 via shared/padded_conv (cuDNN layout transforms) 2026-12-04
CLAIM sonnet-trt 2026-12-04: raft-large/flowformer/memflow/gmflow-scale2 TRT variants (trtq2, trtq3)
CLAIM opus-a3abd159 shared ops.conv_tc routing: gconv2 K%32==16 (48/80..) KxK convs to CUTLASS conv_fused above a work threshold (hrnet-w48*, *-t cspnext pose nets) 2026-12-04
CLAIM opus-a3abd159 flowseek-t: fp16 merge-head resize + BasicBlock residual add+ReLU in one pass (raft_flow.bias_res_relu_) (1080p 170 vs TRT 168 ms) 2026-12-05
CLAIM opus-a3abd159 gmflow/unimatch global matching: fused fp32 flash-style match+expectation kernel (new lib gmflow_match, gated) 2026-12-05
CLAIM opus-a3abd159 gimm-vfi kernels: decoder convblock on sr_conv/sr_ops (PReLU / residual epilogues fused, 1080p 1182 ms, no TRT row) 2026-12-05
CLAIM opus-a3abd159 gimm-vfi kernels: RAFT update loop on the RAFT kernels engine (moved to shared/raft_engine.py; cutlass_conv fused GRU epilogues, 2 x 20 steps 240 ms at 1080p) 2026-12-05
CLAIM opus-a3abd159 gimm-vfi kernels: RAFT fnet/cnet + latent encoders channels-last on cudnn_hacc (O43, done 5037f7617); next: gimm-vfi re-profile, decoder band halo / remaining full-size convs 2026-12-05
CLAIM opus-a3abd159 parseq / parseq-tiny decoder: lean AR step (precomputed position/token K/V tables, no mask/MHA overhead) + encoder/decoder residual add + LayerNorm on the published window_norm (the fused LN+residual candidate; no new binary needed) 2026-12-05
CLAIM opus-a3abd159 swin_v1 shared (birefnet/rmbg-2.0, ben2, inspyrenet): LayerNorm into windows + residual add inside norm2 on the published window_norm (no new binary) 2026-12-05
CLAIM opus-a3abd159 dfine/deim/rtdetrv4 (shared dfine net) + rtdetrv2: HGNetv2 Lab scale folded into conv weights, residual/CSP adds into conv epilogues, fp32 head GEMMs (published libs) 2026-12-05
CLAIM opus-a3abd159 inspyrenet context (PAA_e) + decoder (PAA_d): channels-last convs with fused bias / residual, 1x1 convs as one GEMM, no layout transposes (fused NHWC conv+add candidate) 2026-12-05
CLAIM opus-a3abd159 las2 FasterNet PartialConv3 / FasterNet blocks: no split copy / cat (strided-input / in-place channel-slice partial conv), profile-led las2 kernels work 2026-12-05
CLAIM opus ppocrv5/v6 continued (kernels: v5 recogniser + detector gap, like-for-like TRT pipeline row) 2026-12-05
CLAIM opus lineart / lineart-coarse / lineart-anime (edges kernels: profile-led, instance-norm/reflection-pad/copy overheads) 2026-12-05
CLAIM opus pidinet (edges kernels: fvm_conv network) 2026-12-05 done 1f421003f
CLAIM opus hed (edges kernels: profile-led) 2026-12-05 -- done ba69c2619 (8.14 -> 5.15 ms)
CLAIM opus isnet + u2net family (max pools on fvm_conv) 2026-12-05 -- done 2c01c5900, 6ed032998 (isnet 10.56 -> 9.90, u2netp 2.88 -> 2.58, u2net 4.96 -> 4.53 ms)
- CLAIM opus gfpgan-v1.4 kernels 2026-12-05 -- done 78ff3ba47, c145bd8ea (13.90 -> 11.42 ms, bit-exact)
- CLAIM opus waft-a1 kernels (DPT ResidualConvUnit / BasicBlock epilogue fusion) 2026-12-05 -- done b2f6055b1 (389.0 -> 364.7 ms, peak -21 %)
- CLAIM opus ema-vfi family kernels (channels-last cats / pixel shuffle / U-Net stack copies) 2026-12-05 -- done 2acbebd90 (small 48.60 -> 47.44 ms; cat layouts rejected)
- CLAIM opus rife-4.25 / 4.26 / 4.25-lite kernels (copy + elementwise overheads) 2026-12-05 -- done 259a4209a (1080p 19.56 -> 18.24, lite 15.87 -> 14.53)
CLAIM opus-kgap hrnet-w32 kernels (tile cfg for K<128 convs at bench batch) 2026-12-05 -- done, no code change (results/kgap_trt/hrnet)
CLAIM opus-kgap tapir/bootstapir kernels (copies, layout transforms, mixer reduce) 2026-12-05 -- DONE 9e0291307 (tapir 132.7->90.5, bootstapir 184.2->121.1 ms)
CLAIM opus-kgap cotracker3-offline kernels (compile gap 154 vs 135 ms) 2026-12-05 DONE (7675c6332, d082888fe)
CLAIM opus-kgap depthsplat-small-re10k kernels (compile gap 91.4 vs 82.2 ms) 2026-12-05 DONE (82.9 -> 65.1 ms, a59a52dd7)
CLAIM opus-kgap mvsplat-re10k kernels (fused window attention as in depthsplat 47140a05b) 2026-12-05 DONE (122.3 -> 96.5 ms, a59a52dd7)
CLAIM opus-kgap xfeat kernels (1080p? 768x1024 6.59 vs compile 5.65 / TRT 5.50 ms) 2026-12-05 -- skipped: keypoint_nms build id not downloadable (owner decision), FP32 by design
CLAIM opus-kgap vitpose-plus-small / vitpose-base kernels (TRT gap 5.99 vs 3.39 ms) 2026-12-05 DONE (decode 5.98 -> 5.52)
CLAIM opus-kgap segformer-b5-face-parsing / cfnet-sceneflow kernels (profile, TRT gap 9.53 vs 7.03 / 225 vs 171 ms) 2026-12-05 DONE (segformer 189afd3c1, cfnet 43728c050, 22d1483cb, 3c4656e78)
CLAIM opus-kgap mlsd kernels (compile gap 6.76 vs 5.19, TRT 3.09 ms) 2026-12-05 REJECTED (cv_resample -1 %, graph-key loss; owner decision: APPROVED graphs at larger sizes)
CLAIM opus-kgap recover-mn / recover family kernels (MobileNetV3 encoder: activation / SE / residual epilogues on fvm_conv; 1080p 28.1 vs TRT 21.2 ms) 2026-12-05 DONE (LOG 124, 22.7 ms)
CLAIM opus-kgap recover-rn / recover-cx kernels (ResNetFPN relu / residual epilogues; 1080p rn 35.9 vs TRT 28.9, cx 54.5 vs 47.5) 2026-12-05 DONE (LOG 125 rn 35.8 -> 30.8 ms a78fb0727; LOG 126 cx 54.4 -> 52.2 ms d99fe05aa)
CLAIM opus-kgap codeformer kernels (graph 22.0 vs TRT 16.3 ms at 512: profile-led, fuse blocks / transformer) 2026-12-05 DONE (LOG 127: 21.94 -> 17.97 ms, c558fd1ef 3df96429c; rest: GroupNorm passes need a conv-epilogue stats kernel)
- CLAIM 2026-12-05 kernel worker (opus, wt-v031-clean): realesrgan kernels upsampling (64-ch transposed conv as parity conv + sr_ops.deconv_gather) DONE (LOG 129)
- CLAIM 2026-12-05 kernel worker (opus, wt-v031-clean): loftr-indoor/outdoor kernels (85.9 ms at 768x1024 vs compile ~71; transformer still portable) DONE (LOG 131, 0eb826862: 61.2 ms)
- CLAIM 2026-12-05 kernel worker (opus, wt-v031-clean): compact realesr-general-x4v3 tail (last conv on sr_conv) + restoration output cast+clamp in one pass (all restoration models); span-x4 adds/copies DONE (LOG 132, 257fddcff: 12.73 ms; span-x4 9.19 ms)
- CLAIM 2026-12-05 kernel worker (opus, wt-v031-clean): sr_conv tile rule (cfg 4 for 33-64 out ch) DONE (LOG 133, 4ab62f591: span-x4 7.88 ms < TRT 8.28); span tail DONE (LOG 134, 5b5d4a5b1: span-x4 7.57 ms, 217.5 MiB)
- CLAIM 2026-12-05 kernel worker (opus, wt-v031-clean): SD2 family kernels (marigold-depth 186.7 vs TRT 171.8, lotus, marigold-normals, stablenormal; shared sd2 UNet/VAE, profile-led) DONE (LOG 135: band residual 189c34986, -0.4 ms; tuned plans rejected on accuracy)
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): volume nnU-Net kernels for nnfoundation-cnn (212 vs compile 170) and nninteractive (193 vs 162): fused residual epilogue in all families, normalise stats on GPU DONE (LOG 136, f6248d855: 167.9 / 164.0 ms)
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): omni-dc kernels (500.8 vs compile 410.9 ms at 994x1482, profile-led)
- DONE 2026-12-06 kernel worker: omni-dc (c621eaad7, LOG 137): kernels 500.8 -> 319.7 ms (compile 410.9), portable 558.4 -> 394.6 ms, peak 3779 -> 2640 MB
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): nnfoundation-vit kernels (1532 vs compile 1440 ms at 192^3)
- DONE 2026-12-06 kernel worker: nnfoundation-vit attention on flash_hacc (475500809, LOG 138): 1532.3 -> 1134.3 ms, peak unchanged; next: its LayerNorm / copy / elementwise tail (~290 ms)
- DONE 2026-12-06 kernel worker: nnfoundation-vit fp16 LayerNorm (0564d971a) + vit_gemm SwiGLU (ee838df13), LOG 139: 1134.3 -> 1010.6 ms, peak 1481 -> 1418 MB, bit-identical
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): nnfoundation-vit fp32 residual add + LayerNorm -> fp16 in one pass (new vol_norm kernel, local-only build id)
- DONE 2026-12-06 kernel worker: nnfoundation-vit residual add + LayerNorm (aa4d8f8ef, LOG 140): 1010.6 -> 938.7 ms, peak 1418 MB unchanged; vol_norm b91bfc94b895 local-only; attention now 67 % of the call
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): totalsegmentator-total (1.5 mm) kernels vs compile gap (profile-led)
- DONE 2026-12-06 kernel worker (opus, wt-v031-clean): totalseg step 1, decoder transposed convs as 1x1 conv + scatter (75c067829, LOG 141): kernels 1429 -> 1340 ms (compile 1503, TRT 1582), nninteractive 164 -> 156; claim stays open for the remaining totalseg profile
- DONE 2026-12-06 kernel worker (opus, wt-v031-clean): totalseg step 2, seg head fused into the window accumulation (1e3ba8217, LOG 142): kernels 1340 -> 1280 ms, labels identical; claim stays open for the remaining totalseg profile
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): totalseg step 3, nnU-Net 3x3x3 convs on cudnn_hacc (fp16 accumulation, tuned plans with depth-slab tuning)
- DONE 2026-12-06 kernel worker (opus, wt-v031-clean): totalseg step 3, 3x3x3 convs on cudnn_hacc (a14620305, LOG 143): totalseg-total 1280 -> 977 ms, nninteractive 156 -> 116, peak unchanged; nnfoundation-cnn excluded; totalseg claim closed
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): isnet + u2net family RSU residual adds into the CUTLASS conv epilogue (act 3, published cutlass_conv; no new binary)
- DONE 2026-12-06 kernel worker (opus, wt-v031-clean): isnet / u2net RSU residual adds in the CUTLASS epilogue + narrow CUTLASS (4f4577a3b, LOG 144): isnet 9.92 -> 8.91 ms, u2net 4.53 -> 4.42, u2netp 2.57 -> 2.49; peak unchanged
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): flowformer-small kernels (326 vs compile 250 ms at 375x1242, profile-led)
- DONE 2026-12-06 kernel worker (opus, wt-v031-clean): flowformer-small: no gap (kernels now 138.4 ms at 375x1242, stale row 326; compile row 250 from 2026-11-11), nothing changed
- CLAIM 2026-12-06 kernel worker (opus, wt-v031-clean): dedode-v2-b + siglip2 text towers re-profile (stale rows 189 vs compile 164 / 7.1 vs 5.3 ms)
DONE dedode-v2-b/g (+loma) 2026-12-06: fuse_narrow 32 159.41 -> 150.40 ms (06d5e7ca7); fused depthwise 5x5 kernel left as new-binary candidate
CLAIM siglip2 text towers (siglip2-*-text) 2026-12-06
DONE siglip2 text towers 2026-12-06: no gap (l16 3.78 vs compile 5.31, b16 1.87 vs 3.23)
CLAIM stale CUDA-graph pins (segformer-b2-clothes/b5, parseq, vitmatte, inspyrenet-fast, mobile-sam) + pin-vs-card test 2026-12-06 (opus kgap worker)
DONE stale CUDA-graph pins 2026-12-06 (f18e1e0f3 + build-id test)
CLAIM rf-detr-keypoint-preview CUDA-graph admission 1080x1920 (+ rf-detr graph sweep) 2026-12-06 (opus kgap worker)
DONE rf-detr-keypoint-preview graph pin 2026-12-06 (df9e59803: 16.68 -> 8.29 ms); graph sweep of teed/lineart/hed/isnet/span/pidinet: no gain
CLAIM rtmpose-m / rtmpose-m-halpe26 CUDA-graph admission 1080x1920 (15 boxes) 2026-12-06 (opus kgap worker)
DONE rtmpose-m / rtmpose-m-halpe26 graph pins 2026-12-06 (LOG 149); other top-down pose refs < 1.07x
CLAIM CUDA-graph pins segformer-b0/b5-ade20k, segnext-mscan-t, efficientvit-sam-l0/l1/l2, hrnet-w32 2026-12-06 (opus kgap worker)
DONE graph pins segformer-b0/b5-ade20k, segnext-mscan-t, efficientvit-sam-l0/l1/l2, hrnet-w32 2026-12-06 (LOG 150)
CLAIM any2full-s 994x1482 + big-lama 512x512 CUDA-graph admission 2026-12-06 (opus kgap worker)
DONE any2full-s 994x1482 + big-lama 512x512 graph pins (guided ImageGuide route) 5d2ca843f 2026-12-06
CLAIM fast-acvnet-plus kernels (45.2 vs compile 42.0 ms at 994x1482, profile-led) 2026-12-06 (opus kgap worker)
DONE fast-acvnet-plus kernels: correlation volume bmm, 45.5 -> 38.5 ms (compile 42.0), commit 1813d7f39 2026-12-06 (opus kgap worker)
CLAIM gwcnet/psmnet/cas-gwcnet cost volume (per-disparity loop -> batched; profile-led) 2026-12-06 (opus kgap worker)
DONE gwcnet cost volume via published cfnet_volume: gwcnet-gc 544x960 67.3 -> 61.0 ms, commit 74bfe08ff 2026-12-06 (opus kgap worker)
DONE psmnet/gwcnet/cas-gwcnet test tail: new gated-off stereo_regress binary (gates on: psmnet 66.9 -> 56.7, gwcnet-gc 60.9 -> 50.5 ms), commit 06a358d17 2026-12-06 (opus kgap worker)
CLAIM psmnet kernels dgrad fp32-output convs (13.7 ms at 544x960, profile-led) 2026-12-06 (opus kgap worker)
DONE psmnet kernels deconvs on cudnn_hacc: 544x960 67.0 -> 58.9 ms, commit 4bc630d75 2026-12-06 (opus kgap worker)
CLAIM cas-gwcnet kernels (cascade volume: new gated cascade_volume binary) 2026-12-06 (opus kgap worker)
DONE cas-gwcnet kernels (cascade volume: gated cascade_volume binary, 08904b5ce; gc 544x960 69.0 -> 62.4 ms with the gate on) 2026-12-06 (opus kgap worker)
CLAIM cotracker3 kernels (correlation window gather: new gated cotracker_window binary) 2026-12-06 (opus kgap worker)
DONE cotracker3 kernels 2026-12-06: cotracker_window gather8 (0728c6a2d) + fused correlate (37b5c2d98), both gated off; offline 147.90 -> 106.27 ms, online 169.36 -> 121.75 ms (opus kgap worker)
CLAIM segformer-b2-clothes 512x512 CUDA-graph pin (7.44 eager vs 2.81 forced graph; compile 4.38) 2026-12-06 (opus kgap worker)
DONE segformer-b2-clothes 512x512 graph pin 2026-12-06 (LOG 160, 3006512e5)
CLAIM waft-stereo (narrow CUTLASS fused convs, affine_act8) 2026-12-06
DONE waft-stereo + waft-a1 narrow fused convs 2026-12-06 (5d6376dbd)
DONE waft-stereo Mlp fc1 GELU in the CUTLASS epilogue 2026-12-06 (a23912122, 45a1046c1; 994x1482 197.2 -> 195.6 ms)
CLAIM mobile-sam 1024 kernels GPU time (encoder TinyViT / decoder passes) 2026-12-06 (opus kgap worker)
DONE kernels-gap mobile-sam 2026-12-06 (fused norms rejected; aligned SDPA bias kept for tinyvit 7d05265a4)
CLAIM opus-kgap2 ppocr owed items (fp16 NaN/inf re-audit at current HEAD, consolidated TRT-gap write-up) 2026-12-06
DONE opus-kgap2 ppocr owed items 2026-12-06 (LOG 165, 166; locotrack ALiBi rejected LOG 167)
CLAIM opus-kgap2 gem-x-body kernels (SOMA body model: float64 batched SVD / magma GEMMs; backbone GEMM share) 2026-12-06
DONE opus-kgap2 gem-x-body soma_fit 2026-12-06 (LOG 168; gated off, FAST_FIT)
CLAIM opus-kgap2 gem-x-body head fold + SOMA body GEMMs 2026-12-06
DONE opus-kgap2 gem-x-body head fold + SOMA body GEMMs 2026-12-06 (LOG 169, 170)
CLAIM opus-kgap2 sam-3d-body MHR correctives sparse blocks + decoder grid_sample / pass-4 reuse 2026-12-06
DONE opus-kgap2 sam-3d-body MHR correctives blocks + decoder keypoint samples 2026-12-06 (LOG 171-173; ln_pe_2 cache / pass-4 reuse not done, see sam3d_dec/README.md)
CLAIM opus-kgap2 sam3 1024 kernels (DETR rpb bias dtype, pixel decoder fp16-acc convs) 2026-12-06
DONE opus-kgap2 sam3 1024 kernels rpb + pixel decoder convs 2026-12-06 (LOG 174, 175; hdim-32 flash for the DETR encoder open, see sam3_gemm/README.md)
CLAIM opus-kgap2 torch_ln: gated fp16 LayerNorm bit-equal to F.layer_norm (sam3 FastEncoder + general) 2026-12-06
DONE opus-kgap2 torch_ln gated fp16 LayerNorm 2026-12-06 (LOG 176; sam3 -1.6 ms bit-equal once published)
CLAIM opus-kgap2 torch_ln general: every kernels-mode fp16 nn.LayerNorm via the card lib list (gated off until published) 2026-12-06
DONE opus-kgap2 torch_ln general gate 2026-12-06 (LOG 177; card lib list, 7 families -0.7..-1.9 % bit-equal once published)
CLAIM opus-kgap2 sam3 DETR encoder hdim-32 fp16-acc flash (new gated flash32 binary) 2026-12-06
DONE opus-kgap2 sam3 DETR encoder flash32 2026-12-06 (LOG 178; sam3 1024 -1.3 % once published, golden unchanged)
CLAIM opus-kgap2 rtdetr runner (rtdetrv2 / dfine / deim / rtdetrv4): postprocess query selection inside the CUDA graph (bit-identical) 2026-12-06
DONE opus-kgap2 rtdetr runner postprocess-in-graph 2026-12-06 (LOG 179; rejected: no gain, also dense ReLU fvm slower)
CLAIM opus-kgap2 dfine/deim/rtdetrv4 (+rtdetrv2) encoder: concat-free RepNcspElan4 / FPN (conv_fused_into slices, CspRep conv1+conv2 one GEMM), bit-exact 2026-12-06
DONE opus-kgap2 rtdetr encoders concat-free 2026-12-06 (LOG 180; dfine/deim/rtdetrv4 -2 to -3.8 %, rtdetrv2 -1.1 to -1.9 %, bit-exact)
CLAIM opus-kgap2 dfine-n / deim-n: 21-channel ELAN branches zero-padded to 24 (kernels) 2026-12-06
DONE opus-kgap2 dfine-n / deim-n channel padding 2026-12-06 (LOG 181; -6 %)
DONE opus-kgap2 uint8 input one-launch float conversion 2026-12-06 (LOG 182; -0.7 %, bit-equal)
CLAIM opus-kgap2 dfine-n / deim-n HGNetv2 backbone (cat, Lab, dwconv) 2026-12-06
DONE opus-kgap2 dfine-n / deim-n HGNetv2 backbone dw_conv 2026-12-06 (LOG 183; -4 to -6 % gated off, bit-equal; card enable needs graph re-approval)
CLAIM opus-kgap2 u2net family pre/post resizes: PyTorch-exact bilinear / antialias kernels (new lib torch_resize, gated off) 2026-12-06
DONE opus-kgap2 u2net family pre/post resizes torch_resize 2026-12-06 (LOG 184; u2netp -7.2 %, u2net -4.0 % gated off, bit-equal; card enable needs graph re-approval; isnet open)
CLAIM opus-kgap2 isnet pre/post on torch_resize 2026-12-06
DONE opus-kgap2 isnet pre/post on torch_resize 2026-12-06 (LOG 185; isnet -2.5 / -3.0 %, peak -18 MiB gated off, bit-equal; row-strided bl also u2net post -6 us; card enable needs graph re-approval)
CLAIM opus-kgap2 classification preprocessing (resize_crop + scale) on torch_resize 2026-12-06
DONE opus-kgap2 classification preprocessing on torch_resize 2026-12-06 (LOG 186; 1080p resnet18 -7 %, tiny_vit -17 %, convnext_tiny -19 % gated off, logits bit-equal; card enable needs graph re-pin)
CLAIM opus-kgap2 RT-DETR family input (uint8 + one-launch Pillow prepare on torch_resize) 2026-12-06
DONE opus-kgap2 RT-DETR family input (torch_resize pil_cl + uint8 input, gated off; LOG 187) 2026-12-06
CLAIM opus-kgap2 DETR / R-CNN input epilogues on torch_resize pil_cl 2026-12-06
DONE opus-kgap2 DETR / R-CNN input epilogues on torch_resize pil_cl (LOG 188; detr-r50 -2.7 %, rcnn -0.6..-1.3 %, peak -44..-62 MiB, gated off, bit-equal) 2026-12-06
CLAIM opus-kgap2 GroupNorm+SiLU apply / stats speedup (new gated lib norm_act; codeformer, sd2 VAEs) 2026-12-06
DONE opus-kgap2 GroupNorm+SiLU apply on new gated lib norm_act (LOG 189; codeformer -3.8 %, waft-stereo-s -1.4 %, bit-equal; affine_silu_cl dropped, no sd2 gain) 2026-12-06
CLAIM opus-kgap2 u2net/isnet resize+cat per-pixel pack kernel (new gated lib resize_cat_px; pinned resize_cat untouched) 2026-12-06
DONE opus-kgap2 resize_cat_px u2net/isnet resize+cat (LOG 190; u2net -6.4 %, u2netp -7.0 %, isnet -6.5 %, bit-equal, gated off) 2026-12-06
CLAIM opus-kgap2 D-FINE/DEIM/RT-DETRv4 HGNetv2 dense ReLU convs on fvm_conv by shape rule (K>=48, C*taps>=384) 2026-12-06
DONE opus-kgap2 D-FINE/DEIM/RT-DETRv4 dense ReLU convs on fvm_conv by shape rule (LOG 191; x -10.8 %, l -5 %, m -2 %, mAP within noise, goldens pass) 2026-12-06
CLAIM opus-kgap2 cnn_kernels dilated convs on the pinned seg_conv CUTLASS kernel (dilation + affine/ReLU/residual epilogue), gated by card listing seg_conv (isnet/u2net/psmnet/gwcnet/cas-gwcnet...) 2026-12-06
DONE opus-kgap2 cnn_kernels dilated convs on seg_conv, gated (LOG 192; isnet -3.6 %, u2net -3.2 %, psmnet/gwcnet/cas-gwcnet -2.2 %, mlsd -2.3 %; aanet/uvdoc not wired; goldens pass) 2026-12-06
CLAIM opus-kgap2 aanet StereoDRNet refinement BasicBlocks (conv+BN+LeakyReLU0.2 (+residual)) on the published hitnet_conv (dilation, leaky epilogue), gated by card listing hitnet_conv 2026-12-06
DONE opus-kgap2 aanet StereoDRNet blocks on hitnet_conv, gated (-22 %), + hitnet_conv dilated tile rule live (bit-equal; hitnet-middlebury -7.5 %) (LOG 193) 2026-12-06
CLAIM opus-kgap2 rife IFBlock convs (conv + bias (+ residual) + LeakyReLU 0.2) on the published hitnet_conv, gated by card listing hitnet_conv 2026-12-06
DONE opus-kgap2 rife IFBlock convs on hitnet_conv (gated, LOG 195) 2026-12-06
CLAIM opus-kgap2 flowseek-t BasicBlock + merge_head conv + bias + ReLU on fvm_conv (gated by the card) 2026-12-06
DONE opus-kgap2 flowseek-t BasicBlock + merge_head convs on fvm_conv (gated, LOG 196) 2026-12-06
CLAIM opus-kgap2 flowseek-t BasicBlock tail relu(res + relu(conv)) on cutlass_conv act 3 (cnn_kernels.conv_fused batched, gated) 2026-12-06
DONE opus-kgap2 flowseek-t BasicBlock tail on cutlass_conv act 3 + batched cnn_kernels.conv_fused (gated, LOG 197) 2026-12-06
CLAIM opus-kgap2 flowseek-t DAv2 ViT-S on FastViT (fastbb flash attention, fp16-accumulate GEMMs) / SDPA in kernels mode 2026-12-06
DONE opus-kgap2 flowseek-t DAv2 ViT-S SDPA (both modes) + FastViT gated on fastbb (LOG 198) 2026-12-06
CLAIM opus-kgap2 flowseek-t kernels: fp16 motion features (no fp32 768-channel cat + cast per refine block); then dwconv7_ln for 768 channels 2026-12-06
DONE opus-kgap2 flowseek-t kernels: fp16 refine-block input buffer (LOG 199) 2026-12-06
CLAIM opus-kgap2 flowseek-t kernels: dwconv7 + LayerNorm for 768 channels (raft_flow dwconv7_ln_768, gated) 2026-12-06
DONE opus-kgap2 flowseek-t kernels: dwconv7 + LayerNorm for 768 channels, landed in dw_conv (dw7_ln_c768, gated), not raft_flow (LOG 200) 2026-12-07
CLAIM opus-kgap2 hrnet small-channel 3x3 residual convs (halo-tile direct conv, N=32 MMA tiles, gated new binary) 2026-12-07
DONE opus-kgap2 hrnet small-channel 3x3 convs: halo_conv (gated, C = K = 32 / 48, bits of conv_fused / gconv2), -8..-14 % (LOG 201) 2026-12-07
CLAIM opus-kgap2 halo_conv scan of the fx-optimized families (LOG 202) 2026-12-07
DONE opus-kgap2 halo_conv scan: 1-4 nodes per family, at most -1.4 % and mixed (rtmw-m +1.7 %), no gate outside HRNet (LOG 202) 2026-12-07
CLAIM opus-kgap2 waft-stereo resconv residual adds + batch-2 encoder convs (LOG 203) 2026-12-07
DONE opus-kgap2 waft-stereo 48-channel 3x3 convs on halo_conv (fp32 bias, residual, batch 2): -s -9.0 %, -b -4.9 %, goldens in bound (LOG 203) 2026-12-07
CLAIM opus-kgap2 waft-stereo IN + SiLU fused into the halo_conv prologue (LOG 204) 2026-12-07
DONE opus-kgap2 waft-stereo IN + SiLU in the halo_conv prologue (bits of group_silu + conv3): -s -3.9 %, -b -2.1 %, bit-equal to LOG 203 (LOG 204) 2026-12-07
CLAIM opus-kgap2 swin_v1 window attention (ben2, birefnet, rmbg-2.0, inspyrenet): fused bias + shift-mask kernel as a new gated library swin_attn (LOG 205) 2026-12-07
DONE opus-kgap2 swin_v1 window attention on the gated swin_attn library: ben2 -9.4 %, birefnet/rmbg-2.0 -12.9 %, inspyrenet -12.3 %, goldens in bound (LOG 205) 2026-12-07
CLAIM opus-kgap2 ben2 decoder single-head d=128 cross-attention: fp16-accumulate PV flash kernel as a new gated library (LOG 206) 2026-12-07
DONE opus-kgap2 ben2 decoder d=128 cross-attention on the gated attn128 library (fp32 scores, fp16-accumulate PV): ben2 -5.0 % (58.689 ms, TRT 58.2), golden in bound (LOG 206) 2026-12-07
CLAIM opus-kgap2 vitpose kernels: attention on flash_hacc, head deconvs on cudnn_hacc, patch embedding as a GEMM (gated on the card's libs) (LOG 207) 2026-12-07
DONE opus-kgap2 vitpose kernels: patch conv on 4 channels-last channels (live, -0.1 to -1.3 %); flash_hacc attention + cudnn_hacc deconvs gated (vitpose-base -10.2 %, 10.148 ms, TRT 8.88), goldens in bound (LOG 207) 2026-12-07
CLAIM opus-kgap2 patch-embedding convs (C = 3, kernel = stride) on 4 channels-last channels: shared PatchConv4 for FastViT (DINOv2 families) + vitpose, then the timm ViT path (LOG 208) 2026-12-07
DONE opus-kgap2 patch-embedding convs on 4 channels-last channels for every ViT family: rejected (noise only: foundationstereo -0.13 %, vggt +0.09 %; main DINOv2 paths already use a patch GEMM), sources reverted (LOG 208) 2026-12-07
CLAIM opus-kgap2 ConvNeXt 7x7 dwconv + LayerNorm in one dw_conv launch for all widths (timm ConvNeXt kernels blocks, gated on dw_conv) (LOG 209) 2026-12-07
DONE opus-kgap2 ConvNeXt 7x7 dwconv + LayerNorm in one dw_conv launch for all widths: wd-tagger -17.0 %, convnextv2 -16.5 %, convnext V1 -4.6..-8.4 %, memory unchanged, gated on dw_conv (LOG 209) 2026-12-07
CLAIM opus-kgap2 DINOv3 ConvNeXt dwconv + LayerNorm via dw7_layer_norm (gated on dw_conv) (LOG 210) 2026-12-07
DONE opus-kgap2 DINOv3 ConvNeXt dwconv + LayerNorm via dw7_layer_norm: -3.4..-6.3 %, goldens in bound; memfof rejected (2048 wide, no kernel), reverted (LOG 210) 2026-12-07
CLAIM opus-kgap2 rtmw-x-384 kernels: depthwise convs on dw_conv (same bits) + pad_conv precise convs gated on the card's libs (rtmpose + memfof gates from constants to card libs) (LOG 211) 2026-12-07
DONE opus-kgap2 rtmw-x-384 dw_conv + pad_conv card-libs gates: -1.6 % (bit-equal) / -3.8 % / -5.4 % both, goldens rtmw pass; memfof pad_conv gate same as before (spring fails, known) (LOG 211) 2026-12-07
CLAIM opus-kgap2 HRNet fuse-layer add / upsample-add chains + ReLU in one halo_conv launch (gated, same bits) (LOG 212) 2026-12-07
DONE opus-kgap2 HRNet fuse-layer sums in one halo_conv up_add launch: w32-384 -5.2 %, w48-384 -4.7 %, bit-equal, goldens pass (LOG 212) 2026-12-07
CLAIM opus-kgap2 video-depth-anything kernels: dpt_fused encoder epilogues + DPT head on FusedHead pieces (motion modules between) (LOG 213) 2026-12-07
DONE opus-kgap2 video-depth-anything dpt_fused head + encoder epilogues: clip 351.1 -> 220.8 ms (-37 %), peak -335 MiB, image -17 %, goldens pass + recorded (LOG 213) 2026-12-07
CLAIM opus-kgap2 video-depth-anything motion modules (temporal attention / FF / LN glue) on kernels (LOG 214) 2026-12-07
DONE opus-kgap2 video-depth-anything motion modules on gated frame_attn: clip -21.5 %, image -52 %, peak -81/-191 MiB, TUM unchanged, goldens pass (LOG 214) 2026-12-07
CLAIM opus-kgap2 VDA frame_attn follow-up: fa_ln sub-warp rows, geglu index math, FF chunk size for L2 2026-12-07
DONE opus-kgap2 VDA frame_attn follow-up: fa_ln sub-warp rows + L2-sized FF chunks: clip -2.3 %, image -10 %, peak unchanged, goldens pass (LOG 215) 2026-12-07
CLAIM opus-kgap2 recover-cx 7x7 dwconv+LN on gated dw_conv.dw7_layer_norm 2026-12-07
DONE opus-kgap2 recover dw7x7+LN on gated dw_conv: cx 1080p -7.4 % (48.16 vs TRT 47.5), rn -3.1 %, mn -4.1 %, peaks unchanged, goldens pass (LOG 216) 2026-12-07
CLAIM opus-kgap2 oneformer semantic post-processing: two-step bilinear + sigmoid straight into the row strips (new gated lib mask_up) 2026-12-07
DONE opus-kgap2 oneformer mask_up (gated): 1080p 91.3 -> 80.2 ms, peak 1189 -> 594 MiB, labels bit-identical (LOG 217) 2026-12-07
CLAIM opus-kgap2 oneformer query-transformer cross-attention in fp16 2026-12-07
DONE opus-kgap2 oneformer fp16 cross-attention: 1080p 80.1 -> 71.7 ms (-10.5 %), peak unchanged, labels identical, golden errors lower (LOG 218) 2026-12-07
CLAIM opus-kgap2 oneformer decoder masked cross-attention through SDPA 2026-12-07
DONE opus-kgap2 oneformer decoder masked attention SDPA: 1080p 71.8 -> 64.1 ms (-10.7 %), peak 592 -> 429 MiB, labels identical (LOG 219) 2026-12-07
CLAIM opus-kgap2 mask2former decoder masked cross-attention through SDPA 2026-12-07
DONE opus-kgap2 mask2former masked attention SDPA: 1080p 53.0 -> 52.25 ms, 480p -2.3 %, labels identical, golden errors lower (LOG 220) 2026-12-07
CLAIM opus-kgap2 aligned class probabilities (seginfer.class_probs, oneformer/mask2former/eomt) 2026-12-07
DONE opus-kgap2 aligned class probabilities LOG 221 2026-12-07
CLAIM opus-kgap2 oneformer post-processing row chunk (L2) 2026-12-07
CLAIM opus-kgap2 fused mask activation + class GEMM + argmax (mask_up.classify, gated) 2026-12-07
DONE opus-kgap2 oneformer post-processing row chunk (L2): rejected, LOG 223 2026-12-07
DONE opus-kgap2 fused mask activation + class GEMM + argmax (mask_up.classify, gated): LOG 222 2026-12-07
CLAIM opus-kgap2 maskformer Swin layers on vit_gemm epilogues + gated swin_attn (oneformer/mask2former) 2026-12-07
DONE opus-kgap2 maskformer Swin layers on vit_gemm epilogues + gated swin_attn: LOG 224, cuBLASLt rejected LOG 225 2026-12-07
CLAIM opus-kgap2 maskformer decoder attention masks from resized features (oneformer/mask2former) 2026-12-07
DONE opus-kgap2 maskformer decoder attention masks from resized features: LOG 226 2026-12-07
CLAIM opus-kgap2 oneformer query-transformer fp16 memory + pixel-decoder fc1 relu epilogue 2026-12-07
DONE opus-kgap2 oneformer query-transformer fp16 memory + pixel-decoder fc1 relu epilogue: LOG 227 2026-12-07
CLAIM opus-kgap2 maskformer FPN channels_last GroupNorm (no NCHW ping-pong) 2026-12-07
DONE opus-kgap2 maskformer FPN channels_last GroupNorm: LOG 228 2026-12-07
CLAIM opus-kgap2 maskformer SwinBackbone copy-free channels-last stage outputs 2026-12-07
DONE opus-kgap2 maskformer SwinBackbone copy-free channels-last stage outputs 2026-12-07 (LOG 229)
CLAIM opus-kgap2 oneformer/mask2former card-path mask post-processing (channels-last resizes / chunking, plain PyTorch) 2026-12-07
DONE opus-kgap2 oneformer/mask2former card-path mask post-processing variants: rejected, LOG 230 2026-12-07
CLAIM opus-kgap2 maskformer masked cross-attention split-KV (key chunks batched, LSE merge) 2026-12-07
DONE opus-kgap2 maskformer masked cross-attention split-KV: rejected, LOG 231 2026-12-07
DONE opus-kgap2 retinaface-mobilenet0.25 1080p gap analysis: no change, LOG 232 2026-12-07
CLAIM opus-kgap2 rfdetr-seg xl/2xl graph pins + GPU gap profile 2026-12-07
DONE opus-kgap2 rfdetr-seg xl/2xl graph pins + GPU gap profile: seg-xl pinned (LOG 233), census det_gap/stack.log 2026-12-07
CLAIM opus-kgap2 rf-detr layout copies (deform value view, channels-last projector) 2026-12-07
DONE opus-kgap2 rf-detr layout copies: shipped, LOG 234 2026-12-07
CLAIM opus-kgap2 cross-family census of cuDNN layout transposes (nchwToNhwc / nhwcToNchw) + copies in kernels mode 2026-12-07
CLAIM opus-kgap2 tapir/bootstapir channels-last cost-volume convs 2026-12-07
DONE opus-kgap2 tapir/bootstapir channels-last cost-volume convs: shipped, LOG 235 2026-12-07
CLAIM opus-kgap2 megaflow refine: channels-last flow into the update block (block-input copies) 2026-12-07
DONE opus-kgap2 megaflow refine channels-last flow: shipped, LOG 236 2026-12-07
CLAIM opus-kgap2 megaflow head pixel_unshuffle copies (fuse prefix layout) 2026-12-07
DONE opus-kgap2 megaflow head pixel_unshuffle: shipped, LOG 237 2026-12-07
CLAIM opus-kgap2 vitmatte windowed attention route (direct_pack / attention_rp for windows) 2026-12-07
DONE opus-kgap2 vitmatte windowed attention route: shipped (attention_rp for windowed blocks >= 2048 rows), LOG 238 2026-12-07
CLAIM opus-kgap2 sam image encoder attention on flash_hacc.attention_rp (screen) 2026-12-07
CLAIM opus-kgap2 cellpose-sam attention on attend_rp screen 2026-12-07
CLAIM opus-kgap2 tapir mixer LN cast+repeat in one copy 2026-12-07
DONE opus-kgap2 sam image encoder attention_rp: shipped, LOG 239 2026-12-07
DONE opus-kgap2 cellpose-sam attend_rp: shipped, LOG 240 2026-12-07
DONE opus-kgap2 tapir mixer LN cast+repeat: rejected, LOG 242 2026-12-07
DONE opus-kgap2 depthsplat/mvsplat UniMatch fastbb instance norms: shipped, LOG 241 2026-12-07
DONE opus-kgap2 depthsplat/mvsplat ldm_unet GN+SiLU on group_silu: shipped, LOG 244 2026-12-07
