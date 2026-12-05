# Claims (one line per model/family before optimizing; skip what the other agent claimed)

CLAIM opus-a3abd159 ppocrv5/ppocrv6 (TRT-gap analysis + fixes, ocr pipeline) 2026-12-04
CLAIM sonnet romav1,vitmatte-s (C%8 pad scan, other families) 2026-12-04
CLAIM opus-a3abd159 sam-3d-body, cellpose-sam, faster/mask-rcnn, uvdoc (TRT-gap analysis: pipeline vs kernel gap) 2026-12-04
CLAIM opus-a3abd159 memfof, metric3d-vit-large, rt-monster-plusplus (TRT-gap profile + kernel fixes) 2026-12-04
CLAIM opus-a3abd159 detr/rcnn/rtdetrv2 input step + ResNet stem pool (detection, kernels) 2026-12-04
CLAIM opus-a3abd159 swin2sr, hat (swin_sr shared: TRT/compile-gap profile + kernel fixes) 2026-12-04
CLAIM opus-a3abd159 fvm_conv tile rule (shared conv_ops, bit-exact) + rtdetr/dfine SiLU epilogue 2026-12-04
CLAIM opus-a3abd159 new kernel: fused residual add + LayerNorm with window gather/scatter (sr_norm `sr_addnorm*`; sam2 Hiera blocks, post-norm decoders) 2026-12-04
CLAIM opus-a3abd159 new kernel lib `pad_conv` (dpt_fused conv/GEMM/bilinear with replicate-padded outputs: MoGe ConvStack `_pad` copies removed) + moge kernels wiring 2026-12-04
CLAIM opus-a3abd159 rtmo neck (input_proj + CSPRep FPN/PAN) and head conv stacks on the fused cnn kernels via `optimize` (pose, kernels mode) 2026-12-04
CLAIM opus-a3abd159 rtmw-x-384 fp32-accumulate fused conv (pad_conv cfg 6/7 with bias + SiLU/hardswish epilogue, stride 2; replaces cuDNN conv + affine_act in _precise_conv) 2026-12-04
CLAIM opus-a3abd159 memfof fp32-accumulate convs + bias/residual/ReLU on pad_conv's precise fused conv (shared.precise_conv; replaces cuDNN conv + raft_flow.bias_res_relu_, gated off until pad_conv is published) 2026-12-04
CLAIM opus-a3abd159 rtmpose/dwpose/rtmw SimCC head 7x7 convs (out channels 17/26/106/133 zero-padded to x8, channels-last weights; the head-conv candidate of the coordinator list) 2026-12-04
CLAIM opus-a3abd159 rtmo neck/head portable fp16 convs: channels-last weights + odd output channels (1/4/17/vec) zero-padded to x8 via shared/padded_conv (cuDNN layout transforms) 2026-12-04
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
