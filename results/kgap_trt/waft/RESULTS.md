# flow: waft-a1 kernels (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode, torch 2.14.1+cu130)

Code commit b2f6055b1 on dev/v0.4.1. Site rows at 1080x1920: TRT 343 ms, compile 610 ms.

## Profile (bprof.py waft-a1 kernels 1080 1920; before: 389 ms)

flash64_r2_hh 156 ms (already tuned), cudnn_hacc convs + separate `affine_act8` epilogues (convs below 128 output
channels cannot take the CUTLASS fused epilogue), clamp/relu and add kernels of the DPT ResidualConvUnits and the
feature encoder's BasicBlocks (BatchNorm unfolded), cuDNN padding of the stem's 3 + 384 = 387-channel input
(3.2 ms per conv), concatenated stem input held next to the features (mempeak.py: peak inside `fnet`).

## Changes (b2f6055b1)

1. DPT fusion ResidualConvUnits (no BN, ReLU): inner ReLU and residual in the conv epilogues (override in the waft
   kernels path; shared depth_anything_v2 must not import cnn_kernels, test_policy).
2. Feature encoder BasicBlocks: BatchNorm folded, ReLU + shortcut in the conv epilogues; the up-convolutions add
   their skip in the epilogue (`_features`), coarse levels freed after use.
3. The stem's input is written into zero output channels of the Depth Anything head (output_conv1 32 -> 40 channels,
   stem convs padded to a multiple of 8): no cuDNN padding, no concatenated copy; stem input freed after the stem.

## A/B (ab.py: bench_inputs, first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5)

Command: `D=$PWD/results/kgap_trt/waft PY=results/kgap_trt/waft/ab.py TAG=<tag> bash results/kgap_trt/lineart/ab.sh waft-a1 1080 1920`
(before = git archive HEAD, after = working tree). Resident 181 MiB both sides.

| step | before ms | after ms | peak over resident MiB | first call s | flow diff max / mean |
|---|---|---|---|---|---|
| w1: change 1 only | 388.57 | 387.22 | 1254.6 -> 1254.6 | 0.480 -> 0.484 | 0.023 / 0.0032 |
| w2, w3: intermediate (40-channel buffer before the early frees; superseded) | 388.99 / 388.77 | 377.00 / 373.08 | 1254.6 -> 1297.5 / 1314.6 | | 0.027 / 0.0032 |
| w4: changes 1-3 (committed) | 389.02 | **364.66** | 1254.6 -> **989.7** | 0.481 -> 0.458 | 0.025 / 0.0034 |

Total 389.0 -> 364.7 ms (-6.3 %; TRT 343), peak over resident -21 %. Flow diffs are fp16 accumulation-order noise
(flow in pixels). GPU goldens -k waft (waft-a1, -kitti, -sintel, waft-stereo-b/-s; portable + kernels): 10 passed,
kernel list unchanged (no re-record). tests/test_flow_waft.py + policy/contract/docs/testuser/review tests: all pass
except pre-existing failures unrelated to waft (test_contract mlx contract resolution x2,
test_testuser_fixes_1::test_flipped_sam_box_raises).

## Rejected (A/B on top of b2f6055b1; w5, w6 bit-exact)

- w5: refine ViT forward override, output resize through `dpt_fused` bilinear + interpolated pos-embed cached per
  size: 364.11 -> 362.31 ms (-0.5 %), peak 989.7 -> 996.7 MiB (cache grows per input size).
- w6: resize only: 364.08 -> 363.28 ms (-0.2 %), peak unchanged. Not worth a duplicated forward.
- w7-w9: `cnn_kernels.fuse_narrow(net)` (64-127 output-channel convs on the CUTLASS fused kernel; batch-1 convs only,
  i.e. the refinement loop): 1080x1920 364.03 -> 358.47 ms (-1.5 %; min 8 channels: 358.97), but 436x1024
  54.77 -> 54.99 and 540x960 62.58 -> 62.74 ms (+0.3-0.4 %); peaks unchanged, flow max diff 0.02. Mixed: not kept
  (a fix must not regress any size).

Remaining (after, 364 ms): flash 156 ms; affine_act8 187x 24.8 ms (cudnn_hacc has no bias/act fusion: a fused
small-channel epilogue needs a binary change, owner decision); warp_in writes (direct_copy 23x 11.9 ms, fp32 -> fp16
copies 10x 7.7 ms; grid sampling stays fp32 for exactness).

Tools: ab.py (A/B row, any task), bprof.py (top kernels), sites.py (call sites of matching torch functions /
cnn_kernels launches), mempeak.py (peak per top-level child).
