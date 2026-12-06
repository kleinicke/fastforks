# flowseek-t ResNet blocks + merge_head conv + bias + ReLU on fvm_conv (LOG 196, gated)

Base e2d80f2e4 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Why

The profile at 1080p (`prof_before.log`, `prof_shapes.py` -> `prof_shapes.log`; 159.9 ms, 865 launches) showed 12.3 ms in
86 `relu_` (clamp) passes. Most were the separate ReLUs after the cudnn_hacc convs of the three ResNetFPN encoders
(fnet B=2, cnet and bnet B=1) and the `bias_res_relu_` tail of each BasicBlock, plus two ReLUs in `merge_head`.

## Change

- `Kernels` of flowseek, gated: active only when the card lists `fvm_conv`. No card lists it yet.
  - Each BasicBlock runs its two 3x3 convs on fvm_conv's `conv_fused` with bias + ReLU in the epilogue (batched).
  - Without a projection, the tail is `y.add_(x)`. The block input is a ReLU output, so `relu(x + y)` is the plain
    fp16 sum, as recover's `_basic_block` already does.
  - With a projection, the 1x1 conv stays as before (fp32-accumulate cuDNN) and is followed by `bias_res_relu_`.
  - `merge_head`: its first two convs + ReLU run on fvm_conv; the last conv (no ReLU) stays on cudnn_hacc.
- No binary change, no new pins. flowseek runs eager and has no graph pins.
- Enabling it means adding `fvm_conv` to the card's kernels list and re-recording the golden `[validated]` builds. That
  changes the model card, so it is left to the owner, as with rife (LOG 195) and aanet (LOG 193).

## Per-conv microbench (`mb3.py` / `mb4.py`)

Median of 5 x 20 calls.

- **ResNet block shapes:** fvm_conv is faster on 64- and 128-channel convs, by 0.1-0.6 ms per conv, and
  output-identical (max diff 0).
  - At 256 channels and 135x240 it is equal.
  - cutlass_conv's act-3 tail is faster still at batch 1 (64 ch 540x960: 0.68 vs 1.10 ms). It is batch-1 only, so B=2
    would need a per-image loop. Left as a follow-up.
- **merge_head conv 1** (64->96, s2, input 1080x1920): 1.69 -> 1.27 ms. It is not bit-equal: cuDNN picks another plan,
  so the result is 1 ulp off; fvm and cutlass agree with each other.
- **merge_head conv 2** (96->128, s2): 0.54 -> 0.41 ms, bit-equal.
- **Not taken:**
  - flow_head / upsample_weight (256 -> 256 at 135x240): no gain (0.467 vs 0.463 ms).
  - Motion encoder: convc2 gains nothing; `conv` has K = 126, which is not a multiple of 8.

## A/B whole call

`ab.py`, card patched. Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5.

| input | off ms | on ms | gain | peak over resident MiB |
|---|---|---|---|---|
| 1080x1920 | 159.813 / 160.238 / 160.201 (on first) | 151.289 / 152.112 / 151.454 (on first) | -5.3 % | 634.3 both (first model in the process) |
| 1080x1920, blocks only (NOMH=1) | 160.029 | 152.507 | -4.7 % | |
| 720x1280 | 79.540 | 76.180 | -4.2 % | 299.5 / 268.3 (second model lower in both orders) |

- Both run orders were measured at 1080p (ONFIRST=1) and give the same speed gain.
- Peak memory is unchanged. The second model in a process shows ~32 MiB less peak whichever side it is: a script
  artefact. The same goes for `first_s` and the second model's resident MiB.
- Rows are in `ab.jsonl`.

## Exactness

- **1080p bench input:**
  - Blocks only (merge_head as before): all 4 outputs bit-equal to the gate off (bench input + 3 random inputs).
  - With merge_head: mean |diff| 4.9e-4 px vs gate off. Mean |err| vs fp32 portable is 0.004021 off and 0.004024 on.
  - On the random-noise inputs the flow is ill-conditioned in both (28 px vs fp32), so those comparisons say nothing.
- **Small maps:** bit-equality does not hold. cuDNN changes plans at small sizes; at 131x150 with random weights a
  64-channel block is 1 ulp off (`diag.py`, max 0.00098). The new test therefore uses a tolerance.
- **GPU goldens** (`q196.sh` -> `golden.log`). Mean / p99 in px, bound 0.0077 / 0.041; kernels off -> on:

  | ref | off | on |
  |---|---|---|
  | flowseek-t | 0.0069142 / 0.040236 | 0.0068685 / 0.039302 (closer) |
  | flowseek-t-things | 0.0044016 / 0.019672 | 0.0044375 / 0.019511 |
  | flowseek-t-things-notartan | 0.0030843 / 0.013977 | 0.0030665 / 0.013933 |

  Portable is unchanged.
- **Tests:**
  - New GPU test `test_flow_flowseek.py::test_fvm_conv_relu_convs_match_cudnn_hacc` (slow): every BasicBlock and
    merge_head is overridden, and the max |diff| is < 1 % of the mean |flow| (odd size 131x150, B=2).
  - test_flow_flowseek: 6 passed on GPU, gate off and on (`golden.log`).
  - CPU light (`cpu_tests.log`: test_flow_flowseek, test_policy, test_contract, test_docs): 2898 passed.

## Rejected

cudnn_hacc conv + bias + ReLU in one cuDNN graph (`mb.py` -> `mb.log`, `probe.py`, `probe2.py`): cuDNN 9.24 has no
precompiled engine for conv + bias + ReLU (RELU_FWD) in fp16-accumulate. Only runtime-compiled engines (NVRTC) exist,
and the library does not use NVRTC. The plan fell back to conv + bias, so there was no gain. Reverted.

## Next

- The cutlass act-3 block tail for the batch-1 encoders (cnet, bnet): about -1.7 ms more at 1080p.
- DAv2 ViT-S attention in flowseek: the fp32 softmax copy under autocast takes ~8 ms with the softmax.
- 40 `cat` calls take 8.4 ms.
- The [1,768,135,240] cast + bias add takes ~5 ms.
