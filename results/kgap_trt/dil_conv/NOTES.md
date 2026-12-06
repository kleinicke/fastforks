# Dilated convs of the cnn_kernels families on seg_conv (LOG 192)

`cnn_kernels.prepare_generic(..., dilated=True)` marks dilated 2-D convs (groups 1, C % 8 == K % 8 == 0, zero padding)
with `_seg`. `conv_ep` then runs them with their epilogue (scale, shift, ReLU or none, residual) as one launch of the
pinned `seg_conv` CUTLASS kernel (`conv_dilated`, fp16 accumulation, fp32 epilogue, one rounding). Before, they ran on
cuDNN `F.conv2d` (fp32 accumulation; `conv_fused` takes dilation 1 only), followed by a separate affine_act8 pass. The
fallback is unchanged for non-dense or misaligned inputs and for other activations.

The families pass `dilated="seg_conv" in ctx.card.kernel_libs_on(ctx.device)`: isnet, u2net, psmnet, gwcnet,
cas_gwcnet and mlsd. No card lists seg_conv for them yet. Enabling it changes the graph `allows` key, so it needs a
graph re-pin plus golden kernel records (the owner's call).

The code was uncommitted at measurement time, on base 60da414f1. RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Per-shape GPU time (`mb2.py` -> `mb2.log`, `mb2b.log`)

Shapes are recorded from one kernels call. Each is timed with CUDA-graph replays of 20 calls, median of 7. Values are
us per forward, summed over the dilated convs, for torch conv + epilogue vs seg_conv with ReLU.

| ref | input | torch + ep | seg_conv |
|---|---|---|---|
| isnet-general-use | 1080x1920 | 676 | 362 |
| u2net | 1080x1920 | 411 | 256 |
| psmnet / gwcnet-gc / cas-gwcnet-gc | 544x960 | 2957 | 1540 |
| mlsd | 1080x1920 | 231 | 126 |
| aanet-sceneflow | 544x960 | 4260 | 3492 |
| uvdoc | 512x512 | 1000 | 640 |

In the stereo nets, most of the gain comes from 12 convs of shape 128 -> 128 at 136x240 (246 -> 128 us each), where
cuDNN's dilated kernel is slow.

## Whole-call A/B (`ab.py` -> `ab.jsonl`; kernels, graphs on both sides via the `allows` patch)

Off runs first in each process. Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5.

| ref | input | off ms | on ms | change | peak over resident MiB off / on |
|---|---|---|---|---|---|
| isnet-general-use | 1080x1920 | 8.888 | 8.571 | -3.6 % | 128.0 / 128.0 |
| u2net | 1080x1920 | 4.373 | 4.235 | -3.2 % | 10.3 / 10.3 |
| psmnet-sceneflow | 544x960 | 59.033 | 57.724 | -2.2 % | 624.8 / 593.2 (resident 58.1 / 90.1: total equal) |
| gwcnet-gc-sceneflow | 544x960 | 61.192 | 59.851 | -2.2 % | 497.9 / 497.9 |
| cas-gwcnet-gc-sceneflow | 544x960 | 69.307 | 67.839 | -2.1 % | 409.7 / 409.7 |
| mlsd | 1080x1920 | 4.780 | 4.668 | -2.3 % | 77.2 / 77.2 |
| aanet-sceneflow | 544x960 | 25.231 | 25.493 | +1.0 % (not wired) | 66.3 / 66.3 |
| uvdoc | 512x512 | 1.266 | 1.294 | +2.2 % (not wired) | 11.0 / 11.0 |

- aanet is not wired. Its gain was expected from six 32 -> 32 convs at 576x960. Those convs have no epilogue (BN and
  LeakyReLU run outside `conv_ep`), so they were plain cuDNN (285 us) vs seg_conv (314 us). The microbenchmark row
  compared against conv + epilogue.
- uvdoc is not wired. Its dilated convs already run on tuned cudnn_hacc (`tune=True`), not torch.
- Outputs on the bench input plus 3 random inputs, max |off - on| relative to max |off|:

| ref | rel max diff |
|---|---|
| psmnet | 3.4e-3 |
| gwcnet | 4.6e-3 |
| aanet | 3.7e-3 |
| isnet | 1.1e-2 |
| cas-gwcnet | 4.0e-2 |
| u2net | 5.8e-2 |
| uvdoc | 0.16 |

  These inputs are random noise. The goldens below are the accuracy check.

## Accuracy: GPU goldens (`q192.sh` -> `golden.log`; `segon.py` prints the primary error)

`test_golden.py::test_gpu[*-kernels]`, run with seg_conv off and then patched on. All 28 passed. The table shows mean /
p99 error against the fp32 golden.

| ref | off | on | bound |
|---|---|---|---|
| isnet-general-use | 6.6e-5 / 3.3e-4 | 6.4e-5 / 3.3e-4 | 0.02 / 0.25 |
| isnet | 1.7e-4 / 3.9e-3 | 1.4e-4 / 3.2e-3 | 0.02 / 0.25 |
| u2net | 2.2e-4 / 7.1e-3 | 2.3e-4 / 7.3e-3 | 0.02 / 0.25 |
| u2net-human-seg | 3.4e-4 / 5.8e-3 | 9.1e-4 / 1.5e-2 | 0.02 / 0.25 |
| u2netp | 7.3e-4 / 2.0e-2 | 7.3e-4 / 2.1e-2 | 0.02 / 0.25 |
| psmnet-sceneflow | 4.0e-3 / 1.4e-2 | 4.1e-3 / 1.4e-2 | 0.05 / 0.5 |
| gwcnet-gc-sceneflow | 5.0e-3 / 1.8e-2 | 4.9e-3 / 1.7e-2 | 0.05 / 0.5 |
| gwcnet-g-sceneflow | 3.8e-3 / 1.3e-2 | 3.8e-3 / 1.3e-2 | 0.05 / 0.5 |
| cas-gwcnet-gc-sceneflow | 4.5e-3 / 5.9e-2 | 5.0e-3 / 7.6e-2 | 0.05 / 0.5 |
| cas-gwcnet-c-sceneflow | 3.7e-3 / 2.8e-2 | 3.6e-3 / 2.8e-2 | 0.05 / 0.5 |
| mlsd | 2.9e-8 / 0 | 2.9e-8 / 0 | 0.02 / 0.25 |

## Tests

- New GPU fuzz test `test_kernel_fuzz::test_conv_dilated`, 3 seeds, passed. It compares `conv_ep` against the fp32 conv
  for random channels, 3x3 / 5x5 / 3x5 kernels, unequal dilation, padding and stride, the ReLU and residual epilogues,
  and the misaligned fallback.
- CPU tests: policy, contract, docs, fuse_sequentials, matting_ben2, kernel_fuzz (CPU part), testuser_fixes and review.
  3038 passed and 2 failed: `test_flipped_sam_box_raises` and `test_fork_warning_once`. Both fail with
  `SimpleNamespace` has no `backend` in `_core/model.py:873`. They are unrelated to this change, which touches no
  `_core` code.

## Seen on the way (aanet, 544x960, eager profile)

aanet's full-resolution refinement spends 2.1 ms on 12 `leaky_relu_` and 1.6 ms on 6 `add_` at 32x576x960, out of a
13.3 ms GPU total. Both run outside the conv epilogues. This is a candidate for a fused conv + BN + LeakyReLU (+ add)
epilogue.
