# D-FINE / DEIM / RT-DETRv4: wide dense ReLU convs on fvm_conv (LOG 191)

The HGNetv2 backbone's dense ReLU convs ran on cuDNN's fused conv + bias + ReLU (`torch.cudnn_convolution_relu`,
fp32 accumulation) because fvm_conv on all of them was slower (D-FINE-N 2.10 -> 2.30 ms, O47). Per shape the picture
splits: fvm_conv loses on narrow convs and wins clearly on wide ones. `DepthwiseConvs` now sends a dense ReLU conv to
fvm_conv (`conv_fused`, fp16 accumulation like the no-ReLU / SiLU convs already) when `_relu_fvm` holds:
**K >= 48 output channels and C x R x S >= 384**. The narrow ones stay on cuDNN.

Kernel set unchanged (fvm_conv is already on the card), so no graph re-pin. Not bit-equal (fp16 accumulation); goldens
pass unchanged and COCO mAP moves inside noise.

Base 81a1b82c1 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Per-shape GPU time (`shapes.py`; CUDA-graph replays of 20 calls, median of 7, us per forward at 800 x 1344)

Each `_fvm_ok` ReLU conv shape recorded from one call, then cuDNN vs fvm_conv per shape, weighted by call count.

| ref | all cuDNN | all fvm_conv | best per shape |
|---|---|---|---|
| dfine-n | 211 | 362 | 200 |
| dfine-s | 211 | 362 | 200 |
| dfine-m | 526 | 521 | 451 |
| dfine-l | 1158 | 1007 | 891 |
| dfine-x | 2474 | 1738 | 1623 |

- fvm_conv loses (ratio fvm / cuDNN): C64K32 3x3 at 80² 1.18, C128K256 1x1 at 80² 1.13, C160K128 1x1 1.08, C352K192 1x1
  1.07, C256K512 1x1 1.02; and all K <= 32 convs.
- fvm_conv wins: C48K48 3x3 at 160² 0.85, C64K64 3x3 0.67-0.92, C128K128 3x3 0.56, C512K128 3x3 0.44, the C >= 384 1x1
  convs 0.54-1.0.
- The rule keeps a few near-ties on fvm_conv (C128K256 1x1, C256K512 1x1); a finer rule would add code for ~0.01 ms.

## Whole-call A/B (`ab.py` -> `ab.jsonl`; kernels, graphs on, 800 x 1344)

`old` = `_relu_fvm` patched to False (the previous path), one process per side and group, `new` first for the N-M,
DEIM and RT-DETRv4 groups. Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5.

| ref | old ms | new ms | change | peak over resident (both) |
|---|---|---|---|---|
| dfine-n | 1.765 | 1.763 | -0.1 % | 50.7 MiB |
| dfine-s | 2.437 | 2.429 | -0.3 % | 19.4 MiB |
| dfine-m | 3.511 | 3.440 | -2.0 % | 18.7 MiB |
| dfine-l | 4.767 | 4.526 | -5.1 % | 19.6 MiB |
| dfine-x | 7.625 | 6.803 | -10.8 % | 51.5 MiB |
| deim-n | 1.767 | 1.756 | -0.6 % | 50.7 MiB |
| deim-s | 2.435 | 2.423 | -0.5 % | 19.4 MiB |
| deim-m | 3.512 | 3.447 | -1.9 % | 18.7 MiB |
| deim-l | 4.772 | 4.546 | -4.7 % | 20.4 MiB |
| deim-x | 7.629 | 6.808 | -10.8 % | 21.0 MiB |
| rtdetrv4-s | 2.446 | 2.433 | -0.5 % | 50.7 MiB |
| rtdetrv4-m | 3.521 | 3.455 | -1.9 % | 20.3 MiB |
| rtdetrv4-l | 4.824 | 4.556 | -5.6 % | 19.7 MiB |
| rtdetrv4-x | 7.651 | 6.816 | -10.9 % | 20.2 MiB |

Peak memory is unchanged (same buffers; the 50 MiB rows are the first model of each process).

## Accuracy

- Goldens (`q191.sh` -> `golden.log`): `test_golden.py -k "dfine or deim or rtdetrv4" -m gpu --slow`, 28 passed with
  the recorded goldens (no re-record).
- COCO val2017, every 10th image (500), box mAP, kernels tier (`q191.sh` -> `coco.log`):

| ref | old | new |
|---|---|---|
| dfine-l | 54.13 | 54.19 |
| dfine-x | 56.39 | 56.36 |
| rtdetrv4-l | 55.25 | 55.28 |

## Tests

CPU (`cpu_tests.log`): test_detection_models, test_detr_ops, policy, contract, docs, test_kernels_validated,
test_torch_free.
3533 passed. 28 failures, none in detection: `test_kernels_validated` for ben2, gmflow, lineart, moge, ppocrv5/v6,
sam-3d-body, segformer and triposr ("max never validated": no max-mode golden records in the shared golden store for
those refs). This change touches only `detection/_convs.py`.

Raw outputs (`*.pt`, `coco_old/`, `coco_new/`) deleted after the comparison.
