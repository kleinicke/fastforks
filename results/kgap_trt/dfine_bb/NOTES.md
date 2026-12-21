# D-FINE / DEIM HGNetv2 backbone: dw_conv (LOG 183)

New kernel library `dw_conv` (gated off: no card lists it yet). It runs depthwise convs over channels-last fp16 with every
R x S tap unrolled (R = S in 3 / 5 / 7, stride 1 / 2), 2 / 4 / 8 channels and 1 / 2 output columns per thread. It
writes into a channel slice (`out`) and adds the folded Lab shift as a separate fp16 add would. The tap order and fp32
accumulation are those of fvm_conv's `dwconv_tw`, so the outputs are bit-equal to fvm `dwconv` (+ `add_`).

The D-FINE kernels runner sets `DepthwiseConvs.dw` when the card lists `dw_conv`. The light HgBlocks then write their
layers straight into the concatenation buffer: no `cat`, no Lab add launch, and fewer dw launch cycles.

## Per conv (dfine-n, 800x1344, GPU time from CUDA-graph replays, `dw_probe.py dfine-n-coco 800 1344`)

| conv | fvm dwconv | ocr_levels dw_nhwc | dw_conv (auto) |
|---|---|---|---|
| 64x160x160 k3 s2 | 6.7 us | - (no s2 3x3) | 4.5 us |
| 256x80x80 k3 s2 | 6.4 | - | 4.5 |
| 64x40x40 k5 s1 (x6) | 9.6 | 5.0 | 4.0 |
| 512x40x40 k3 s2 | 5.9 | - | 3.5 |
| 128x20x20 k5 s1 (x3) | 9.5 | 4.9 | 3.5 |
| total, all dw convs | 105.3 | 63.8 (fvm where unsupported) | 47.1 |

dfine-l: 282.8 -> 164.7 us. All variants (vec 2 / 4 / 8, tw 1 / 2) and acts 0 / 1 / 3 (+ shift) are bit-equal on
dfine-n / s / l.

## End to end (`detr_dfine/ab_post.py`, 800x1344 kernels, graphs, tags dwoff2 / dwon2, rows in `detr_dfine/ab_post.jsonl`)

`dwon2` enables the library with this patch:

```
kernel_libs_on += "dw_conv"
linux_graph_defaults.allows -> True for model calls
```

The second line is needed because the approved graph profiles key on the card's kernel set. An unlisted library would
otherwise run eagerly, which measured 8.4 ms instead of 1.7 ms. **Enabling `dw_conv` on the card needs new approved
graph profiles for the D-FINE / DEIM refs.**

| ref | off ms | on ms | delta | peak over resident (MiB) |
|---|---|---|---|---|
| dfine-n | 1.767 | 1.662 | -5.9 % | 50.7 = |
| deim-n | 1.768 | 1.665 | -5.8 % | 19.4 = |
| dfine-s | 2.440 | 2.333 | -4.4 % | 18.7 = |
| dfine-m | 3.515 | 3.357 | -4.5 % | 51.0 = |
| dfine-l | 4.772 | 4.580 | -4.0 % | 19.1 = |

Outputs are bit-equal (`cmp_outs.py`, 48 tensors per ref, all 5 refs).

## Tests

| test | result |
|---|---|
| `test_kernel_fuzz.py::test_dw_conv` (GPU, 12 seeds, < 1 s each) | passed |
| goldens `test_gpu[*-kernels]` for dfine / deim n-x (gate off) | 10 passed |
| CPU kernels / policy / declarations / bounds / contract | 3509 passed |
| CPU detection | 35 passed |

`test_testuser_fixes_1::test_flipped_sam_box_raises` and `_3::test_fork_warning_once` fail in promptable_segmentation /
fork code that this change does not touch.

## Open

- Card enable: re-approve the graph profiles, then add `dw_conv` to the dfine card kernels.
- ocr_levels `dw_nhwc*` (PP-OCR) is slower than dw_conv on these shapes (5.0 vs 4.0 us at k5 s1). Moving OCR onto
  dw_conv would drop that kernel; dw_conv would need K 9 and the (2, 1) stride first.
- ScDown / downsample could write straight into the pan or concatenation slice.
