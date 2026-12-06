# aanet StereoDRNet blocks on hitnet_conv, and hitnet_conv's tile choice for dilated convs (LOG 193)

Two changes. Both use the published `hitnet_conv` binary; nothing is rebuilt and its pins stay valid.

1. **aanet leaky blocks (gated).** `prepare_kernels(..., leaky_blocks=...)` handles the dilated `BasicBlock`s of
   aanet's StereoDRNet refinements (24 blocks in aanet-sceneflow). Each block is conv + BN + LeakyReLU(0.2), then
   conv + BN + residual + LeakyReLU(0.2). BN is folded into the convs, and each block becomes two `hitnet_conv`
   launches (`FusedConv`: bias, residual and leaky epilogue, fp16 accumulation). Before, each block ran 2 cuDNN convs
   plus separate BN, `leaky_relu_` and `add_` passes. `model.py` turns this on when the card lists `hitnet_conv`.
   No card lists it yet: enabling it changes the graph `allows` key, so it needs a graph re-pin (the owner's call).
   aanet-plus uses hourglass refinement (ReLU) and is not affected.
2. **Dilated tile rule (live, all users).** The library's fixed rule `pick` switches every dilated conv to an
   analytic-iterator config (113 / 109 / 102). The optimized iterator handles dilation too. In the fuzz it is
   bit-equal and gives the same return code on all geometries, and it is 1.2-2x faster. `HitnetConv.conv` now passes
   the rule's base config (13 / 9 / 2 / 8 / 7) itself when dilation > 1 (`HitnetConv._cfg`, Python only). HITNet
   (its dilated refinement ResBlocks) and the aanet path above both get it.

Base 3d4f004de (code uncommitted at measurement), RTX 5060 Ti (36 SMs), torch 2.14.1+cu130, 2026-12-06.

## Per-config GPU time (`mb.py` -> `mb.log`, `fz.py` -> `fz.log`; CUDA graph of 20 calls, median of 7, us per call)

3x3 conv + bias + residual + leaky, batch 1, padding = dilation:

| shape | rule (old) | 13 | 113 | 9 | 109 | 8 | 2 | 102 |
|---|---|---|---|---|---|---|---|---|
| 544x960 C32 K32 d2 | 465.1 | 293.1 | 466.3 | 337.2 | 424.9 | 523.4 | 476.4 | 476.1 |
| 1088x1920 C32 K32 d4 | 1839.3 | 1180.6 | 1864.0 | 1396.3 | 1725.4 | 2113.5 | 1893.4 | 1924.9 |
| 136x240 C64 K64 d2 | 49.6 | 48.2 | 95.7 | 39.8 | 49.6 | 67.9 | 42.8 | 50.0 |
| 272x480 C64 K64 d4 | 200.5 | 214.5 | 375.3 | 160.2 | 197.5 | 253.9 | 197.3 | 216.6 |
| 136x240 C128 K128 d2 | 171.8 | 170.7 | 320.3 | 137.0 | 166.4 | 130.3 | 147.3 | 179.0 |
| 68x120 C32 K32 d2 | 8.3 | 5.3 | 8.3 | 7.3 | 8.7 | 11.5 | 8.5 | 10.4 |
| 136x240 C16 K16 d4 | 29.4 | 15.6 | 29.4 | 22.7 | 29.0 | 37.6 | 26.0 | 29.6 |

The new rule picks 13 / 9 / 8 for these shapes (the old rule's base config).

## Bit-equality

- `fz.py` -> `fz.log`: 300 random dilated geometries (C 8-128, K 8-128, 1x3 to 7x7 kernels, unequal dilation up to
  16, padding 0 to over-padded, stride 1 / 2 / (1, 2), batch 1-3, odd sizes, residual on / off, act none / leaky).
  Pairs 13/113, 9/109 and 2/102 were bit-equal with the same return code: 900 of 900 pairs.
- `fz2.py` -> `fz2.log`: 400 random geometries through `HitnetConv.conv` (the new rule) vs the library's `cfg -1`.
  All 400 were bit-equal, using configs 2 (249 times), 8 (59), 13 (47), 7 (24) and 9 (21).
- Whole calls (`ab.py` with `RULE=1`, gate on both sides): aanet-sceneflow, hitnet-eth3d and
  hitnet-middlebury-d400 outputs are bit-equal at both sizes.

## Whole-call A/B (`ab.py` -> `ab.jsonl`, logs `ab2.log`, `ab3.log`; kernels, graphs on both sides)

Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Both run orders were measured.

Dilated tile rule (`RULE=1`; off = the library's rule), ms:

| ref | input | old rule | new rule | change |
|---|---|---|---|---|
| hitnet-middlebury-d400 | 544x960 | 22.301 | 20.646 | -7.4 % |
| hitnet-middlebury-d400 | 1080x1920 | 74.585 | 68.806 | -7.7 % |
| hitnet-eth3d | 544x960 | 8.305 | 8.185 | -1.4 % |
| hitnet-eth3d | 1080x1920 | 30.859 | 30.400 | -1.5 % |
| aanet-sceneflow (gate on) | 544x960 | 21.063 | 19.642 | -6.7 % |
| aanet-sceneflow (gate on) | 1080x1920 | 93.405 | 88.070 | -5.7 % |

HITNet's peak over resident (29.3 / 31.5 / 785.5 / 1640.6 MiB) and its resident memory are unchanged.

aanet leaky-block gate (off = card as shipped; on = card patched to list hitnet_conv; new tile rule), aanet-sceneflow:

| input | order | off ms | on ms | change | first call s off / on | peak over resident MiB off / on |
|---|---|---|---|---|---|---|
| 544x960 | off first | 25.208 | 19.637 | -22.1 % | 0.275 / 0.028 | 66.3 / 66.3 |
| 544x960 | on first | 25.194 | 19.666 | -21.9 % | 0.033 / 0.268 | 66.3 / 66.3 |
| 1080x1920 | off first | 113.739 | 88.244 | -22.4 % | 0.321 / 0.088 | 669.4 / 636.8 |
| 1080x1920 | on first | 113.749 | 88.241 | -22.4 % | 0.114 / 0.299 | 636.8 / 669.4 |

- Memory is unchanged. The 1080p peak difference follows the run order, not the path: the first model in the
  process gets resident 203 MiB + peak 669 MiB, the second 235 + 637 MiB, with the same total.
- With the old tile rule the gate alone gave -16.4 % (25.164 -> 21.041 ms) and -17.7 % (113.593 -> 93.449 ms).

## Accuracy

- Gate on vs off, outputs on the bench input + 3 random inputs: relative max diff 4.9e-3 at 544x960 and 1.15e-2 at
  1080p. The difference comes from fp16 accumulation and the folded BN.
- GPU goldens (`q193.sh`, `q193b.sh` -> `golden.log`, `segon.py`; mean / p99, bound 0.02 / 0.25), gate off -> on:
  - aanet-sceneflow: 0.0042112 / 0.047733 -> 0.0040781 / 0.047309. Passed.
  - aanet-plus-sceneflow: 0.0029829 / 0.021229, unchanged. Passed.
- HITNet goldens with the new tile rule were identical to before (bit-equal path):
  - hitnet-eth3d: 0.0034254 / 0.025475 (bound 0.15 / 1.0).
  - hitnet-middlebury-d400: 0.1139 / 0.74705. This is the recorded level; it is close to its bound already.

## Tests

- New GPU test `test_hitnet_kernels.py::test_conv_dilated_tiles` (5 cases, 0.1 s). It checks that the wrapper's
  dilated convs are bit-equal to the library's own pick for 3 padding / dilation pairs, and that the 36-SM config
  column covers 13, 2, 9, 8 and 7.
- `test_hitnet_kernels.py`: 8 passed (GPU).
- CPU tests (`cpu_tests.log`): policy, contract, docs, fuse_sequentials, kernel_declarations, stereo_graphs,
  stereo_small_graphs and hitnet_kernels. 2905 passed, 96 skipped.

## Profile (gate on, old rule, 544x960; `prof.py`)

GPU total 21.04 ms. The 12 analytic 128x32 launches took 3.389 ms and the 12 optimized ones 2.057 ms. That gap led
to change 2.

## Left

- `final_conv` (32 -> 1) of the refinement still runs on cuDNN. It is small.
- aanet aggregation's leaky lines (`aggregation.py`) are not covered.
