# LOG 209: ConvNeXt 7 x 7 depthwise conv + LayerNorm in one dw_conv launch, every width (gated on dw_conv)

RTX 5060 Ti (36 SMs), base 8bdbbfcaf + change, torch 2.14.1+cu130, dw_conv build 2342402ab706 (local only, pip CUDA
13.0 via `b0.sh`), 2026-12-07.

## Change
- `dw_conv.dw7_layer_norm` was 768 channels only (flowseek). Now there is one kernel `dw7_ln_c{C}` for each ConvNeXt
  width: 96, 128, 192, 256, 384, 512, 768, 1024, 1536 (`LN_CHANNELS`).
- Kernel layout:
  - one thread = 8 channels x 4 consecutive pixels of one row;
  - block = (C / 8, rows), at most 192 threads (`__launch_bounds__(192, 3)`, 96 registers, at most 8 bytes of stack);
  - the channel sums use xor shuffles over lane groups, then a small shared-memory pass.
- `dw7_layer_norm` picks the rows: the most rows per block (at most 1536 / C) that still give every SM a block.
- Wiring, gated on `"dw_conv" in card.kernel_libs_on(device)`:
  - timm ConvNeXt kernels blocks (`_optimize.transformer.convnext_dw_ln`, through `libnet.Kernels`): wd-convnext-tagger,
    convnextv2;
  - the ConvNeXt V1 trunk (`shared/convnext_trunk`, `dw_ln=`): classification convnext and convnext_features. Widths not
    in `LN_CHANNELS` (xlarge 2048) keep the old path.

## Kernel steps (`sweep*.log`, us per call in a replayed 50-call graph; `prof.log`, `prof2.log` CUPTI)
1. First version: ~10 us even on 7 x 7 maps. SASS showed a branch per tap with the load inside it, so the 49 tap loads
   ran one after another. Fix: select out-of-bounds taps on a clamped in-bounds address (large maps 1.5-2.4x faster).
   The shuffle reduction and unrolling ky alone gave nothing (`sweep1.log`, `sweep2.log`).
2. LN_TX 1 / 2 / 4 variants at 384 threads per block (`sweep.log`): 80 registers with spills. A single TX 4 variant at
   192 threads per block (`sweep3.log`) is faster in every case. Example: 384x14 at B = 1 drops from 9.1 to 6.1.
3. Inside the network the kernel took ~10 us at every width (`prof2.log`): each block's weights are cold in DRAM, and the
   `unroll 1` ky loop fetched one tap row per iteration, serially.
   - Fix: the block prefetches all 49 x C weights into L1 at the start, one 128-byte line per thread per step.
   - A per-thread prefetch of all 49 taps was also faster in the network, but it cost +0.5-3.5 us on hot weights (`sweep4.log`).
   - The cooperative prefetch (`sweep5.log`) is within ~0.5 us of no prefetch on hot weights, and it is the best whole-call version (below).
   - convnext_tiny per call in the network: c384 10.2 -> 6.8, c192 10.5 -> 7.4, c768 10.5 -> 6.7 us.

Isolated, against the V1 trunk (fs `dwconv7_nhwc` + `ln_gather_h`; fvm dwconv at B > 1), from `sweep5.log`:

| shape C x HW (B) | trunk us | fused us |
|---|---|---|
| 96 x 56 (1) | 13.4 | 9.4 |
| 384 x 14 (1) | 7.8 | 6.8 |
| 1024 x 7 (1) | 9.0 | 6.7 |
| 128 x 112 (1) | 47.0 | 26.5 |
| 1536 x 7 (1) | 14.4 | 8.2 |
| 128 x 56 (8) | 133.7 | 50.2 |

## Whole call (ab.py / q5.sh, rows ab.log / ab.jsonl; kernels mode, protocol: first call, 3 warm-ups, median of 3 x 5)
| ref | input | before ms | after ms | change | peak / resident MiB |
|---|---|---|---|---|---|
| wd-convnext-tagger-v3 | 448 | 4.497 | 3.734 | -17.0 % | 38.9 / 197.6 unchanged |
| convnextv2_base | 224 | 3.017 | 2.519 | -16.5 % | 34.5 / 172.7 unchanged |
| convnext_tiny | 224 | 1.075 | 1.026 | -4.6 % | 34.5 / 60.1 unchanged |
| convnext_base | 224 | 1.747 | 1.638 | -6.2 % | 34.5 / 176.2 unchanged |
| convnext_base_384 | 384 | 2.699 | 2.471 | -8.4 % | 37.1 / 180.1 unchanged |
| convnext_large | 224 | 3.014 | 2.843 | -5.7 % | 34.5 / 387.0 unchanged |

First call is unchanged (0.086-0.18 s).

The outputs are not bit-equal: the conv rounding is the same as `dwconv`, but the LayerNorm reduction order differs, and
for V1 the trunk's fp32-weight fs conv is replaced. Logit max |d| is 6.6e-3 to 1.2e-2; wd-tagger probability max |d| is 5.5e-2.

## Goldens (q7.sh / golden.log, GPU kernels mode, SEGON = dw_conv vs without)
All 17 convnext / convnext_features / wd-tagger refs, convnextv2 and 3 flowseek refs pass both ways, with errors at the
same level. Examples (mean / p99):
- convnext_tiny.fb_in22k_ft_in1k: 0.00220 / 0.0069 -> 0.00251 / 0.0080 (bound 0.0033 / 0.012);
- wd-convnext-tagger-v3: 0.01015 / 0.0344 -> 0.00996 / 0.0343;
- convnextv2_base: 0.00113 / 0.0046 -> 0.00095 / 0.0045;
- flowseek-t: p99 0.0403 -> 0.0408 (bound 0.041; flowseek's c768 path, which existed before, now uses the new kernel).

## Tests
- `test_kernel_fuzz::test_dw7_layer_norm` now draws C from every width: 40 seeds passed (`fuzz.log`).
- CPU rule tests: policy / contract / docs / kernels_structure / cards, 2954 passed (`cpu_tests.log`).

## Status
Gated: no card lists dw_conv yet. Enabling it needs dw_conv published and the cards' libraries updated.

## LOG 210: DINOv3 ConvNeXt, memfof, flowseek (q9 / q10 / q11.sh; q11 reran q10 after a container restart)
- dinov3_convnext `Kernels` uses `dw_conv.dw7_layer_norm` for every block whose width is in `LN_CHANNELS` (gated on
  dw_conv). Whole call (ab.py, protocol, peak/resident unchanged): 224 tiny 1.045 -> 0.989 ms (-5.4 %), small 1.631 ->
  1.546 (-5.2 %), base 1.858 -> 1.741 (-6.3 %), large 3.200 -> 3.016 (-5.8 %); 512 tiny 2.188 -> 2.064 (-5.7 %),
  large 8.791 -> 8.488 (-3.4 %). Goldens (mean / p99, bound 0.01 / 0.04): tiny 0.00491 / 0.0173 -> 0.00500 / 0.0181,
  small 0.00412 / 0.0153 -> 0.00504 / 0.0195, base 0.00540 / 0.0206 -> 0.00541 / 0.0209, large 0.00570 / 0.0267 ->
  0.00516 / 0.0219.
- flowseek: the `dw_conv` check takes any `LN_CHANNELS` width instead of only 768 (flowseek-t is 768: same path,
  goldens unchanged).
- memfof: rejected, source reverted. Its refine blocks are 2048 wide (3 x 512 + 512), which has no dw7_layer_norm
  kernel, so the wiring never ran: 1080x1920 215.22 vs 215.54 ms, 540x960 50.29 vs 50.39, outputs equal. A 2048 kernel
  would save at most ~0.1 ms per refine call at 1/16 resolution; not built.
- CPU rule tests 2954 passed (`cpu_tests.log`).
