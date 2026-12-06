# WAFT-Stereo kernels: 48-channel 3x3 convs on halo_conv (gated; LOG 203, 204)

Base 203b50782 (code uncommitted at measurement), RTX 5060 Ti (36 SMs), torch 2.14.1+cu130, 2026-12-07.

## Why

- `census.py` -> `census_s_994.log`: waft-stereo-s at 994x1482 spends 71 of 195 ms in `conv_ep`.
  - 36 ms of it is 48 -> 48 3x3 stride-1 convs at 504x744 (and smaller).
  - The resconv's second conv carries the skip: cuDNN hacc + a separate `affine_act8` pass (26 calls, 18.5 ms).
  - The batch-2 (left + right) encoder convs also take cuDNN + pass, since the CUTLASS kernel convolves one image.
  - The rest use the CUTLASS narrow kernel (31 calls, 13.7 ms).
- `mb.py` -> `mb0.log`: halo_conv (LOG 201) runs these shapes 1.4-2x faster.

## Change

- **halo_conv** (build f1e146548a57, local only, no card lists it):
  - A float32 bias (`fb`, order 0 only). The epilogue is float(acc) + bias (+ res), then the activation, which is cutlass_conv's affine mode. So `conv3` has the bits of `cnn_kernels.conv_fused`.
  - The next tile's cp.async loads are issued before the epilogue (after the MMA loop), not after it.
  - C = 48 only: the residual is read into registers before the MMAs. Read in the epilogue, it stalled behind the prefetch traffic: 1x48x504x744 + res went 427 -> 480 us.
    - C = 48: 133 registers, 1 CTA/SM.
    - C = 32 keeps 80 registers and 2 CTAs/SM, so the preload is off there. With it on, C = 32 took 123 registers and lost 20-28 %.
- **`cnn_kernels.use_halo(model, device)`** marks prepared Conv2d 3x3 / s1 / p1 / groups 1 with C = K in `halo_conv.SHAPES` as `_halo`.
  - `conv_ep` then runs `halo_conv.conv3` when there is no BN affine, act is none / relu, the input is supported, and any residual has the output's shape.
  - Any batch.
- **waft_stereo** `prepare_kernels(..., halo=)` calls it when the card lists `halo_conv`. That is 84 convs in -s and 50 in -b.
- Flow WAFT (waft-a1) is unchanged: its resconvs are 64 / 96 channels, and halo_conv has no 64 instance (LOG 201: slower than CUTLASS).

## Microbench (`mb1.log`, us per call, median of 7 x 20)

| shape | cuDNN hacc + pass | CUTLASS narrow | halo fp32 bias (LOG 203) |
|---|---|---|---|
| 1x48x504x744 | 614.6 | 432.3 | **297.9** (bit-equal to narrow) |
| 1x48x504x744 + res | 706.1 | | **345.2** |
| 2x48x504x744 | 1236.9 | | **579.7** |
| 2x48x504x744 + res | 1412.7 | | **673.0** |
| 1x48x252x372 + res | 130.7 | | **94.4** |
| 1x48x126x186 + res | 41.4 | | **27.4** |

- HRNet shapes (`mb1_hrnet.log`, against `hrnet_halo/NOTES.md`):
  - C = 48 is faster. 16x48x96x72 + res: 99.4 -> 84.4 us. 16x48x64x48 + res: 46.3 -> 43.4.
  - C = 32 is within +-3 %.
  - All bits are unchanged.
- HRNet whole call (`hrnet_after.log`, rows appended to `hrnet_halo/ab.jsonl`), LOG 201 -> now, ms:

  | ref | LOG 201 | now |
  |---|---|---|
  | hrnet-w48 | 11.957 | 11.954 |
  | hrnet-w48-384 | 25.226 | 24.805 |
  | hrnet-w32 | 7.462 | 7.513 |

## A/B whole call (`ab.py` -> `ab.log`; before = card libs, after = + halo_conv, same tree)

Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5.

| ref | input | before ms | + halo_conv ms | gain | TRT ms (table h) | first call s | peak over resident MiB (both) |
|---|---|---|---|---|---|---|---|
| waft-stereo-s | 994x1482 | 195.085 | **177.453** | -9.0 % | 169.99 | 0.304 -> 0.285 | 644.4 |
| waft-stereo-s | 1080x1920 | 289.944 | **264.430** | -8.8 % | | 0.395 -> 0.365 | 896.3 |
| waft-stereo-b | 994x1482 | 268.056 | **254.926** | -4.9 % | (no engine) | 0.374 -> 0.353 | 960.9 |

## Exactness

- The outputs are not bit-equal: the residual convs no longer use cuDNN's sum order.
  - Bench-pair disparity, before vs after: mean |d| 9e-4 px, max 0.014 to 0.055 px.
  - Random-noise pairs differ by 0.2-3 px mean. Noise has no stereo structure, so it is chaotic for both paths.
- GPU goldens, kernels (`golden.log`, segon plugin), mean / p99 px; the bound is 0.02 / 0.25:

  | ref | card libs | + halo_conv |
  |---|---|---|
  | waft-stereo-s | 0.001363 / 0.00390 | 0.001289 / 0.00360 |
  | waft-stereo-b | 0.001302 / 0.00407 | 0.001383 / 0.00443 |

- **Tests:**
  - New GPU test `test_kernel_fuzz::test_halo_conv_ep`:
    - Without residual, `conv_ep` through `use_halo` is bit-equal to `cnn_kernels.conv_fused` (fp32 bias, act none / relu, C 32 / 48, odd sizes).
    - With a residual, batch 2 is close to the fp32 conv.
  - `test_halo_conv` and `test_halo_conv_ep`: 9 seeds pass.
  - CPU light run (policy, contract, docs, kernel_fuzz, kernels_structure, stereo_small_graphs, cards): 2950 passed, 486 skipped.

## Enabling

- Add `halo_conv` to the waft-stereo card's `[modes.kernels]`, after the library is published.
- Then re-record the `[validated]` builds and the golden errors (above).

## LOG 204: IN + SiLU in the halo_conv prologue (build acd4e07328f4)

Base 5f82a1a84 (code uncommitted at measurement), RTX 5060 Ti, 2026-12-07.

- **Change.**
  - `halo_conv.conv3(..., pre=stats)`: C = 48, order 0, 4 x 3 warps only. `stats` is `group_silu.group_stats(x, 48, eps)` (float32 [n*c, 2]).
  - New instance `halo3_c48_k48_o0_w4x3_n`. After the tile's cp.async wait, each thread normalizes the 16-byte packs it copied, so no extra barrier is needed. It skips the zero halo border.
  - The math is normalize_silu8's: `u = fma((x - mean) * rstd, 1, 0)`, `u / (1 + exp(-u))`, half round.
  - The division is a branch-free rcp + 2-Newton form with nvcc's IEEE result. One range check per 8-element pack falls back to `/`.
    - The first version used plain `/`. nvcc's per-element FCHK slow-path branch serialized the pack, so the prologue cost ~130 us per 504x744 conv. The second version is ~95 us.
  - waft_stereo `_resconv_forward`: both convs of a resconv take `pre` instead of `_in_act` + `conv_ep`. This is gated by the card listing halo_conv and a 48-channel, CL, 16-byte-aligned input. Otherwise the old path runs.
  - Registers: _n 132, others unchanged (c48 o0 133 / o1 104, c32 80). No spills.
- **Microbench** (`mb2.py` -> `mb2.log`, us, median of 7 x 20). Two-pass is group_silu (stats + normalize) + conv3. All rows are torch.equal.

  | shape | stats | normalize (incl. stats) | conv | two-pass | fused |
  |---|---|---|---|---|---|
  | 1x48x504x744 | 70.4 | 272.6 | 293.6 | 562.1 | **459.8** |
  | 1x48x504x744 + res | 70.8 | 272.8 | 345.8 | 609.6 | **511.7** |
  | 2x48x504x744 | 178.8 | 546.5 | 580.4 | 1112.9 | **893.7** |
  | 2x48x504x744 + res | 178.7 | 546.3 | 671.3 | 1208.2 | **994.1** |
  | 1x48x252x372 + res | 23.5 | 46.9 | 94.9 | 161.6 | **122.7** |
  | 1x48x126x186 + res | 23.4 | 46.2 | 27.5 | 72.7 | **47.9** |

- **Whole call** (`ab.py` -> `ab.log`, `ab.jsonl`; protocol; halo = LOG 203 path, after = + prologue, same tree), ms:

  | ref | input | card libs | halo (LOG 203) | after | TRT | peak over resident MiB | first call s |
  |---|---|---|---|---|---|---|---|
  | waft-stereo-s | 994x1482 | 195.013 | 177.524 | **170.657** (-3.9 %) | 169.99 | 644.4 -> 643.6 | 0.284 -> 0.276 |
  | waft-stereo-s | 1080x1920 | 290.063 | 264.436 | **254.318** (-3.8 %) | | 896.3 -> 896.2 | 0.364 -> 0.355 |
  | waft-stereo-b | 994x1482 | 268.44 | 255.283 | **249.859** (-2.1 %) | | 960.9 -> 961.6 | 0.356 -> 0.348 |

- **Exactness.**
  - The outputs are bit-equal to the LOG 203 path in every config.
  - Goldens (`golden.log`, SEGON=halo_conv) are unchanged: s 0.0012887 / 0.0036031, b 0.001383 / 0.0044318 (bound 0.02 / 0.25).
  - New GPU test `test_kernel_fuzz::test_halo_conv_pre`: bit-equal to `conv3(group_silu(...))`, odd sizes, batch 2 + residual, u = 0 and u < -41 channels. halo_conv / _ep / _pre pass 9 seeds (27 passed).
  - CPU light (policy, contract, docs, kernel_fuzz, kernels_structure, stereo_small_graphs): 2898 passed, 488 skipped. Cards / card_sync / kernels_structure: 61 passed.

## Next

- The prologue still costs ~95 us per 504x744 conv, about 2x its FP32 issue estimate. It is not overlapped with the MMAs (1 CTA/SM, one tile buffer).
  - Double-buffering with 8 x 24 tiles (2 x 25 KB + 41.5 KB weights) would hide it.
- Computing the stats in the producing conv's epilogue would save ~70 us per conv. It is not bit-equal (only within the bound).
- The fp32-bias epilogue costs 2-5 % over the fp16 bias, because of the per-element float2 bias loads. Keep the bias in registers or shared memory.
