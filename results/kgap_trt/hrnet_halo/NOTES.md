# HRNet kernels: 32 / 48-channel 3x3 convs on halo tiles (halo_conv, gated; LOG 201)

Base b014900a6 (code uncommitted at measurement), RTX 5060 Ti (36 SMs), torch 2.14.1+cu130, 2026-12-07.

## Why

- `../hrnet/RESULTS.md`: the gap to TRT is the conv kernel itself, not the tile rule (a per-shape tile oracle saves
  1.8 %).
- The 32-channel branch's 3x3 residual convs run at ~43 us each, about 2x their memory bound.
- The implicit-GEMM convs re-read the input once per tap. Their N tile is 64..128 output channels, so half the MMA
  width is wasted at K = 32.

## Change

- New gated library `halo_conv` (`src/fastforks/kernels/halo_conv`, build halo_conv@95861859d28e, local only, no card
  lists it).
  - `conv3`: a persistent CTA keeps all weights in shared memory.
  - It stages one 16 x 24 output tile plus its 1-pixel halo with cp.async and runs all 9 taps from shared memory.
  - 12 warps of 4 x 8 pixels; mma.sync m16n8k16 with fp16 accumulation.
- Bits: every output runs the MMA chain of the conv it replaces.
  - `order=0` is CUTLASS `conv_fused`: 32-channel blocks, then taps, then k16 halves; float epilogue with bias +
    residual + act.
  - `order=1` is `gconv2`: taps, then 16-channel blocks; half2 bias, ReLU on half2.
- Instances C = K = 32 and 48, both orders. Registers 78-102, no spills (the c48 o0 stack of 72 B is the erff / tanhf
  act paths).
- `ops.halo3` / `halo3_into` and `cnn.to_halo3(gm)` rewrite fx nodes:
  - `conv_fused`, `conv_fused_into`, `conv_tc` and `conv_tc_into` with a 3x3 s1 p1 fp16 channels-last weight
    [K, K, 3, 3], K in {32, 48};
  - `conv_tc` keeps its own CUTLASS / gconv2 choice (`_tc_narrow`).
- `hrnet.model.Kernels` calls `to_halo3` when the card lists `halo_conv`. It replaces 64 nodes in every HRNet variant.
- Not applied to `hrnet-w48-fcn-ade20k` (mmseg). Its convs are `seg_conv` CUTLASS convs with an fp32 epilogue on
  another path, so a port there is a separate bit contract.

## Microbench (`mb.py` -> `mb.log`, us per call, median of 7 x 30, act ReLU)

| shape (N x C x H x W) | CUTLASS conv_fused | gconv2 | halo 4x3 warps |
|---|---|---|---|
| 16x32x64x48 + res | 42.0 | | **19.9** |
| 16x32x64x48 | 42.1 | 25.3 | **19.5** |
| 16x32x96x72 + res | 87.9 | | **36.5** |
| 1x32x270x480 + res | 103.0 | | **44.7** |
| 3x32x61x45 + res | 19.5 | | 19.7 (launch floor) |
| 16x48x64x48 + res | 60.4 | | **46.3** |
| 16x48x64x48 | 59.7 | 87.6 | **41.1** |
| 16x48x96x72 + res | 127.1 | | **99.4** |

- Tiles of 8x1, 4x2 and 6x2 warps were also tried. 4x3 was best or within 2 % on every HRNet shape, so the library
  keeps only 4x3.
- A 2-stage (double-buffered) variant and 16-warp tiles for C = 48 exceed the 99 KB shared memory limit.
- C = 64 was 1.8-2x slower than CUTLASS and was dropped.
- Every variant is bit-equal to its reference (torch.equal) for act 1 and 3, with and without residual, odd sizes
  included.

## A/B whole call (`ab.py`, one model per process)

- Protocol: first call, 3 warm-ups, peak reset, median of 3 x median of 5.
- Bench input 1080x1920 with 15 person crops; rows are in `ab.jsonl`.

| ref | before ms | + halo_conv ms | gain | TRT ms (table h) | first call s | peak over resident MiB (both) |
|---|---|---|---|---|---|---|
| hrnet-w32 | 8.372 | **7.462** | -10.9 % | 5.18 | 0.269 -> 0.267 | 29.0 |
| hrnet-w32-384 | 15.827 | **13.635** | -13.8 % | 10.67 | 0.264 -> 0.270 | 61.5 |
| hrnet-w48 | 13.186 | **11.957** | -9.3 % | 9.46 | 0.203 -> 0.199 | 28.4 |
| hrnet-w48-384 | 27.529 | **25.226** | -8.4 % | 22.28 | 0.215 -> 0.215 | 61.5 |

- Keypoints and keypoint scores are **bit-equal** to before for the bench input and 2 random images, in all 4 refs.
- Resident memory is unchanged.

## Exactness and tests (`q201.sh` -> `golden.log`)

- GPU goldens `-k "test_gpu and hrnet"` with SEGON=halo_conv: 10 passed.
  - The numbers equal the card path, since the outputs are bit-equal.
  - hrnet-w32-384 kernels keypoints mean 0.101 / p99 2.16 px, bound 0.32 / 4.8.
- test_pose_hrnet on GPU with SEGON=halo_conv: 12 passed.
- New GPU test `test_kernel_fuzz::test_halo_conv` (0.19 s worst): bit-equal to `conv_fused` and `gconv2`.
  - Covers every act, residual, odd sizes, channel-slice input and output.
  - 6 seeds pass; the conv_fused fuzz tests still pass.
- CPU light (policy, contract, docs, kernel_fuzz, optimize, pose_hrnet): 2959 passed, 243 skipped.

## Enabling

Add `halo_conv` to the hrnet card's `[modes.kernels]` and re-record the `[validated]` builds. The outputs are
bit-equal, so the goldens do not move.
