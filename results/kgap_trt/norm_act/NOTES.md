# norm_act: GroupNorm + SiLU apply with a fixed channel pack per thread (LOG 189)

New unpublished lib `norm_act` (gated off, no card lists it). Its one kernel, `gn_silu_cl`, replaces the apply half of
`group_silu.group_silu` (`group_stats` still computes the statistics). The per-element arithmetic is that of
`normalize_silu8`, and the build flags are the same (no fast-math), so the bits are the same.

Users take it when the card lists `norm_act`:
- codeformer ResBlocks: `prepare_kernels(..., fast_norm=)`.
- waft-stereo resconv InstanceNorm + SiLU: one group per channel.

Base 88139dcc4 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Kernel

- Each block has `packs * r` threads (packs = C / 8, r = 256 / packs pixels). The grid is (pixel blocks, batch).
- Each thread keeps one 16-byte channel pack and loads its mean, rstd, weight and bias once. The loop body is then one
  16-byte load, the arithmetic and one 16-byte store, unrolled 2x.
- normalize_silu8 pays, for every pack: a 64-bit `i % packs` and `i / spatial`, 8 statistics loads and 8 int
  divisions. For L2-resident maps it is limited by that overhead, not by memory.
- Grid size:
  - 8 blocks per SM while the map fits in L2 (the factor loads are amortised over longer-lived threads).
  - 64 per SM above L2 (more loads in flight; DRAM-bound maps come out equal to the old path).
- 68 regs, no stack (sm_120).
- Falls back to `group_silu` for channels % 8, over 2048 channels, a sample of 2^31 elements or more, and 16-byte
  misalignment. NCHW input raises the same ValueError as group_silu.
- Tried and dropped:
  - `__ldcs` loads: slower when the input is reused (the resblock skip).
  - A 4-ahead statistics kernel (`rows_moments_u`): bit-equal, no gain.
  - `affine_silu_cl` (sd2 affine + SiLU): bit-equal and 1.2-1.25x faster in isolation (`mb_l2rule.log`), but lotus 768²
    gained nothing in the whole call (176.468 -> 176.485 ms), so it was removed.

## GPU time (`mb.py` -> `mb_final.log`; CUDA-graph replays of 20 calls, median of 7, us, stats included)

| shape (groups) | group_silu | norm_act | bit-equal |
|---|---|---|---|
| 1x64x512x512 (32) | 252.1 | 234.3 | yes |
| 1x128x256x256 (32) | 75.2 | 43.9 | yes |
| 1x128x128x128 (32) | 22.4 | 16.1 | yes |
| 1x256x64x64 (32) | 14.5 | 11.4 | yes |
| 1x512x32x32 (32) | 12.1 | 11.3 | yes |
| 2x320x96x96 (32) | 55.5 | 34.8 | yes |
| 1x128x96x160 (128, instance norm) | 21.2 | 16.2 | yes |
| 1x256x135x240 (32) | 76.3 | 45.3 | yes |
| 1x512x270x480 (32, over L2) | 1004.5 | 1001.6 | yes |

## Whole-call A/B (`ab.py` -> `ab.jsonl`)

`ab.py` patches the card to list `norm_act` and turns graphs on for both sides through the `allows` patch.

Protocol: off then on in one process (ONFIRST=1 reverses the order); first call, 3 warm-ups, peak reset, median of 3
rounds x median of 5.

| ref | input | off ms | on ms | change | outputs |
|---|---|---|---|---|---|
| codeformer | 512² | 17.846 | 17.162 | -3.8 % | 4 bit-equal |
| codeformer (on first) | 512² | 17.888 | 17.166 | -4.0 % | 4 bit-equal |
| waft-stereo-s | 994x1482 | 195.632 | 192.866 | -1.4 % | 4 bit-equal |
| waft-stereo-s (on first) | 1080x1920 | 290.381 | 287.559 | -1.0 % | 4 bit-equal |
| lotus-normal-d (affine_silu_cl, dropped) | 768² | 176.468 | 176.485 | 0 | 8 bit-equal |

The outputs compared are the bench input plus 3 random inputs.

Peak memory is unchanged. The apply writes the same buffers, and the 44 vs 12 MiB peak difference follows the run
order (allocator growth in whichever side runs first), not the kernel.

## Tests

- `test_kernel_fuzz::test_norm_act` (new): bit-equal to group_silu in and out of place.
  - Random batch, 8-2048 channels and 1-90 sides; 1 / 2 / 8 / 32 / C/8 / C groups.
  - A map over L2.
  - Fallbacks: C = 12 and a 2-byte-misaligned view. NCHW raises.
  - 12 seeds passed, under 1 s each.
- Targeted tests (`-k "norm_act or codeformer or waft or group_silu or policy or contract or kernel_lib or manifest"`):
  3285 passed.
  - One failure that existed before this change: `test_kernels_structure::test_kernels_passes_convert_as_before[waft-stereo-s@1]`.
  - Its record lacks the `Block.forward: 24` override added by 60194d063 (DINOv2 streamed blocks, 2026-12-03).
  - The `_fast_norm` flag is a bool, not a callable attribute, so it does not show up in the structure record.

## Enabling (not done)

1. Add `norm_act` to the codeformer and waft-stereo cards' kernels lists.
2. Re-pin the graph profiles: the kernel set is part of the `allows` key, and codeformer has an APPROVED entry with
   golden kernel tags.
3. Update the golden kernel tags.
