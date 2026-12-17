# resize_cat_px: decoder resize + skip concat with one channel pack per thread (LOG 190)

New unpublished lib `resize_cat_px`, gated off: no card lists it. Its one kernel, `resize_cat8`, replaces the pinned
`resize_cat@60f9273249a3`, which is left unchanged, in `matting._decoder.fuse_resize_cat`. The users are u2net, u2netp
and isnet. Outputs are bit-equal to resize_cat.

Base f952d0b98 (code uncommitted at measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Kernel

- **Layout.** Each block has `packs * R` threads: packs = (C + K) / 8 and R = 256 / packs output pixels of one output
  row. The grid is (row blocks, output rows, batch), so no thread divides an index.
- **Work per thread.** Each thread writes one 16-byte output pack:
  - a skip pack: one 16-byte copy;
  - an upsampled pack: four 16-byte gathers and 8 blends.
- **What it replaces.** resize_cat runs a linear grid over half2 elements. For every 4 bytes it pays a 64-bit `% (c+k)`
  and `/ (c+k)`, then `/ ow % oh`, two float divisions and four 4-byte gathers.
- **Resources.** 40 regs, no stack (sm_120).
- **Same bits: contraction.** A first build with the same `(1 - t) * a + t * b` source differed on 276 of 300 random
  non-2x shapes (`mb.log`); 2x U-Net steps were equal because their blend products are exact.
  - The pinned build (sm_120 SASS) contracts the three blends differently:
    - y0 row: `fma(t, b, (1 - t) * a)`;
    - y1 row and vertical blend: `fma(1 - t, a, t * b)`.
  - The kernel writes these with `__fmaf_rn` / `__fmul_rn`. The coordinate arithmetic is the same source.
  - Result: 0 of 300 random shapes differ (up and down, any ratio, 1-pixel sides).
  - The contraction comes from the arch-independent PTX, so other archs should match too. Only sm_120 is checked.
- **Fallback to resize_cat:**
  - channels % 8, more than 1024 packs, empty maps, more than 65535 rows or batch;
  - not 16-byte aligned, not channels-last.
- **Tried and dropped.** Two pixels per thread (`resize_cat8x2`, `mb3.log`): isnet 766 -> 760 us, u2net 258 -> 256,
  u2netp 211 -> 212. No gain worth a second kernel.

## GPU time per call shape (`mb.py 1080 1920` -> `mb_final.log`)

CUDA-graph replays of 20 calls, median of 7. Totals are weighted by the call count, in us per forward.

| model (33 calls) | resize_cat | resize_cat_px | bit-equal |
|---|---|---|---|
| u2net | 535.7 | 256.8 | all shapes |
| u2netp | 364.9 | 211.9 | all shapes |
| isnet-general-use | 1337.4 | 768.3 | all shapes |

- L2-resident shapes run 2.5-4x faster, e.g. (1,32,160²)+(1,32,320²) 83 -> 23 us.
- Maps over L2 are DRAM-bound and gain 1.2x:
  - (1,64,160²)+(1,64,320²): 138 -> 112 us;
  - (1,64,256²)+(1,64,512²): 354 -> 292 us, about 83 % of DRAM bandwidth.

## Whole-call A/B (`ab.py` -> `ab.jsonl`)

`ab.py` patches the card to list `resize_cat_px`. Graphs are on for both sides through the `allows` patch.

Protocol:
- off then on in one process (ONFIRST=1 reverses the order);
- first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5;
- outputs compared bit for bit on the bench input and 3 random inputs.

| ref | input | off ms | on ms | change | peak over resident | outputs |
|---|---|---|---|---|---|---|
| u2net | 1080x1920 | 4.373 | 4.095 | -6.4 % | 10.3 -> 10.3 MiB | 4 bit-equal |
| u2netp | 1080x1920 | 2.455 | 2.283 | -7.0 % | 10.3 -> 10.3 MiB | 4 bit-equal |
| isnet-general-use | 1080x1920 | 8.891 | 8.312 | -6.5 % | 128.0 -> 128.0 MiB | 4 bit-equal |

Supporting runs (`ab_prelim_787e88b2699e.jsonl`):
- The preliminary build also carried the dropped x2 kernel; its `resize_cat8` is the same code.
- isnet gave the same result.
- With on first: u2net 4.375 -> 4.111 and isnet-general-use 8.901 -> 8.303.

Before this change, TRT ran u2net at 1080p in 3.07 ms and isnet in 6.7 ms (table_i).

## Tests

- **Fuzz** (`test_kernel_fuzz::test_resize_cat_px`, new): bit-equal to resize_cat.
  - Random cases: batch 1-2, 8-512 channels on each side, any sizes from 1 to 120, so up and down at any ratio.
  - A U-Net 2x step and odd sizes.
  - Fallbacks: channels % 8, a 4-byte-aligned skip, NCHW input.
  - 12 seeds passed, 0.15-0.6 s each.
- **Targeted:**
  - u2net, isnet, resize_cat, manifest and kernel lib tests: 385 passed.
  - Policy and contract: 2865 passed.

## Enabling (not done, owner decision)

1. Add `resize_cat_px` to the u2net and isnet cards' kernels lists.
2. Re-pin the graph profiles: the kernel set is part of the `allows` key.
3. Update the golden kernel tags.
