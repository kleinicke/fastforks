# RT-DETR family input on `torch_resize` (LOG 187)

`pil_cl` (gated off) runs `detr_ops.prepare` of `x / 255` in one launch from uint8 RGB levels: Pillow's two fixed-point
passes (bilinear or bicubic taps of `pil_resize.pil_passes`), `/ 255`, float16 channels-last. The RT-DETR kernels
runner (dfine, deim, rtdetrv2, rtdetrv4) uses it when the card lists `torch_resize` (no card does yet) and then asks
the API for uint8 images (`uint8_input`), so the float32 image copy is gone too. Base 68b6eb0d8 (code uncommitted at
measurement), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Kernel

- One block per 32 x 32 output tile (256 threads): tap tables transposed into shared memory, pass one into a uint8
  shared buffer over the tile's pass-two source span (`31 * scale + taps + 2`), pass two into a half tile, coalesced
  channels-last stores. 4 rows x 3 channels per thread in registers (64 regs, no stack).
- Falls back (returns None) for one-pass cases, non-RGB / non-uint8 inputs and spans needing over 64 KiB of shared
  memory (downscales beyond about 20x); the runner then takes `detr_ops.prepare` / the portable step as before.
- Tried and dropped: a region-staging design, `__launch_bounds__(256, 6)`, local-memory accumulators, float input.

## Exactness

`exact.py`: 300 random sizes (every 5th vertical-first, batch 2 every 7th), bilinear and bicubic: 0 of 289 taken cases
differ from `detr_ops.prepare(x / 255)` (11 fall back). Fuzz `test_kernel_fuzz::test_torch_resize` (vs the torch
reference `pil_bilinear` / `pil_bicubic`): 60 seeds passed.

## GPU time (CUDA-graph replays, us, `exact.py` / `scale.py`)

| input -> 640² | pil_cl (uint8) | uint8 -> float + detr_ops | detr_ops 2 passes alone |
|---|---|---|---|
| 400x672 | 15.6 | | 41.5 |
| 800x1344 | 28.2 | 82.5 | |
| 1080x1920 | 34.2 | 120.7 | |
| 1600x2688 | 80.1 | | 160 |
| 2160x3840 | 165.9 | 653 | |

800x1344 -> 1280²: 53.8 vs 159.3. Still about 2-3x above the DRAM floor.

## A/B whole call (`ab.py`, graphs on both sides via the `allows` patch, off then on in one process, uint8 bench input)

| ref | 800x1344 off / on ms | peak over resident MiB | 1080x1920 off / on ms | peak MiB |
|---|---|---|---|---|
| dfine-n-coco | 1.732 / 1.671 (-3.5 %) | 50.9 / 4.9 | 1.728 / 1.679 (-2.8 %) | 62.9 / 4.9 |
| dfine-s-coco | 2.393 / 2.343 (-2.1 %) | 18.8 / 4.9 | 2.400 / 2.353 (-2.0 %) | 30.8 / 4.9 |
| rtdetrv2-s-coco | 2.509 / 2.455 (-2.2 %) | 19.7 / 4.9 | 2.519 / 2.464 (-2.2 %) | 31.2 / 5.4 |

- Detections bit-equal off vs on: bench input plus 4 uint8 COCO images at their own sizes, 4 calls each (51 tensors
  per ref). Rows in `ab.jsonl`.
- The peak drop is the float32 image (and its first-call allocator growth on dfine-n) no longer made.

## Tests

`test_kernel_fuzz::test_torch_resize` (2 RT-DETR cases per seed, 60 seeds) passed; detr_ops / detection models /
kernel fuzz / policy / contract (`-k detr or dfine or rtdetr or deim or torch_resize or policy or contract`): 2884
passed.

## Enabling (not done)

Add `torch_resize` to the rtdetrv2 / dfine cards' kernels list, re-pin the graph profiles (the kernel set is part of
the `allows` key) and update the golden kernel tags.
