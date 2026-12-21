# Classification preprocessing on `torch_resize` (LOG 186)

`resize_crop` (gated off) runs the classification preprocessing in one launch, or two for large downscales. The steps are:

- the centre-crop window of the antialiased bilinear or bicubic resize;
- the clamp;
- then either `* 255` or mean / std.

The result is bit-equal to `scale(resize_crop(x, io), io)`. `ClassificationModel` uses it in kernels mode when the card
lists `torch_resize` (no card does yet). Code commit bf208abdb (A/B rows were measured at 892c3cfbe, the same code
uncommitted), RTX 5060 Ti, torch 2.14.1+cu130, 2026-12-06.

## Kernels

- `aa_table` takes a filter flag:
  - Bicubic is ATen's `BicubicFilterFunctor` (a = -0.5) written exactly as ATen writes it. nvcc's default contraction
    then gives bit-equal weights.
  - The support is 2 instead of 1, times max(scale, 1).
- `aa_crop`: one thread per output pixel and channel, computing only the crop window. It runs the clamp, `* mul`, or
  `__fsub_rn` / `__fdiv_rn` mean / std. NaN is kept through the clamp, as in torch.
- `aa_rows`: when `nx * ny > 64` (large downscales), the x pass runs once per needed input row into a float buffer. The
  y pass then reads it with the same fma order, so the result stays exact.
- The 645 resize_crop cases and the weight tables read off an identity resize match bit for bit (`exact.py`). One table
  reports a "difference" of 0.0: that is the sign of zero outside the span, not data.

## GPU time (`pre_probe.py`, CUDA-graph replays, us)

| input | resize / crop | filter | torch | torch_resize |
|---|---|---|---|---|
| 224x224 | 256 / 224 | bilinear | 14.1 | 4.9 |
| 224x224 | 235 / 224 | bicubic | 19.7 | 8.2 |
| 480x640 | 235 / 224 | bicubic | 57.4 | 14.1 |
| 1080x1920 | 256 / 224 | bilinear | 117 | 24.3 |
| 1080x1920 | 235 / 224 | bicubic | 299.6 | 44.6 (direct 2-D only: 156) |
| 1080x1920 | 248 / 224 | bicubic | 270 | 37.0 |

## A/B whole call (`ab.py`, graphs on both sides via the `allows` patch, off then on in one process, ms)

| ref | 224x224 off | on | 1080x1920 off | on |
|---|---|---|---|---|
| resnet18 | 0.524 | 0.511 | 0.590 | 0.549 (-7 %) |
| mobilenet_v3_large | 0.612 | 0.597 | 0.671 | 0.652 (-3 %) |
| tiny_vit_11m_224 | 0.950 | 0.912 | 1.162 | 0.966 (-17 %) |
| convnext_tiny.fb_in1k | 1.082 | 1.052 | 1.316 | 1.069 (-19 %) |

- Logits are bit-equal off vs on. Each ref has 13 outputs: the bench input plus 4 COCO images at their own sizes, 3
  calls each.
- Peak over resident (`ab.jsonl`) is order-dependent: the off side runs first and pays the allocator growth. resnet18
  224 is off 34.5 / on 1.2 MiB. The other refs are within about 1 MiB of each other.
- The torch path allocates the full resized image before cropping. The kernel only writes the 224² fp32 crop, plus
  for big inputs a float row buffer: 3 x about 250 rows x 224 for 1080p.

## Tests

- `tests/test_kernel_fuzz.py::test_torch_resize` gained 3 random classification cases per seed:
  - crop 0 / 224 / 299 / 384;
  - imagenet / 0-255 / 0-1 io;
  - bilinear / bicubic;
  - images of 60..1400 px.

  60 seeds passed in 6.4 s.
- Declarations / bounds / structure / kernels / policy / contract / classification_graphs / wd_tagger: 3523 passed.
- Docs / testuser / review: 167 passed. The 2 failures are pre-existing and unrelated: `test_flipped_sam_box_raises`
  and `test_fork_warning_once`, both from a SimpleNamespace stub missing an attribute.

## Enabling (not done)

1. Add `torch_resize` to the classification cards' `[modes.kernels] kernels`.
2. Re-pin the measured graph profiles.
3. Update the golden kernel tags.
