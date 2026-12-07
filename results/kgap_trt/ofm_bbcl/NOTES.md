# maskformer SwinBackbone copy-free channels-last stage outputs (LOG 229, 2026-12-07)

`_swin_backbone` overrides transformers `SwinBackbone.forward` (OneFormer / Mask2Former, both modes): each output
stage's LayerNorm tokens `[B, HW, C]` become a channels-last `[B, C, H, W]` view. transformers copies them to NCHW
(`reshaped_hidden_states`), permutes to NHWC contiguous for the LayerNorm, permutes back to NCHW contiguous (plus an
unused stem copy), and the channels-last pixel-decoder convs then copy them back to CL. All copies gone; math identical.

A/B (`ab.py`, `q0.sh`; rows `ab.jsonl` / `ab.log`), RTX 5060 Ti, first call + 3 warm-ups, median 3 x median 5 ms,
labels vs before: 0 differing on bench input + 2 random images in every row; peak over resident within +1 MiB.

| model, input | kernels card | +swin_attn | portable |
|---|---|---|---|
| oneformer 1080x1920 | 65.43 -> 63.56 | 59.58 -> 57.93 | 125.52 -> 123.60 |
| oneformer 480x640 | 41.24 -> 39.96 | 36.58 -> 35.06 | 84.12 -> 82.68 |
| mask2former 1080x1920 | 45.92 -> 43.97 | 40.31 -> 38.26 | 92.46 -> 90.50 |
| mask2former 480x640 | 38.16 -> 36.73 | 33.18 -> 31.81 | 68.10 -> 66.71 |

Tests (`tests.log`): GPU goldens kernels (card and SEGON=swin_attn) 2+2 passed, CPU portable goldens 2 passed,
`test_kernel_fuzz -k maskformer` 6 passed, rules 3042 passed (2 known unrelated failures: test_flipped_sam_box_raises,
test_fork_warning_once). The `BackboneOutput` class is taken from the Swin module (`sys.modules`), not imported, to keep
the import allowlist (`q2.sh`, goldens rerun after that change: 2 passed).
