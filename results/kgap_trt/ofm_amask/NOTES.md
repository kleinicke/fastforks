# Decoder attention masks from resized features (OneFormer / Mask2Former kernels mode)

Commit: see LOG 226 (base 1c5a754c3). GPU: RTX 5060 Ti 16 GB. Date: 2026-12-07.
Command: `systemd-run --user --wait -p MemoryMax=20G results/kgap_trt/ofm_amask/q0.sh` (A/B via `ab.py`, BEFORE=1 = old head masks).

Each decoder prediction head formed full-size masks `E F` (Q x C x H/4 x W/4 einsum) and resized them to the next layer's
attention size. Only the last head's full-size masks are an output; bilinear resizing is linear, so the earlier heads'
attention masks are `E resize(F)`: the mask features are resized once per call per attention size (3 sizes) and the
einsum runs at the small size. Same threshold (`sigmoid < 0.5`); fp16 rounding differs slightly, labels identical.

| model, input | card before | card new | +swin_attn before | +swin_attn new |
|---|---|---|---|---|
| oneformer 1080x1920 | 70.75 | 68.95 | 65.06 | 63.13 |
| oneformer 480x640 | 42.99 | 41.60 | 38.29 | 37.02 |
| mask2former 1080x1920 | 48.70 | 48.00 | 42.99 | 42.30 |
| mask2former 480x640 | 38.05 | 37.99 | 33.30 | 33.17 |

ms, median of 3 rounds x median of 5. Peaks unchanged (+-0.7 MiB), first call unchanged, labels 0 differing on 3 inputs
(bench + 2 random). Goldens pass (SEGON '' and swin_attn). Rules: only the known pre-existing test_flipped_sam_box_raises
(-x stops there). Mask2Former gains less: its heads were already cheaper (no class head work on full masks).
