# pad_conv: replicate-padded epilogue stores (MoGe ConvStacks)

Status (2026-12-04, opus-a3abd159): code + build script + bit-exactness tests committed on dev/v0.4.1; the binary is
built locally only (build/kernels/pad_conv, `pad_conv@257900c10f53` since q97: + relu6 / SiLU / hardswish, stride,
fp32-accumulate precise cfgs for shared/precise_conv.py), NOT published. MoGe has it gated off
(`PAD_EPILOGUE = False` in src/fastforks/depth/models/moge/model.py) and the card does not list it.

What: `pad_conv` = a copy of `dpt_fused`'s conv / GEMM / bilinear kernels (same math, same tiles) whose epilogue can
also store the output replicate-padded by 1 (and ReLU'd for the next block), plus an optional second padded store `y2`.
MoGe's ConvStacks then skip the separate `_pad` copy pass in front of every 3x3 replicate conv.

To activate (next agent):
1. `tools/build_kernels.py pad_conv` (all arches) + publish with the next kernel upload (user decides).
2. Set `PAD_EPILOGUE = True`, add `"pad_conv"` to `[modes.kernels].kernels` in src/fastforks/depth/models/moge/card.toml.
3. GPU goldens of the 4 moge refs with `--record` (kernels_validated fails until then), tests/test_pad_conv.py on GPU.

Measured (RTX 5060 Ti, 720x1280, bs 1, median, commit 6554a68e7 + this diff, 2026-12-04, ab2.log / q95.sh):

| ref | base ms | pad_conv ms | base peak MB | pad_conv peak MB | outputs |
|---|---|---|---|---|---|
| moge-2-vits-normal | 28.72 | 25.84 | 374 | 377 | bit-equal |
| moge-2-vitb-normal | 37.47 | 34.77 | 381 | 385 | bit-equal |
| moge-2-vitl-normal | 74.86 | 72.10 | 383 | 391 | bit-equal |
| moge-3-vitl | 146.43 | 143.21 | 429 | 429 | bit-equal |

Expected gain: -2.7 to -3.2 ms per 720p call (-10 % vits, -7 % vitb, -4 % vitl, -2 % moge-3), +3-8 MB peak.
Goldens (kernels, no record) pass for all 4 refs (golden.log); tests/test_pad_conv.py: 18 passed on GPU (tests_gpu.log).

Other users of the same epilogue idea (not wired yet): any DPT-style ConvStack with replicate/zero pad in front of a
3x3 conv (depth_anything_v2 heads use zero pad inside the conv already, so no gain there).
