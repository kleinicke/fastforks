# DeDoDe v2 kernels: refiner convs on narrow CUTLASS (2026-12-06, RTX 5060 Ti)

Change: `_dedode_kernels.prepare` routes the ConvRefiner convs with >= 32 channels (was the `fuse_narrow` default)
to CUTLASS with the BN + ReLU epilogue fused (no cuDNN conv + separate affine pass). Base commit 6a75f6195.

Command: `TAG=2026-12-06<tag> D=results/kgap_trt/dedode PY=results/kgap_trt/loftr/ab.py CMP=results/kgap_trt/dedode/cmp.py
bash results/kgap_trt/lineart/ab.sh dedode-v2-b 768 1024` (before = HEAD src, after = working tree; first call,
3 warm-ups, peak reset, median of 3 rounds x median of 5; capped unit under gpulock-low).

| variant (dedode-v2-b, 768x1024) | ms | first call s | peak over resident MiB | file |
|---|---|---|---|---|
| before (HEAD) | 159.41 | 0.519 | 900.9 | ab_2026-12-06n32.jsonl |
| fuse_narrow min 64 | 151.55 | 0.511 | 900.9 | ab_2026-12-06narrow.jsonl |
| **fuse_narrow min 32 (kept)** | **150.40** (-5.7 %) | 0.511 | 900.9 | ab_2026-12-06n32.jsonl |
| fvm_conv dwconv for the depthwise 5x5 (rejected) | 158.99 | 0.38 | 900.9 | ab_2026-12-06dw.jsonl |

Exactness (not bit-exact, fp32 accumulation in CUTLASS vs cuDNN): keypoint recall 0.9994 / 0.9995, matches 7881 vs
7881, 99.91 % of matches within 1 px, max score diff 0.28 (`*_exact.log`). Goldens pass: dedode-v2-b / dedode-v2-g
kernels + kernels_validated, loma-b/b64/b128/l/g/r kernels + kernels_validated (loma uses the same prepare).

Left: a fused depthwise 5x5 + BN + ReLU kernel (new binary) would save ~14 ms (roofline ~11 ms vs ~25 ms of cuDNN
depthwise + affine); the fvm `dwconv_tw<2>` path is slower than cuDNN (32 vs 15.3 ms + affine).
