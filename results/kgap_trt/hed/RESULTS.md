# edges: hed kernels (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode)

Code commit ba69c2619 (dev/v0.4.1); before = 7d8b12e26 (`git archive HEAD`, results/kgap_trt/lineart/ab.sh).

## Profile (before, results/kgap_trt/lineart/prof.py hed kernels 1080 1920)

8.13 ms (site compile 8.25, TRT 4.96): cutlass fused convs 2.77 ms + cuDNN first conv 0.68 ms, 13 unfused ReLU clamps
0.96 ms, native max pools 0.78 ms, `affine_act8` 0.57 ms, portable detect resize ~0.9 ms (CPU-style index kernels).

## Change

The detect resize on CUDA (`to_detect_cuda`, equal to `to_detect` here); `x - norm` (fp32) packed to 8 channels
(`input_nhwc8`, first conv weight zero-padded 3 -> 8); each 3x3 conv one `fvm_conv` `conv_fused` with bias + ReLU in
the epilogue; `fvm_conv` max pools; the 1-channel projections stay cuDNN (an 8-channel padded projection on
conv_fused was slower, 4.81 vs 4.66 ms). Original weights used in place (no second copy).
Prototype (proto.py, network + side fusion at 512 x 896): 6.90 -> 4.66 ms; detect 0.92 -> 0.22 ms.

## A/B (ab.py: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; ab_2026-12-05hd1.jsonl)

Command: `TAG=2026-12-05hd1 bash results/kgap_trt/lineart/ab.sh hed 1080 1920 hed 1024 1024 hed 480 640`

| input | before ms | after ms | resident MiB | peak over resident MiB | first call s |
|---|---|---|---|---|---|
| 1080x1920 | 8.137 | 5.154 | 52 -> 52 | 150.1 -> 125.2 | 0.157 -> 0.195 |
| 1024x1024 | 4.356 | 3.119 | 41 -> 41 | 87.1 -> 71.9 | 0.142 -> 0.211 |
| 480x640 | 5.873 | 4.318 | 32 -> 32 | 112.9 -> 93.7 | 0.112 -> 0.208 |

1080x1920: 5.15 ms vs site TRT 4.96 (1.04x), compile 8.25. First call +40-100 ms (fvm_conv library load).

Exactness (edges in [0, 1], ab_2026-12-05hd1_exact.log): max <= 4.2e-3 (480x640, upscaled detect), mean <= 1.9e-4,
p99 <= 1.9e-3. GPU goldens hed portable + kernels pass (re-recorded, p99 9.8e-4); tests/test_edges_hed.py --slow
3 passed; policy/contract/docs: edges --slow 67 passed, fast 2856 passed (2 pre-existing mlx contract failures).
