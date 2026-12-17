# sr_conv tile rule: cfg 4 for 33-64 output channels (2026-12-05)

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1; code before = 925ffdc85 (rule cfg 9),
after = 4ab62f591 (rule cfg 4). sr_conv binary unchanged (sr_conv@131811dfa1c4:sm_120): only the Python tile choice.

## Microbench (mb_cfg.py C K H W [CFGS]; CUDA events, median of 3 x median of 5 x 10 calls; dense NHWC input)

| conv | epilogue | cfg 4 ms | cfg 9 ms | cuDNN hacc conv+bias ms |
|---|---|---|---|---|
| 48 -> 48, 512^2 | bias / PReLU / SiLU / gate | 0.271 / 0.283 / 0.311 / 0.354 | 0.304 / 0.331 / 0.361 / 0.449 | 0.429 |
| 64 -> 64, 512^2 | bias / PReLU / SiLU / gate | 0.302 / 0.312 / 0.343 / 0.388 | 0.338 / 0.368 / 0.397 / 0.474 | 0.504 |
| 64 -> 64, 1080x1920 | bias / PReLU / SiLU / gate | 2.498 / 2.550 / 2.701 / 2.992 | 2.576 / 2.772 / 3.017 / 3.635 | 3.729 |
| 192 -> 64, 512^2 | leaky / gate | 0.827 / 0.901 | 0.872 / 0.934 | 0.951 |
| 32 -> 32, 512^2 | bias | 0.163 (cfg 2: 0.190) | - | 0.131 |

All of cfg 2/3/4/7/8/9 gave max |diff| 0 against cfg 9 (same summation order); cfg 1/5/6 (K tile 64) differ by rounding.

## Whole models (rules.py REF H W: one process, the three rules interleaved, 4 warm-ups each, median of 3 rounds x
median of 5; rules.jsonl). current = cfg 9 for 33-64; k48_64 = cfg 4 for 33-64 (adopted); k64 = cfg 4 also for <= 32

| model | input | current ms | k48_64 ms | k64 ms | max |diff| |
|---|---|---|---|---|---|
| span-x4 | 512x512 | 9.278 | 7.876 | 7.899 | 0 |
| span-x4 | 1080x1920 | 70.421 | 62.240 | 62.334 | 0 |
| span-x2 | 512x512 | 8.729 | 7.347 | 7.370 | 0 |
| realesr-general-x4v3 | 512x512 | 13.252 | 12.031 | 12.066 | 0 |
| realesr-general-x4v3 | 1080x1920 | 98.298 | 90.879 | 90.964 | 0 |
| realesrgan-x4plus | 256x256 | 53.517 | 52.952 | 54.190 | 0 |
| realesrgan-x4plus-anime-6b | 512x512 | 68.635 | 68.178 | 70.045 | 0 |
| realesrgan-x2plus | 512x512 | 53.526 | 52.960 | 54.179 | 0 |
| film | 544x960 | 52.696 | 52.534 | 52.567 | 0 |
| gimm-vfi-r | 544x960 | 209.997 | 209.545 | 209.956 | 0 |
| inspyrenet | 1024x1024 | 47.238 | 46.981 | 46.956 | 0 |

TRT references (table_i, 512): span-x4 8.28 ms, realesr-general-x4v3 11.91 ms: span-x4 kernels now below TRT.
Peak memory unchanged by construction (same buffers, only the launch grid differs).

Tests: goldens (kernels) film, gimm-vfi-r/-r-p, inspyrenet/-fast, realesr-general-x4v3, realesrgan x2/x4/anime, span
x2/x4 pass (--record; FILM and InSPyReNet records gained their missing sr_conv entry); restoration / interpolation /
matting + policy/contract/docs 3083 passed (2 pre-existing test_contract failures); --slow realesrgan / span / compact /
sr_ops / film / inspyrenet 55 passed.

# span kernels tail: conv_1 into its slice, conv_cat bias fused, x4 upsampler on sr_conv, fewer buffers (2026-12-05)

Before = d2c17f215, after = 5b5d4a5b1 (same GPU / torch). Command:
`D=results/kgap_trt/span TAG=tail5 bash results/kgap_trt/lineart/ab.sh span-x4 512 512 span-x2 512 512 span-x4 1080 1920`
(ab.py protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5).

| model | input | before ms | after ms | peak over resident MiB before -> after | max |diff| |
|---|---|---|---|---|---|
| span-x4 | 512x512 | 7.892 | 7.565 | 313.5 -> 217.5 | 0 |
| span-x2 | 512x512 | 7.332 | 7.131 | 241.5 -> 181.5 | 0 |
| span-x4 | 1080x1920 | 62.249 | 59.123 | 2481.7 -> 1721.7 | 0 |

TRT fp16 (table_i, 512): span-x4 8.28 ms / 319 MiB, span-x2 7.98 ms / 243 MiB: kernels now faster and smaller.

Steps, all bit-identical (ab_tail*.jsonl, *_exact.log, ab_tail{2,3}_vs_tail.log):
- conv_1 (3 -> 48, cuDNN) stores its bias add straight into the base slice of the packed buffer (cudnn_hacc
  `epilogue`), no copy; conv_cat's bias fused (`fuse_bias`; the same output here); the x4 upsampler conv (48 -> 48) on
  sr_conv (scale 1: bias only) + pixel_shuffle; x2 (12 channels) keeps cuDNN.
- The gated residual in place from block 3 on (sr_conv mode 4 reads each element's gate before the same thread writes
  it), so the blocks need 3 dense scratch buffers instead of 4; the packed buffer and conv_cat's output freed once read.
- Rejected: tap / mid slices of the packed buffer as the scratch (peak 169.5 MiB at 512, 1342 at 1080p) costs
  +0.45 ms / +3 ms (pixel stride 192 reads / writes; ab_tail2.jsonl).
- Rejected: conv_1 on sr_conv with the input zero-padded to 8 channels (ab_tail.jsonl: 7.52 ms, 0.04 ms faster than
  the adopted step) changes the fp16 sums: span-x2 golden mean 0.00159 -> 0.00193, p99 0.0166 -> 0.0232, and on
  DIV2K 0801-0820 vs portable float32 (div2k_err.py, div2k_err.log) mean 0.000284 -> 0.000291, p99 0.00118 -> 0.00123
  (span-x4 0.000308 -> 0.000316); DIV2K-val every-2 PSNR / SSIM unchanged (acc/, 36.01 / 0.9408, 30.30 / 0.8275).

Note: on the bench's synthetic image span-x2 (all float16 tiers, portable too: diag2.py) has ~400-950 output pixels
with |error| > 0.1 vs float32: an fp16 property of the x2 weights on that image, not of the kernels; real images
(DIV2K) show max 0.022.

Tests: goldens span-x2 / span-x4 kernels pass (records unchanged); test_restoration_span, test_kernel_sr_ops, policy /
contract / docs 2877 passed (2 pre-existing test_contract failures); --slow span 6 passed.
