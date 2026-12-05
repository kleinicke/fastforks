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
