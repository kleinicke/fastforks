# Real-ESRGAN kernels: upsampling as parity conv + deconv_gather (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, kernels mode, 512 x 512 bench input. Protocol (`results/kgap_trt/waft/ab.py` via
`lineart/ab.sh`): first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Commit 13c9ae5d6 (before 24d818dc1).

Each nearest 2x + 3x3 conv (+ bias + LeakyReLU 0.2) ran as one cuDNN fp16-accumulate stride-2 transposed conv +
`sr_ops.bias_activation`; now as the 2x2 parity conv (`shared.up_deconv.parity_weight`, cudnn_hacc) + one
`sr_ops.deconv_gather` pass (interleave + bias + leaky). The tail stripe budget drops 64 -> 56 MiB so the transient
parity output (4K channels at (H + 1) x (W + 1)) costs no peak.

| model | ms before -> after | resident MiB | peak over resident MiB | golden p99 px |
|---|---|---|---|---|
| realesrgan-x4plus | 213.912 -> 211.414 | 35 -> 35 | 305.5 -> 305.5 | 0.01326 -> 0.01327 |
| realesrgan-x4plus-anime-6b | 71.097 -> 68.132 | 12 -> 12 | 305.5 -> 305.5 | 0.00871 -> 0.00874 |
| realesrgan-x2plus | 53.498 -> 52.943 | 35 -> 35 | 165.6 -> 161.1 | 0.00752 -> 0.00754 |

(mean px unchanged; which p99 belongs to which variant: see golden.toml.) `ab_gather.jsonl`: the 64 MiB stripe budget
(x4plus 210.29, anime-6b 67.43, x2plus 52.58 ms, but x2plus peak 165.6 -> 178.8 MiB): rejected for the peak.
Commands: `D=$PWD/results/kgap_trt/realesrgan PY=results/kgap_trt/waft/ab.py TAG=gather56 bash results/kgap_trt/lineart/ab.sh
realesrgan-x4plus 512 512 realesrgan-x4plus-anime-6b 512 512 realesrgan-x2plus 512 512` (and `TAG=gather`).

## Microbenchmark (`mb_up.py`, us, median of 7 x 20 calls; max error vs float32)

| C, H x W in | cuDNN deconv + bias_act | fvm parity + gather | hacc parity + gather | maxerr cur / fvm / hacc |
|---|---|---|---|---|
| 64, 128x128 | 89 | 58 | 64 | 0.0038 / 0.0033 / 0.0038 |
| 64, 256x256 | 411 | 335 | 283 | 0.0055 / 0.0042 / 0.0042 |
| 64, 512x512 | 1737 | 1316 | 1154 | 0.0044 / 0.0043 / 0.0043 |
| 64, 1024x1024 | 6982 | 5222 | 4629 | 0.0049 / 0.0055 / 0.0055 |
| 64, 270x480 | 922 | 659 | 567 | 0.0044 / 0.0041 / 0.0041 |
| 512, 96x96 | 1037 | 1109 | 1116 | 0.0101 / 0.0103 / 0.0103 |
| 512, 192x192 | 4596 | 4544 | 4368 | 0.0133 / 0.0122 / 0.0122 |
| 256, 384x384 | 5521 | 5393 | 5174 | 0.0087 / 0.0098 / 0.0098 |
| 512, 64x64 | 477 | 485 | 577 | 0.0107 / 0.0107 / 0.0055 |
| 512, 128x128 | 1978 | 2044 | 1961 | 0.0110 / 0.0121 / 0.0121 |
| 256, 256x256 | 2429 | 2404 | 2296 | 0.0084 / 0.0085 / 0.0085 |

The 256 / 512-channel rows are the SD2 VAE decoder upconv shapes (`shared/sd2/net/fast.py`): within +-5 % of cuDNN
plus a transient parity buffer the size of the output, so that path stays on the cuDNN transposed conv.

## Generic deconv -> parity rule (rejected, 2026-12-05)

`mb_deconv.py` (commit d8c6bbfde tree, RTX 5060 Ti): stride-2 4x4 transposed conv without bias, cuDNN `deconv_half_acc` vs
hacc 2x2 parity conv + `sr_ops.deconv_gather`, us (median of 7 x 20 calls):

| C -> K, input | cuDNN deconv | parity + gather |
|---|---|---|
| 32 -> 32, 540x960 | 1450 | 1134 |
| 64 -> 64, 540x960 | 2100 | 2290 |
| 128 -> 128, 270x480 | 953 | 1487 |
| 64 -> 32, 540x960 | 2088 | 1227 |
| 96 -> 96, 256x256 | 701 | 497 |

Geometry-dependent either way; the realesrgan / codeformer gains come from fusing bias + activation into the gather and
from replacing nearest 2x + 3x3 conv, not from the parity conv itself. No blanket rewrite of ConvTranspose2d.
