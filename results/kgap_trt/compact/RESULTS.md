# Restoration output cast + clamp in one pass; compact's last conv on sr_conv (2026-12-05)

GPU NVIDIA GeForce RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.4.1; before = 4c7e3ddd3, after = 257fddcff.
Protocol: lineart/ab.py (first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5), same synthetic input.
Command: `D=results/kgap_trt/compact TAG=tail bash results/kgap_trt/lineart/ab.sh realesr-general-x4v3 512 512 span-x4 512 512`

## Changes

1. `RestorationModel._pass.finish` (all restoration models, torch path): `_check_outputs(cast=False)` then
   `torch.clamp(out, zero_f32[1], one_f32[1])`; one-element float32 bounds promote the result to float32 in the clamp
   pass, so the float16 map is no longer copied to float32 first (one full-size pass and buffer fewer).
2. compact kernels: the last conv (64 -> 48 channels) on `sr_conv` with the bias in the identity epilogue (scale 1.0)
   instead of cuDNN fp16-acc + a separate bias add (8-aligned channels; else the old path).

Microbench (mb_tail.py, 512x512 realesr-general tail): last conv 0.623 -> 0.318 ms (max |diff| 7.3e-4 on a 0.30 max);
output step 0.468 -> 0.217 ms, equal values, same strides.

## A/B (512x512, ab_tail.jsonl, ab_tail_exact.log)

| model | before ms | after ms | first call s | peak over resident MiB | max |diff| |
|---|---|---|---|---|---|
| realesr-general-x4v3 | 13.00 | 12.73 | 0.052 -> 0.028 | 168.0 -> 120.0 | 0 |
| span-x4 | 9.46 | 9.19 | 0.058 -> 0.057 | 313.5 -> 313.5 | 0 |

TRT reference (table_i): realesr-general-x4v3 11.91 ms, span-x4 8.28 ms at 512.

Tests: goldens realesr-general-x4v3 / span-x2 / span-x4 kernels pass (--record); tests/test_restoration_*.py +
policy/contract/docs 3006 passed (2 pre-existing test_contract failures); --slow compact/span/lama/load_file/realesrgan
47 passed.
