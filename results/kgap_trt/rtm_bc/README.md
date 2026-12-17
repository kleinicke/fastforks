# rt-monster++ kernels: fused BasicConv LeakyReLU epilogue, fp16 lookups and cats (2026-12-04, opus-a3abd159)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode, bench inputs, eager (CUDA graph off), median of 7 x 5 calls.
Capped units under gpulock-low. Base: commit 84012338a; new: the working tree (`change.diff`).

The changes:

1. `kernels/inference.py`. `BasicConv` and `BasicConv_IN` call `nn.LeakyReLU()(x)` inline, which is a separate pass
   over every activation (~470 MB per call at 994x1482). They now run conv + BN + LeakyReLU(0.01) as one `conv_ep`
   epilogue, and conv + InstanceNorm + LeakyReLU through `cnn_kernels.instance_norm(..., act)`. This is not bit-equal:
   the leaky slope is now applied in fp32 before the fp16 rounding.
2. `net/inference.py`. `_lookup` writes its cat straight into the features' dtype (`cat(out=fp16)`), with no fp32 cat
   followed by a half cast. This is bit-equal (`tests/test_stereo_monster_gwc.py::test_lookup_in_fp16_matches_fp32_cast`).
3. `net/update.py:127/603`. `disp` is cast to the features' dtype before the encoder cats, so there is no fp32 promotion
   of the 128-channel cat. This is bit-equal: the following convs round to fp16 anyway.

## Process A/B, all three changes (`ab_proc.py`, `ab_proc.log`)

| input | base ms | new ms | peak alloc base -> new | peak reserved base -> new |
|---|---|---|---|---|
| 994x1482 | 54.61 / 54.62 | 52.63 / 52.66 | 976 -> 897 MB | 1108 -> 1000 MB |
| 1080x1920 | 82.47 / 82.57 | 79.43 / 79.58 | 1327 -> 1223 MB | 1526 -> 1390 MB |

The outputs differ by at most 0.023 px (mean 0.0012 px, p99 0.005 px). TRT is 44.1 ms at 994x1482.

## In-process A/B, change 1 alone (`ab.py`, `ab.log`)

| input | base ms | new ms |
|---|---|---|
| 994x1482 | 53.53 / 53.68 | 52.66 / 52.70 |
| 1080x1920 | 81.08 / 81.05 | 79.50 / 79.53 |

## Tests

- `tests_golden.log`: `test_golden.py::test_gpu[rt-monster-plusplus-mix-all@1-portable|kernels]` pass.
- `tests_cpu.log`: the new `test_lookup_in_fp16_matches_fp32_cast[None|8]`.
- `struct.log`: the module structure after the change. `tests/test_kernels_structure.py` now counts the
  `BasicConv.forward` / `BasicConv_IN.forward` overrides.
