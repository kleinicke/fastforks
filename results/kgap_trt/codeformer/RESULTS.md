# CodeFormer kernels: fvm_conv convs and sub-pixel Upsample (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, codeformer@1 kernels mode (CUDA graphs on), 512 x 512 bench input.
Protocol (`results/kgap_trt/waft/ab.py` via `lineart/ab.sh`): first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5. Start: graph 21.96 ms vs TRT 16.29 ms (table_i_2026-12-04).

| step | commit | ms before -> after | resident MiB | peak over resident MiB | golden vs fp32 upstream (mean / p99) |
|---|---|---|---|---|---|
| multiple-of-8 convs on fvm_conv (bias / residual in the epilogue) | c558fd1ef | 21.936 -> 19.515 | 186 -> 186 | 47 -> 47 | 0.00198 / 0.02295 -> 0.00185 / 0.02255 |
| Upsample = one sub-pixel 2x2 conv + interleaving copy, 3x3 weights freed | 3df96429c | 19.492 -> 17.969 | 186 -> 195 | 47 -> 47 | 0.00185 / 0.02255 -> 0.00182 / 0.0226 |
| the same via the shared helpers: `shared.up_deconv` parity weight (taps summed in float64) + `sr_ops.deconv_gather` (interleave + bias in one pass) | 33b0daf1b | 17.896 -> 17.797 | 195 -> 193 | 47 -> 47 | 0.00182 / 0.0226 -> 0.00182 / 0.02264 |

Commands: `D=$PWD/results/kgap_trt/codeformer PY=results/kgap_trt/waft/ab.py TAG=fvm bash results/kgap_trt/lineart/ab.sh codeformer 512 512`
(before 738cc5311 + d99fe05aa state, HEAD 1497f1304), `TAG=up2` (before c558fd1ef). `ab_up.jsonl`: the same step with the 3x3
weights kept (17.976 ms, resident 200 MiB). `TAG=gather` (before 28f20a52d): the shared-helper step; sr_ops@bdc1ebcdeb83
(published) added to the card and the APPROVED pin. Graph-on vs eager identical for both (scratch/graph_parity.py, 4 admitted
calls); the APPROVED pin lists fvm_conv@f1d064e539e1:sm_120. The bench input is noise, so code-index flips make the
before/after max diff large (ab_*_exact.log); the golden face is the accuracy check (re-recorded, tolerance mean 0.02 /
p99 0.25).

## Microbenchmarks (us, median of 7 x 20 calls)

`mb_cf.py`: ResBlock convs, current `cnn_kernels.conv_ep` (cudnn_hacc / CUTLASS + separate affine_act8) vs fvm `conv_fused`:

| conv | conv1 cur | conv1 fvm | conv2+res cur | conv2+res fvm |
|---|---|---|---|---|
| 64->64 @512 | 478 | 311 | 564 | 343 |
| 64->128 @256 | 175 | 136 | 254 | 250 |
| 128->128 @256 | 265 | 250 | 301 | 266 |
| 128->128 @128 | 79 | 75 | 75 | 75 |
| 128->256 @64 | 61 | 39 | 73 | 70 |
| 256->256 @64 | 91 | 69 | 73 | 70 |
| 256->256 @32 | 27 | 21 | 53 | 21 |
| 512->512 @16 | 39 | 22 | 53 | 23 |
| 512->256 @32 | 39 | 37 | 53 | 21 |
| 256->128 @128 | 132 | 136 | 74 | 73 |
| 128->64 @512 | 696 | 567 | 569 | 330 |

`mb_up.py`: Upsample (nearest 2x + 3x3 conv, fvm) vs the sub-pixel form; max error vs fp32 reference in brackets:

| C, in -> out | current | sub-pixel (its conv) | maxerr cur / sub |
|---|---|---|---|
| 512, 16 -> 32 | 79 | 52 (46) | 0.0269 / 0.0171 |
| 256, 32 -> 64 | 94 | 47 (35) | 0.0196 / 0.0141 |
| 256, 64 -> 128 | 359 | 155 (122) | 0.0235 / 0.0141 |
| 128, 128 -> 256 | 477 | 202 (125) | 0.0171 / 0.0120 |
| 128, 256 -> 512 | 1847 | 868 (476) | 0.0168 / 0.0131 |

Second run with the shared helpers (`parity_weight(up_deconv_weight(w))` + `sr_ops.deconv_gather`, the same max error as
the sub-pixel form): 48 / 43 / 132 / 163 / 806 us vs the strided copy 52 / 47 / 155 / 202 / 866 us (same rows).

Profile after both steps (`bprof.py codeformer kernels 512 512`, before the sub-pixel step): 19.50 ms, kernel sum 19.17,
650 launches; fvm convs 11.9 ms, normalize_silu8 2.26, upsample_nearest 1.28 (now gone), rows_moments 1.12, copies 0.46,
transformer adds / GEMMs / attention ~0.7 ms.
