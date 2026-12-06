# matting: isnet kernels max pools on fvm_conv (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode)

Code commit 2c01c5900 (on dev/v0.4.1); before = ba69c2619 tree (`git archive HEAD`, ab.sh).

## Profile (before, 1080x1920, prof.py)

isnet 10.56 ms (site TRT 6.70): 33 native `max_pool_forward_nhwc` fp16 max pools 0.84 ms (about 4x slower than fvm_conv
`maxpool_nhwc8`), resize_cat 33x, igev affine_act8 epilogues of the dilated convs, 11 fp16 RSU residual adds 0.65 ms.

## Change

`_d1_only` runs `fastforks._optimize.cnn.replace_maxpool` on the traced graph: every MaxPool2d(2, 2, ceil_mode=True) is
one fvm_conv `maxpool`.

## A/B (ab.py: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; ab_2026-12-05mp1.jsonl)

Command: `TAG=2026-12-05mp1 bash results/kgap_trt/lineart/ab.sh isnet 1080 1920 isnet 1024 1024 isnet 480 640 isnet-general-use 1080 1920`

| ref | input | before ms | after ms | resident MiB | peak over resident MiB | first call s |
|---|---|---|---|---|---|---|
| isnet | 1080x1920 | 10.558 | 9.896 | 111 -> 111 | 135.9 -> 135.9 | 0.074 -> 0.074 |
| isnet | 1024x1024 | 10.368 | 9.690 | 101 -> 101 | 132.0 -> 132.0 | 0.073 -> 0.075 |
| isnet | 480x640 | 10.398 | 9.733 | 93 -> 93 | 129.2 -> 129.2 | 0.093 -> 0.098 |
| isnet-general-use | 1080x1920 | 10.560 | 9.920 | 111 -> 111 | 135.9 -> 135.9 | 0.072 -> 0.074 |

Bit-exact (ab_2026-12-05mp1_exact.log: max 0). GPU goldens isnet + isnet-general-use portable + kernels pass
(re-recorded: fvm_conv in the validated kernels); tests/test_matting_isnet.py --slow 2 passed; policy/docs
-k "isnet or matting or kernels_match" --slow 127 passed; fast policy/contract/docs 2856 passed (2 pre-existing mlx
contract failures).

## u2net / u2netp / u2net-human-seg (commit 6ed032998)

Same swap in `_alpha_only`. First try ran u2netp 2.87 -> 8.87 ms: fvm_conv in the launched libraries no longer matched
the `_core/_measured_graphs.py` resource pins, so Linux CUDA-graph admission failed (eager). `_U2NET_KERNELS` now lists
fvm_conv@f1d064e539e1 (same procedure as the igev re-pin f8ec67432): scratch/graph_parity.py, graph-admitted vs forced
eager, bit-identical at every pinned size (u2netp 512x768 / 1080x1920, u2net 512x768 / 1080x1920, u2net-human-seg
1080x1920; 4 admitted calls each).

Command: `TAG=2026-12-05mp2 bash results/kgap_trt/lineart/ab.sh u2netp 1080 1920 u2netp 512 768 u2net 1080 1920 u2net 512 768 u2net-human-seg 1080 1920`
(ab_2026-12-05mp2.jsonl; graph env, both sides graph-admitted)

| ref | input | before ms | after ms | resident MiB | peak over resident MiB | first call s |
|---|---|---|---|---|---|---|
| u2netp | 1080x1920 | 2.877 | 2.580 | 27 -> 27 | 18.2 -> 18.2 | 0.118 -> 0.121 |
| u2netp | 512x768 | 2.757 | 2.461 | 7 -> 7 | 6.5 -> 6.5 | 0.118 -> 0.121 |
| u2net | 1080x1920 | 4.957 | 4.525 | 111 -> 111 | 18.2 -> 18.2 | 0.078 -> 0.066 |
| u2net | 512x768 | 4.849 | 4.414 | 93 -> 93 | 6.5 -> 6.5 | 0.099 -> 0.102 |
| u2net-human-seg | 1080x1920 | 4.971 | 4.533 | 111 -> 111 | 18.2 -> 18.2 | 0.065 -> 0.067 |

Site TRT 1080x1920: u2netp 1.87, u2net 3.07 ms. Bit-exact (ab_2026-12-05mp2_exact.log: max 0). GPU goldens u2net,
u2netp, u2net-human-seg portable + kernels pass (re-recorded); tests/test_matting_u2net.py --slow 7 passed (fixed the
stale `resize_cat` import of test_alpha_graph_fuses_decoder_skips); test_linux_graph_defaults --slow 30 passed;
policy/docs -k "u2net or matting or kernels_match" --slow 127 passed; fast policy/contract/docs 2856 passed (2
pre-existing mlx contract failures). Goldens need `FF_TEST_DEFAULT_CACHES=1` here: the Google Drive download of
u2net.pth returns a different file (721fec9f...) into the isolated test cache.

Remaining u2net gap: RSU residual adds (relu then add) cannot join the cudnn_hacc epilogue; the gated fvm_conv relu+add
epilogue would cover them (owner decision).

## 2026-12-06: RSU residual adds in the CUTLASS epilogue (commit 4f4577a3b)

RTX 5060 Ti, kernels mode, `TAG=2026-12-06res_final D=$PWD/results/kgap_trt/isnet bash results/kgap_trt/lineart/ab.sh
isnet 1080 1920 ...` (before = 13b2ae53d src, after = 4f4577a3b; first call, 3 warm-ups, peak reset, median of 3x5).
Raw rows: ab_2026-12-06res_final.jsonl, exactness ab_2026-12-06res_final_exact.log; exploration rows res1 (fold only),
res_tail (64-channel RSU tails on CUTLASS), res_all (all 64-channel convs on CUTLASS).

Change: an fx pass (`matting._decoder.fold_residual_adds`) turns each RSU tail `rebnconv1d(x) + rebnconvin(...)` into
`rebnconv1d(x, r)`; `cnn_kernels.conv_relu_add` runs it as one CUTLASS kernel (epilogue act 3: fp16 ReLU + fp16 add,
bit-equal to conv + add; the final ReLU is the identity as both terms are ReLU outputs). Alone (>= 128-channel tails
only) it is bit-exact but small (isnet 9.90 -> 9.82, u2net 4.53 -> 4.50). The 64-channel tails need the narrow CUTLASS
kernel (`fuse_narrow`) as well: u2net / u2netp mark only the RSU tails (tails 4.42 / 2.50 ms vs all narrow 4.45 / 2.52),
isnet every 64-channel conv (all 8.92 vs tails 9.11).

| ref | input | before ms | after ms | peak over resident MiB | max abs alpha diff |
|---|---|---|---|---|---|
| isnet | 1080x1920 | 9.918 | 8.912 | 135.9 / 135.9 | 1.8e-3 |
| isnet | 1024x1024 | 9.700 | 8.680 | 132.0 / 132.0 | 2.4e-3 |
| isnet | 480x640 | 9.756 | 8.736 | 129.2 / 129.2 | 1.0e-2 |
| isnet-general-use | 1080x1920 | 9.925 | 8.916 | 135.9 / 135.9 | 9.0e-3 |
| u2netp | 1080x1920 | 2.568 | 2.491 | 18.2 / 18.2 | 7.4e-2 |
| u2net | 1080x1920 | 4.531 | 4.423 | 18.2 / 18.2 | 4.1e-2 |
| u2net-human-seg | 1080x1920 | 4.533 | 4.423 | 18.2 / 18.2 | 9.0e-3 |
| u2netp | 512x768 | 2.455 | 2.373 | 6.5 / 6.5 | 6.0e-2 |
| u2net | 512x768 | 4.423 | 4.302 | 6.5 / 6.5 | 2.9e-2 |

First call unchanged (0.07-0.12 s). Not bit-exact for the narrow convs (CUTLASS fp32 accumulation instead of cuDNN fp16
accumulation); error vs the portable fp32 output at 1080x1920 (all-narrow variant, ~/.cache/ff_r5_tmp/scripts/vs32.py):
u2netp mean 5.45e-3 -> 5.64e-3, u2net 3.87e-3 -> 3.76e-3, isnet 3.5e-6 -> 2.8e-6 (max 8.9e-4 -> 1.4e-3); same range.
GPU goldens isnet, isnet-general-use, u2net, u2netp, u2net-human-seg pass (portable + kernels, `FF_TEST_DEFAULT_CACHES=1`),
test_matting_isnet / test_matting_u2net pass, graph-on vs eager identical (scratch/graph_parity.py: u2netp / u2net
graph-admitted, isnet eager). TRT 1080x1920: isnet 6.70, u2net 3.07, u2netp 1.87 ms.

Rejected 2026-12-06: narrow CUTLASS also for the 32- / 16-channel isnet convs (`fuse_narrow(net, 32 / 16)`, before =
ec5332303): 1080x1920 8.904 -> 9.205 / 9.479 ms (the 128x64 tile wastes half its columns). Rows ab_2026-12-06n32/n16.
