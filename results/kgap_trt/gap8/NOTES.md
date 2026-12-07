# gap8: rtmw-x-384 kernels gaps (LOG 211)

Profile (prof0.log, 775ec7d26, 1080x1920): 35.2 ms (TRT 19.3); cuDNN fp32-accumulate convs ~24.5 ms, fvm `dwconv_tw` 2.50 ms
(32x), `affine_act_k` bias + act passes 1.91 ms (91x), adds 0.67 ms, cats 0.63 ms.

Change: the rtmpose (and memfof) `FUSED_PRECISE` constants became card-libs gates: `pad_conv` in the card's kernels
libs -> the fused fp32-accumulating precise convs; for rtmpose `dw_conv` -> the precise backbone's depthwise convs on
`dw_conv.dwconv` (same bits as fvm `dwconv`: fp32 accumulation from the bias, same tap order; `_dw_unrolled` falls back
where `dw_conv.supported` is false). No card lists either lib (both local only), so the default path is unchanged.

A/B (ab.log, protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; q1.sh; RTX 5060 Ti, 2026-12-07):

| rtmw-x-384 1080x1920 | ms | vs before | peak over resident MiB | outputs vs before |
|---|---|---|---|---|
| before | 35.108 | | 91.8 | |
| + dw_conv | 34.551 | -1.6 % | 91.8 | torch.equal |
| + pad_conv | 33.784 | -3.8 % | 91.5 | fp32-sum epilogue (one rounding) |
| + both | 33.216 | -5.4 % | 91.5 | as pad_conv |

Goldens (golden.log, SEGON plugin): rtmw m / l / l-384 / x / x-384 pass with every gate set (x-384 keypoints mean 0.665 ->
0.679, p99 2.150 -> 2.068, bound 1.1 / 4.4; dw_conv alone identical). memfof with `pad_conv`: memfof-spring mean 0.001023
vs bound 0.00099 FAILS (known since memfof_precise; needs an owner decision before that card lists pad_conv); others pass.
CPU rule tests 2954 passed.

To activate rtmw-x-384 (owner): publish dw_conv + pad_conv, list them on the card, re-check the graph admission profile.

## LOG 212: HRNet fuse-layer sums in one halo_conv launch (2026-12-07, RTX 5060 Ti, base 00943f780)

HRNet's fuse layers ran as chains of `cnn.add_upsampled` broadcast adds (non-vectorized `elementwise_kernel`, 29x,
0.84 / 1.28 ms in `prof2.log`) plus a separate ReLU clamp (22x). New `halo_conv.up_add` kernel (gated lib, local only,
build 3d82be92645c): `relu?(((a + up(t0, s0)) + up(t1, s1)) ...)`, up to 4 terms, nearest upsampling by integer s
(s = 1 is a plain add), 8 channels per thread, each add float then rounded to fp16 in turn and ReLU as torch's
clamp_min (`v < 0 ? 0 : v`: NaN and -0 kept; the first build used fmaxf and turned -0 into +0, caught by the fuzz test,
`fuzz3_run1.log` / `ab3_run1.log`). fx pass `cnn.fuse_add_chains` (single-user add / add_upsampled chains, then
F.relu) runs after `cnn.to_halo3` under HRNet's `halo_conv` gate.

| 1080x1920, EXTRA=halo_conv | before ms | up_add ms | change | peak over resident MiB | outputs |
|---|---|---|---|---|---|
| hrnet-w32-384 | 13.658 | 12.948 | -5.2 % | 61.5 / 61.5 | torch.equal |
| hrnet-w48-384 | 24.775 | 23.613 | -4.7 % | 61.5 / 61.5 | torch.equal |

Goldens hrnet (5 refs, SEGON=halo_conv) pass, same errors as before (`golden.log`); fuzz `test_halo_conv_up_add` 3
seeds (`fuzz3.log`); CPU rule tests 2954 passed (`cpu_tests3.log`); CPU pass test `test_fuse_add_chains_is_exact`.
Queue: `q3.sh` (before = src with hrnet/model.py at HEAD, same build).
