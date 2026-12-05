# edges: lineart / lineart-anime kernels (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode)

Code commit 6dc2a406a (on dev/v0.4.1); before = 7900fb427 (`git archive`, ab.sh).

## Profile (prof.py, prof_2026-12-05.log; before)

- lineart 1080x1920: 9.90 ms (site TRT 9.3, compile 10.8): at TRT, left as is.
- lineart-anime 1080x1920: 6.48 ms (site compile 4.9, TRT 3.7): 30 nchwToNhwc transposes (0.81 ms), cuDNN dgrad deconvs
  far below tensor-core rate, separate instance-norm/act passes.

## Change (lineart-anime kernels, fp16 CUDA)

U-Net channels-last; each instance norm is one `vol_norm.norm_act_` pass pair with the conv bias and the following
LeakyReLU/ReLU in place; each ConvTranspose2d(4, 2, 1) a 2x2 parity conv + `sr_ops.deconv_gather`
(`shared.up_deconv.parity_weight`), the 1-channel output layer an as_strided copy. Weights rearranged in place
(no second copy). Network alone at 512x1024 (la_nhwc.py): NCHW 5.18 -> NHWC+vol_norm 4.09 -> + parity deconvs 3.47 ms.

## A/B (ab.py: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; ab_2026-12-05la1.jsonl)

Command: `TAG=2026-12-05la1 bash results/kgap_trt/lineart/ab.sh lineart-anime 1080 1920 lineart-anime 1024 1024 lineart-anime 480 640`

| input | before ms | after ms | resident MiB | peak over resident MiB | first call s |
|---|---|---|---|---|---|
| 1080x1920 | 6.489 | 4.719 | 128 -> 128 | 98.4 -> 98.2 | 0.074 -> 0.089 |
| 1024x1024 | 3.700 | 2.621 | 116 -> 116 | 50.5 -> 50.0 | 0.085 -> 0.077 |
| 480x640 | 6.094 | 3.907 | 108 -> 107 | 69.4 -> 69.1 | 0.096 -> 0.082 |

1080x1920 kernels 4.72 ms is now below the site's compile row (4.9); TRT 3.7.

Exactness (edges in [0, 1], ab_2026-12-05la1_exact.log): max 5.6e-4, mean <= 1.2e-5, p99 <= 1.6e-4. GPU goldens
lineart-anime portable + kernels pass (re-recorded, p99 5.2e-4); tests/test_edges_lineart_anime.py --slow 2 passed;
policy/contract/docs fast pass (2 pre-existing mlx contract failures, not touched).
