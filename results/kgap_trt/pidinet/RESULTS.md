# edges: pidinet kernels (2026-12-05, RTX 5060 Ti, Linux, fp16 kernels mode)

Code commit 1f421003f (dev/v0.4.1); before = 9904df96b + merge (`git archive HEAD`, results/kgap_trt/lineart/ab.sh).

## Profile (before, results/kgap_trt/lineart/prof.py pidinet kernels 1080 1920)

12.26 ms (site compile 10.65, TRT 9.04): 27 fp16 adds 2.66 ms + 23 ReLU clamps 1.73 ms (residuals, CDCM sums,
block ReLUs), cuDNN 1x1 convs at 60 / 120 / 240 channels (no 16-byte alignment), max pools 0.81 ms.

## Change

Channels zero-padded to multiples of 8 (60 -> 64, 120 -> 128, 240 -> 256; the padding stays zero, so the sums are
unchanged); each depthwise conv + ReLU one `fvm_conv` dwconv; each 1x1 conv (and the stride-2 shortcut) `conv_fused`
with the residual in the epilogue; `fvm_conv` max pool; CDCM's 1x1 on `conv_fused`, its four dilated convs summed in
place; CSAM's attention applied to the 1-channel MapReduce output (`reduce(s * a) = a * reduce_w(s) + b`).
Network alone at 512 x 896 (proto.py, proto_2026-12-05.log): 11.71 -> 8.21 ms.

## A/B (ab.py: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; ab_2026-12-05pd1.jsonl)

Command: `TAG=2026-12-05pd1 bash results/kgap_trt/lineart/ab.sh pidinet 1080 1920 pidinet 1024 1024 pidinet 480 640`

| input | before ms | after ms | resident MiB | peak over resident MiB | first call s |
|---|---|---|---|---|---|
| 1080x1920 | 12.267 | 8.759 | 25 -> 27 | 313.5 -> 239.8 | 0.561 -> 0.199 |
| 1024x1024 | 6.395 | 4.855 | 13 -> 15 | 178.1 -> 137.0 | 0.558 -> 0.197 |
| 480x640 | 9.345 | 6.947 | 5 -> 6 | 240.4 -> 183.4 | 0.565 -> 0.198 |

1080x1920 8.76 ms is below the site's TRT row (9.04) and compile (10.65). Resident +2 MiB: the padded weight copies.

Exactness (edge map in [0, 1], ab_2026-12-05pd1_exact.log): max 2.4e-3, mean <= 1.2e-4, p99 <= 8.5e-4 (fvm_conv
accumulates in fp16). GPU goldens pidinet portable + kernels pass (re-recorded, p99 1.89e-3 vs 1.92e-3 before);
tests/test_edges_pidinet.py --slow 3 passed; policy/contract/docs (-k edges, --slow) 66 passed.
