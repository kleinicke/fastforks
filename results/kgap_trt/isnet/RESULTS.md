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

## Not done: u2net / u2netp / u2net-human-seg

Same swap measured u2netp 1080x1920 2.87 -> 8.87 ms: adding fvm_conv to the launched libraries changes the resource
profile of the shipped `_core/_measured_graphs.py` APPROVED entries (u2netp, u2net, u2net-human-seg), so Linux CUDA-graph
admission fails and the net runs eagerly. Reverted. The kernel sum gain (2.73 -> 2.45 ms) needs a re-measured APPROVED
entry: owner decision. isnet has no APPROVED entry (runs eagerly before and after).
