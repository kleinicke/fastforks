# O54 ppocrv5-server detector neck + head on fvm_conv (2026-12-05)

Base commit bbd8987e6 (before = `old/model_bbd8987e6.py`), GPU RTX 5060 Ti 16 GB, fp16 kernels mode, no new binary.
Command: `TAG=2026-12-05 bash results/kgap_trt/ocr_v5det/ab_queue.sh ppocrv5-server@1 ppocrv5-mobile@1`
(`../ocr_v5rec/ab.py`: speed_check text_page 1080x1920; first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5; det/rec parts with the same protocol). Raw: `ab_2026-12-05.jsonl`.

Change (`src/fastforks/ocr/models/ppocrv5/model.py`, server fp16 kernels only):
- `_FvmLKPAN`: the LKPAN neck channels-last on fvm_conv; top-down adds and bottom-up (stride-2 pan head) adds in the
  conv epilogues, nearest upsampling as one CL copy (exact), output written in place of the concatenation.
- `_FvmIntraCL`: k x k + k x 1 + 1 x k convs summed into one k x k conv (1-D kernels padded into the middle
  column/row), BN folded into `ret`, ReLU in the epilogue, residual add into the output slice.
- `_FvmDBHead`: BNs folded, 2 x 2 stride-2 conv transposes as GEMM + pixel-shuffle copy, conv3 as addmm, the local
  3x3 refinement in 256-row strips over one `[shrink, up(f), 0-pad]` 72-channel CL buffer.

| model | side | full ms | det ms | rec ms | peak over resident MiB | resident MiB | first call s | texts md5 |
|---|---|---|---|---|---|---|---|---|
| ppocrv5-server | before | 125.63 | 45.59 | 63.14 | 375 | 121 | 0.323 | aca7407014 |
| ppocrv5-server | after | 109.43 | 29.64 | 62.91 | 375 | 120 | 0.230 | aca7407014 |
| ppocrv5-mobile | before | 47.52 | 5.88 | 23.96 | 186 | 48 | 0.453 | aca7407014 |
| ppocrv5-mobile | after | 47.41 | 5.88 | 23.97 | 186 | 48 | 0.453 | aca7407014 (unchanged path) |

TRT det engine for comparison (ocr_trt_gap_2026-12-04.md): server 25.07 ms. Texts identical, goldens 4/4.
Det part times after (`parts.py`, median of 9): backbone 9.30, neck 9.96, head 10.29 ms.
Profile after (`prof_v5s_det1.log`, 219 launches, was 419): fused_conv 128x64 15.5 ms, elementwise copies 6.4 ms
(upsampling / pixel shuffle / strip copies / HGBlock slices), other convs 3.2 ms.
Peak is unchanged: it is set by the recogniser batch, not the detector.

## O55 local refinement in the 2 x 2 phase domain (2026-12-05, base a18af43c5)

`_FvmDBHead`: a 3 x 3 conv over a nearest-2x-upsampled map is, per output phase (a, b), a 2 x 2 conv at the source
resolution (taps that hit the same source pixel summed). The shrink map stays in its four phases (the conv3 GEMM's output
`z`, sigmoid applied in place) next to `f` in one `[f, shrink phases, 0]` 72-channel buffer at 544 x 960; one 2 x 2 conv
(padding 1) with 4 x 64 outputs gives all phases (77 vs 173 GFLOP, no full-resolution upsampled copy), last_1 is one GEMM
with a block-diagonal `[256, 4]` weight, and the final mean is written phase by phase. Strips of 128 `f` rows
(rows 64 / 128 / 272 / 544: head 5.35 / 5.25 / 5.19 / 5.15 ms, kept 128 for large pages).
Command: `OLD=model_a18af43c5.py TAG=2026-12-05b bash results/kgap_trt/ocr_v5det/ab_queue.sh ppocrv5-server@1`
(raw `ab_2026-12-05b.jsonl`); parts: `parts.py`.

| model | side | full ms | det ms | rec ms | peak over resident MiB | first call s | texts md5 |
|---|---|---|---|---|---|---|---|
| ppocrv5-server | before (a18af43c5) | 109.18 | 29.64 | 62.90 | 375 | 0.230 | aca7407014 |
| ppocrv5-server | after | 104.17 | 24.53 | 62.92 | 375 | 0.227 | aca7407014 |

Head 10.29 -> 5.23 ms; det now below the TRT det engine (25.07 ms). Goldens 4/4, texts identical.
Neck pieces after (`neckparts.py`): inp0 9x9 (256 -> 64 at 272 x 480, 346 GFLOP) 4.34 ms = 80 TFLOP/s, inp1 1.23, lat0 1.13,
incl0 0.80 ms; the neck is compute bound. Not done: composing ins0 (1x1) into inp0 + the up(in3) term as a 5 x 5 phase
conv (~1 ms estimate): the composed weights of the 1/256-scaled neck would be fp16 subnormals.

## O56 ppocrv5-mobile detector on fvm_conv (2026-12-05, base 949f3d1a0)

GPU RTX 5060 Ti 16 GB, fp16 kernels mode, no new binary. Before = `old/model_949f3d1a0.py`.
Command: `OLD=model_949f3d1a0.py TAG=2026-12-05c bash results/kgap_trt/ocr_v5det/ab_queue.sh ppocrv5-mobile@1`
(protocol of `../ocr_v5rec/ab.py`; raw `ab_2026-12-05c.jsonl`); parts: `parts.py`, `mparts.py`, `detprof.py`.

Change (`src/fastforks/ocr/models/ppocrv5/model.py`, mobile fp16 kernels only):
- `_ConvBNCL`: the 3-channel stem conv with BN folded on cuDNN, channels-last (fvm_conv needs 8-aligned inputs):
  0.18 vs 0.36 ms.
- `_FvmRSEFPN`: the backbone's 1 x 1 projections and the bias-free 1 x 1 `ins_conv` composed into one conv; the RSE
  scale `1 + s` comes from the input channel means (`mean(Wx + b) = W mean(x) + b`) and scales the conv weights per
  image, top-down add in the epilogue. The four SEs of each kind run as one block-diagonal pair of GEMMs.
  The 3 x 3 `inp_conv` outputs go unscaled into the concatenation (nearest copies).
- `_FvmDBHead`: takes the inp SE scales into conv1's input-channel weights per image (exact: zero padding stays zero);
  without local refinement the shrink logits are one GEMM on conv2's GEMM output with a block-diagonal conv3 over the
  4 phases, and the sigmoid writes them 4 x 4 shuffled into the output.

| model | side | full ms | det ms | rec ms | peak over resident MiB | first call s | texts md5 |
|---|---|---|---|---|---|---|---|
| ppocrv5-mobile | before (949f3d1a0) | 47.39 | 5.86 | 23.88 | 186 | 0.454 | aca7407014 |
| ppocrv5-mobile | after | 44.72 | 3.13 | 23.82 | 186 | 0.383 | aca7407014 |

Det parts (`parts.py`, median of 9): backbone 2.16 -> 1.71, neck 2.26 -> 1.23, head 1.60 -> 0.47 ms. TRT det engine
2.68 ms; the rest is mostly CPU launch overhead (det at 1088 x 1920 is above `_DETECTOR_GRAPH_PIXELS`, not graphed)
and the backbone's act_lab affines (an affine after the activation before a padded dw conv cannot be folded exactly;
needs an epilogue in a new binary, owner decision). Goldens ppocrv5 7/7, texts identical.
