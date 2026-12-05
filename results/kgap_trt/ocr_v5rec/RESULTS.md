# ppocrv5-mobile kernels: PP-LCNetV3 rep layers on fvm_conv (2026-12-05)

- GPU: NVIDIA GeForce RTX 5060 Ti (sm_120), torch 2.14.1+cu130, fp16, kernels mode, 1080x1920 `text_page` (speed_check OCR input, 22 lines).
- Before: commit 4755c5f33 (`git show 4755c5f33:src/fastforks/ocr/models/ppocrv5/model.py > old/model_4755c5f33.py`, injected via `OLD_MODEL`). After: the commit that adds this file.
- Command: `XENV=OLD_MODEL OLD_MODEL=$PWD/old/model_4755c5f33.py bash env.sh abbefore results/kgap_trt/ocr_v5rec/ab.py ppocrv5-mobile@1`
  and `bash env.sh abafter results/kgap_trt/ocr_v5rec/ab.py ppocrv5-mobile@1` (capped unit + gpulock-low). Raw: `ab_2026-12-05.jsonl`.
- Protocol: first call, 3 warm-ups, peak reset, full call = median of 3 rounds x median of 5; det / rec = median of 9.

| | before | after |
|---|---|---|
| full call (ms) | 80.40 | 47.37 |
| detector (ms) | 7.13 | 5.88 |
| recogniser, 22 lines in batches of 6 (ms) | 55.36 | 23.94 |
| peak over resident (MiB) | 230 | 186 |
| first call (s) | 1.218 | 0.453 |
| load (s) | 0.279 | 0.277 |
| texts md5 | aca7407014 | aca7407014 (identical) |

Change: every folded `_RepLayer` (conv + bias + hardswish (+ act_lab affine)) of the mobile det/rec in fp16 runs on the
published `fvm_conv` lib, channels-last: depthwise via `conv_ops.dwconv` (fp32 accumulation; `dwconv2` with half2
accumulation was 2 ms faster but 13 vs 5 argmax diffs against fp32 portable, rejected), 1x1 via `conv_fused` with the
hardswish epilogue, a remaining act_lab as one `affine_act`. Before, the recogniser ran NCHW cuDNN convs with separate
bias / hardswish / affine passes and, on pages > 1 MPix, without CUDA graphs. Recogniser argmax vs fp32 portable: 3
positions differ of ~7.4k (before 5). No new binary.

Goldens: `tests/test_golden.py -k "test_gpu and ppocrv5" --record` 4 passed, mobile/server kernels mean_px 0, p99_px 0
(records now list fvm_conv@f1d064e539e1). Unit test `test_fvm_rep_layers_keep_the_output[det|rec]`.

Remaining recogniser time (profile, after): dwconv 6.9 ms, conv_fused ~7.5, affine_act 3.7 (16 per batch), fc GEMM 1.7,
softmax 1.4. Next candidates: act-then-affine epilogue (removes the affine_act passes, new-binary candidate), CTC argmax
without the softmax. The table_i TRT row (2.68 ms) is the detector engine only, not the OCR pipeline
(`../ocr_trt_gap_2026-12-04.md`), so after/trt is not like-for-like.
