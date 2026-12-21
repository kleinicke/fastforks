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

# ppocrv5-server kernels: HGNetV2 ConvBN layers + HG blocks on fvm_conv (2026-12-05)

- Same GPU / protocol / input as above. Before: commit afae5cf0c (`old/model_afae5cf0c.py` = `git show afae5cf0c:src/fastforks/ocr/models/ppocrv5/model.py`).
- Command: `XENV=OLD_MODEL OLD_MODEL=$PWD/old/model_afae5cf0c.py bash env.sh sabbefore results/kgap_trt/ocr_v5rec/ab.py ppocrv5-server@1`
  and `bash env.sh sabafter results/kgap_trt/ocr_v5rec/ab.py ppocrv5-server@1`. Raw: `ab_server_2026-12-05.jsonl`;
  accuracy `acc.py` -> `acc_server_2026-12-05.log`; profiles `prof_v5s_0.log` (before), `prof_v5s_1.log` (ConvBN only), `prof_v5s_2.log` (after).

| | before | after |
|---|---|---|
| full call (ms) | 182.91 | 125.70 |
| detector (ms) | 48.99 | 45.67 |
| recogniser, 22 lines in 4 batches (ms) | 117.27 | 63.15 |
| peak over resident (MiB) | 382 | 375 |
| resident (MiB) | 121 | 121 |
| first call (s) | 0.697 | 0.324 |
| load (s) | 0.562 | 0.544 |
| texts md5 | aca7407014 | aca7407014 (identical) |

Change: each fp16 `ConvBN` with C, K % 8 == 0 (164 layers, det + rec) runs as one fvm_conv kernel with the BatchNorm
folded into weight / bias (fp32 fold) and ReLU / SiLU in the epilogue; depthwise ones on `dwconv` (fp32 accumulation).
Before: cuDNN conv + `affine_act8` (BN) + clamp (ReLU) per layer; the recogniser's stride-(2,1)/(1,2) depthwise
downsample convs alone took 30 ms in cuDNN's grouped direct kernel. `_HGBlock` concatenations removed: each layer writes
into its channel slice of one buffer (`conv_fused_into`, the next layer reads the slice in place); cat 11.5 -> 6.2 ms of
copies (x and the light layers' outputs). Rec argmax vs fp32 portable 8/7672 (before 7/7654), texts == fp32 both.
Goldens 4/4 (no record change). Pitfall found: folding with autograd on kept the old fp16 weights alive through
`grad_fn` (+188 MiB resident); `_FvmConvBN.__init__` runs under `no_grad`.

Remaining det (45.7 ms): cuDNN 9x9 LKPAN convs 11.0 ms (near the fp16 tensor peak for their FLOPs), nearest upsample
5.7, cat 6.8, cuDNN padding 2.3, ConvTranspose dgrad 2.2, affine_act8 2.2 (IntraCL / head BN), clamp 1.9.
Remaining rec (63 ms): fvm convs 37, dwconv 8.7, slice copies 6.2, identity adds 2.7, CTC fc GEMM (align1) 1.8, softmax 1.5.

# O83 ppocrv5-server: HGNet blocks chained through their buffers, int64 slice copies (2026-12-05)

- GPU RTX 5060 Ti, before = 7031e81ca, after = working tree of that commit + this change (commit cf821b6a2). Page 1080x1920 `text_page`, fp16 kernels.
- Command: `TAG=2026-12-05zf bash results/kgap_trt/ocr_host/ab_host.sh ppocrv5-server@1` (raw `../ocr_host/ab_2026-12-05zf.jsonl`;
  first try without the in-place add: `ab_2026-12-05ze.jsonl`, peak 397 MiB, rejected).
- Exactness: `o83_dump.py` before (SRC = `git archive 7031e81ca`) and after, `o83_cmp.py`: det map, rec logits (graph path 6x48x2688 and eager 4x48x1200) bitwise equal.
  Copy micro-bench: `o83_copy_bench.py` -> `o83_copy_bench_2026-12-05.log`.

| | before | after |
|---|---|---|
| full call (ms) | 95.98 | 93.27 |
| detector (ms) | 24.55 | 24.40 |
| recogniser, 4 batches (ms) | 61.43 | 59.03 |
| peak over resident (MiB) | 366 | 348 |
| texts md5 | aca7407014 | aca7407014 |

Change (`_FvmHGBlock`): a block followed by another block of its stage writes its excitation conv straight into the first
channels of the next block's concat buffer (`conv_fused_into`, identity added in place), so the next block skips its
input copy (rec stage 3: 2 x 266 us per batch). The light layers' dwconv outputs are copied into their slices as int64 words
(192 channels: 22.4 -> 10.2 us per copy, 24 per batch). The excitation's packed temporary is gone, so peak drops too.
Rec batch vs TRT: 16.16 -> ~15.5 ms (TRT 13.44); the rest is the post-activation identity adds (gated fused conv+add binary) and fvm conv tiles.

# O84 ppocrv5-server: HGNet stem max pool and rec average pool on fvm_conv (2026-12-05)

- GPU RTX 5060 Ti, before = cf821b6a2, after = + this change. Command: `TAG=2026-12-05zg bash results/kgap_trt/ocr_host/ab_host.sh ppocrv5-server@1`
  (raw `../ocr_host/ab_2026-12-05zg.jsonl`). Exactness: `o83_dump.py` / `o83_cmp.py` before vs after: det map and rec logits bitwise equal.
  Pool micro-bench: `o84_pool_bench.py` -> `o84_pool_bench_2026-12-05.log` (rec batch shapes).

| | before | after |
|---|---|---|
| full call (ms) | 93.20 | 89.93 |
| detector (ms) | 24.40 | 23.49 |
| recogniser, 4 batches (ms) | 58.81 | 56.92 |
| peak over resident (MiB) | 348 | 348 |
| texts md5 | aca7407014 | aca7407014 |

Change: `_Stem.max_pool` and `PPHGNetV2B4.pool` are swappable functions (portable unchanged); kernels mode uses
`conv_ops.maxpool` (the SAME pad as the symmetric pad's output minus the first row / column: the stem's input is >= 0,
so -inf padding equals the zero padding) and `conv_ops.avgpool` (bitwise as PyTorch). Per rec batch: max pool + pad copy 358 -> 25 us,
average pool 384 -> 125 us; detector stem max pool 0.82 ms -> ~0.05.

# O85 (rejected) CTC classifier GEMM with N padded to a multiple of 8 (2026-12-05)

- `o85_fc_bench.py` -> `o85_fc_bench_2026-12-05.log` (RTX 5060 Ti, commit d123b1534). The `[M, 120] x [120, 18385]` classifier
  runs cuBLAS's align1 kernel; padding N to 18392 (zero weights, -inf bias) gets align8: linear 0.51 -> 0.41 / 0.50 -> 0.32 ms
  per rec batch, linear + softmax_best 0.71 -> 0.60 ms. Logits are not bitwise equal (another GEMM kernel), argmax equal,
  p differs up to 1.5e-3. Rejected: ~0.5 ms per page is not worth losing bit equality.

# O86 ppocrv5: stride-1 5x5 depthwise layers on ocr_levels.depthwise_nhwc (2026-12-05)

- GPU RTX 5060 Ti, before = d123b1534, after = + this change. Command: `TAG=2026-12-05zh bash results/kgap_trt/ocr_host/ab_host.sh ppocrv5-server@1 ppocrv5-mobile@1`
  (raw `../ocr_host/ab_2026-12-05zh.jsonl`). Exactness: `o83_dump.py` / `o83_cmp.py`: det map and rec logits bitwise equal.
  Per-layer bench: `o86_dw_bench.py` -> `o86_dw_bench_2026-12-05.log`. Tests: test_ocr_ppocrv5 + kernel fuzz (ocr/fvm) 86 passed.

| ppocrv5-server | before | after |
|---|---|---|
| full call (ms) | 89.86 | 85.90 |
| detector (ms) | 23.46 | 23.06 |
| recogniser, 4 batches (ms) | 56.99 | 53.35 |
| peak over resident (MiB) | 348 | 348 |
| texts md5 | aca7407014 | aca7407014 |

v5-mobile: 36.14 -> 36.18 ms (no change: its depthwise layers use hardswish, which `depthwise_nhwc` does not cover).

Change: `_FvmConvBN` / `_FvmRep` depthwise layers that fit `ocr_levels.depthwise_nhwc` (stride 1, 5/7/9 taps, act none/relu;
the v6 graph path already did this) run there instead of fvm_conv's `dwconv_tw`. Per layer: rec `[6, 192, 6, 662]` 97 -> 55 us
(18 per batch), `[6, 384, 3, 662]` 83 -> 46 us (6 per batch), detector `[1, 192, 68, 120]` 56 -> 38 us (36), `[1, 384, 34, 60]` 43 -> 30 us (12).
Like-for-like: v5-server Kernels 85.9 ms vs TRT pipeline estimate 88.3 ms (0.97x).

# O87 ocr_levels.depthwise_nhwc: K 3, hardswish, affine, row stride 2, slice output (v5 + v6) (2026-12-05)

- GPU RTX 5060 Ti, before = 0953fd105, after = 32de35814 (ocr_levels build 9f4f297e8d18, pip CUDA 13.0).
  Command: `TAG=2026-12-05o87b bash results/kgap_trt/ocr_host/ab_host.sh ppocrv6-tiny@1 ppocrv5-mobile@1 ppocrv5-server@1 ppocrv6-small@1 ppocrv6-medium@1`
  (raw `../ocr_host/ab_2026-12-05o87b.jsonl`). Exactness: `o83_dump.py OUT REF` / `o83_cmp.py` -> `o87_exact_2026-12-05.log`
  (v5-mobile/server det map + rec logits bitwise equal); per-layer benches bitwise (packed and slice output):
  `o87_dw_bench.py` -> `o87_dw_bench_{mobile,server}_2026-12-05.log`, `o87_v6_dw.py` -> `o87_v6_dw_{tiny,small}_2026-12-05.log`.
  Tests: test_ocr_ppocrv5 + kernel fuzz (ocr/fvm) 86 passed, test_ocr_ppocrv6 17 passed, depthwise fuzz 32 seeds passed.

| ref | full ms before -> after | det ms | rec ms (4 batches) | peak over resident MiB | texts md5 |
|---|---|---|---|---|---|
| ppocrv5-mobile | 36.14 -> 34.15 | 3.00 -> 3.00 | 22.57 -> 20.46 | 177 -> 177 | equal |
| ppocrv5-server | 86.09 -> 85.33 | 23.12 -> 23.08 | 53.58 -> 52.77 | 348 -> 348 | equal |
| ppocrv6-tiny | 18.14 -> 17.97 | 3.38 -> 3.39 | 5.39 -> 5.61 | 82 -> 82 | equal |
| ppocrv6-small | 32.81 -> 32.24 | 4.22 -> 4.15 | 18.39 -> 17.85 | 114 -> 114 | equal |
| ppocrv6-medium | 71.02 -> 70.49 | 12.77 -> 12.68 | 49.78 -> 49.11 | 242 -> 242 | equal |

Change: `dw_nhwc<K, R, SH>` takes act none/relu/hardswish, fvm_conv's per-layer `affine_act` constants (fp16(fp16(y) * a + c)),
row stride 2 (K 5) and an output row stride (writes into a concat-buffer channel slice). Kernels: K 3 (4 rows per thread),
K 5 (2), K 5 row stride 2 (2), K 7 / 9 (2); all 124-128 registers, no stack (K 5 with 3 rows spilled 24 bytes with the hardswish
epilogue: 2 rows). v5 `_FvmRep` / HGBlock light layers and v6 `_fvm_depthwise` route through it. Per layer (mobile rec):
5x5 `[6, 240, 12, 617]` 220 -> 160 us, `[6, 480, 6, 617]` + affine 287 -> 157 us, row stride 2 + affine 167 -> 80 us;
layer sums v5-mobile 3710 -> 2863 us, v6-tiny 1740 -> 1472, v6-small 3592 -> 2635.
v6-tiny: the isolated rec batch timing rises 5.39 -> 5.61 ms (launch-bound; `o87_host_dw.py`: depthwise_nhwc 15.3 vs dwconv
14.2 us host time per call) while the full page drops 18.14 -> 17.97; with the 3x3 layers excluded (`ab_2026-12-05o87c.jsonl`)
tiny full 18.04 -> 18.13 and small 32.90 -> 32.93 (no gain), so the 3x3 path is kept.
Rejected: 3x3 stride-2 variants (v5-server 3x3 s21 at 512/1024 channels 200 -> 214 us, det s22 114 -> 134 us).
