# PP-OCRv6 kernels: recogniser convolutions on fvm_conv (`Program.fvm_convs`, 2026-12-05)

- GPU: NVIDIA GeForce RTX 5060 Ti (sm_120), torch 2.14.1+cu130, fp16, kernels mode, 1080x1920 `text_page` (speed_check OCR input, 22 lines).
- Before: commit 55db64735 (`old/net_55db64735.py`, `old/model_55db64735.py` = `git show 55db64735:src/fastforks/ocr/models/ppocrv6/{net,model}.py`,
  injected with `OLD_MODS`). After: the commit that adds this file.
- Command: `ab_queue.sh` (runs `../ocr_v5rec/ab.py ppocrv6-{medium,small,tiny}@1` before / after, capped unit + gpulock-low). Raw: `ab_2026-12-05.jsonl`.
- Protocol: first call, 3 warm-ups, peak reset, full call = median of 3 rounds x median of 5; det / rec likewise.

| model | full ms before | after | rec ms before | after | det ms before | after | peak over resident MiB | first call s | texts |
|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-medium | 127.64 | 101.55 | 82.90 | 57.83 | 27.76 | 27.77 | 553 / 553 | 1.533 / 1.365 | identical |
| ppocrv6-small | 57.44 | 51.73 | 30.93 | 25.35 | 9.33 | 9.36 | 234 / 234 | 1.483 / 1.462 | identical |
| ppocrv6-tiny | 32.36 | 30.87 | 10.53 | 8.90 | 7.92 | 7.83 | 170 / 170 | 1.738 / 1.725 | identical |

Resident memory unchanged (105 / 53 / 41 MiB): the 1x1 weights are reused as they are (contiguous = channels-last),
the depthwise weights are replaced by their `[R, S, C]` copy.

Change: in the fp16 channels-last recogniser program every biased 1x1 conv (`pointwise_act`: cuBLAS + a separate GELU
pass, 56 GELU passes = 9.5 ms on medium) runs as one fvm_conv kernel with the bias + relu / gelu / residual epilogue;
depthwise convs on `dwconv` (fp32 accumulation; cuDNN's grouped direct kernel took 10.6 ms for the 8 stride-(2, 1)
layers of the 4 batches), k x k convs with C, K % 8 == 0 on `conv_fused`. One-pixel maps (squeeze-excitation) stay
on cuBLAS. Prototype `fvm.py`: all depthwise on fvm 57.8 ms vs only the strided ones 60.8 (stride 1 also faster).
Medium rec argmax vs fp32 portable: 1 of 7550 positions (before 4). Goldens 6/6 pass (re-recorded: fvm_conv added to
the validated libs, mean_px / p99_px unchanged). Unit test `test_fvm_ops_match_the_program_ops[none|relu|gelu|residual]`.

Remaining medium rec (prototype profile): fvm convs 34.7 ms, dwconv 5.2, broadcast adds 2.4, SE multiplies 2.0,
maxpool 1.7, softmax 1.5, copies 1.5, CTC matmul (N = 18710, align2) 1.1. Detector unchanged here (NCHW; 27.8 ms); see the next section.

# PP-OCRv6 kernels: detector channels-last on fvm_conv (2026-12-05, O53)

- Same GPU / input / protocol as above. Before: commit 7722f5623 (`old/{net,model}_7722f5623.py`, injected with `OLD_MODS`).
  After: the commit that adds this section. Command: `ab_det_queue.sh`. Raw: `ab_det_2026-12-05.jsonl`.

| model | full ms before | after | det ms before | after | rec ms before | after | peak over resident MiB | first call s | texts |
|---|---|---|---|---|---|---|---|---|---|
| ppocrv6-medium | 101.10 | 88.57 | 27.74 | 18.08 | 57.91 | 54.84 | 553 / 310 | 1.361 / 0.336 | identical |
| ppocrv6-small | 51.68 | 47.43 | 9.33 | 6.80 | 25.34 | 23.16 | 234 / 181 | 1.464 / 0.383 | identical |
| ppocrv6-tiny | 31.51 | 29.02 | 7.99 | 5.94 | 9.02 | 8.98 | 170 / 118 | 1.746 / 0.529 | identical |

Resident unchanged (105 / 53 / 41 MiB). Like-for-like detector vs the TRT det engine: medium 18.08 vs 17.4 ms
(was 1.60x), small 6.80 vs 4.5, tiny 5.94 vs 2.0 (launch-bound). First call drops: no `depthwise9_kernel` (NCHW
`ocr_levels`) path and no cuDNN autotune of the NCHW convs.

Change (fp16 CUDA only; float32 keeps the NCHW depthwise9 kernel): the detector program runs channels-last through
`Program.fvm_convs`, which now also handles
- SAME stride-1 convs with an odd pad (the extra pixel goes after): symmetric pad = after plus a zero first weight
  row/column (same products; no `F.pad` copy),
- relu after an fvm conv: folded into the conv epilogue (`_relu_epilogues`; also applies to the recogniser),
- stride-1 max pool on `conv_ops.maxpool` (SAME: symmetric pad then an offset slice), 1.84 -> 0.39 ms,
- conv transpose (kernel == stride) + bias + relu head as one fvm GEMM with a pixel-shuffle copy (`fvm_convt`),
  1.16 -> 0.71 ms; the 64 -> 1 transpose as a matmul + copy, 2.35 -> 0.22 ms,
- nearest upsample by power-of-two factors as a channels-last expand copy (exact), 1.86 -> 0.77 ms.
Prototype per-op totals medium det (`steps_v6m_det_0.log` NCHW vs `steps_v6m_det_cl3.log`). Goldens 6/6 pass
(unchanged records). Tests: `test_fvm_convs_keep_the_detector_head_and_stem`, nearest sizes in
`test_fvm_ops_match_the_program_ops`.

Remaining: the 9x9 depthwise layers on fvm `dwconv` ~3.3 ms vs 1.9 ms for the NCHW depthwise9 kernel: an NHWC 9x9
depthwise kernel is a new-binary candidate (gated, ~1.4 ms on medium); the C=3 stem conv (0.65 ms + relu).
