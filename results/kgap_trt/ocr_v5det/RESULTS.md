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
