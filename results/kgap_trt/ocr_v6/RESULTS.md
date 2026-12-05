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
maxpool 1.7, softmax 1.5, copies 1.5, CTC matmul (N = 18710, align2) 1.1. Detector unchanged (NCHW; 27.8 ms).
