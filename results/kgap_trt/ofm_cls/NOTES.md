# Aligned class probabilities (LOG 221)

GPU RTX 5060 Ti, torch 2.14.1+cu130, base 3881f2a11, 2026-12-07.

The class projection `einsum("bqc,bqhw->bchw", probs, masks)` of OneFormer / Mask2Former / EoMT (150 ADE classes) had
probs rows 150 halves apart (300 B): cuBLAS took the `align2` cutlass kernel. `seginfer.class_probs` now places the rows
`C` rounded up to 8 apart (a zero-padded buffer, sliced) on CUDA eager; unchanged on CPU / compile / trace / ONNX.

Microbench (`mb0.py`, `mb0.log`), one 1080x1920 OneFormer chunk [1, 250, 139, 1920]: ld 150 0.852 ms, ld 152 0.694,
ld 160 0.677, ld 256 0.677, all bit-identical. Rejected: transposed probs (0.893 ms), K padded to 256 (0.685 ms,
4828 values differ, no gain over ld 160).

Whole call (`ab.py`, `q1.sh`, rows `ab.jsonl`; kernels mode, OneFormer with mask_up; median of 3 x 5; peaks unchanged,
labels identical on 3 inputs each):

| model | input | before ms | after ms |
|---|---|---|---|
| oneformer-swinl-ade20k | 1080x1920 | 64.01 | 62.81 (-1.9 %) |
| oneformer-swinl-ade20k | 480x640 | 43.62 | 43.39 |
| mask2former-swinl-ade20k | 1080x1920 | 52.36 | 51.71 (-1.2 %) |
| mask2former-swinl-ade20k | 480x640 | 39.90 | 39.80 |
| eomt-l-dinov3-ade20k | 1080x1920 | 39.09 | 38.87 (-0.6 %) |
| eomt-l-dinov3-ade20k | 480x640 | 37.56 | 37.35 |

Goldens (kernels, oneformer / mask2former / eomt, card default and SEGON=mask_up): 4 + 4 passed (`tests.log`). Rules +
seginfer-using CPU tests: 28 known `test_kernels_validated` failures, 4074 passed (`rules.log`).
