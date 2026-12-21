# Fused OneFormer scores / labels kernel (LOG 222)

GPU RTX 5060 Ti, torch 2.14.1+cu130, base dae1c2279, 2026-12-07. Gated lib `mask_up` (local only, no card lists it),
build 5b1f5648e79e; measured with EXTRA / SEGON = mask_up.

`mask_up.classify` (kernel `mask_cls{2,4,6,8,10}`, up to 160 classes) does OneFormer's semantic post-processing in one
kernel per 8 x 16 output tile: per chunk of 16 queries the masks region is copied asynchronously (cp.async, 4-byte
words) into shared memory, resized twice and activated exactly as `sigmoid_rows` (fp16 in shared memory), multiplied
with the class probabilities on the tensor cores (mma m16n8k16, fp32 accumulators for all classes); the epilogue writes
the fp16 scores or their argmax (torch order: first maximum, NaN largest; same rounded accumulators, so the labels are
exactly the argmax of the fused scores). No activated masks or scores in memory. OneFormer `_one` / `labels` use it in
kernels mode when `classify_supported` holds, else the LOG 217 row blocks / plain path.

Microbench (`mb0.py`, `mb0.log`; mask part only, real OneFormer masks at 1080x1920, else random, Q250 C150):

| case | labels ref ms (peak) | labels fused ms (peak) | scores ref ms (peak) | scores fused ms (peak) |
|---|---|---|---|---|
| real 1080x1920 | 10.19 (+297 MiB) | 7.73 (+16) | 11.71 (+875) | 7.68 (+594) |
| 480x640 | 3.24 (+219) | 1.70 (+3) | 3.45 (+304) | 1.71 (+88) |
| 720x1280 | 5.39 | 3.90 | 6.08 | 3.92 |
| 2000x3000 | 28.73 (+327) | 20.21 (+46) | 33.18 (+1997) | 20.03 (+1717) |

Label flips vs the cuBLAS einsum (summation order): 0 on the real masks, 1/307200 and 3/6M on random masks; scores max
|d| 0.00195 (1 fp16 ulp near 1), 1e-4 of the values differ.

Kernel steps at 1080x1920 labels: v1 11.93 ms -> tap tables (no divisions) 9.96 -> cp.async prefetch of the raw region
8.63 -> fp16 conversions two at a time in the output stage 7.75 (f32<->f16 conversions bound that stage on sm_120).
Rejected: KQ 32 (spills, slower), CTY 16 tiles, packed y-pass + packed argmax rounding (7.92), threshold argmax (7.99),
double-buffered raw prefetch (8.06, 28 B spills). Stage costs (skipping stages): setup 0.31 ms, x-pass + y-pass +
outputs (activation) 5.60, mma 1.5, epilogue 0.74.

Whole call (`ab.py`, `q1.sh`, rows `ab.jsonl`; kernels mode, labels, median of 3 x 5, two runs each; before = card
without mask_up, rows = LOG 217 row blocks (NOCLS=1), after = fused):

| input | before ms (peak) | rows ms (peak) | after ms (peak) | labels after vs before |
|---|---|---|---|---|
| 1080x1920 | 73.74 (1181.6 MiB) | 62.69 (428.9) | 60.27 (428.9) (-3.9 % vs rows) | 0 differing (3 inputs) |
| 480x640 | 44.83 (321.5) | 43.41 (321.5) | 41.85 (322.3) (-3.6 %) | 0 differing (3 inputs) |

First call 0.34-0.35 s in all three. The peak is the network now (post-processing peak +16 MiB vs +297).

Tests: fuzz `test_kernel_fuzz.py -k "mask_up or mask_cls"` 6 seeds pass (new `test_mask_cls`: any Q / C <= 160, up /
down sizes, NaN mask; scores within fp16 rounding of the fp32 einsum, labels == argmax of the fused scores). Goldens
SEGON=mask_up pass but do NOT reach either mask_up path (`cnt.py`, `dbg.py`): the 100x150 golden input is upscaled to
640x960 and its masks downscaled 6.4x, beyond both kernels' region limits, so it runs the plain path (this holds for
LOG 217 too). Rules 28 known failures (`rules.log`). Mask2Former / EoMT (`mask_semantic`) sum the classes at the padded
size and upsample the scores (`seg_up`): a different order, not applicable.
