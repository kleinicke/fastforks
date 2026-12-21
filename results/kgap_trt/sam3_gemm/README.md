# sam3 1024 kernels: where the gap to TRT is (2026-12-06, RTX 5060 Ti, torch 2.14.1+cu130)

Table i: kernels 101.8 ms, TRT 89.6 ms. Here (bench input, `ab.py` protocol) kernels 100.1-100.7 ms; 97 ms GPU.

| part (opprof.py, 1024) | GPU ms | state |
|---|---|---|
| encoder GEMMs (32 ViT layers, M=5184, C=1024, fp16 acc) | 57 | 60-77 TF; `gemm_probe.py` / `cfg_sweep.py`: dpt_fused cfg 0 is the best of dpt_fused cfgs 0-4, vit_gemm and cuBLAS for every shape, nothing to gain by tiles |
| DETR encoder flash attention, head dim 32 | 4.16 | fp32-accumulating SDPA; needs a new fp16-acc hdim-32 flash binary (open) |
| pixel decoder 3x3 convs (cuDNN fp32 acc) + bias add_ | ~2.9 | **done (LOG 175)**: cudnn_hacc, bias fused, -1.3 ms |
| box-RPB MLPs, fp32 small-N addmm | 1.5 | an fp16 GEMM there changes outputs; open |
| DETR rpb float32 bias + `.to(fp16)` copy | ~1.2 | **done (LOG 174)**: built in fp16, bit-equal, -0.6 ms |
| text encoder at M=3 | ~1.2 | bandwidth-bound |
| fp16 LayerNorms (133 a call, 3.2 ms) | ~2.4 | **gated off (LOG 176)**: `torch_ln` bit-equal, -1.6 ms once published (`../torch_ln/NOTES.md`) |

## A/B (`ab.jsonl`; first call, 3 warm-ups, peak over resident, median of 3 rounds x median of 5)

| tag | commit | mode | ms | peak over resident MiB | max abs diff vs before (raw 200 queries) |
|---|---|---|---|---|---|
| before_final | 4305a39fd (sam3 code = d82e5ecfd) | kernels | 100.48 | 226.5 | - |
| final | 443f177b3 | kernels | **98.40** | 226.5 | scores 0, boxes 0, mask logits 0.312 |
| before_portable | 4305a39fd | portable fp16 | 168.92 | 188.8 | - |
| final_portable | 443f177b3 | portable fp16 | 168.23 | 188.8 | (portable path not captured; rpb bit-equal by `tests/test_sam3_net.py`) |

Exploratory rows (rpb alone, bit-equal: 99.53 / 99.81 / 99.84 ms vs before 100.11 / 100.75 / 100.19; hacc without
bias fusion 98.64; with fusion 98.47 / 98.49 / 98.57). Resident 1668.7 MiB everywhere. `+dirty` on the final rows is
tracked `.pyc` files of other workers under src/, not code. Four rows timed with a raw-output copy in every call were
dropped (136-141 ms, measurement artifact).

## Golden (`golden_err.py`, `golden_err.jsonl`; as tests/test_golden.py::test_gpu, kernels; bound mean 0.35, p99 2.0)

pred_masks mean / p99: before 0.1341 / 0.7645, after 0.1347 / 0.7642; scores, boxes and all box_* / mixed_* rows
identical. `golden.sh` (capped unit) passes sam3@1 portable + kernels.

Command: `[SRC=~/.cache/ff_r5_tmp/before_s3d/src] [PIXEL_HACC=n XENV=PIXEL_HACC] bash results/kgap_trt/ocr_v5rec/env.sh s3ab results/kgap_trt/sam3_gemm/ab.py results/kgap_trt/sam3_gemm/ab.jsonl TAG MODE 1024 1024 OUT.npz [REF.npz]`.

## DETR encoder attention probe (`attn_probe.py`, real q / k / v of the 6 layers, [1, 8, 5184, 32])

SDPA (fp32-accumulating flash, hdim 32) 0.70 ms a layer; flash_hacc with d zero-padded to 64: fp32 scores 1.10, fp16
scores 0.89, one tile 0.94. Padding loses; a native hdim-32 fp16-accumulate flash is still the open item (est. 0.3-0.4
ms a layer). Kernel profile at 1024 (`kprof.py`): 94.6 ms GPU, fused_gemm 44.4, vit_gemm 12.6, flash64 10.9, PyTorch
flash hdim 32 4.3, fp16 layer_norm 3.2 (133 calls), fmha_cutlassF 1.7.

## flash32: native hdim-32 fp16-accumulate flash for the DETR encoder (LOG 178; gated off until published)

New binary `flash32` (`src/fastforks/kernels/flash32`, the fastbb flash64 schedule at head dim 32: 64 query rows a
CTA, 80 B padded smem rows, variants hh / fh / ff with the `Flash64` overflow fallback). Gate: the card's kernels lib
list (`"flash32" in kernel_libs_on`), then `Kernels.__init__` overrides the 6 encoder self-attentions with
`fast.detr_self_attention`. Probe (`../flash32/probe.py`, `probe_final.jsonl`; real q / k / v [1, 8, 5184, 32]):
SDPA 0.678-0.694 ms a layer, hh 0.413-0.418, fh 0.459-0.465, ff 0.620-0.622; max |diff| to fp32 SDPA hh
0.00032-0.0069 (SDPA fp16 0.00027-0.0023), mean 2.0e-5-1.9e-4 (SDPA 1.8e-5-1.4e-4). Dropped on the way
(`probe_v1.jsonl`, `probe.jsonl`): 128 / 256-row CTAs (slower; 256 spills), fp16 softmax (`hx`, -3 % for 2x mean
error). Whole call (`ab.jsonl` tags `f32_*`, 1024, kernels): off 98.56 / 98.29 ms, on 97.21 / 97.20 ms, peak 226.5
MiB both, resident 1668.7 both; raw outputs vs off: scores 0.00035, boxes 0.026, mask logits 5.06 (max). Golden
(`golden_err.jsonl` tags `f32_off` / `f32_on`): pred_masks mean / p99 0.1347 / 0.7642 -> 0.1348 / 0.7640, scores p99
0.6213 -> 0.6125, boxes p99 0.2718 -> 0.2841, box_scores p99 2.1843 -> 2.2546 (bound 6.8), all far inside the bounds.
Commands: `[FLASH32=1 XENV=FLASH32] bash results/kgap_trt/ocr_v5rec/env.sh s3ab results/kgap_trt/sam3_gemm/ab.py
results/kgap_trt/sam3_gemm/ab.jsonl TAG kernels 1024 1024 OUT.npz [REF.npz]`; golden_err.py with `FLASH32=1`.
