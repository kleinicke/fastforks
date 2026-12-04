# cellpose-sam kernels: ViT-L block GEMMs in fp16 accumulation (2026-12-04)

- Commit: cfa827e59 + worktree (dev/v0.4.1); change in `detection/models/cellpose_sam/model.py` `Kernels._block`.
- GPU: RTX 5060 Ti (sm_120), torch 2.14.1+cu130. All runs went through `gpulock-low` in capped units (ff-q16..q18, MemoryMax 16-20G).
- Scope: the TRT comparison row (flows of one 256x256 image = 4 tiles of 272) is in `../trt_scope_2026-12-04.md`.
  Like for like it is 82.8 ms kernels vs 55.41 ms TRT.

## 1. Are the GEMMs slow? (`gemm_cfg.py`, `gemm_cfg.jsonl`)

The proj, fc1 + GELU, fc2 and qkv GEMMs (M = 16384) run on `dpt_fused` with fp32 accumulation.
- Tile cfg 6 (64x64, current) and cfg 5 (128x64) are within 1-4 % of each other.
- Both are 15-20 % faster than cuBLAS + a torch epilogue.
- About 46 TFLOPS, the fp32-accumulate tensor-core peak of this GPU.
- Retiling gains nothing. The only lever left is fp16 accumulation (2x the tensor-core rate on sm_120).

## 2. Speed and error vs the original (`ab_acc.py`, `ab_acc.jsonl`; bench inputs; median of 7 x 5 calls; two passes, identical)

| input | variant | ms | peak MB (alloc / reserved) | flow mean / p99 / max err vs original | cellprob sign flips |
|---|---|---|---|---|---|
| 256x256 | acc32 (before) | 83.44 | 78 / 786 | 0.00114 / 0.00468 / 0.0105 | 0.031 % |
| 256x256 | acc16 for K=1024 (proj, fc1) | 75.50 | 78 / 786 | 0.00235 / 0.00823 / 0.0209 | 0.050 % |
| 256x256 | **acc16 all (proj, fc1, fc2)** | **68.50** | 78 / 786 | 0.00519 / 0.0202 / 0.0511 | 0.19 % |
| 1024x1024 | acc32 (before) | 509.5 | 185 / 980 | 0.00094 / 0.00724 / 0.0226 | 0.020 % |
| 1024x1024 | acc16 for K=1024 | 460.2 | 185 / 992 | 0.00193 / 0.0213 / 0.0766 | 0.079 % |
| 1024x1024 | **acc16 all** | **414.5** | 185 / 992 | 0.00237 / 0.0236 / 0.122 | 0.073 % |

qkv stays an fp32-accumulate cuBLAS `F.linear` in every variant. The golden tolerance is gpu_mean 0.02 / p99 0.25.

## 3. Task accuracy (`eval_acc.py VARIANT`, `eval_acc.jsonl`)

DSB 2018 stage1_test, every 5th image (n = 27), metric of `tools/eval_cellpose.py`; kernels mode.

| variant | AP50 | AP75 | AP90 | DSB AP | ms / image (incl. post-processing) |
|---|---|---|---|---|---|
| acc32 (before) | 86.13 | 68.99 | 32.19 | 62.63 | 107.0 |
| acc16 K=1024 | 86.14 | 68.98 | 32.17 | 62.62 | 99.8 |
| acc16 all | 86.12 | 68.86 | 32.10 | 62.58 | 92.3 |

The differences are at most 0.13 AP. For scale, the 2026-11-30 DSB eval measured original fp32 vs portable fp16 at
DSB 60.85 vs 61.30.

## Decision

All three block GEMMs now run with fp16 accumulation, which is the `use_fast_vit` default of the other ViT families.
- Flows at 256x256: 83.4 -> 68.5 ms (-18 %).
- At 1024x1024: 509 -> 415 ms (-19 %).
- Peak memory is unchanged.
- The gap to TRT (55.41 ms) shrinks from 1.51x to 1.24x.
- The `cellpose-sam@1` kernels golden was re-recorded in `../spx_rollout/goldens.log` (q19).
