# SAM 2.1 kernels gap vs TensorRT (O23, 2026-12-04, RTX 5060 Ti, 1024x1024, one point prompt)

Base commit 48bea074a + working tree; scripts in this dir, queues q68-q73 (copied here).
Profile (`prof.py`, q68, CUDA graphs off): tiny GPU 12.8 ms; LayerNorm 1.32 ms (24 calls, ~4x the bandwidth bound at
C=96/192), the fp32 prompt decoder's SDPA picks the memory-efficient kernel (`fmha_cutlassF_f32`, 1.1 ms for 8 query
tokens vs 4096 keys), the q-pool max_pool2d + layout copies ~0.8 ms.

Changes (`src/fastforks/promptable_segmentation/models/sam2/`):
- `fused._pool`: one `amax` over the strided view (bit-identical, no layout copies) -> peak -42..-62 MB.
- `fused._ln`: `sr_norm.layer_norm` (fp32 affine; card kernels += sr_norm, goldens re-recorded with `--record`).
- `model._attention_math`: the prompt decoder's `Attention` as two small matmuls (sam2 Kernels only; EdgeTAM is
  host-bound and got slower: 7.4 -> 8.1 ms, `prof_attn.log`).

A/B (`ab_proc.py`, one process, base/new A B A B, then new with one change reverted; `ab_proc.log`), median ms:

| ref | base | new | new w/o pool | new w/o LN | new w/o attn | peak base -> new MB | TRT |
|---|---|---|---|---|---|---|---|
| sam2.1-hiera-tiny | 13.23 | 10.91 | 11.54 | 11.86 | 11.81 | 180 -> 138 | 8.56-8.84 |
| sam2.1-hiera-small | 14.88 | 12.60 | 13.16 | 13.56 | 13.36 | 180 -> 138 | 9.93 |
| sam2.1-hiera-base-plus | 22.51 | 19.29 | 20.13 | 20.87 | 19.99 | 208 -> 159 | 16.7 |
| sam2.1-hiera-large | 48.58 | 44.68 | 45.78 | 46.92 | 45.62 | 264 -> 202 | - |

Golden (`golden.log`, kernels, `--record`): all 4 pass; mean_px tiny 0.0012->0.0034, small 0.019->0.0094,
base-plus 0.0054->0.0084, large 0.0012->0.0035 (tolerances 0.0074-0.057). `ab_proc_attn_not_toggled.log` is the
first run, where the attention toggle did not apply (overridden class); ignore its attention columns.
CPU tests (`tests_cpu.log`): test_sam2_fused + policy pass; test_contract fails on InsID3's MLX import on Linux
(`contract_fail.log`, committed in 5214f355f, unrelated).
