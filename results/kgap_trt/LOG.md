# kernels vs TensorRT (phase 2, 2026-12-03 ->)

Runtime only; TRT peak memory is not compared. Table of all gaps: results/kgap_trt/gap_table_2026-12-03.tsv.

| date | model | kernels before ms | kernels after ms | TRT ms | note |
|---|---|---|---|---|---|

## 2026-12-03 coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k (RelPosMlp bias cache)
Commit 5871670a9+dirty, RTX 5060 Ti, `tools/speed_check.py run --sides lib --modes kernels portable` (relpos_after2.jsonl).
kernels 12.80 -> 10.05 ms (TRT 3.69); portable 13.93 -> 10.37 ms. Bit-identical fp16 output.
Cause: timm RelPosMlp.get_bias recomputed MLP + gather every forward (16 gathers). Now cached per module (blocks.cache_relpos_bias), mask kept contiguous after channels_last (SDPA fused path).
Memory trade-off: peak alloc ~300 -> 426 MB kernels / 435 MB portable (+~130 MB = the cached fp16 tables); gc.collect() after optimize frees the fold copies (was 704 MB).

## 2026-12-03 coatnet_rmlp_2_rw_384 graphs admitted (native, OMP 4, 1 thread)
graph_admit.py (fa230dd06): eager 10.038 -> graph 6.770 ms (TRT 3.69), logits max diff 0.0, peak alloc 443 -> 365 MB, reserved 792 -> 904 MB. Row: results/kgap/graph_admit.jsonl. Key added to APPROVED + BUILDER_VERSIONS (timm 1.0.30). Tests: linux_graph_defaults, speed_floor, policy pass.
