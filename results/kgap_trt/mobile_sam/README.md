# mobile-sam kernels vs TensorRT: scope of the rows, graph admission (2026-12-04)

- Commit: 13b8c997a (dev/v0.4.1), GPU RTX 5060 Ti (sm_120), torch 2.14.1+cu130.
- Commands (capped units, `gpulock-low timeout 175`):
  - `results/kgap_trt/mobile_sam/prof.py` (q20): full call (encoder + prompt + decoder) and the image embedding alone,
    median of 7 x 5 calls, graphs on / off, plus a CUDA kernel profile (`prof.log`).
  - `tools/speed_check.py run --only mobile-sam --modes kernels --check` with `OMP_NUM_THREADS=8`
    (`speed_check.{log,jsonl}`) and without it (`speed_check_noomp.{log,jsonl}`).

## Result

| row | ms | note |
|---|---|---|
| TRT (speed_compile.jsonl, 2026-11-10) | 4.99 | fp16 engine of `module()` = the image encoder only |
| kernels, image embedding only | 5.24 | like-for-like with the TRT row: 1.05x |
| kernels, full call, graphs not admitted | 9.10-9.17 | eager (`prof.log`, both speed_check logs) |
| kernels, full call, admitted graph (floor row) | 7.10 | `docs/data/speed.jsonl`, eager 9.20 -> graph 7.10 |

- Peak allocated 166 MB (1024x1024), 212 MB (840x1297), unchanged.
- GPU time of one full call is 6.58 ms in 452 launches; the largest kernel is the flash attention at 0.70 ms. No single
  hot spot is left to fuse.
- The TRT gap in the tables (4.99 vs 7.1-9.1 ms) compares an encoder-only engine with the full call. Like-for-like
  it is 5.24 vs 4.99 ms. No code change.

## Graph admission

Both speed_check runs flag a REGRESSION against the 7.22 ms floor. This is not a code change: Linux CUDA graphs are
admitted only for the measured runtime tuple in `src/fastforks/_core/_measured_graphs.py`
(`_TORCH_214_NATIVE`: `OMP_NUM_THREADS=4` and `torch.get_num_threads() == 1`, as set by `results/kgap/graph_admit.py`
and `tools/graph_profile.py`). Under any other thread setup, including a plain `speed_check` run, the call runs eagerly
(9.1 ms). The floor rows were measured under the admitted profile. Reported only; the admission policy is not in this
workstream.
