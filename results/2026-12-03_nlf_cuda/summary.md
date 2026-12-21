# NLF-L on CUDA (2026-12-03, RTX 5060 Ti, torch 2.14.1+cu130)

Code: `src/fastforks/pose/models/nlf` with this branch's changes (`module()`, eager path without person-bucket padding,
channels_last on CUDA, a synchronize after the field upload). Command per row set: `run_sc.sh [--trt] run --modes ...`
(`driver.py`: speed_check jobs of nlf-l), protocol: first call, 3 warm-up, peak reset, median of 3 rounds x median of 5.
Input: speed_check's synthetic pose frame, one box per 128 px of width (360x640: 5 people, 1080x1920: 15). Rows are
the whole call (host cameras, sampling, network, decode, placement) except tensorrt (network + decode of one chunk).

| row | dtype | 360x640 (5) ms | peak alloc / reserved MB | 1080x1920 (15) ms | peak alloc / reserved MB |
|---|---|---|---|---|---|
| upstream original (tools/golden/nlf.py pipeline) | fp32 | 71.7 | 671 / 730 | 225.7 | 995 / 1140 |
| upstream original, half network | fp16 | 39.2 | 359 / 438 | 107.2 | 534 / 658 |
| portable | fp32 | 54.5 | 636 / 684 | 151.1 | 760 / 824 |
| portable | fp16 | 22.0 | 313 / 374 | 59.2 | 441 / 512 |
| compile | fp32 | 69.5 | 686 / 724 | 138.4 | 724 / 764 |
| compile | fp16 | 23.5 | 384 / 412 | 46.0 | 429 / 470 |
| tensorrt (net only) | fp32 | 28.2 | 1086 / 1118 | not run | |
| tensorrt (net only) | fp16 | 9.7 | 582 / 604 | 32.7 | 732 / 776 |

Compile at 5 people is slower than portable because compiled graphs run padded person buckets (5 -> 8 crops); at 15
people (8 + 7 -> 8 + 8) fp16 gains 22 %. first call compile: 15-26 s (cold cache).

TensorRT (engine of `module()`, one chunk: 5 crops at 360x640, 8 at 1080x1920), start from zero:

| dtype | input | ONNX export s | engine build s | engine MB (file / device, not ranked) | engine load s | first call s |
|---|---|---|---|---|---|---|
| fp16 | 360x640 | 8.3 | 30.5 | 228 / 314 | 0.10 | 0.018 |
| fp16 | 1080x1920 | 7.9 | 30.2 | 226 / 426 | 0.10 | 0.040 |
| fp32 | 360x640 | 8.9 | 28.3 | 451 / 594 | 0.15 | 0.037 |

Accuracy (camera.png, one box; CUDA vs our CPU fp32 run of the same code, which the golden pins; no Mac golden file is
on this machine): `accuracy.txt` (mean / p99 / max). fp32: 2D 0.016 / 0.11 / 0.13 px, 3D 0.05 / 0.29 / 0.32 mm,
translation 0.01 mm. fp16: 2D 0.055 / 0.25 / 0.33 px, 3D 0.16 / 0.74 / 0.80 mm, translation 0.46 mm.
The golden gate (gpu_mean 0.2, gpu_p99 1.0 px) holds with room. TensorRT output vs the PyTorch module: max 0.23 (fp16)
/ 0.12 (fp32) on values up to 354. The CPU golden generator `tools/golden/nlf.py` was refactored into functions; its
CPU output is byte-identical (npz sha256 equal before and after, regenerated on this machine).

Findings
- Eager used to pad 5 crops to the bucket of 8: 87 ms; unpadded 57 ms. Only the compiled path pads now.
- channels_last: 23.3 -> 18.6 ms (fp16, network only), 56.3 -> 52.8 ms (fp32).
- A CUDA race (illegal memory access in the field's first matmuls, gone with CUDA_LAUNCH_BLOCKING=1) came from the
  async upload of the memory-mapped checkpoint; a synchronize after the field upload removes it. Root cause not
  isolated further.
- Larger chunks (16 crops fp32) were not worth it: cost scales with crops (about 11 ms per crop fp32).

Kernels: status stays "none". Profile (`profile_fp16.txt`, fp16, 5 crops, 18.7 ms): 6.5 ms are elementwise adds
(341 launches), SiLU, scale and mean around cuDNN convolutions (the rest). No existing kernel library covers it; the
easy win is a fused conv + SiLU / residual / squeeze-excite epilogue (a new EfficientNetV2 kernel), estimated at best
-5 ms of 22 ms (fp16, 5 people). Recommendation for the caller, not done here.

Files: `rows_*.jsonl` (raw speed_check rows), `upstream_rows.jsonl`, `floor_rows.jsonl`, `chain.log`, `prof.py`,
`cl_test.py`, `profile_kernels.py`, `accuracy.py`.

Update 2026-12-03: the synchronize() after the field upload hid the warm-up race (5a250e586, removed). Kernels mode: ../../../results/2026-12-03_nlf_kernels.md (13.6 / 35.1 ms).
