# SAM 3D Body (sam-3d-body-dinov3-h) CUDA: portable vs torch.compile vs kernels

GPU: RTX 5060 Ti 16 GB (sm_120), date 2026-12-02, base commit 12f4c9060 (dev/v0.4.1) + branch sam3d-kernels.
Command: `results/sam3d/bench.py {portable|kernels|compile}` (camera.png 512x512, box [0,62,335,510], 1 person;
first call, 3 warm-up, peak reset, median of 3 rounds x median of 5). Raw rows: rows.jsonl.

| mode | dtype | ms/call | first call s | peak alloc MB |
|---|---|---|---|---|
| portable | fp32 | 946.7 | 1.26 | 4503 |
| portable | fp16 | 343.4 | 0.66 | 2853 |
| torch.compile (backbone + decoder layers, manual) | fp16 | 331.2 | 29.5 | 2838 |
| `m.compile()` (backbone only, d4c8428da, results/2026-12-02_mesh_export.md) | fp16 | 329.3 | 21.5 | 2864 |
| TensorRT fp16 engine of `module()` (backbone on 1 crop; network only, not the call) | fp16 | 29.6 | 0.034 (build 25.0 + 18.7) | torch 2780 + engine 1676 |
| kernels (final) | fp16 | 223.1 | 0.63 | 2844 |

Kernels = DINOv3 backbone kernels (fastbb flash64, dpt_fused fp16-accumulate GEMMs, swiglu, rope) + new `mhr_rig`
cubin library (float64 skeleton + skinning, 1.8 ms CPU -> 0.1 ms GPU per call, x26 calls).
Parity vs portable fp32: keypoints mean 0.11 px / max 0.5 px; vertices mean 1.4e-4 / max 1.2e-3; body pose mean 3e-4.
TF32 for the fp32 decoders tested: +2 % only, rejected.
Remaining: ~85 ms host launch overhead (fp32 decoders, Rig.split/pose small ops); GPU kernel time ~138 ms.
Not done: CUDA graph of predict. mhr_rig binaries are local-only (build/kernels, manifest URL not uploaded; HF upload at release).
