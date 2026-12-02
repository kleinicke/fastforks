# gem-x-body + sam-3d-body: `module()` (compile, TensorRT) (2026-12-02)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, TensorRT 11.4 (fastforks/.venv, `PYTHONPATH=src`), protocol "first call, 3 warm-up,
peak reset, median of 3 rounds x median of 5". Code: d4c8428da (module) + f3fb4f2cb (speed_check capture fix), base fc8e45e68 (measured as 7ff43cb99 + 80653f2d1, the raw rows' commit; rebased onto 3d806e372 unchanged).
Command: `results/2026-12-02_mesh_export_driver.py run --out results/raw/2026-12-02_mesh_export_rows.jsonl --force --no-core
--prefix gpulock-low --modes {portable kernels|compile|tensorrt}` (tools/speed_check.py with per-job dtype; capped unit).
Inputs: gem-x speed_check synthetic (one box per 128 px: 360x640 -> 5 people, 1080x1920 -> 15); sam3d camera.png 512x512
(grey, 3 channels), 1 person, box 0,62,335,510.
Accuracy: `results/2026-12-02_mesh_export_check.py` -> raw/2026-12-02_mesh_export_accuracy.jsonl.

## What changed
- gem-x portable: `module()` = DINOv3 ViT-H+ backbone + head on crops `[B,3,256,256]` in [0,1] + CLIFF `[B,3]`
  -> rotations, identity, scales, camera; `compile()` compiles `_network` (backbone + head). Crops, CLIFF and SOMA stay eager.
- sam3d portable: `module()` = DINOv3-H backbone + "no mask" embedding on the 512x512 crop; `compile()` compiles `_encode`.
- kernels of both: `module` stays unavailable (custom backbone kernels).
- speed_check `_Capture.__class__` = the runner's class (mesh results read `runner.faces`; core timing and TRT `_net_input` failed).

## Kernels vs compile vs TensorRT (ms = runtime; ranked by runtime only)
compile and kernels = the whole call; TensorRT = one engine call of `module()` (network only) at the crops of one timed call.

| model | input | dtype | kernels ms | compile ms | TRT ms (network only) | portable ms |
|---|---|---|---|---|---|---|
| gem-x-body | 360x640 (5 crops) | fp16 | 60.6 | 78.5 | 37.8 | - |
| gem-x-body | 1080x1920 (15; TRT: 1 chunk of 8, the call runs 8+7) | fp16 | 165.1 | 226.0 | 59.3 | - |
| gem-x-body | 360x640 | fp32 | - | 294.8 | 117.1 | 299.4 |
| gem-x-body | 1080x1920 | fp32 | - | 874.0 | - | 889.9 |
| sam-3d-body | 512x512 (TRT: body crop, backbone; the call runs it 3x: body + 2 hands) | fp16 | 223.0 | 329.3 | 29.6 | 345.9 |
| sam-3d-body | 512x512 | fp32 | - | 899.9 | 115.0 | 908.5 |

Memory, peak alloc / reserved MB (torch allocator). TRT in its own column: not comparable (the engine and its workspace
are outside torch's allocator), never ranked.

| model | input | dtype | kernels | compile | TRT torch-side peak | TRT engine device_mb | TRT engine file MB |
|---|---|---|---|---|---|---|---|
| gem-x-body | 360x640 | fp16 | 1986 / 2108 | 1968 / 2006 | 1878 / 1924 | 1850 | 1780 |
| gem-x-body | 1080x1920 | fp16 | 2055 / 2168 | 2023 / 2104 | 1901 / 1944 | 1882 | 1780 |
| gem-x-body | 360x640 | fp32 | - | 3628 / 3646 | 3481 / 3524 | 3500 | 3379 |
| sam-3d-body | 512x512 | fp16 | 2829 / 2858 | 2864 / 2896 | 2780 / 2810 | 1676 | 1608 |
| sam-3d-body | 512x512 | fp32 | - | 4516 / 4536 | 4383 / 4412 | 3434 | 3211 |

Start-up (s): compile = cold first call (inductor, empty cache); TRT from zero = ONNX export + engine build, then engine
load + first call with a cached engine.

| model | input | dtype | compile first call | TRT ONNX export | TRT engine build | TRT engine load | TRT first call |
|---|---|---|---|---|---|---|---|
| gem-x-body | 360x640 | fp16 | 29.0 | 28.7 | 40.9 | 1.39 | 0.045 |
| gem-x-body | 1080x1920 | fp16 | 37.1 (after 360x640 in the process: recompile for the new shapes) | 27.9 | 33.7 | 1.29 | 0.065 |
| gem-x-body | 360x640 | fp32 | 29.0 | 31.4 | 33.3 | 2.39 | 0.124 |
| sam-3d-body | 512x512 | fp16 | 21.5 | 25.0 | 18.7 | 1.10 | 0.034 |
| sam-3d-body | 512x512 | fp32 | 23.3 | 27.4 | 31.9 | 2.27 | 0.12 |

sam3d compile now covers the backbone only (`m.compile()`); the earlier manual compile of backbone + decoder layers
(results/sam3d/README.md) gave 331.2 ms, first call 29.5 s.

## A/B: portable and kernels unchanged (ms / peak alloc MB)

| row | base fc8e45e68 | new d4c8428da | floor |
|---|---|---|---|
| gem-x portable fp32 1080x1920 | 891.4 / 3704 | 889.9 / 3704 | 886.5 |
| gem-x portable fp32 360x640 | 300.1 / 3603 | 299.4 / 3603 | 299.7 |
| gem-x kernels 1080x1920 | 165.3 / 2055 | 165.1 / 2055 | 155.1 |
| gem-x kernels 360x640 | 60.6 / 1986 | 60.5 / 1986 | 60.4 |
| sam3d portable fp32 | 906.0 / 4488 | 908.5 / 4488 | 946.7 |
| sam3d portable fp16 | 343.8 / 2838 | 345.9 / 2838 | 343.4 |
| sam3d kernels | 222.1 / 2829 | 223.0 / 2829 | 223.1 |

gem-x kernels 1080x1920 is 165 ms on base and new alike (floor row 155.1 from d117dc1fb+dirty): not this change.

Outputs (98 float arrays: gem-x portable fp32 + kernels at both inputs, sam3d portable fp32 / fp16 + kernels): base vs
new 68 bit-identical; a rerun of the new code (new vs new2) differs in the same arrays (69 identical), so the rest is
run-to-run nondeterminism (gem-x vertices max 1.2e-7; sam3d portable ~1e-6 relative, keypoints max 2.4e-4 px).
gem-x keypoints and sam3d kernels outputs are bit-identical. Goldens unchanged.

## Task accuracy of compile / TensorRT vs portable fp32 eager (mean / max abs)
TRT = the `module()` engine substituted for the network inside the portable runner (same crops, same host code).

| model | how | keypoints px | keypoints_3d m | vertices m |
|---|---|---|---|---|
| gem-x 360x640 | portable fp16 eager | 0.050 / 0.18 | 1.7e-4 / 8.0e-4 | 1.4e-4 / 8.1e-4 |
| gem-x 360x640 | TRT fp16 | 0.078 / 0.35 | 2.5e-4 / 1.4e-3 | 2.3e-4 / 1.4e-3 |
| gem-x 360x640 | TRT fp32 | 0.009 / 0.041 | 4.3e-5 / 2.8e-4 | 4.3e-5 / 3.0e-4 |
| gem-x 360x640 | compile fp16 | 0.031 / 0.12 | 9.0e-5 / 4.6e-4 | 7.8e-5 / 4.7e-4 |
| sam3d 512x512 | portable fp16 eager | 0.021 / 0.14 | 4.7e-5 / 3.7e-4 | 3.8e-5 / 4.0e-4 |
| sam3d 512x512 | TRT fp16 | 0.059 / 0.47 | 2.0e-4 / 1.5e-3 | 1.8e-4 / 1.5e-3 |
| sam3d 512x512 | TRT fp32 | 0.026 / 0.18 | 5.5e-5 / 4.1e-4 | 3.3e-5 / 4.5e-4 |
| sam3d 512x512 | compile fp16 | 0.009 / 0.095 | 3.3e-5 / 3.7e-4 | 2.1e-5 / 4.0e-4 |

Engine outputs vs eager `module()`: gem-x fp16 rotations max 2.0e-3 (fp32 6e-4); sam3d embeddings fp16 max 0.031 (ref
max 6.15, mean 8.7e-4), fp32 max 6.4e-3.

## Not exportable (stays outside `module()`)
- sam3d decoders: each decoder layer's read-out runs `Rig.pose` -> `MHR.skeleton` with `joints.to("cpu").double()`
  (float64 on the CPU; TensorRT has no float64); the hand crops and the prompted second pass are data dependent
  (`prompt[:, mask]`, `if not prompt.shape[1]`).
- gem-x: crop (integer arithmetic), `host.cliff_features` and the SOMA body model (partly NumPy) stay on the host.
- kernels mode of both: custom backbone kernels (fastbb flash attention, fused fp16-accumulate GEMMs, CUDA graphs).
