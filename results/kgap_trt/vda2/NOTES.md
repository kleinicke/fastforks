# LOG 214: Video Depth Anything motion modules on the gated frame_attn lib (2026-12-07, RTX 5060 Ti)

Base 6e8502840 (LOG 213). New cubin lib `frame_attn@bbcd218dbc4d` (CUDA 13.0 pip, `tools/build_kernels.py frame_attn
--cuda-home .../001-gsplat-runtime/.venv/.../nvidia/cu13 --jobs 4`), GATED: not in the card; used when
`frame_attn` is in `card.kernel_libs_on(device)` (measured with SEGON=frame_attn). Owner decides enabling.

## What
`_FrameMotion` runs each motion module on the NHWC maps' frame-major rows `[F, gh*gw, C]`, no layout copies:
GroupNorm (fa_gn_part/final/apply, deterministic two-pass fp32) -> proj_in GEMM -> per attention block LN + ape
encoding (fa_ln) -> one packed q/k/v GEMM -> fa_attn_hd{D} (lane = query frame, warp = head, F <= 32, fp32 softmax)
-> to_out GEMM with bias + residual in place -> FF: LN -> GEGLU proj GEMM in 64 MB row chunks -> fa_geglu -> ff2 GEMM
+ residual in place -> proj_out GEMM + module input in the epilogue. GEMMs: dpt_fused with fp32 accumulation
(acc16 measured: 1.4 ms/window faster, error above torch's; rejected).

## Motion modules alone, one 32-frame window at 994x1482 (mb.log; error vs an fp32 copy of the module)
| module | input | torch fp16 | frame_attn acc16 | frame_attn acc32 (shipped) |
|---|---|---|---|---|
| 0 | 32x37x55x192 | 10.86 ms, +263 MiB, max err 0.0055 | 4.39 ms, 0.0082 | 4.87 ms, +144 MiB, 0.0043 |
| 1 | 32x19x28x384 | 6.01 ms, +224 MiB, 0.0331 | 2.51 ms, 0.0359 | 3.34 ms, +121 MiB, 0.0314 |
| 2 | 32x37x55x64 | 4.29 ms, +144 MiB, 0.0389 | 1.55 ms, 0.0412 | 1.53 ms, +112 MiB, 0.0351 |
| 3 | 32x74x110x64 | 19.96 ms, +350 MiB, 0.0369 | 6.16 ms, 0.0377 | 6.28 ms, +160 MiB, 0.0369 |
| total | | 41.11 ms | 14.61 ms | 16.02 ms |

Kernels: LN + pe and GEGLU bit-equal to torch (fraction 1.0000), GN 99.95 % bit-equal (max 1 ulp); attention vs fp32
SDPA max err 0.00097 (torch fp16 SDPA 0.0010), C192 4.66 -> 1.06 ms, C384 6.14 -> 2.16, C64 3.81 -> 0.42.

## Whole calls (ab.log; first call, 3 warm-ups, peak reset, median of 3 x median of 5)
| ref | input | off (= HEAD) | SEGON=frame_attn |
|---|---|---|---|
| video-depth-anything-s | 32x994x1482 clip | 219.95 ms, peak 1027.3 MiB, reserved 2056, first 0.37 s | 172.64 ms (-21.5 %), 946.2 MiB, 1890, 0.29 s |
| video-depth-anything-metric-s | 32x994x1482 clip | 219.80 ms, 1027.3 MiB | 172.54 ms (-21.5 %), 946.2 MiB |
| video-depth-anything-s | 480x640 image | 42.62 ms, peak 549.2 MiB, first 0.175 s | 20.34 ms (-52 %), 358.3 MiB, 0.112 s |
| video-depth-anything-metric-s | 480x640 image | 42.64 ms, 549.2 MiB | 20.22 ms (-53 %), 358.3 MiB |

SEGON=frame_attn,torch_ln (encoder LNs on torch_ln, same output): s clip 167.08 ms (-5.6 ms more).
Clip vs off: rel mean 0.00021 / p99 0.00083 (s), 0.00020 / 0.00072 (metric-s).

## Accuracy / tests
- TUM RGB-D, 110 frames x 3 sequences, kernels tier (tum.log, `eval_seg.py` = tools/eval_video_depth.py + SEGON):
  s AbsRel 0.0549 / d1 0.9802 both; metric-s abs 0.1424 / 0.6793, rel 0.0785 / 0.9769 both; 6.26 -> 5.28 ms/img.
- Goldens SEGON=frame_attn (golden.log): s mean 0.00036 p99 0.00128, metric-s 0.00224 / 0.00323 (bounds 0.0042 /
  0.0055) PASS. Fuzz test_frame_attn 9 seeds PASS (fuzz.log). CPU rule tests: only the 28 known
  test_kernels_validated failures (cpu_tests.log).

## Commands
q1.sh (build + mb.py), q2.sh (A/B via prof_vda_seg.py / gap8/prof_seg.py), q3.sh (fuzz, goldens, CPU), q4.sh (TUM).
