# CoTracker3 kernels: fused encoder InstanceNorm + ReLU (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux; capped `gpulock-low` units. Bench input 480x854 (registry bench video),
median of 3 rounds x median of 5 after first call + 3 warm-ups, peak reset before the rounds.
Command: `D=results/kgap_trt/cotracker PY=results/kgap_trt/waft/ab.py TAG=<tag> bash results/kgap_trt/lineart/ab.sh <ref> 480 854`
(before = git archive of the parent commit, after = the working tree, then committed as 7675c6332).
Table reference: kernels 154 ms vs torch.compile 135 ms (cotracker3-offline).

| commit | change | ref | ms | peak over resident MiB | before vs after (px max / mean / p99) | file |
|---|---|---|---|---|---|---|
| 7675c6332 | `BasicEncoder` on channels-last fp16: InstanceNorm + ReLU as one in-place kernel (`locotrack_sample.instance_norm_relu`, 64 / 128 / 256 channels; 96 keeps `_inorm`), conv biases before an InstanceNorm skipped | cotracker3-offline | 164.06 -> 151.38 | 590.1 -> 498.1 | 0.048 / 0.0064 / 0.023 | ab_2026-12-05c2 |
| 7675c6332 | same | cotracker3-online | 185.20 -> 172.48 | 590.2 -> 497.2 | 0.020 / 0.0026 / 0.0095 | ab_2026-12-05c2on |
| d082888fe | no ReLU after the residual add of two ReLU outputs (blocks without downsample; exact), feature normalisation as `x / max(vector_norm(x, fp32 accumulation), 1e-6)` (no fp32 copy and square pass) | cotracker3-offline | 151.29 -> 148.08 | 498.1 -> 497.1 | 0.043 / 0.0062 / 0.023 | ab_2026-12-05c3 |
| d082888fe | same | cotracker3-online | 172.57 -> 169.31 | 497.2 -> 497.2 | 0.019 / 0.0023 / 0.0085 | ab_2026-12-05c3on |

Total kernels: offline 164.1 -> 148.1 ms (-9.8 %, compile 135), online 185.2 -> 169.3 ms (-8.6 %), peak 590 -> 497 MiB.

Goldens (`tests/test_golden.py -k cotracker`, portable + kernels) pass and were re-recorded for kernels: offline
mean / p99 0.00177 / 0.00952 -> 0.00140 / 0.00692 (7675c6332) -> 0.00146 / 0.00792 px (d082888fe), online 0.00149 /
0.00738 -> 0.00183 / 0.01287 -> 0.00172 / 0.01147 px (tolerance 0.0027 / 0.014). Any fp16 reordering moves the tracks
by ~0.006 px mean between runs of equivalent maths (the before / after columns), so the recorded p99 wanders by
~0.004 px from change to change. Targeted tests (tests/test_tracking*.py + policy/contract/docs) pass except the 2 pre-existing mlx
contract failures.

Root bug found on the way: `instance_norm_relu` accepted C = 96 (C % 8 == 0, C <= 256), but its statistics pass gives
each pixel row 256 / (C / 8) lanes; with 12 lanes the last 4 threads wrote past shared memory (illegal access, first
A/B ab_2026-12-05c1 has only the before row). The wrapper now rejects C / 8 not dividing 256 (new test), LocoTrack's
fallback guard follows the same rule.

## Profile before (kernels 164.2 ms, torch profiler)

cotracker_corr gather 26.8 ms (fixed lib), update-transformer fused GEMMs 25.9 ms, magma bmm 14.0 ms, encoder cuDNN
convs ~30 ms, encoder elementwise ~28 ms (bias add 7.6, relu 7.3, addcmul 6.8, Welford 3.5; the target of this change),
flash attention 7.5 ms, upsample 2.9 ms, cat 1.6 ms.

## Rejected / owner decision

- Point / virtual tokens transposed separately in the update transformer, joined back by one `cat` in time-major
  order (two fewer copies per space block): 148.10 -> 147.97 ms, bit-exact, within noise; reverted (ab_2026-12-05c4).
- Owner decision: the 416 -> 256 channel 3x3 encoder conv on `cudnn_hacc` (fp16 accumulation): 148.01 -> 143.44 ms,
  goldens pass but online p99 0.01147 -> 0.01326 px of 0.014 (offline 0.00792 -> 0.00918, mean 0.00172 -> 0.00215
  of 0.0027); reverted for the margin (ab_2026-12-05c5). Microbenchmark (convb.py, 16 frames, channels-last fp16):
  torch / cuDNN already runs the encoder convs at 35-48 TFLOPS (fp32-accumulate peak ~47, `cudnn.benchmark` picks the
  same plans); `cudnn_hacc` 64 ch @ 192x256 1.39 -> 0.87 ms, 96 ch @ 96x128 0.90 -> 0.50, 416 -> 256 7.87 -> 4.81,
  128 ch @ 48x64 0.33 -> 0.17: all encoder convs ~-10 ms at 24 frames, only with a looser kernels tolerance.
- The correlation (cotracker_corr gather ~27 ms + batched GEMM 14 ms) is the other large block; a fused
  gather + GEMM would be a new kernel (gated).
