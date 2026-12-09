# swin_mlp: DRCT growth widths, AREG, HAT OCAB (2026-12-09)

GPU RTX 5060 Ti (sm_120), driver 595.99.02, torch 2.14.1+cu130, branch dev/v0.4.2-kernels.

## Kernel bench (270400 rows = SwinIR/DRCT tokens at 520 x 520, fp16, median of timed runs after warm-up)

Command: `gpulock timeout 400 .venv/bin/python results/kopt_2026-12-09/bench_swin_mlp_wide.py` (variants built as
`x_pre_<CP>_w<warps>_a<ACC2>_r<AREG>` in lib `swin_mlp@4561de79a91c`, raw: `bench_swin_mlp_wide.log`).
Error = |out - fp32 reference|, unfused = the kernels-mode module path (fp16-accumulate GEMMs).

| C (padded) | unfused ms / MB | chosen variant | ms / MB | err max (unfused / fused) | rejected variants (ms) |
|---|---|---|---|---|---|
| 180 (192) | 4.504 / 465 | w8 ACC2 4 AREG 1 (existing) | 2.222 / 93 | 0.00464 / 0.00437 | AREG 0: 2.346 |
| 212 (224) | 5.418 / 547 | w8 ACC2 4 AREG 0 | 2.992 / 109 | 0.00438 / 0.00426 | ACC2 0: 3.364, AREG 1: 3.018 |
| 240 (240) | 5.769 / 619 | w7 ACC2 4 AREG 0 | 3.610 / 124 | 0.00521 / 0.00437 | AREG 1 (old): 3.744 |
| 244 (256) | 6.143 / 629 | w6 ACC2 4 AREG 0 | 4.427 / 126 | 0.00513 / 0.00448 | ACC2 0: 5.228 |
| 276 (288) | 7.895 / 712 | w5 ACC2 4 AREG 0 | 6.628 / 142 | 0.00484 / 0.00427 | ACC2 0: 7.663 |
| 308 (320) | 9.030 / 794 | w4 ACC2 0 AREG 0 | 8.212 / 159 | 0.00465 / 0.00447 | ACC2 4: 8.806 (128 B spill) |

ptxas (sm_120, final lib `swin_mlp@7ab943334b64`): no spills except pre_144 (104 B, unchanged); 168-255 registers.
Warps per block: the most that fit 99 KB of shared memory (224: 8, 240: 7, 256: 6, 288: 5, 320: 4).

## Model speed (kernels mode, `tools/speed_check.py run --modes kernels --force --no-profile`, under gpulock)

Before: the committed floor rows (docs/data/speed.jsonl); after: commit 7faae1d30 (`speed_wide.sh`, `speed_wide.jsonl`).
DRCT gains from the wide widths, HAT from OCAB + AREG, SwinIR-L from AREG at C 240; Swin2SR unchanged (noise).

| ref | input | ms before -> after | peak alloc / reserved MB before -> after | first call s before -> after |
|---|---|---|---|---|
| anysplat | 336x518 | 317.0 -> 310.8 (-2.0 %) | 4048/5018 -> 4039/4214 | 0.766 -> 0.66 |
| swinir-m-x4 | 512x512 | 360.7 -> 360.1 (-0.2 %) | 947/966 -> 947/966 | 0.533 -> 0.53 |
| swinir-l-x4-real | 512x512 | 676.6 -> 667.3 (-1.4 %) | 1286/1358 -> 1286/1358 | 0.806 -> 0.797 |
| hat-x4 | 512x512 | 746.3 -> 732.9 (-1.8 %) | 1053/1164 -> 1055/1086 | 1.004 -> 0.993 |
| hat-s-x4 | 512x512 | 527.7 -> 517.3 (-2.0 %) | 824/914 -> 825/836 | 0.749 -> 0.751 |
| mvsplat-re10k | 336x518 | 83.4 -> 81.7 (-2.1 %) | 907/1186 -> 905/1116 | 0.826 -> 0.713 |
| megaflow | 375x1242 | 181.8 -> 180.3 (-0.9 %) | 2079/2212 -> 2074/2106 | 1.549 -> 0.622 |
| megaflow | 1080x1920 | 618.6 -> 609.9 (-1.4 %) | 2646/2890 -> 2642/2726 | 0.624 -> 0.614 |
| drct-x4 | 512x512 | 590.2 -> 559.9 (-5.1 %) | 1527/1630 -> 1537/1640 | 0.656 -> 0.625 |
| drct-l-x4 | 512x512 | 1148.8 -> 1088.4 (-5.3 %) | 1572/1674 -> 1591/1694 | 1.204 -> 1.142 |
| swin2sr-x2 | 512x512 | 400.8 -> 400.9 (+0.0 %) | 1178/1364 -> 1178/1364 | 0.526 -> 0.524 |
| swin2sr-x4 | 512x512 | 424.8 -> 425.2 (+0.1 %) | 1234/1746 -> 1234/1746 | 0.543 -> 0.553 |

## Fused conv bias (cudnn_hacc.module_conv_fused_bias) A/B

`ab_fuse_bias.sh`: A1 / B (all module_conv calls fused via `fusebias_site/sitecustomize.py`) / A2, kernels mode,
median ms (noise <= 0.45 %):

| ref | input | A1 | B | A2 | B vs mean A | decision |
|---|---|---|---|---|---|---|
| anysplat | 336x518 | 317.58 | 310.94 | 317.54 | -2.1 % | fused |
| mvsplat-re10k | 336x518 | 83.33 | 81.59 | 83.37 | -2.1 % | fused |
| megaflow | 375x1242 | 182.06 | 180.28 | 181.57 | -0.8 % | fused |
| megaflow | 1080x1920 | 618.41 | 609.79 | 618.46 | -1.4 % | fused |
| geocalib-pinhole | 1080x1920 | 52.48 | 50.31 | 52.07 | -3.8 % | kept: golden fails (focal 873.7 -> 871.7, mean 0.43 > 0.087) |
| nafnet-gopro | 512 / 720x1280 | 28.27 / 119.60 | 28.38 / 118.54 | 28.27 / 119.63 | +0.4 / -0.9 % | kept (mixed) |
| nafnet-sidd | 512x512 | 22.07 | 22.22 | 22.12 | +0.5 % | kept |
| span-x4, dat-light-x4, realesr-general-x4v3 | 512x512 | | | | -0.2 / 0.0 / +0.1 % | kept (no gain) |

Peak memory unchanged in every row.

Second A/B (`ab_fuse2_*.jsonl`): vggt-1b 336x518 414.46 / 407.14 / 414.65 ms (-1.8 %), lingbot-map 480x640 457.15 /
452.67 / 457.23 ms (-1.0 %); both goldens pass with the bias in the plan. Every `route_convs` family is now faster
fused, so `route_convs` always fuses (commit c3545f1b0, `speed_route.sh`):

| ref | input | ms before -> after | peak alloc / reserved MB before -> after | first call s before -> after |
|---|---|---|---|---|
| vggt-1b | 336x518 | 415.8 -> 405.6 (-2.5 %) | 3517/4124 -> 3507/3694 | 0.69 -> 0.627 |
| vggt-omega-1b-512 | 336x518 | 382.6 -> 381.6 (-0.3 %) | 3002/3186 -> 2996/3090 | 0.659 -> 0.702 |
| lingbot-map | 480x640 | 456.3 -> 452.5 (-0.8 %) | 3879/5222 -> 3868/4050 | 0.847 -> 0.7 |

Third A/B (`ab_fuse_bias3.sh`, `ab_fuse3_*.jsonl`), the other `module_conv` families: lw-detr-medium-coco 8.90 / 8.81 /
8.79 ms (-0.4 %, noise 0.8 %), anycalib-pinhole 27.40 / 27.27 / 27.16 (-0.1 %), swinir-m-x4 360.50 / 362.79 / 359.97
(+0.7 %), drct-x4 559.70 / 558.22 / 560.04 (-0.3 %), swin2sr-x4 424.82 / 426.46 / 424.66 (+0.4 %): no gain, they keep
`module_conv`.

## C 144 (HAT-S) spill (`bench_144.sh`, `gpu_tests_144.sh`, `speed_144.jsonl`)

270400 rows, ms (two runs equal to 0.002 ms): w12 AREG 1 (old, 104 B spill) 1.455, w12 AREG 0 1.481, w8 AREG 1 1.561,
w12 ACC2 0 1.611, **w16 AREG 0 1.389** (-4.5 %, 172 B spill, 99 KB shared memory exactly), same error (max 0.00425).
Adopted (lib `swin_mlp@c2e2c51e29bc`, swin goldens re-recorded). hat-s-x4 512x512: 517.3 -> 516.8 ms (core 518.7 -> 513.7),
peak 825/836 MB unchanged, first call 0.751 -> 0.74 s.
