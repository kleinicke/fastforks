# Remaining TRT gaps: kernel profiles (2026-12-04, opus)

RTX 5060 Ti (sm_120), torch 2.14.1+cu130, kernels mode, commit in `commit.txt`. Capped units under gpulock-low.
`prof.py REF H W` prints wall / GPU time, kernel count, peak memory and the top 25 kernels (`prof_a.log`,
`prof_b.log`). `ops_rtm.log` attributes rt-monster's cat / copy ops to source lines (`../prof_1204/ops.py`).

| model, input | wall ms | GPU ms | kernels | peak MB | TRT ms |
|---|---|---|---|---|---|
| uvdoc 512 | 2.80 | 1.03 | 109 | 62 | 0.85 |
| rt-monster++ 994x1482 | 52.63 | 52.38 | 1327 | 901 | 44.1 |
| metric3d-vit-large 994x1482 | 104.27 | 103.44 | 1325 | 1616 | 91.42 |
| mask-rcnn 800x1344 | 15.38 | 12.63 | 653 | 357 | |

- uvdoc is host-bound: 1.03 ms on the GPU against 2.80 ms wall. The CUDA graphs are admitted only under the measured
  runtime, which gives 1.907 ms.
- rt-monster: the remaining time is spread out.
  - cuDNN convs 5.2, fused convs 3.0, flash 2.9 ms.
  - cats 2.57 + 0.81 ms (1.5 GB moved; sources in `ops_rtm.log`).
  - affine_act8 2.05, fp32 bilinear upsample 1.84 (17x), selective_cl 1.7, dgrad 1.55, clamp 1.37 ms (88x).
- metric3d: cuDNN implicit-GEMM convs 28.2 ms (88x), flash 14.4, fused GEMMs 17.5, cutlass GEMM 8.3 ms, copies
  5.1 + 1.3 ms, upsample 2.3 ms, nhwcAddPadding 2.2 ms.
- mask-rcnn: no single large item. The fused convs take 6.6 ms, roi_align 1.0 ms, and the rest is small ops.
