# Peak-memory probe of the stale kernel_gaps peak rows (2026-12-05)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, commit d8c6bbfde. `mem.py REF H W MODE...` (bench_inputs; first call, 3 warm-ups,
peak reset, median of 3 rounds x median of 5). Command: `bash results/kgap_trt/ocr_v5rec/env.sh rmem
results/kgap_trt/resplat/mem.py REF H W kernels portable`. MiB.

| ref, size | mode | ms | resident | peak alloc | peak reserved |
|---|---|---|---|---|---|
| resplat-small (bench size) | kernels / portable | | | 1099 | 1111 |
| moge-2-vits-normal 994x1482 | kernels | 28.348 | 87 | 602 | 734 |
| moge-2-vits-normal 994x1482 | portable | 56.182 | 121 | 536 | 812 |
| loftr-indoor 768x1024 | kernels | 85.886 | 40 | 740 | 976 |
| loftr-indoor 768x1024 | portable | 109.982 | 72 | 740 | 1440 |

resplat: the kernel_gaps peak row is stale (now kernels 1099 vs portable 1111, fixed). moge kernels peak alloc +66 MiB
over portable (reserved lower): claimed by another worker (pad_conv). loftr: no peak gap; speed gap vs compile next.
