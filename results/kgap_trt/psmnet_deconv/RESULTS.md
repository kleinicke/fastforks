# PSMNet kernels: hourglass upsampling convs on fp16 accumulation (2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux, capped `gpulock-low` units. Before = HEAD 06a358d17 (`git archive`),
after = the commit that adds this file. Command: `[SRC=<before>/src] PARITY=1 XENV=PARITY bash
results/kgap_trt/ocr_v5rec/env.sh U force_ab.py psmnet-sceneflow:HxW` (scratch A/B script: first call, 3 warm-ups,
peak reset, median of 3 x 5; PARITY: graph-admitted output vs forced eager). Raw rows: `ab_2026-12-06.jsonl`.

Profile before (gap_scan2/prof.py, 544x960, GPU 65.7 ms): the 6 output-padded stride-2 `ConvTranspose3d`s of the
three hourglasses ran on torch's fp32-accumulate data-gradient kernel, 13.5 ms. Change: the Kernels runner calls the
existing `hacc_padded_deconvs` (as GwcNet / Cas-GwcNet / CFNet already do), so they run on `cudnn_hacc`'s
fp16-accumulate path. No new binary, card kernels unchanged.

| input | before ms | after ms | peak alloc MiB | reserved MiB |
|---|---:|---:|---|---|
| 544x960 | 67.024 | 58.920 | 649.1 -> 649.1 | 894 -> 894 |
| 994x1482 | 192.218 | 168.933 | 1783.4 -> 1783.4 | 1960 -> 1962 |
| 256x384 (graph pin) | 12.881 | 11.317 | 52.9 -> 52.9 | 330 -> 328 |

256x384: 20 calls admitted, graph output bit-identical to eager. GPU goldens (`-m gpu --record -k psmnet`): 2 passed,
kernels mean 0.00404 -> 0.00399 px, p99 0.0141 -> 0.01405 (re-recorded). tests/test_linux_graph_defaults.py +
test_policy.py pass. With the gated-off `stereo_regress` tail (LOG 155) on top, the tail saves another ~10 ms.
