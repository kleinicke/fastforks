# Drop-in benchmark: fastforks.compat vs rembg 2.0.88 / controlnet_aux 0.0.10

- date 2026-11-29, GPU RTX 5060 Ti 16 GB, base commit 4e55ae0ba (dev/v0.3.1-dropins), 3 runs median, 2 test images
- command: tools/bench_dropins.py rembg --impl ours|ref --out DIR --runs 3, then report --out DIR; peak = nvidia-smi per-pid sampler incl. CUDA context
- reference rembg: onnxruntime-gpu 1.32 (CUDA EP, cuDNN 9) in ref-venvs/rembg; raw data: results/2026-11-29_dropins_bench.json

| lib | model | ref ms | ours ms | ref peak MiB | ours peak MiB | size | MAE | corr | IoU@0.5 |
|---|---|---|---|---|---|---|---|---|---|
| rembg | u2netp | 19.6 | 11.4 | 794 | 284 | same | 0.018 | 0.991 | 0.935 |
| rembg | u2net | 26.5 | 10.5 | 1298 | 384 | same | 0.007 | 0.999 | 0.996 |
| rembg | u2net_human_seg | 26.7 | 10.5 | 1298 | 394 | same | 0.003 | 0.999 | 0.997 |
| rembg | isnet-general-use | 110.5 | 13.0 | 1298 | 774 | same | 0.002 | 1.000 | 0.996 |
| rembg | birefnet-general-lite | 278.8 | 40.9 | 14614 | 1016 | same | 0.002 | 1.000 | 0.999 |
| rembg | birefnet-general | 495.6 | 103.9 | 15638 | 1374 | same | 0.002 | 1.000 | 0.999 |

## controlnet_aux (ours only; reference not measured)

| class | ours ms | ours peak MiB |
|---|---|---|
| HEDdetector | 6.8 | 352 |
| MLSDdetector | 8.4 | 354 |
| TEEDdetector | 4.7 | 310 |
| AnylineDetector | 20.6 | 792 |
| MidasDetector | 50.9 | 1318 |
| ZoeDetector | 147.5 | 2990 |
| LineartDetector | 8.1 | 494 |
| LineartAnimeDetector | 6.6 | 540 |
| PidiNetDetector | 9.8 | 620 |
| OpenposeDetector | 14.1 | 780 |
| DWposeDetector | 14.2 | 970 |

Gaps: the controlnet_aux reference run (speed, memory, agreement) never got the GPU lock (starved > 1 h behind other jobs); DWpose reference needs mmcv/mmdet/mmpose (not installable); reference rembg peaks include the ORT memory arena.
