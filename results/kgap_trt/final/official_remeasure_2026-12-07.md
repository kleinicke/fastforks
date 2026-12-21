# Official CUDA re-measure, 2026-12-07

Device RTX 5060 Ti 16 GB, torch 2.14.1+cu130, code dev/v0.4.1 at 16559bae3 (includes all Opus kernel worker commits, LOG 224-244).
Command: `OUT=results/kgap_trt/official/f1207<a-f>.jsonl results/kgap_trt/official/run.sh <refs>` (queue `official/final_1207.sh`): `tools/speed_check.py run --sides lib --force --modes kernels`, one gpulock-low (timeout 175) per ref, graph host env of `graphenv_kernels.sh`, protocol of docs/data/speed.jsonl (first call, 3 warm-up, median of 3 rounds x 5), run in a cpuslot --gpu capped unit (12 GB). Raw rows: `official/f1207[a-f].jsonl`; exported (appended, latest row wins) via `speed_check.py export` to docs/data/speed.jsonl (`official/f1207_floor_rows.jsonl`).

Old = previous docs/data/speed.jsonl row (8af94a393 and earlier), new = this run. Memory = peak allocated MB.

| ref | input | old ms | new ms | change | old MB | new MB | first call s | noise |
|---|---|---|---|---|---|---|---|---|
| sam-vit-b | 1024x1024 | 31.91 | 22.21 | -30.4 % | 359 | 343 | 0.285 | 0.0058 |
| sam-vit-b | 840x1297 | 32.36 | 22.64 | -30.0 % | 359 | 343 | 0.023 | 0.0035 |
| sam-vit-l | 1024x1024 | 70.33 | 56.89 | -19.1 % | 811 | 781 | 0.303 | 0.0096 |
| sam-vit-l | 840x1297 | 70.68 | 57.66 | -18.4 % | 811 | 782 | 0.057 | 0.013 |
| sam-vit-h | 1024x1024 | 124.29 | 122.49 | -1.5 % | 1457 | 1458 | 0.383 | 0.0015 |
| sam-vit-h | 840x1297 | 125.02 | 122.89 | -1.7 % | 1458 | 1458 | 0.123 | 0.0014 |
| sam-hq-vit-b | 1024x1024 | 34.19 | 24.42 | -28.6 % | 369 | 356 | 0.342 | 0.004 |
| sam-hq-vit-b | 840x1297 | 34.53 | 24.84 | -28.1 % | 370 | 356 | 0.025 | 0.0003 |
| sam-hq-vit-l | 1024x1024 | 72.68 | 59.26 | -18.5 % | 824 | 794 | 0.378 | 0.005 |
| sam-hq-vit-l | 840x1297 | 73.28 | 59.74 | -18.5 % | 824 | 795 | 0.06 | 0.0022 |
| sam-hq-vit-h | 1024x1024 | 126.91 | 124.88 | -1.6 % | 1473 | 1474 | 0.438 | 0.001 |
| sam-hq-vit-h | 840x1297 | 127.53 | 125.39 | -1.7 % | 1474 | 1475 | 0.125 | 0.0024 |
| vitmatte-s | 1080x1920 | 50.22 | 47.23 | -5.9 % | 591 | 595 | 0.171 | 0.0019 |
| vitmatte-b | 1080x1920 | 83.94 | 75.30 | -10.3 % | 722 | 731 | 0.236 | 0.0054 |
| cellpose-sam | 677x677 | 326.16 | 218.86 | -32.9 % | 801 | 787 | 0.21 | 0.0037 |
| cellpose-sam | 2048x2048 | 2127.44 | 1453.60 | -31.7 % | 1425 | 1418 | 1.45 | 0.0012 |
| cellpose-sam | 383x512 | 145.78 | 101.67 | -30.3 % | 746 | 735 | 0.509 | 0.0104 |
| mask2former-swinl-ade20k | 1024x2048 | 60.15 | 50.17 | -16.6 % | 999 | 926 | 0.059 | 0.0013 |
| mask2former-swinl-ade20k | 512x512 | 35.95 | 32.37 | -10.0 % | 873 | 695 | 0.288 | 0.0007 |
| oneformer-swinl-ade20k | 1024x2048 | 105.52 | 70.07 | -33.6 % | 1768 | 1687 | 0.079 | 0.0016 |
| oneformer-swinl-ade20k | 512x512 | 43.77 | 35.06 | -19.9 % | 948 | 759 | 0.371 | 0.0008 |
| depthsplat-small-re10k | 336x518 | 91.36 | 58.43 | -36.0 % | 766 | 549 | 0.745 | 0.0032 |
| tapir | 480x854 | 140.75 | 87.65 | -37.7 % | 463 | 457 | 0.612 | 0.0023 |
| bootstapir | 480x854 | 190.66 | 118.03 | -38.1 % | 499 | 508 | 0.418 | 0.0017 |
| mvsplat-re10k | 336x518 | 122.81 | 83.45 | -32.0 % | 928 | 907 | 0.826 | 0.0029 |
| megaflow | 1080x1920 | 699.03 | 618.56 | -11.5 % | 2642 | 2646 | 0.624 | 0.0002 |
| megaflow | 375x1242 | 199.78 | 181.82 | -9.0 % | 2095 | 2079 | 1.549 | 0.0005 |
| tapnext | 480x854 | 380.74 | 324.38 | -14.8 % | 1205 | 804 | 0.583 | 0.0036 |
| rf-detr-n-coco | 800x1344 | 2.39 | 2.08 | -13.1 % | 117 | 117 | 0.397 | 0.0056 |
| rf-detr-s-coco | 800x1344 | 3.33 | 2.96 | -11.2 % | 128 | 129 | 0.363 | 0.0009 |
| rf-detr-m-coco | 800x1344 | 3.86 | 3.46 | -10.4 % | 136 | 137 | 0.363 | 0.0037 |
| rf-detr-l-coco | 800x1344 | 5.30 | 4.85 | -8.6 % | 149 | 150 | 0.377 | 0.0018 |
| rf-detr-seg-n-coco | 800x1344 | 3.68 | 3.40 | -7.6 % | 125 | 126 | 0.332 | 0.0008 |
| rf-detr-seg-s-coco | 800x1344 | 4.28 | 3.96 | -7.3 % | 132 | 133 | 0.325 | 0.002 |
| rf-detr-seg-m-coco | 800x1344 | 5.31 | 5.01 | -5.5 % | 141 | 142 | 0.383 | 0.001 |
| rf-detr-seg-l-coco | 800x1344 | 6.60 | 6.17 | -6.6 % | 150 | 151 | 0.318 | 0.0002 |
| rf-detr-seg-xl-coco | 800x1344 | 10.44 | 9.85 | -5.7 % | 178 | 178 | 0.316 | 0.0002 |
| rf-detr-seg-2xl-coco | 800x1344 | 15.98 | 15.52 | -2.9 % | 209 | 210 | 0.331 | 0.0071 |
| monster-sceneflow | 375x1242 | 185.94 | 178.69 | -3.9 % | 1231 | 1124 | 0.503 | 0.002 |
| monster-sceneflow | 994x1482 | 654.51 | 623.54 | -4.7 % | 2216 | 1844 | 0.634 | 0.0004 |
| monster-mix-all | 375x1242 | 186.75 | 178.50 | -4.4 % | 1231 | 1124 | 0.445 | 0.0055 |
| monster-mix-all | 994x1482 | 655.78 | 622.61 | -5.1 % | 1829 | 1844 | 0.627 | 0.0009 |
| monster-plusplus-mix-all | 994x1482 | 657.58 | 638.78 | -2.9 % | 1919 | 1842 | 0.638 | 0.0008 |
| faster-rcnn-r50-fpn-3x-coco | 800x1344 | 14.99 | 13.32 | -11.2 % | 350 | 346 | 0.411 | 0.002 |
| mask-rcnn-r50-fpn-3x-coco | 800x1344 | 16.41 | 14.88 | -9.3 % | 360 | 357 | 0.343 | 0.0017 |
| detr-r50-coco | 800x1344 | 7.25 | 7.00 | -3.5 % | 220 | 214 | 0.207 | 0.0009 |
| detr-r101-coco | 800x1344 | 9.71 | 8.76 | -9.8 % | 256 | 251 | 0.128 | 0.0061 |
| u2net | 1080x1920 | 5.18 | 4.43 | -14.5 % | 161 | 160 | 0.139 | 0.0013 |
| u2netp | 1080x1920 | 2.92 | 2.50 | -14.2 % | 72 | 72 | 0.126 | 0.0019 |
| u2net-human-seg | 1080x1920 | 5.14 | 4.43 | -13.7 % | 161 | 160 | 0.131 | 0.0033 |
| isnet-general-use | 1080x1920 | 12.10 | 8.91 | -26.4 % | 487 | 241 | 0.097 | 0.0039 |
| isnet | 1080x1920 | 12.12 | 8.91 | -26.5 % | 487 | 241 | 0.096 | 0.0038 |
| retinaface-resnet50 | 1080x1920 | 11.70 | 11.12 | -4.9 % | 379 | 386 | 0.087 | 0.0075 |
| retinaface-mobilenet0.25 | 1080x1920 | 2.74 | 1.93 | -29.4 % | 105 | 106 | 0.074 | 0.0047 |
| rt-monster-plusplus-mix-all | 375x1242 | 29.47 | 25.29 | -14.2 % | 884 | 341 | 0.358 | 0.0271 |
| rt-monster-plusplus-mix-all | 994x1482 | 93.76 | 48.22 | -48.6 % | 1277 | 836 | 0.064 | 0.0018 |
| metric3d-vit-large | 518x770 | 111.84 | 90.00 | -19.5 % | 1152 | 1248 | 0.475 | 0.0063 |
| metric3d-vit-large | 994x1482 | 112.64 | 90.79 | -19.4 % | 1164 | 1260 | 0.088 | 0.0031 |
| moge-2-vitl-normal | 518x770 | 73.92 | 71.89 | -2.8 % | 1481 | 1180 | 0.497 | 0.0117 |
| moge-2-vitl-normal | 994x1482 | 73.43 | 72.44 | -1.3 % | 1498 | 1308 | 0.254 | 0.007 |
| sam2.1-hiera-tiny | 1024x1024 | 13.91 | 9.69 | -30.4 % | 316 | 263 | 0.167 | 0.0031 |
| sam2.1-hiera-tiny | 840x1297 | 13.90 | 9.78 | -29.6 % | 316 | 263 | 0.01 | 0.0062 |
| sam2.1-hiera-small | 1024x1024 | 15.56 | 10.99 | -29.3 % | 330 | 277 | 0.156 | 0.0077 |
| sam2.1-hiera-small | 840x1297 | 15.54 | 11.07 | -28.8 % | 330 | 277 | 0.012 | 0.0079 |
| sam2.1-hiera-base-plus | 1024x1024 | 22.57 | 17.18 | -23.9 % | 422 | 367 | 0.184 | 0.0042 |
| sam2.1-hiera-base-plus | 840x1297 | 22.58 | 17.19 | -23.9 % | 423 | 368 | 0.018 | 0.0029 |
| sam2.1-hiera-large | 1024x1024 | 49.19 | 38.09 | -22.6 % | 751 | 689 | 0.187 | 0.0178 |
| sam2.1-hiera-large | 840x1297 | 48.66 | 38.30 | -21.3 % | 752 | 689 | 0.037 | 0.0174 |
| moge-2-vitb-normal | 518x770 | 40.17 | 36.54 | -9.0 % | 983 | 742 | 0.402 | 0.0008 |
| moge-2-vitb-normal | 994x1482 | 40.70 | 37.34 | -8.2 % | 1093 | 864 | 0.222 | 0.0006 |
| memfof | 1080x1920 | 239.95 | 216.52 | -9.8 % | 749 | 755 | 0.216 | 0.0004 |
| memfof | 375x1242 | 50.47 | 46.76 | -7.4 % | 282 | 288 | 0.163 | 0.0086 |
| memfof-kitti | 1080x1920 | 1565.08 | 1036.16 | -33.8 % | 3805 | 3823 | 1.034 | 0.0006 |
| memfof-kitti | 375x1242 | 308.84 | 195.22 | -36.8 % | 786 | 655 | 0.291 | 0.001 |
| ema-vfi | 1080x1920 | 134.06 | 125.45 | -6.4 % | 1601 | 1610 | 0.134 | 0.0007 |
| ema-vfi | 480x854 | 24.75 | 23.55 | -4.8 % | 477 | 485 | 0.155 | 0.0066 |
| ema-vfi-small | 1080x1920 | 51.96 | 47.52 | -8.6 % | 977 | 1010 | 0.073 | 0.0007 |
| ema-vfi-small | 480x854 | 10.93 | 9.31 | -14.9 % | 250 | 259 | 0.147 | 0.0004 |
| ema-vfi-t | 1080x1920 | 133.91 | 125.53 | -6.3 % | 1601 | 1610 | 0.134 | 0.0015 |
| ema-vfi-t | 480x854 | 24.76 | 23.55 | -4.9 % | 477 | 485 | 0.154 | 0.0065 |
| ema-vfi-small-t | 1080x1920 | 51.90 | 47.52 | -8.4 % | 977 | 1010 | 0.07 | 0.0013 |
| ema-vfi-small-t | 480x854 | 10.28 | 9.26 | -9.9 % | 250 | 259 | 0.147 | 0.0004 |
| moge-2-vits-normal | 518x770 | 31.79 | 27.98 | -12.0 % | 813 | 590 | 0.382 | 0.008 |
| moge-2-vits-normal | 994x1482 | 33.26 | 28.47 | -14.4 % | 932 | 710 | 0.232 | 0.0001 |
| moge-3-vitl | 518x770 | 145.26 | 143.83 | -1.0 % | 1293 | 1302 | 0.63 | 0.001 |
| moge-3-vitl | 994x1482 | 142.16 | 140.96 | -0.8 % | 1416 | 1425 | 0.326 | 0.0011 |
| memfof-sintel | 1080x1920 | 1540.61 | 1036.21 | -32.7 % | 3805 | 3823 | 1.036 | 0.0004 |
| memfof-sintel | 375x1242 | 309.07 | 195.24 | -36.8 % | 786 | 655 | 0.289 | 0.0008 |
| memfof-spring | 1080x1920 | 240.29 | 216.49 | -9.9 % | 749 | 755 | 0.301 | 0.0006 |
| triposr | 512x512 | 111.99 | 80.90 | -27.8 % | 1025 | 1048 | 0.483 | 0.0043 |
| rtdetrv2-s-coco | 800x1344 | 4.10 | 2.58 | -37.3 % | 137 | 128 | 0.358 | 0.0043 |
| rtdetrv2-m-coco | 800x1344 | 5.19 | 3.23 | -37.8 % | 159 | 154 | 0.295 | 0.0035 |
| rtdetrv2-ms-coco | 800x1344 | 5.40 | 3.77 | -30.3 % | 169 | 162 | 0.265 | 0.0064 |
| rtdetrv2-l-coco | 800x1344 | 6.53 | 4.55 | -30.3 % | 180 | 185 | 0.255 | 0.001 |
| rtdetrv2-x-coco | 800x1344 | 9.17 | 6.78 | -26.1 % | 247 | 252 | 0.235 | 0.0055 |
| dfine-n-coco | 800x1344 | 2.48 | 1.78 | -28.4 % | 94 | 62 | 0.309 | 0.0013 |
| dfine-s-coco | 800x1344 | 3.75 | 2.44 | -34.9 % | 108 | 105 | 0.32 | 0.0062 |
| dfine-m-coco | 800x1344 | 5.07 | 3.47 | -31.6 % | 129 | 124 | 0.317 | 0.0012 |
| dfine-l-coco | 800x1344 | 6.53 | 4.54 | -30.5 % | 151 | 146 | 0.281 | 0.0021 |
| dfine-x-coco | 800x1344 | 9.59 | 6.83 | -28.7 % | 231 | 216 | 0.247 | 0.0006 |

Not exported (input differs from the floor row, so not comparable; floor row kept): `sam-3d-body-dinov3-h` (floor: camera.png + golden box, tool used synthetic: 390.8 ms), `edgetam` (floor dtype and scene differ), `monster-plusplus-mix-all` 375x1242 (floor synthetic, tool used KITTI).
Notes: `rt-monster-plusplus-mix-all` 375x1242 noise 2.7 %. portable / compile / TensorRT rows were not re-measured. Not re-measured (changed after 8af94a393 but small or shared-lib only; needs a later pass): stereo spx_upsample families (9), raft_flow tiled correlation (raft, sea-raft, memflow, gimm-vfi), pad_conv / precise_conv gated-off paths, rtmpose / rtmo, flowseek, cotracker.
Opus partial rows `official/b1207*.jsonl` (commit 3eb4147d1+dirty) were not used; all refs above were re-run at 16559bae3.
