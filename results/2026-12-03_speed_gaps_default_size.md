# Missing / failed speed cells at the site default size (2026-12-03)

Source: `tools/site_data.py` run on dev/v0.4.1 (0244064ee) over docs/data/speed*.jsonl. Default size = the site's `speed.preferred` = native input, else the task's standard (`_STD_SIZE`, default 1080x1920) if the eager rows have it, else the largest eager input.
Cells checked per model id: original (fp16 or fp32), portable, kernels (only where the card has them), compile, tensorrt. 625 variants (model ids); kernels, portable: no gap.

## Counts

78 cells not "ok": compile 7, original16 12, tensorrt 59

## never measured (20) - state BEFORE the fill; the 4 mediapipe cells (face/hand compile + tensorrt @ 1080x1920), cellpose-sam, 5 flow tensorrt and sapiens2-seg cells are measured since, see 'After the fill' and the mediapipe table below

- `cellpose-sam` compile @ 2048x2048
- `cellpose-sam` tensorrt @ 2048x2048
- `gem-x-body` original16 @ 1080x1920
- `gmflow-scale1-things` tensorrt @ 1080x1920
- `gmflow-scale1-mixdata` tensorrt @ 1080x1920
- `mediapipe-face-landmarker` compile @ 1080x1920
- `mediapipe-face-landmarker` tensorrt @ 1080x1920
- `mediapipe-hand-landmarker` compile @ 1080x1920
- `mediapipe-hand-landmarker` tensorrt @ 1080x1920
- `memfof-spring` tensorrt @ 1080x1920
- `sapiens2-seg-0.4b` compile @ 2048x1536
- `sapiens2-seg-0.4b` tensorrt @ 2048x1536
- `sapiens2-seg-1b` compile @ 2048x1536
- `sapiens2-seg-1b` tensorrt @ 2048x1536
- `sapiens2-normal-0.4b` compile @ 2048x1536
- `sapiens2-normal-0.4b` tensorrt @ 2048x1536
- `sapiens2-normal-1b` compile @ 2048x1536
- `sapiens2-normal-1b` tensorrt @ 2048x1536
- `sea-raft-m-spring` tensorrt @ 1080x1920
- `sea-raft-s-spring` tensorrt @ 1080x1920

## card marks public API planned (documented unavailable): TensorRT 11.4 engines diverge from portable on rectified KITTI pairs. Use ONNX R (2)

- `cas-gwcnet-gc-sceneflow` tensorrt @ 994x1482
- `cas-gwcnet-c-sceneflow` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): TensorRT 11.4 fails the Myelin tactic check at 994 x 1482. The 375 x 1242 standa (1)

- `las2-h` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): TensorRT 11.4 still fails the Myelin tactic check at 994 x 1482 (2)

- `bridgedepth-sf` tensorrt @ 994x1482
- `defom-stereo-vitl-sceneflow` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): TensorRT 11.4 still fails the Myelin tactic check at 994 x 1482 and 375 x 1242 (1)

- `bridgedepth-rvc-pretrain` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): component trials with FP32 DINOv2 or fine VGG engines introduce pose failures or (1)

- `romav1` tensorrt @ 768x1024

## card marks public API planned (documented unavailable): dynamic optimizer convergence and unsupported ONNX Cholesky decomposition (1)

- `geocalib-pinhole` tensorrt @ 1080x1920

## card marks public API planned (documented unavailable): the NF4 transformer expands its weights per call; no ONNX path yet (1)

- `marigold-v2-depth` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): the TensorRT 10 engine build fails (Myelin error on the attention graph) (7)

- `gmflow-scale2-things` tensorrt @ 1080x1920
- `gmflow-scale2-sintel` tensorrt @ 1080x1920
- `gmflow-scale2-mixdata` tensorrt @ 1080x1920
- `gmflow-scale2-regrefine6-things` tensorrt @ 1080x1920
- `gmflow-scale2-regrefine6-sintelft` tensorrt @ 1080x1920
- `gmflow-scale2-regrefine6-kitti` tensorrt @ 1080x1920
- `gmflow-scale2-regrefine6-mixdata` tensorrt @ 1080x1920

## card marks public API planned (documented unavailable): the fp16 engine outputs all NaN. At 994x1482, the fp32 builder also fails when a (1)

- `waft-stereo-b` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): the full FP32 engine diverges on pixels; the fixed RAFT encoder stage also loses (1)

- `gimm-vfi-r` tensorrt @ 1080x1920

## card marks public API planned (documented unavailable): the public graph's CNN outputs diverge from portable FP32. The validated standal (1)

- `mlsd` tensorrt @ 1080x1920

## card marks public API planned (documented unavailable): the staged CNN raises pose AUC@5 from 40.92 to 41.41 on 300 MegaDepth pairs. One (1)

- `xfeat-lighterglue` tensorrt @ 768x1024

## card marks public API planned (documented unavailable): the staged DISK CNN loses 1.92 pose AUC@5 points with default FP32 and 4.13 poin (1)

- `disk-lightglue` tensorrt @ 768x1024

## card marks public API planned (documented unavailable): torch.export cannot capture data-dependent Gaussian renderer shapes (1)

- `resplat-small-dl3dv` tensorrt @ 480x640

## card marks public API planned (documented unavailable): torch.export fails (TorchExportError, step 1/3 of the ONNX export) (5)

- `alltracker` tensorrt @ 480x854
- `alltracker-tiny` tensorrt @ 480x854
- `cotracker3-online` tensorrt @ 480x854
- `moge-3-vitl` tensorrt @ 994x1482
- `omni-dc` tensorrt @ 994x1482

## card marks public API planned (documented unavailable): torch.export stops at a data-dependent branch (the query start frames, model.py: (2)

- `track-on2` tensorrt @ 480x854
- `track-on-r` tensorrt @ 480x854

## measured, failed: unsupported: TensorRT 11 build at 1080x1920 needs a 20 GB Myelin buffer for the all-pairs correlation / attention (> 16 GB of this GPU). Tried: memory-pool limit 6, 4 and 2 GiB, builder optimization l (11)

- `flowformer-small-chairs` tensorrt @ 1080x1920
- `flowformer-small-things` tensorrt @ 1080x1920
- `flowformer-small-sintel` tensorrt @ 1080x1920
- `memflow` tensorrt @ 1080x1920
- `memflow-sintel` tensorrt @ 1080x1920
- `memflow-kitti` tensorrt @ 1080x1920
- `memfof-kitti` tensorrt @ 1080x1920
- `memfof-sintel` tensorrt @ 1080x1920
- `raft-large` tensorrt @ 1080x1920
- `raft-large-things` tensorrt @ 1080x1920
- `raft-large-kitti` tensorrt @ 1080x1920

## measured, failed: unsupported: engine build needs more than the 16 GB of this GPU at 1080x1920 (CUDA OOM in the builder) (1)

- `raft-small` tensorrt @ 1080x1920

## measured, failed: unsupported: the TensorRT export accepts only prepared 192x192x192 network patches (sliding-window inference runs in eager code around them), so the table size 200x200 has no whole-model engine (1)

- `nninteractive` tensorrt @ 200x200

## measured, failed: unsupported: the engine builds, but its execution context needs 16.4 GB of activation memory at 994x1482 (more than the 16 GB GPU); torch.compile is measured (1)

- `great-igev-middlebury` tensorrt @ 994x1482

## measured, failed: unsupported: the exported graph has a scatter_add node (reduction) that the TensorRT 11 ONNX parser rejects (same limit as gimm-vfi-r); no replacement without changing the flow-splatting op (1)

- `gimm-vfi-r-p` tensorrt @ 1080x1920

## measured, failed: unsupported: the full model cannot be exported (the Gaussian pruning in the renderer reads data-dependent counts with .tolist(), torch.export raises GuardOnDataDependentSymNode); only the standalone G (1)

- `resplat-base-re10k` tensorrt @ 480x640

## measured, failed: unsupported: the portable matanyone path is a stateful video pipeline (memory bank updated per frame, inference_core) and exposes no single exportable module (BackendUnavailableError); a fixed-shape p (1)

- `matanyone` tensorrt @ 1080x1920

## measured, failed: unsupported: the portable network is a sliding-window nnU-Net run (no single exportable module); torch.compile is measured (1)

- `totalsegmentator-v3-total-single` tensorrt @ 200x200

## original fp32 OOM (accepted by policy) (11)

- `depthfm-v1` original16 @ 994x1482
- `flowformer-small-chairs` original16 @ 1080x1920
- `flowformer-small-things` original16 @ 1080x1920
- `flowformer-small-sintel` original16 @ 1080x1920
- `gimm-vfi-r` original16 @ 1080x1920
- `gimm-vfi-r-p` original16 @ 1080x1920
- `great-igev-middlebury` original16 @ 994x1482
- `marigold-v2-depth` original16 @ 994x1482
- `memfof-kitti` original16 @ 1080x1920
- `memfof-sintel` original16 @ 1080x1920
- `seedvr2-7b` original16 @ 512x512


## After the fill (2026-12-03, same day, RTX 5060 Ti, dev/v0.4.1 + this commit)

Command: `speed_check.py run --modes tensorrt compile --only <refs> --out ...` under `review/cpuslot --gpu systemd-run -p MemoryMax=20G`, venv `fastforks/.venv` (has tensorrt 11.4), `gpulock-low`. Raw rows: `results/raw/2026-12-03_speed_gap_fill.jsonl` (also appended to docs/data/speed_compile.jsonl).

Root causes fixed: (1) `speed_check.jobs()` measured compile/TRT at the last portable input, the site shows the standard (1080x1920) one, so the cells were absent at the shown size; (2) mediapipe: compile/TRT used synthetic inputs with no hand/face, the CUDA-graph cache of `TfliteNet` broke export/compile (now bypassed when exporting/compiling), the face net input was the detector size; (3) cellpose-sam: the exported module contained the percentile normalisation (torch.quantile sort -> TensorRT TopK K limit); the module now takes the normalised image.

Cells at default size: compile 7 -> 0 non-ok; tensorrt 59 -> 49 non-ok (10 refs filled: 2 mediapipe, cellpose-sam, 5 flow nets, 2 sapiens2-seg, ... see raw rows); original16 12 unchanged (upstream fp16 OOM or no fp16 run, 11 OOM + gem-x-body missing: upstream rerun, not done).

Still blocked tensorrt (49): 11 Myelin 20 GB build at 1080x1920 (flowformer, memflow, ...), 7 gmflow-scale2 Myelin attention, 5 torch.export fails (alltracker x2, cotracker3-online, moge-3-vitl, omni-dc), 2 sapiens2-normal ONNX conversion (owned by the sapiens2 agent), 2+2+1+1 Myelin/divergence at 994x1482 (bridgedepth, defom, cas-gwcnet, las2-h), 2 track-on data-dependent branch, rest single cases with a card `planned_reason` (see gaps2 grouping above in the card reasons).

## Mediapipe at 1080x1920 (ms, median of 3x5; TRT = landmark network only, fp16 engine)

| model | upstream | portable (end to end) | compile | TensorRT | TRT build / ONNX export / cached load |
|---|---|---|---|---|---|
| hand landmarker | 27.81 | 3.10 | 4.89 | 0.263 | 8.3 s / 3.9 s / 0.01 s |
| face landmarker | 7.86 | 3.04 | 8.61 | 0.588 | 38.8 s / 7.5 s / 0.06 s |

TRT peak memory is torch-side only (hand 108 MB, face 38 MB) and is not compared.
