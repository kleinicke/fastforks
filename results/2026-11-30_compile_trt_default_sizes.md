# torch.compile / TensorRT at the default table sizes (2026-11-30)

GPU: NVIDIA GeForce RTX 5060 Ti 16 GB, torch 2.14.1+cu130, TensorRT 11.4.0.106. Worktree `wt-v031-comfy` (dev/v0.3.1).
Command per row (capped unit, gpulock): `tools/speed_check.py run --only <ref> --modes <mode> --out <scratch>.jsonl --no-core --timeout <s> --force`,
rows appended to `docs/data/speed_compile.jsonl`. The worker uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, cold Inductor cache.

| ref | mode | input | result | commit |
|---|---|---|---|---|
| memfof-sintel | compile | 1080x1920 | 1949.0 ms, compile 62.2 s, peak 14294/14636 MB alloc/reserved (supersedes the 11-15 OOM row, which used the default allocator) | ab3bbfa9b |
| flowformer-small-things | compile | 1080x1920 | 3500.6 ms, compile 104.1 s, peak 10137 MB alloc (was OOM: the global attention scores of the latent encoder, 8 GiB, now fused SDPA under torch.compile; patch embedding + latent projection chunked) | HEAD (uncommitted at measurement, see next commit) |
| flowformer-small-chairs | compile | 1080x1920 | 3497.6 ms, compile 104.0 s, peak 10137 MB alloc | same |
| flowformer-small-sintel | compile | 1080x1920 | 3500.2 ms, compile 103.5 s, peak 10137 MB alloc | same |

TensorRT at the default size, 2026-11-30 (same command, `--modes tensorrt`). The builder now gets the export's cached torch blocks back first (`build_tensorrt`: `gc.collect()` + `empty_cache()`), which fixed the 11-15 OOM of the HAT family:

| ref | input | result |
|---|---|---|
| hat-s-x4 | 512x512 | 604.3 ms, engine build 65.6 s, peak 1915 MB |
| hat-x4 | 512x512 | 961.8 ms, engine build 61.5 s, peak 2515 MB |
| real-hat-gan-x4 | 512x512 | 960.7 ms, engine build 60.7 s, peak 2515 MB |
| drct-l-x4 | 512x512 | 1412.0 ms, engine build 118.9 s, peak 2031 MB |
| raft-large(-things/-kitti), memflow(-sintel/-kitti), memfof-sintel/-kitti, flowformer-small-things/-chairs/-sintel | 1080x1920 | not possible: build needs > 16 GB (raft-large: one Myelin tactic asks for a 20 GB buffer; the others OOM in the builder / find no fitting tactic), unchanged after freeing torch's cache; `unsupported` rows |

## Segment 2 (2026-11-30, RTX 5060 Ti 16 GB)
Command: `tools/speed_check.py --only <ref> --force` (compile, tensorrt) under gpulock-low + cpuslot; rtdetrv4 originals via `tools/speed_original.py`. Rows in `docs/data/speed_compile.jsonl`, originals in `results/2026-11-30_speed_rtdetrv4_original.jsonl`.

| ref | compile ms | TRT ms |
|---|---|---|
| llmdet-tiny / base / large | 80.1 / 98.7 / 357.9 | 82.4 / 95.0 / 376.4 |
| mm-grounding-dino-large | 358.9 | 378.4 |
| rtdetrv4-s / m / l / x | 5.52 / 6.62 / 7.98 / 11.03 | 2.06 / 2.94 / 3.92 / 5.69 |
| pplcnet-doc-ori / docling-figure-classifier-v2.5 / uvdoc | 1.51 / 5.47 / 1.98 | 0.27 / 0.54 / 0.85 |
| ppocrv6 tiny / small / medium (1080x1920) | - | 2.0 / 4.5 / 17.4 |
| sapiens2 seg/normal/pose 0.4b, 1b | - | 291/403, 280/394, 197/565 |
| depthfm-v1 (994x1482) | - | 2234.7 |
| totalsegmentator-v3-total-single | 1915.7 | unsupported (no exportable module) |

Unsupported rows with reasons: great-igev-middlebury (context needs 16.4 GB), mediapipe-hand-landmarker, track-on-r, alltracker(-tiny), cotracker3-online, omni-dc, moge-3-vitl (torch.export), gimm-vfi-r (ONNX parser scatter_add). Fixes: plain rms_norm during ONNX export, ppocrv6 stack op.
