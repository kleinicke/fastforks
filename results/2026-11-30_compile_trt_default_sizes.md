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
