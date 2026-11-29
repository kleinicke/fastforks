# torch.compile / TensorRT at the default table sizes (2026-11-30)

GPU: NVIDIA GeForce RTX 5060 Ti 16 GB, torch 2.14.1+cu130, TensorRT 11.4.0.106. Worktree `wt-v031-comfy` (dev/v0.3.1).
Command per row (capped unit, gpulock): `tools/speed_check.py run --only <ref> --modes <mode> --out <scratch>.jsonl --no-core --timeout <s> --force`,
rows appended to `docs/data/speed_compile.jsonl`. The worker uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, cold Inductor cache.

| ref | mode | input | result | commit |
|---|---|---|---|---|
| memfof-sintel | compile | 1080x1920 | 1949.0 ms, compile 62.2 s, peak 14294/14636 MB alloc/reserved (supersedes the 11-15 OOM row, which used the default allocator) | ab3bbfa9b |
