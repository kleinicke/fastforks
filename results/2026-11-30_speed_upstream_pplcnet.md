# Upstream speed + memory: PP-LCNet doc orientation (2026-11-30)
Command: `ref-venvs/paddleocr/bin/python tools/bench_docnets_original.py pplcnet OUT.jsonl [--half]` (gpulock-low), RTX 5060 Ti, paddlepaddle 3.3.1 GPU, `paddle.inference` on the PaddleX `inference.json`, 224x224 synthetic, median of 15 after 3 warm-ups.
Rows: `upstream-default` fp32 2.905 ms, 68 MB; `upstream` Paddle fp16 GPU precision 3.213 ms, 62 MB (fp16 is slower than fp32 for this tiny net).
Memory: Paddle's own allocator counters do not see the predictor's pools (they read 4 MB), so the value is the process' NVML GPU memory above the idle CUDA context (alloc = reserved).
Timing includes the host-side PaddleX transform (OpenCV resize, crop, normalise) and host copies.
