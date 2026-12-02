# Upstream speed + memory: UVDoc (2026-11-30)
Command: `fastforks/.venv/bin/python -I tools/bench_docnets_original.py uvdoc OUT.jsonl [--half]` (gpulock-low), RTX 5060 Ti, torch 2.14.1+cu130, the unchanged vendored upstream `model.py` (tanguymagne/UVDoc 4c9b82b), 512x512 synthetic, median of 15 after 3 warm-ups.
Path = demo.py `unwarp_img`: cv2 resize to 488x712, model, bilinear unwarping at the input size (host image in, GPU out).
Rows: `upstream-default` fp32 9.483 ms, 67/94 MB alloc/reserved; `upstream` autocast fp16 10.721 ms, 62/94 MB (autocast casts cost more than they save).
