# RT-DETRv4 s/m/l/x speed + memory (2026-11-29)
RTX 5060 Ti, 800x1344, speed_check protocol (first call, 3 warm-ups, median of 3x5). Rows: `2026-11-29_speed_rtdetrv4.jsonl`, appended to docs/data/speed.jsonl.
Kernels are 7-10 % SLOWER than portable (s 12.30 vs 11.45 ms). Cause: Linux CUDA graphs are off unless a workload is in APPROVED (44ca51f0f, 2026-11-26); 800x1344 dfine-family is not. Control: dfine-s kernels now 12.3 ms vs 3.75 ms floor (2026-11-16). Allowlisted with this reason; open decision.
