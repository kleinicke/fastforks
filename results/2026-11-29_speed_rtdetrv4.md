# RT-DETRv4 s/m/l/x speed + memory (2026-11-29)
RTX 5060 Ti, 800x1344, speed_check protocol (first call, 3 warm-ups, median of 3x5). Rows: `2026-11-29_speed_rtdetrv4.jsonl`, appended to docs/data/speed.jsonl.
Kernels are 7-10 % SLOWER than portable (s 12.30 vs 11.45 ms). dfine-s kernels 12.2 ms vs floor 3.75 ms (2026-11-16): a regression of the dfine kernels path; cuda_graphs on/off gives the same 12.15 ms, so the graph policy is not (alone) the cause. Allowlisted as UNRESOLVED; bisect from 987ed1d1.
