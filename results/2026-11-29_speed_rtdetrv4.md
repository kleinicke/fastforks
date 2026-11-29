# RT-DETRv4 s/m/l/x speed + memory (2026-11-29)
RTX 5060 Ti, 800x1344, speed_check protocol (first call, 3 warm-ups, median of 3x5). Rows: `2026-11-29_speed_rtdetrv4.jsonl`, appended to docs/data/speed.jsonl.
Kernels are 7-10 % SLOWER than portable (s 12.30 vs 11.45 ms) because Linux CUDA graphs are admitted only for measured profiles (_measured_graphs.APPROVED: dfine-m/n 480x640 only). With graphs dfine-s kernels take 3.63 ms at 800x1344 (floor row 2026-11-16: 3.75 ms, measured with graphs; HEAD default is eager 12.2 ms). Open: approve the 800x1344 profiles.
