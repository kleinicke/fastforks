# Speed and memory rows: PP-LCNet document orientation, UVDoc (2026-11-29)

GPU RTX 5060 Ti, torch 2.14.1+cu130, branch dev/v0.3.1. Protocol of tools/speed_check.py (first call, 3 warm-ups, median of 3 x 5), synthetic bench inputs, fresh process per row.
Rows (also appended to docs/data/speed.jsonl): results/2026-11-29_speed_pplcnet_uvdoc.jsonl. Upstream (original code) rows are not measured yet.

| ref | mode | input | ms | peak alloc / reserved MB |
|---|---|---|---|---|
| pplcnet-doc-ori | portable | 224x224 | 2.06 | 38 / 48 |
| pplcnet-doc-ori | kernels | 224x224 | 1.19 | 38 / 46 |
| uvdoc | portable | 512x512 | 4.99 | 35 / 60 |
| uvdoc | kernels | 512x512 | 4.17 | 33 / 42 |
