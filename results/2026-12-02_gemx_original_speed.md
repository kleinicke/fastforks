# GEM-X body: original code rows (2026-12-02)
RTX 5060 Ti, torch 2.14.1+cu130, protocol "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5", library bench inputs (synthetic, one box per 128 px).
Original = NVlabs/GEM-X 4aef1452e `PosePredictor.predict` (host crop, network, py-soma-x 0.3.3 on the GPU), venv ~/.cache/ff_r5_tmp/gemx_orig_venv (OpenCV 4.10), `results/2026-12-02_gemx_original_speed.py --tier fp32|fp16`, raw: results/raw/2026-12-02_gemx_original_*.jsonl. fp16 = torch.autocast (no authors' flag).

| input (people) | original fp32 ms (alloc/res MB) | original autocast fp16 ms | portable fp32 | kernels fp16 |
|---|---|---|---|---|
| 1080x1920 (15) | 884.1 (5295/6030) | 413.9 (5293/6152) | 886.5 | 155.1 |
| 360x640 (5) | 267.3 (5261/5668) | 115.9 (5259/5760) | 299.7 | 60.4 |

compile / TensorRT: not available at fc8e45e68 (no exportable module, raw/2026-12-02_gemx_compile.jsonl); since d4c8428da portable has `module()`: fp16 compile 226.0 / 78.5 ms, TensorRT fp16 engine (network only) 59.3 / 37.8 ms at 1080x1920 / 360x640 (results/2026-12-02_mesh_export.md).
