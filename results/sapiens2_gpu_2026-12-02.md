# Sapiens2 pose/seg/normal: portable vs kernels vs torch.compile, RTX 5060 Ti, torch 2.14.1+cu130, fp16, 2026-12-02
Base commit ec8ee0a2e (+ the working-tree change in depth/models/sapiens2_normal/model.py). Command:
`tools/speed_check.py run --force --sides lib --modes portable kernels compile --only <refs> --out results/raw/...` under gpulock-low,
systemd-run -p MemoryMax=20G. Protocol: first call, 3 warm-up, peak reset, median of 3 rounds x median of 5.
Inputs: seg/normal 1024x768, pose 335x500 synthetic = 3 person crops (so ~3x the single-crop floor row of 106 ms; the
old pose compile row 313 ms vs kernels floor row 106 ms was a protocol mismatch, not a gap).
Raw rows: results/raw/sapiens2_*.jsonl (trace rows: sapiens2_trace_*).

| ref | portable ms | kernels ms | compile ms | kernels/compile | peak MiB p/k/c |
|---|---|---|---|---|---|
| pose-0.4b (3 crops) | 391.5 | 316.6 | 312.7 | 1.012 | 1405/1393/1393 |
| pose-1b (3 crops) | 1096.1 | 912.7 | 914.0 | 0.999 | 3707/3502/3568 |
| seg-0.4b | 119.4 | 98.4 | 95.0 | 1.037 | 1045/1018/1044 |
| seg-1b | 332.2 | 283.8 | 281.0 | 1.010 | 3075/3048/3074 |
| normal-0.4b before | 158.0 | 136.2 | 127.1 | 1.072 | 1396/1396/1322 |
| normal-1b before | 375.2 | 325.7 | 317.4 | 1.026 | 3467/3467/3394 |
| normal-0.4b after | 151.6 | 129.8 | 127.1 | 1.021 | 1396/1396/1322 |
| normal-1b after | 368.0 | 319.3 | 317.4 | 1.006 | 3467/3467/3394 |

Profile (normal-0.4b): GEMM/flash/conv kernels identical in kernels and compile (~52+23+35 ms); the gap was the decoder's
pixel_shuffle (4.9 ms) + .contiguous(channels_last) (3.8 ms) = two copies; fixed by one fused permute-copy (_shuffle_cl,
bit-identical to F.pixel_shuffle). Remaining gap is compile fusing bias add + norm into the conv epilogue (~2-3 ms).
Seg/pose kernels are within 1-4 % of compile (backbone-bound, GEMM+flash = 75 %), no worthwhile change left.
