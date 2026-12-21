# cudnn_hacc convs with input channels not a multiple of 8 (2026-12-05)

Follow-up to the cfnet padded stage volumes (3c4656e78, 154.4 -> 142.7 ms): do other models feed cuDNN's
fp16-accumulate convs odd-channel inputs (align-2 / align-4 engines, NHWC padding pass)? `scan.py` wraps
`CudnnHalfConv.conv` with CUDA events, kernels mode, one warm call at 544x960 (bench inputs), commit 9c299af69,
RTX 5060 Ti, torch 2.14.1+cu130, capped `gpulock-low` units:
`TMO=175 bash results/kgap_trt/ocr_v5rec/env.sh o94 scan.py 544 960 <refs>` (scan_2026-12-05.jsonl).

| ref | wall ms | hacc conv ms | odd-C ms | largest odd-C conv |
|---|---|---|---|---|
| igev-stereo / selective-igev / great-igev / mocha-v1 | 105-183 | 14-28 | 3.4-3.8 | 1x1 162 -> 64 of the corr features, 1.85 ms over all iterations (~58 us each) |
| las2-s, s2m2-s, rt-monster++, aanet | 18-42 | 7-14 | 0.5-0.8 | small first / corr convs |
| gwcnet, psmnet, cas-gwcnet, fast-acvnet, dlnr, waft-stereo-s, mvsanywhere, crestereo, cfnet (now) | | | <= 0.5 | 3-channel image stems |

No other model spends more than ~2-3 % of its wall time in odd-channel cuDNN convs; the 162-channel IGEV motion
encoder input (~1.9 ms / 105 ms) would need the correlation lookup to write 168 channels: not worth a change. No
generic input-channel padding in `cudnn_hacc` (it would add a copy per call for the many 3-channel stems).
