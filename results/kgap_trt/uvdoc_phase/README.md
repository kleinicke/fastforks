# uvdoc: space-to-batch dilated convs, rejected (2026-12-04, opus-a3abd159)

RTX 5060 Ti, torch 2.14.1+cu130, kernels mode, 512x512 input (the network runs at 712x488). Commit 84012338a,
capped unit under gpulock-low.

`micro.py` / `micro.log` take each of the 31 dilated convs, with the input recorded from a real call, and compare:
- the current tuned cuDNN fp16-accumulate dilated plan (`conv_raw`);
- the same conv as d x d phase sub-images (pad to a multiple of d, then a dense conv, then interleave back).

Times are CUDA-event throughput per call, median of 9 x 20.

| path | total over 31 convs |
|---|---|
| dilated (current) | 777 us (23-30 us per conv) |
| phase pack + dense conv + unpack | 3348 us |
| phase pack + dense conv only | ~2300 us |

Outputs match: they are bit-equal, or differ by about 2e-3 relative from fp16 accumulation order.

Every conv is tiny (at most 32 x 178 x 122) and costs about 25 us per call with the current plan, so the extra
pack/unpack launches only add time. Rejected; no code change.

The remaining gap to TRT (0.85 ms) is fusing these small convs into fewer kernels, which needs a custom kernel.
