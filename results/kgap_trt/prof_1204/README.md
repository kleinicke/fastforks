# Kernels-vs-TRT gap profiles: memfof, metric3d-vit-large, rt-monster++ (2026-12-04, opus-a3abd159)

RTX 5060 Ti, torch 2.14.1+cu130, kernels mode, bench inputs, commit e1253b447. Capped units under gpulock-low.

- `prof.log`: GPU kernel time by op from torch.profiler, with the CUDA graph off.

  | model | ms | peak | TRT |
  |---|---|---|---|
  | memfof 1080p | 217.77 | 755 MB | 160.1 |
  | metric3d-vit-large 994x1482 | 110.09 | 1172 MB | 91.42 |
  | rt-monster++ 994x1482 | 54.60 | 976 MB | 44.1 |

- `ops.py REF H W op1,op2`: attributes the bytes of the chosen aten ops to source lines (3 frames).
  - `ops.log` covers rt-monster++. Its copies are scattered and add up to 2.2 GB. The largest is the fp32 cat at
    net/inference.py:63, (1,256,376,81) at 119 MB.
  - `ops_m3d.log` covers metric3d. Its largest source is the `_inference_gru` channels-last packing copy
    (model.py:90): gru08 moves 320 MB, gru16 moves 2 x 157 MB. pool2x(net[0]) gives 77x133 against net[1] at
    88x152, so the bilinear interp is a real resample and cannot be skipped.
- memfof: the remaining gap is the fp32-accumulate convs. fp16 accumulation fails the memfof-spring golden (see
  earlier LOG rows), so the gap is accuracy-bound and was not pursued.
