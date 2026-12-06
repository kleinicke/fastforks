# Stereo test tail in one kernel: `stereo_regress` (gated off, 2026-12-06)

RTX 5060 Ti 16 GB, torch 2.14.1+cu130, Linux, capped `gpulock-low` units, base HEAD 08466cf56. New binary
`stereo_regress@bbb6c0b528b5` (`tools/build_kernels.py stereo_regress --cuda-home <pip nvidia/cu13, nvcc 13.0.88>`,
sm_80/86/89/90/100/120 + compute_80, 0.4 MB). Not published: `FUSED_TAIL = False` in
`stereo/models/{psmnet,gwcnet,cas_gwcnet}/regress.py`, so nothing changes until it is uploaded.

What: upstream's test tail `F.interpolate(cost, [D, H, W], "trilinear")` -> softmax over D -> `sum(p * disparity)`
(PSMNet / GwcNet / Cas-GwcNet; our chunked PyTorch version was trilinear 6.5 + softmax 4.2 + GEMV 0.8 ms of 66 ms at
544x960). One thread per output pixel: the `d` bilinear values go to its shared-memory column (PyTorch's blend order),
then max and exp-sum passes over the `D` upsampled values; per-pixel or broadcast `values` (Cas-GwcNet hypotheses).
Not bit-exact (sum of `e * v` / sum instead of softmax then GEMV): max |diff| 9e-5 px.

Commands: `TAIL={0,1} PARITY=1 XENV="TAIL PARITY" bash results/kgap_trt/ocr_v5rec/env.sh U tail_ab.py REF:HxW ...`
(`tail_ab.py` sets the three gates, then runs the scratch `force_ab.py`: first call, 3 warm-ups, peak reset, median
of 3 x 5). Raw rows: `ab_2026-12-06.jsonl`.

| ref | input | gate off ms | gate on ms | peak alloc MiB | reserved MiB |
|---|---|---:|---:|---|---|
| psmnet-sceneflow | 544x960 | 66.941 | 56.744 | 649.1 -> 618.2 | 894 -> 694 |
| gwcnet-gc-sceneflow | 544x960 | 60.939 | 50.466 | 559.5 -> 560.4 | 656 -> 652 |
| cas-gwcnet-gc-sceneflow | 544x960 | 69.159 | 66.086 | 479.7 -> 480.0 | 826 -> 812 |
| psmnet-sceneflow | 994x1482 | 192.075 | 162.765 | 1783.4 -> 1751.4 | 1960 -> 1960 |
| gwcnet-gc-sceneflow | 994x1482 | 182.701 | 149.206 | 1548.7 -> 1548.7 | 1938 -> 1954 |
| cas-gwcnet-gc-sceneflow | 994x1482 | 210.006 | 199.851 | 1303.3 -> 1303.3 | 2274 -> 2278 |

Tail alone (psmnet cost fp16, D=192): 544x960 10.915 -> 0.585 ms (its peak 298.9 -> 2.0 MiB), 992x1480 30.919 ->
1.558 ms (464.2 -> 5.6 MiB). Graph-admitted vs eager identical at 544x960 (PARITY). GPU goldens with the gates on
(`tail_golden.py`: gates on, card launch-declaration check skipped since the library is not on the cards): 10 passed
(psmnet, gwcnet-g/-gc, cas-gwcnet-c/-gc, portable + kernels). `tests/test_stereo_regress.py` (fp16/fp32, factors
4/1, per-pixel / broadcast / index values, d=200 -> 64-thread blocks) passes against the chunked tail.

To enable (with the next kernel upload, user decides): set the three gates, add `stereo_regress` to the three cards'
`[modes.kernels] kernels`, add `stereo_regress@<id>:sm_120` to the `_PSMNET`, `_GWCNET_GC` and cas-gwcnet graph pins
(check PARITY), re-record the goldens.
