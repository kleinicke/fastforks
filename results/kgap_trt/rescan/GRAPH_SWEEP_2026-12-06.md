# CUDA-graph sweep of host-bound kernels refs without a pin (2026-12-06, RTX 5060 Ti, torch 2.14.1+cu130)

Base commit 8c7666b8e. Commands: `bash results/kgap_trt/ocr_v5rec/env.sh <unit> ~/.cache/ff_r5_tmp/force_ab.py REF:HxW ...`
(eager) and the same with `FORCE=1 PARITY=1` (graphs forced on, graph output vs eager compared); the admitted entry with
`results/kgap_trt/rescan/repin_ab.py` (real admission, before = `git archive HEAD`, after = working tree). Protocol: first
call, 3 warm-ups, peak reset, median of 3 rounds x 5. Capped 20G unit under gpulock-low.
Raw rows: `graph_sweep_2026-12-06.jsonl`, `rfdetr_kp_graph_2026-12-06.jsonl`.

| ref | input | eager ms | graph ms | peak alloc MiB eager -> graph | identical | action |
|---|---|---|---|---|---|---|
| **rf-detr-keypoint-preview** | 1080x1920 | **16.681** | **8.292** (2.0x) | 177.5 -> 138.0 | yes (4 leaves) | pinned (kernels, pose-image) |
| teed | 1024x1024 | 1.079 | 0.784 | 37.7 -> 36.1 | yes | not pinned (card size is 1080x1920) |
| teed | 1080x1920 | 1.260 | 1.248 | 67.1 -> 69.6 | yes | no gain |
| lineart-anime | 1080x1920 | 4.702 | 4.686 | | yes | no gain |
| lineart | 1080x1920 | 9.909 | 9.904 | | yes | no gain |
| hed | 1080x1920 | 5.220 | 5.207 | | yes | no gain |
| isnet | 1080x1920 | 8.914 | 8.897 | | yes | no gain |
| span-x2 | 512x512 | 7.110 | 7.106 | | yes | no gain |
| span-x4 | 512x512 | 7.567 | 7.546 | | yes | no gain |
| pidinet | 1080x1920 | 8.787 | 8.773 | | yes | no gain |

rf-detr-keypoint-preview kernels was 16.5 ms vs 7.8 ms compiled with only 8.1 ms of GPU time (995 launches): with the
graph it is at the compile row. First call 0.388 -> 0.355 s, reserved 212 -> 224 MiB.

## Batch 2: top-down pose refs (pose-boxes, 15 boxes on a 1080x1920 frame)

| ref | eager ms | forced graph ms | peak alloc MiB eager -> graph | identical | action |
|---|---|---|---|---|---|
| **rtmpose-m** | **3.588** | **3.002** (1.20x) | 147.2 -> 110.8 | yes | pinned (real admission, `rtmpose_m_graph_2026-12-06.jsonl`) |
| **rtmpose-m-halpe26** | **3.592** | **3.017** (1.19x) | 148.4 -> 111.4 | yes | pinned |
| dwpose-m | 3.483 | 3.244 (1.07x) | 154.6 -> 118.7 | yes | below the 1.15x admission bar |
| rtmpose-m-hand5 | 3.807 | 3.745 | | yes | no gain |
| rtmpose-l | 4.138 | 4.064 | | yes | no gain |
| vitpose-plus-small | 5.526 | 5.446 | | yes | no gain |
| dwpose-l | 4.495 | 4.437 | | yes | no gain |
| rtmw-m | 5.480 | 5.369 | | yes | no gain |
| rtmpose-m-384 | 5.984 | 5.958 | | yes | no gain |
| rtmw-l | 7.432 | 7.402 | | yes | no gain |

Reserved memory with the graph: rtmpose-m 228 -> 242 MiB, rtmpose-m-halpe26 234 -> 224 MiB.

## Stale gap rows rechecked (real admission, `rescan2_2026-12-06.jsonl`, commit df9e59803)

All below their compile rows now: lvface-t 0.735 ms (row 3.38, compile 2.05), lvface-b 1.765, lvface-l 2.577,
rtmpose-t-face6 2.211, rtmpose-s 1.848, dwpose-s 2.079, zipdepth-base 1.242 (994x1482), uvdoc 1.308 (512),
rtmo-m 4.27, rtmpose-m-384 5.99, retinaface-mobilenet0.25 1.919, yunet-n 1.532, clip-b16-openai-text 1.843,
seedvr2-3b 1348 ms (row 2296, compile 1941).
