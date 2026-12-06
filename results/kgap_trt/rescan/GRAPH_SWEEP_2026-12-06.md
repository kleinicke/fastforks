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
