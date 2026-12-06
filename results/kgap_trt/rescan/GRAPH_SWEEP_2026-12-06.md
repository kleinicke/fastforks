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

## Batches 3-5: classification, segmentation, promptable segmentation, detection, depth, restoration, pose

Pinned (real admission before = HEAD bce56abe1, after = working tree, `graph_pins3_2026-12-06.jsonl`; graph vs eager
bit-identical in every row):

| ref | input | before ms | after ms | speedup | peak alloc MiB | reserved MiB |
|---|---|---|---|---|---|---|
| segformer-b0-ade20k | 1024x2048 | 5.151 | 2.932 | 1.76x | 115.7 -> 121.1 | 142 -> 164 |
| segformer-b0-ade20k | 512x512 | 4.241 | 1.334 | 3.18x | 62.2 -> 77.1 | 98 -> 112 |
| segformer-b5-ade20k | 512x512 | 23.447 | 11.082 | 2.12x | 286.4 -> 260.7 | 354 -> 410 |
| segnext-mscan-t-ade20k | 1024x2048 | 9.496 | 5.814 | 1.63x | 126.7 -> 106.9 | 158 -> 184 |
| segnext-mscan-t-ade20k | 512x512 | 8.552 | 3.201 | 2.67x | 69.2 -> 70.5 | 114 -> 126 |
| efficientvit-sam-l0 (encode + decode) | 1024x1024 | 7.217 | 4.521 | 1.60x | 172.4 -> 173.3 | 202 -> 278 |
| efficientvit-sam-l1 (encode + decode) | 1024x1024 | 8.249 | 5.237 | 1.58x | 200.4 -> 211.4 | 218 -> 272 |
| efficientvit-sam-l2 (encode + decode) | 1024x1024 | 9.280 | 6.083 | 1.53x | 227.3 -> 235.0 | 254 -> 352 |
| hrnet-w32 (15 boxes) | 1080x1920 | 9.545 | 8.436 | 1.13x | 193.9 -> 113.1 | 264 -> 256 |

hrnet-w32 is under the 1.15x bar but faster with lower peak and reserved memory, so it is pinned too.

Not pinned (forced graph vs eager, `graph_sweep_2026-12-06.jsonl`): shufflenet_v2 224 0.945 -> 0.862, vgg16 224
1.52 -> 1.49, tiny_vit_21m_512 3.28 -> 3.15, wd-vit-tagger-v3 448 4.18 -> 4.11, tipsv2-l14 224 5.21 -> 4.62 (1.13x),
distill-any-depth-s 994x1482 4.71 -> 4.65, detr-r50-coco 800x1344 6.88 -> 6.06 (1.14x), yolox-x 7.20 -> 7.01,
convnext_large 224 4.93 -> 4.84, segformer-b5-ade20k 1024x2048 25.41 -> 23.63, efficientvit-sam-xl0 9.86 -> 9.92,
efficientvit-sam-xl1 15.46 -> 15.46, dinov2-s-linear-ade20k 11.82 -> 11.90, retinaface-resnet50 11.07 -> 11.13,
anyline 1024 7.06 -> 7.04, realesr-general-x4v3 512 11.73 -> 11.71, segnext-mscan-b 12.77 -> 11.56 (1.10x),
segnext-mscan-l 21.70 -> 19.46 (1.12x), hrnet-w48 13.19 -> 13.09, hrnet-w32-384 16.02 -> 15.93, hrnet-w48-384
27.85 -> 27.66.

## Batches 6-7: guided requests (image + mask / depth prompt)

Forced graph vs eager (`force_ab.py`, `graph_sweep_2026-12-06.jsonl`, commit 39b9937a1), all bit-identical. Under
the 1.15x bar: vjepa2-vitl 224 5.00 -> 4.99, clip-h14-dfn5b 8.56 -> 8.28, siglip2-g16-256 11.02 -> 10.78,
wd-vit-large-tagger-v3 448 12.78 -> 12.63, rtmdet-x 7.91 -> 7.71, sam2.1-hiera-base-plus 17.16 -> 17.21,
sea-raft-s-spring 1080p 14.49 -> 14.57, dinov2-b-linear-ade20k 19.95 -> 19.92, prompt-depth-anything-s 11.27 -> 11.27,
any2full-b 994x1482 17.12 -> 16.78, recover-mn 22.59 -> 22.57, ema-vfi-small-t 47.49 -> 47.79, nafnet-sidd 22.09 ->
22.08, hitnet-eth3d 23.30 -> 23.25, owlv2-b16 23.80 -> 23.78, moge-2-vits-normal 28.47 -> 28.49, sam-vit-b 31.86 ->
31.85.

The two winners, any2full-s (depth prompt) and big-lama (inpainting mask), never asked for graphs: requests with a
second map passed `graph_input=None`. The matting trimap key became a general `ImageGuide(image, guide)` key with the
routes `matting-trimap` (unchanged), `restoration-mask` (`[1, 1, H, W]` mask) and `depth-prompt` (2-D prompt of any
size). `guide_parity.py` (scratch) captured with guide A and replayed with a new image and guide B: the replay equals
eager on B, bit for bit, for both refs.

Pinned (real admission, before = HEAD 39b9937a1, after = working tree, `guided_graph_2026-12-06.jsonl`; graph vs
eager bit-identical):

| ref | input | before ms | after ms | speedup | peak alloc MiB | reserved MiB |
|---|---|---|---|---|---|---|
| any2full-s (+ 124x185 prompt) | 994x1482 | 9.611 | 8.073 | 1.19x | 181.3 -> 154.1 | 250 -> 308 |
| big-lama (+ mask) | 512x512 | 28.418 | 19.695 | 1.44x | 255.1 -> 156.7 | 312 -> 320 |

## Batches 8-10: pose, segmentation, restoration, flow, tracking, matching, stereo

Forced graph vs eager (`force_ab.py`, `graph_sweep_2026-12-06.jsonl`, commit 5d2ca843f). No ref reaches the 1.15x
bar; none pinned. Eager -> graph ms: vitpose-plus-small 1080p 5.51 -> 5.49, vitpose-base 11.32 -> 11.32,
sam2.1-hiera-tiny 9.67 -> 9.73, sam2.1-hiera-small 11.04 -> 11.04, birefnet-lite 35.49 -> 35.59,
eomt-l-dinov2-ade20k 512 15.95 -> 16.00, dat-light-x4 256 19.11 -> 19.12, swinir-m-x2 256 109.5 -> 109.6,
restormer-sidd 512 97.3 -> 97.5, neuflow-v2 436x1024 11.00 -> 10.83, gmflow-scale1-things 20.83 -> 20.78,
flowformer-small-things 127.0 -> 127.0, memflow 87.2 -> 87.1, alltracker-tiny 384x512 224.0 -> 223.9, tapir 256
89.5 -> 89.5, locotrack-s 256 48.9 -> 48.8, aliked-lightglue 768x1024 23.74 -> 21.83 (1.09x, below the bar),
disk-lightglue 44.80 -> 44.81, gem-x-body 1080p 129.4 -> 129.6 (graph output NOT identical: not eligible),
rtmpose-m-face6 4.04 -> 4.02, rtmpose-m-ap10k 3.78 -> 3.75, fast-acvnet-plus-sceneflow 994x1482 45.17 -> 45.25,
memfof-sintel 375x1242 195.4 -> 195.2, rt-monster-plusplus-mix-all 994x1482 48.25 -> 48.20, cotracker3-offline
480x854 148.37 -> 148.34.

Stale gap rows rechecked (real admission, `rescan2_2026-12-06.jsonl`, side `now`): kernels is now at or below
compile for locotrack-s 480x854 (49.9 vs 74.1 ms), locotrack-b (67.2 vs 82.6), rtmpose-t-face6 1080p (2.21 vs 2.23),
rtmw-x-384 (35.6 vs 35.8), gmflow-scale2-regrefine6-kitti 1080p (841 vs 1116), memfof-sintel (195 vs 258),
rt-monster-plusplus-mix-all (48 vs 77). Real gaps left: fast-acvnet-plus-sceneflow 994x1482 45.2 vs compile 42.0 ms
(1.08x), cotracker3-offline 480x854 148.4 vs 134.9 ms (1.10x).

## Batch 5: rescan of stale kernels/compile rows (base 37b5c2d98)

`tools/kernel_gaps.py` rows re-measured with `force_ab.py` (eager kernels, current tree): lvface-t 480x640 0.740 ms
(stale 3.38, compile 2.05), lvface-b 1.762 (stale 5.93, compile 3.79), zipdepth-base 994x1482 1.248 (stale 2.33,
compile 1.60), locotrack-s 480x854 49.85 (stale 150.6, compile 74.1), uvdoc 512 1.313 (stale 2.83, compile 1.98): no
gap left. segformer-b2-clothes 512x512 had a pin only at 1024x2048:

| ref | input | eager ms | graph ms (real admission) | peak alloc MiB | reserved MiB | identical | action |
|---|---|---|---|---|---|---|---|
| **segformer-b2-clothes** | 512x512 | **7.394** | **2.852** (2.59x; compile 4.38) | 128.2 -> 103.0 | 166 -> 190 | yes | pinned (kernels, 512x512) |

First call 0.081 -> 0.080 s. Raw rows: `graph_sweep_2026-12-06.jsonl` (batch `segformer-b2-clothes-512`).

## Batch 6: rescan of the remaining kernels/compile rows (base 3006512e5)

`tools/kernel_gaps.py` rows re-measured with `force_ab.py` (eager kernels unless noted, current tree, RTX 5060 Ti):

| ref | input | kernels ms | compile ms |
|---|---|---|---|
| mobile-sam | 1024 | 7.005 (graph admitted) | 6.22 |
| retinaface-mobilenet0.25 | 1080p | 1.922 | 2.16 |
| yunet-n | 1080p | 1.529 | 1.79 |
| memfof-sintel | 375x1242 | 195.3 | 258 |
| drct-x4 | 512 | 603.1 | 618 |
| gimm-vfi-r-p | 1080p | 849.4 | 1498 |
| gmflow-scale2-regrefine6-kitti | 1080p | 839.2 | 1116 |
| lvface-s | 480x640 | 1.155 | 2.22 |
| lvface-l | 480x640 | 2.578 | 4.28 |
| lineart | 1080p | 9.909 | 10.86 |
| lineart-anime | 1080p | 4.712 | 4.92 |
| locotrack-b | 480x854 | 67.0 | 82.6 |
| rtmo-m | 1080p | 4.275 | 4.99 |
| rtmw-x-384 | 1080p | 35.64 | 35.82 |
| rtmpose-t-face6 | 1080p | 2.222 | 2.23 |
| rtmw-m | 1080p | 5.594 | 6.23 |
| rtmo-l | 1080p | 5.811 | 7.07 |
| totalsegmentator-total-3mm | 200x200 | 27.69 | 52.7 |

Only mobile-sam 1024 stays above compile (1.13x); the compile-gap list is otherwise exhausted. Next: the TRT gaps
(waft-stereo, LOG 161).
