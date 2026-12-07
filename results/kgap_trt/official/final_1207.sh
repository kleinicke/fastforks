#!/bin/bash
# Final-code official re-measure (dev/v0.4.1 16559bae3): kernels floor rows of the refs changed after 8af94a393 (LOG 192-244).
# One run.sh call = one ref list; run.sh does one gpulock-low (timeout 175) per job. Whole queue in one capped unit.
set -u
R=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/results/kgap_trt/official
OUT=$R/f1207a.jsonl $R/run.sh vitmatte-s vitmatte-b sam-vit-b sam-vit-l sam-vit-h sam-hq-vit-b sam-hq-vit-l sam-hq-vit-h cellpose-sam
OUT=$R/f1207b.jsonl $R/run.sh depthsplat-small-re10k mvsplat-re10k tapir bootstapir tapnext megaflow mask2former-swinl-ade20k oneformer-swinl-ade20k
OUT=$R/f1207c.jsonl $R/run.sh rf-detr-n-coco rf-detr-s-coco rf-detr-m-coco rf-detr-l-coco rf-detr-seg-n-coco rf-detr-seg-s-coco rf-detr-seg-m-coco rf-detr-seg-l-coco rf-detr-seg-xl-coco rf-detr-seg-2xl-coco
OUT=$R/f1207d.jsonl $R/run.sh metric3d-vit-large rt-monster-plusplus-mix-all monster-sceneflow monster-mix-all monster-plusplus-mix-all faster-rcnn-r50-fpn-3x-coco mask-rcnn-r50-fpn-3x-coco detr-r50-coco detr-r101-coco isnet isnet-general-use u2net u2netp u2net-human-seg retinaface-resnet50 retinaface-mobilenet0.25
OUT=$R/f1207e.jsonl $R/run.sh sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large edgetam triposr sam-3d-body-dinov3-h ema-vfi ema-vfi-small ema-vfi-t ema-vfi-small-t memfof memfof-kitti memfof-sintel memfof-spring moge-2-vitl-normal moge-2-vitb-normal moge-2-vits-normal moge-3-vitl
OUT=$R/f1207f.jsonl $R/run.sh rtdetrv2-s-coco rtdetrv2-m-coco rtdetrv2-ms-coco rtdetrv2-l-coco rtdetrv2-x-coco dfine-n-coco dfine-s-coco dfine-m-coco dfine-l-coco dfine-x-coco
