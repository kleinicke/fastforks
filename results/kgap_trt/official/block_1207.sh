#!/bin/bash
# Official kernels floor rows for the refs changed by LOG 224-241 (maskformer family, rf-detr, tapir, megaflow,
# vitmatte, SAM / SAM-HQ, cellpose-sam, depthsplat / mvsplat); three runs, one gpulock-low per job (run.sh).
set -u
R=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/results/kgap_trt/official
OUT=$R/b1207a.jsonl $R/run.sh sam-vit-b sam-vit-l sam-vit-h sam-hq-vit-b sam-hq-vit-l sam-hq-vit-h vitmatte-b vitmatte-s cellpose-sam
OUT=$R/b1207b.jsonl $R/run.sh depthsplat-small-re10k mvsplat-re10k megaflow tapir bootstapir mask2former-swinl-ade20k oneformer-swinl-ade20k
OUT=$R/b1207c.jsonl $R/run.sh rf-detr-n-coco rf-detr-s-coco rf-detr-m-coco rf-detr-l-coco rf-detr-seg-n-coco rf-detr-seg-s-coco rf-detr-seg-m-coco rf-detr-seg-l-coco rf-detr-seg-xl-coco rf-detr-seg-2xl-coco
