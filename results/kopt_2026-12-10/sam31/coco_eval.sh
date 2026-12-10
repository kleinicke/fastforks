#!/bin/bash
# SAM 3.1 image parity / COCO check queue: every GPU step under gpulock (one process each, < 5 min)
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
U=/home/florian/projects/experiments/007-meta-vision/.venv/bin/python
G=/home/florian/projects/shared/bin/gpulock
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
cd $V/results/kopt_2026-12-10/sam31
GM=/home/florian/projects/data/gated_models
$G timeout 600 $U coco_eval.py up $GM/sam3/sam3.pt up-sam3
$G timeout 600 $U coco_eval.py up $GM/sam3.1/sam3.1_multiplex.pt up-sam3.1
$G timeout 600 $V/.venv/bin/python coco_eval.py ff sam3@1 kernels ff-sam3-kernels
$G timeout 600 $V/.venv/bin/python coco_eval.py ff sam3.1@1 kernels ff-sam3.1-kernels
$G timeout 600 $V/.venv/bin/python coco_eval.py ff sam3.1@1 portable ff-sam3.1-portable
$U coco_eval.py compare
