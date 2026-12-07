#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_detcl6; mkdir -p $TMPDIR
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/det_cl
echo "## ab3 cv1-nchw $(git rev-parse --short=9 HEAD)+det_cl $(date '+%F %T')" >> $W/ab3.log
$L .venv/bin/python $W/ab3.py 800 1344 rf-detr-seg-m-coco rf-detr-seg-s-coco rf-detr-seg-l-coco rf-detr-seg-2xl-coco < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab3.log
$L .venv/bin/python $W/ab3.py 800 1344 rf-detr-m-coco rf-detr-s-coco < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab3.log
$L .venv/bin/python $W/ab3.py 432 432 rf-detr-seg-m-coco rf-detr-seg-n-coco rf-detr-n-coco rf-detr-keypoint-preview < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab3.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detcl6
