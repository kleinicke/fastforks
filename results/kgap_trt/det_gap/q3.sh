#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_detgap3; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/det_gap
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/stack.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/stack.py rf-detr-seg-xl-coco 800 1344 < /dev/null >> $W/stack.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detgap3
