#!/bin/bash
# flash64 hh census + microbench (mb0.py). One capped unit; GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qfl0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flash_hh
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
$L .venv/bin/python $W/mb0.py waft-a1:1080:1920 metric3d-vit-large:994:1482 triposr:512:512 depth-anything-v2-s:1080:1920 < /dev/null >> $W/mb0.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qfl0
echo done >> $W/mb0.log
