#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_rcxq0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rcx_dwln
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
$L .venv/bin/python $W/mb0.py recover-cx 1080 1920 < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-300 >> $W/mb0.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_rcxq0
