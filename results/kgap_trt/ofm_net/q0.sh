#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmnet; mkdir -p $TMPDIR
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
W=results/kgap_trt/ofm_net
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/shp.log
SEGON=mask_up /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/shp.py oneformer-swinl-ade20k 1080 1920 < /dev/null >> $W/shp.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmnet
