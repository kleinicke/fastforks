#!/bin/bash
# LOG 207 microbench: vitpose attention, deconvs, patch embedding. One capped unit; GPU via gpulock-low.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qvh0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vitpose_hacc
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
$L .venv/bin/python $W/mb.py < /dev/null 2>&1 | grep -v "^USDT\|Warn\|warn" >> $W/mb0.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qvh0
echo done >> $W/mb0.log
