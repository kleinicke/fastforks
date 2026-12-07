#!/bin/bash
# swin_attn microbench (mb.py). One capped unit; GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qsw1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/swin_attn
echo "## $(git rev-parse --short=9 HEAD) + uncommitted swin_attn@555b4bb6a58d $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
$L .venv/bin/python $W/mb.py < /dev/null 2>&1 | grep -v "Warn\|warn" >> $W/mb0.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qsw1
echo done >> $W/mb0.log
