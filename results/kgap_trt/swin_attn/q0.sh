#!/bin/bash
# swin_attn census (census.py). One capped unit; GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qsw0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/swin_attn
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/census.log
$L .venv/bin/python $W/census.py ben2:1080:1920 birefnet:1080:1920 rmbg-2.0:1080:1920 inspyrenet:1080:1920 < /dev/null 2>&1 | grep -v "Warn\|warn" >> $W/census.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qsw0
echo done >> $W/census.log
