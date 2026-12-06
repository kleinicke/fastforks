#!/bin/bash
# LOG 204 step a: microbench + bits of the IN + SiLU halo prologue (mb2.py).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q204a; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/waft_res
echo "## $(git rev-parse --short=9 HEAD) + uncommitted halo_conv@acd4e07328f4 $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb2.log
$L .venv/bin/python $W/mb2.py < /dev/null >> $W/mb2.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q204a
