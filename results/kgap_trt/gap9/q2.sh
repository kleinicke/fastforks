#!/bin/bash
# Rescan of uncliamed TRT gaps (docs rows): current kernels time + top kernels, default libs.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gap9q2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap9
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof2.log
echo "### video-depth-anything-s 32x994x1482 clip" >> $W/prof2.log
$L .venv/bin/python $W/prof_vda.py video-depth-anything-s 32 994 1482 40 < /dev/null 2>&1 | grep -v -i "warn\|USDT" | cut -c1-230 >> $W/prof2.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap9q2
