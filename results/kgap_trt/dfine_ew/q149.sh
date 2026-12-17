#!/bin/bash
# Scope / op-shape attribution profile of dfine-s and deim-m (kernels, eager).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q149; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_ew
for r in dfine-s-coco deim-m-coco; do
  $L .venv/bin/python $W/prof2.py $r 800 1344 < /dev/null 2>&1 | grep -v USDT >> $W/prof2.log
done
rm -rf $TMPDIR
