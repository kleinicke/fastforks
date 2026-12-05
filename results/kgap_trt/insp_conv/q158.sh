#!/bin/bash
# inspyrenet(-fast) 1080p kernels profile after O46.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q158; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/insp_conv
for r in inspyrenet-fast inspyrenet; do
  $L .venv/bin/python $W/prof.py $r 1080 1920 < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
done
rm -rf $TMPDIR
