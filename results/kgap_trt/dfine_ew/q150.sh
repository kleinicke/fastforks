#!/bin/bash
# D-FINE cluster A/B (ab.py), one ref per locked call.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q150; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_ew
for r in dfine-s-coco deim-m-coco rtdetrv4-s-coco dfine-n-coco dfine-x-coco; do
  $L .venv/bin/python $W/ab.py $r:800x1344 < /dev/null 2>&1 | grep -v USDT | tail -3 >> $W/ab.log
done
rm -rf $TMPDIR
