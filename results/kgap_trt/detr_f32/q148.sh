#!/bin/bash
# Fresh kernels-mode profiles of the D-FINE / DEIM / RT-DETRv4 cluster (800x1344).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q148; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/detr_f32
for r in dfine-s-coco deim-m-coco rtdetrv4-s-coco dfine-x-coco; do
  $L .venv/bin/python results/kgap_trt/rtdetr_gap/prof.py $r 800 1344 < /dev/null 2>&1 | grep -v USDT | head -48 >> $W/prof.log
done
rm -rf $TMPDIR
