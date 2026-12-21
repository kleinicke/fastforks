#!/bin/bash
# COCO val2017 (every 10th: 500 images) box mAP, kernels tier, old vs new (rtdetrv4-s), D-FINE kernels path; 140 s per locked call.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q154; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_ew
for v in old new; do
  O=$W/coco_$v; mkdir -p $O
  for i in 1 2 3; do
    DFINE_OLD=$([ $v = old ] && echo 1 || echo 0) $L .venv/bin/python $W/evrun.py run --task detection --every 10 --budget 140 \
      --models rtdetrv4-s-coco --tiers kernels --out $O < /dev/null 2>&1 | grep -v USDT | tail -3 >> $W/coco.log
  done
  .venv/bin/python tools/eval_coco.py summarize --out $O >> $W/coco.log 2>&1
done
rm -rf $TMPDIR
