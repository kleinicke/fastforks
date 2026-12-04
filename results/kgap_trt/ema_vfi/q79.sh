#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q79; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
O=results/kgap_trt/ema_vfi/ab_pack.log
: > $O
for r in ema-vfi-small ema-vfi; do
  $L .venv/bin/python results/kgap_trt/ema_vfi/ab_pack.py $r 1080 1920 >> $O 2>&1
done
rm -rf $TMPDIR
