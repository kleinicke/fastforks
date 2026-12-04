#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
L=/home/florian/projects/shared/bin/gpulock-low
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q69; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/sam2_gap
: > $D/ab_proc.log
for r in sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large edgetam; do
  $L timeout 175 .venv/bin/python $D/ab_proc.py $r < /dev/null >> $D/ab_proc.log 2>&1; echo "$r rc=$?" >> $D/ab_proc.log
done
rm -rf $TMPDIR
