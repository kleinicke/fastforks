#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q94; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/rtmw_f32conv
$L .venv/bin/python $D/shapes_ab.py < /dev/null > $D/shapes_ab.log 2>&1; echo "rc=$?" >> $D/shapes_ab.log
rm -rf $TMPDIR
