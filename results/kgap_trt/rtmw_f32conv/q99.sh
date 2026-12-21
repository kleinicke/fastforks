#!/bin/bash
# rtmw-x-384 1080p kernel profile, FUSED_PRECISE off vs on
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q99; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rtmw_f32conv
$L .venv/bin/python $W/prof.py < /dev/null 2>&1 | grep -v USDT > $W/prof.log; echo "rc=$?" >> $W/prof.log
rm -rf $TMPDIR
