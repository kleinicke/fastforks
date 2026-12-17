#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q108; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/conv_tc_rule
$L .venv/bin/python $W/micro.py < /dev/null 2>&1 | grep -v USDT > $W/micro.log; echo "rc=${PIPESTATUS[0]}" >> $W/micro.log
rm -rf $TMPDIR
