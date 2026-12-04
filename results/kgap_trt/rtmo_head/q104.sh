#!/bin/bash
# rtmo kernel profile at 1080p (head conv shapes)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q104; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rtmo_head
$L .venv/bin/python $W/prof.py rtmo-m rtmo-l < /dev/null 2>&1 | grep -v USDT > $W/prof.log; echo "rc=${PIPESTATUS[0]}" >> $W/prof.log
rm -rf $TMPDIR
