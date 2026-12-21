#!/bin/bash
# TRT-gap kernel profiles of unclaimed families (hrnet pose, vitpose, lineart, bisenet)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q107; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap_scan2
for r in hrnet-w32 hrnet-w48 vitpose-plus-small lineart; do $L .venv/bin/python $W/prof.py $r < /dev/null 2>&1 | grep -v USDT >> $W/prof.log; echo "rc=${PIPESTATUS[0]}" >> $W/prof.log; done
H=1024 W=2048 $L .venv/bin/python $W/prof.py bisenet-face-parsing < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
rm -rf $TMPDIR
