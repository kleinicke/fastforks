#!/bin/bash
# TRT-gap kernel profiles of unclaimed refs (compact SR, flowseek, gem-x-body, sam3)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q115; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap_scan3
P=results/kgap_trt/gap_scan2/prof.py
H=512 W=512 $L .venv/bin/python $P realesr-general-x4v3 < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
$L .venv/bin/python $P flowseek-t < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
$L .venv/bin/python $P gem-x-body < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
H=1024 W=1024 $L .venv/bin/python $P sam3 < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
rm -rf $TMPDIR
