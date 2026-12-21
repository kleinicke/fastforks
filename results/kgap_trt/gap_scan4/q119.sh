#!/bin/bash
# kernel profiles: refs with the RAFT-style BasicBlock relu(x + y) (sea-raft, gmflow, mvsplat) + flowseek after O38
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q119; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap_scan4
P=results/kgap_trt/gap_scan2/prof.py
$L .venv/bin/python $P sea-raft-m-spring < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
$L .venv/bin/python $P gmflow-scale1-things < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
$L .venv/bin/python $P flowseek-t < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
H=336 W=518 $L .venv/bin/python $P mvsplat-re10k < /dev/null 2>&1 | grep -v USDT >> $W/prof.log
rm -rf $TMPDIR
