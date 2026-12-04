#!/bin/bash
# gimm-vfi-r kernels 1080p: CUDA time per sub-module and per op shape (before the sr_conv decoder).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q126; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gimm_sr
$L .venv/bin/python $W/prof_mod.py gimm-vfi-r < /dev/null 2>&1 | grep -v USDT >> $W/prof_${1:-before}.log
rm -rf $TMPDIR
