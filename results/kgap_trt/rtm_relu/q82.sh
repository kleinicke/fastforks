#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q82; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/rtm_relu; O=$D/ops.log; : > $O
$L .venv/bin/python results/kgap_trt/prof_1204/ops.py rt-monster-plusplus-mix-all 994 1482 relu,relu_,clamp_min,clamp_min_,clamp,clamp_,hardtanh,hardtanh_ < /dev/null >> $O 2>&1; echo "rc=$?" >> $O
rm -rf $TMPDIR
