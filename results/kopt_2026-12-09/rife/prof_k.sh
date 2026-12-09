#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
P="/home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/rife/prof_k.py rife-4.25 1080 1920 kernels"
echo "##### NEW"; $P
true
