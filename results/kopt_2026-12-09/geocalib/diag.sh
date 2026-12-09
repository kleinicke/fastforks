#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k; mkdir -p $TMPDIR
/home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/geocalib/engines_fused_bias.py
