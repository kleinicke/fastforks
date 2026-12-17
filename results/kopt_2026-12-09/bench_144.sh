#!/bin/bash
# pre_144 spill experiment: build variants, bench C=144 (HAT-S) under gpulock
set -e
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
mkdir -p $TMPDIR
.venv/bin/python tools/build_kernels.py swin_mlp --jobs 4
for i in 1 2; do WIDTHS="[144]" /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/bench_swin_mlp_wide.py; done
