#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
R=results/kopt_2026-12-09/startup
for j in "depth da3-giant-1.1" "pose sam-3d-body-dinov3-h" "pose sapiens2-pose-1b" "stereo monster-plusplus-mix-all" "depth da3-large-1.1"; do
  $G timeout 300 bash -c "for mode in kernels portable kernels; do .venv/bin/python $R/loadprof.py $j \$mode 2>&1 | grep ': load '; done"
done > $R/load4.txt 2>&1
