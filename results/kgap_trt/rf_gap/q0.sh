#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_rfgap; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/rf_gap
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/prof.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/prof.py < /dev/null >> $W/prof.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_rfgap
