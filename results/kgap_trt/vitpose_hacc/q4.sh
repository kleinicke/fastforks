#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qvh4; mkdir -p $TMPDIR
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
W=results/kgap_trt/vitpose_hacc
echo "## $(git rev-parse --short=9 HEAD) mb_patch $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb_patch.py < /dev/null 2>&1 | grep -v -i warn >> $W/mb0.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qvh4
