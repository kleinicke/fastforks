#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofml21; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
W=results/kgap_trt/ofm_l2
echo "## mb2 $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/mb2.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb2.py < /dev/null >> $W/mb2.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofml21
