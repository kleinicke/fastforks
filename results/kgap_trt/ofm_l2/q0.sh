#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofml20; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
W=results/kgap_trt/ofm_l2
for hw in "1080 1920" "480 640"; do
  echo "## $hw $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/mb1.log
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb1.py $hw < /dev/null >> $W/mb1.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofml20
