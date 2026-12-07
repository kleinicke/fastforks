#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmgemm0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/src
W=results/kgap_trt/ofm_gemm
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/al.log
echo "## kernels by op" >> $W/al.log; SEGON=mask_up /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/al.py oneformer-swinl-ade20k 1080 1920 < /dev/null 2>&1 | grep -v "Warning\|warn(" >> $W/al.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmgemm0
