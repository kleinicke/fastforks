#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmfuse3; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/src
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python results/kgap_trt/ofm_fuse/dbg.py < /dev/null > results/kgap_trt/ofm_fuse/dbg.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmfuse3
