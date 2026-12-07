#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmfuse0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
W=results/kgap_trt/ofm_fuse
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
.venv/bin/python tools/build_kernels.py mask_up --cuda-home $CH --jobs 4 > $W/build.log 2>&1 || { echo BUILD FAILED >> $W/build.log; exit 1; }
echo "## $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/mb0.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb0.py < /dev/null >> $W/mb0.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmfuse0
