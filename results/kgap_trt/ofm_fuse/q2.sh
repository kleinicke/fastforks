#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmfuse2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
W=results/kgap_trt/ofm_fuse
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8:$PWD/$W
echo "## goldens SEGON=mask_up + call count $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
SEGON=mask_up /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and oneformer" -m gpu --slow -p segon -p cnt -p no:cacheprovider -v -s >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmfuse2
