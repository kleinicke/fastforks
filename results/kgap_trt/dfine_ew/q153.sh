#!/bin/bash
# deim-m kernels golden failure message; once with the O47 switches off (DFINE_OLD via conftest-free env: plugin).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q153; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_ew
echo "## q153 re-record deim-m-coco after the Lab fold detach fix" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "deim-m-coco" -m gpu --slow --record -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "FAIL\|passed\|failed" >> $W/golden.log
rm -rf $TMPDIR
