#!/bin/bash
# flowseek GPU goldens (all modes) with the fp16 resize + block epilogue, --record
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q117; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flowseek_epi
$L .venv/bin/python -m pytest tests/test_golden.py::test_gpu -k "flowseek" -m gpu --slow -p no:cacheprovider -v --record < /dev/null 2>&1 | grep -v USDT > $W/golden.log
rm -rf $TMPDIR
