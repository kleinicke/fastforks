#!/bin/bash
# swin_v1 window_norm fusion: goldens before re-record (check), re-record, after.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q146; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/swin_norm
K="birefnet or rmbg or ben2 or inspyrenet"
for step in check record after; do
  echo "## q146 goldens $step" >> $W/golden.log
  extra=""; [ $step = record ] && extra="--record"
  $L .venv/bin/python -m pytest tests/test_golden.py -k "$K" -m gpu --slow $extra -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "PASS\|FAIL\|Error\|passed\|failed" | tail -30 >> $W/golden.log
done
rm -rf $TMPDIR
