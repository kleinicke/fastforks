#!/bin/bash
# O49: inspyrenet goldens after the gamma .detach() fix.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q164; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/insp_conv
g() {
  echo "## q164 goldens $1" >> $W/golden.log
  $L .venv/bin/python -m pytest tests/test_golden.py -k "inspyrenet" -m gpu --slow $2 -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "PASS\|FAIL\|Error\|Warning\|passed\|failed" | tail -40 >> $W/golden.log
}
g check ""
if tail -1 $W/golden.log | grep -q failed; then g record --record; g after ""; fi
rm -rf $TMPDIR
