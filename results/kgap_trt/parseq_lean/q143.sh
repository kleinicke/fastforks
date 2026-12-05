#!/bin/bash
# parseq goldens: re-record kernels (window_norm added), then check.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q143; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/parseq_lean
echo "## q143 record" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "parseq" -m gpu --slow --record -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" | tail -8 >> $W/golden.log
echo "## q143 check" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "parseq" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" | tail -8 >> $W/golden.log
rm -rf $TMPDIR
