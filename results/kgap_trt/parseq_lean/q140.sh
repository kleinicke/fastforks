#!/bin/bash
# parseq lean decoding: A/B (speed, peak, IIIT5K agreement), goldens.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q140; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/parseq_lean
echo "## q140 lean vs base" >> $W/ab.log
$L .venv/bin/python $W/ab.py parseq@1:kernels parseq-tiny@1:kernels parseq@1:portable < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
echo "## q140 goldens" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "parseq" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" >> $W/golden.log
rm -rf $TMPDIR
