#!/bin/bash
# rtmo neck/head layout A/B (HEAD_LAYOUT 0..3) at 1080p + goldens for layout 3 and 2
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q105; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rtmo_head
for r in rtmo-t rtmo-s rtmo-m rtmo-l; do $L .venv/bin/python $W/ab.py $r < /dev/null 2>&1 | grep -v USDT >> $W/ab.log; done
for v in 3 2; do echo "## HEAD_LAYOUT=$v" >> $W/golden.log; $L .venv/bin/python $W/golden_var.py $v "rtmo" < /dev/null 2>&1 | grep -E "PASSED|FAILED|passed|failed|Error|assert" >> $W/golden.log; done
rm -rf $TMPDIR
