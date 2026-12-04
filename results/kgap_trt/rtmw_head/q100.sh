#!/bin/bash
# rtmpose-family head conv channel padding (PAD_HEAD): A/B at 1080p, all family goldens on, rtmw-x-384 with FUSED_PRECISE
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q100; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rtmw_head
: > $W/ab.log
for r in rtmw-x-384 rtmw-l dwpose-l rtmpose-m rtmpose-t-face6; do
  $L .venv/bin/python $W/ab.py 0 $r < /dev/null 2>&1 | grep -v USDT >> $W/ab.log; echo "rc=${PIPESTATUS[0]}" >> $W/ab.log
done
$L .venv/bin/python $W/ab.py 1 rtmw-x-384 < /dev/null 2>&1 | grep -v USDT >> $W/ab.log; echo "rc=${PIPESTATUS[0]}" >> $W/ab.log
: > $W/golden.log
for v in "1 0" "1 1" "0 0"; do
  echo "VARIANT PAD_HEAD FUSED_PRECISE $v" >> $W/golden.log
  $L .venv/bin/python $W/golden_var.py $v "rtmpose or rtmw or dwpose" < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|p99|passed|failed" >> $W/golden.log; echo "rc=${PIPESTATUS[0]}" >> $W/golden.log
done
rm -rf $TMPDIR
