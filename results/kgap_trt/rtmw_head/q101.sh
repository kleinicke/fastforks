#!/bin/bash
# rtmpose-family golden error stats per head variant (PAD_HEAD off / all convs / odd-K convs only)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q101; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rtmw_head
: > $W/golden_stats.log
for v in 0 1 2; do
  $L .venv/bin/python $W/golden_stats.py $v -k "(rtmpose or rtmw or dwpose) and kernels" < /dev/null 2>&1 | grep -E "^STAT|passed|failed" >> $W/golden_stats.log; echo "rc=${PIPESTATUS[0]}" >> $W/golden_stats.log
done
rm -rf $TMPDIR
