#!/bin/bash
# rtmo neck / head on the fused kernels, separately (trimmed duplicate weights): A/B + goldens per variant.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q96; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
R=results/kgap_trt/rtmo_neck
: > $R/ab3.log
for r in rtmo-t rtmo-s rtmo-m rtmo-l; do
  $L .venv/bin/python $R/ab.py $r < /dev/null >> $R/ab3.log 2>&1; echo "rc=$?" >> $R/ab3.log
done
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $R/golden3.log
for v in "1 0" "0 1" "1 1"; do
  echo "VARIANT neck/head $v" >> $R/golden3.log
  $L .venv/bin/python $R/golden_var.py $v rtmo-t rtmo-s rtmo-m rtmo-l < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|p99|passed|failed" >> $R/golden3.log; echo "rc=${PIPESTATUS[0]}" >> $R/golden3.log
done
rm -rf $TMPDIR
