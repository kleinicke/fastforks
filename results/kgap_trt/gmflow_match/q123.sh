#!/bin/bash
# gmflow_match (BK=32): model A/B at 1080p + kernels goldens of the 9 gmflow refs with FUSED_MATCH on.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q123; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
M=results/kgap_trt/gmflow_match
$L .venv/bin/python $M/ab.py gmflow-scale1-things:1080x1920 gmflow-scale2-things:1080x1920 gmflow-scale2-regrefine6-things:1080x1920 < /dev/null 2>&1 | grep -v USDT > $M/ab.log
echo "rc=$?" >> $M/ab.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $M/golden.log
for r in gmflow-scale1-things gmflow-scale1-mixdata gmflow-scale2-things gmflow-scale2-sintel gmflow-scale2-mixdata gmflow-scale2-regrefine6-things gmflow-scale2-regrefine6-sintelft gmflow-scale2-regrefine6-kitti gmflow-scale2-regrefine6-mixdata; do
  $L .venv/bin/python $M/golden_var.py 1 $r < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|mean|max|passed|failed" >> $M/golden.log; echo "rc=${PIPESTATUS[0]} $r" >> $M/golden.log
done
rm -rf $TMPDIR
