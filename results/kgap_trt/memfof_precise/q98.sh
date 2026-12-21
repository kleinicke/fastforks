#!/bin/bash
# memfof FUSED_PRECISE A/B (1080p) + kernels goldens of the 4 memfof refs with the switch on.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q98; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
M=results/kgap_trt/memfof_precise
$L .venv/bin/python $M/ab.py memfof < /dev/null > $M/ab.log 2>&1; echo "rc=$?" >> $M/ab.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $M/golden.log
for r in memfof memfof-kitti memfof-sintel memfof-spring; do
  $L .venv/bin/python $M/golden_var.py 1 $r < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|mean|max|passed|failed" >> $M/golden.log; echo "rc=${PIPESTATUS[0]} $r" >> $M/golden.log
done
rm -rf $TMPDIR
