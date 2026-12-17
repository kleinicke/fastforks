#!/bin/bash
# gmflow_match variant: rebuild, unit test, attention microbench (VARIANT label in $1).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
M=results/kgap_trt/gmflow_match
$M/build.sh
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q122; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
echo "### $1" >> $M/variants.log
$L .venv/bin/python -m pytest tests/test_gmflow_match.py -m gpu -p no:cacheprovider -q < /dev/null 2>&1 | tail -1 >> $M/variants.log
$L .venv/bin/python $M/ab.py < /dev/null 2>&1 | grep -v USDT >> $M/variants.log
rm -rf $TMPDIR
