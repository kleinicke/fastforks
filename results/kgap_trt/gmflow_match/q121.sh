#!/bin/bash
# gmflow_match: unit test, attention microbench + model A/B (1080p).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q121; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
M=results/kgap_trt/gmflow_match
$L .venv/bin/python -m pytest tests/test_gmflow_match.py -m gpu -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT > $M/test.log
$L .venv/bin/python $M/ab.py gmflow-scale1-things:1080x1920 gmflow-scale2-things:1080x1920 < /dev/null 2>&1 | grep -v USDT > $M/ab.log
echo "rc=$?" >> $M/ab.log
rm -rf $TMPDIR
