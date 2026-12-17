#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q90; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/rtm_warp
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $D/golden.log
$L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[rt-monster-plusplus-mix-all@1-kernels]" -m gpu --slow --record -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
for v in kernels portable; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[rt-monster-plusplus-mix-all@1-$v]" -m gpu --slow -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
done
rm -rf $TMPDIR
