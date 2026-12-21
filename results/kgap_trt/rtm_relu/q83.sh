#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q83; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/rtm_relu
$L .venv/bin/python -m pytest tests/test_rt_monster_relu_fusion.py tests/test_monster_gru_cl.py tests/test_stereo_monster_gwc.py -m gpu -p no:cacheprovider -v --durations=5 < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
: > $D/ab.log
for s in "994 1482" "1080 1920"; do
  $L .venv/bin/python $D/ab.py rt-monster-plusplus-mix-all $s < /dev/null >> $D/ab.log 2>&1; echo "rc=$?" >> $D/ab.log
done
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
for v in kernels portable; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[rt-monster-plusplus-mix-all@1-$v]" -m gpu --slow -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
done
rm -rf $TMPDIR
