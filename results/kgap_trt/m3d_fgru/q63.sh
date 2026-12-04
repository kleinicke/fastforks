#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q63; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/m3d_fgru
L=/home/florian/projects/shared/bin/gpulock-low
$L timeout 175 .venv/bin/python -m pytest -v -m gpu --slow tests/test_metric3d_fused_gru.py -p no:cacheprovider < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
grep -q "3 passed" $D/tests_gpu.log || { rm -rf $TMPDIR; exit 1; }
$L timeout 175 .venv/bin/python $D/ab_proc.py 994 1482 < /dev/null > $D/ab_proc.log 2>&1; echo "rc=$?" >> $D/ab_proc.log
$L timeout 175 .venv/bin/python $D/ab_proc.py 1080 1920 < /dev/null > $D/ab_proc_1080p.log 2>&1; echo "rc=$?" >> $D/ab_proc_1080p.log
FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1 $L timeout 175 .venv/bin/python -m pytest -v -m gpu --slow "tests/test_golden.py::test_gpu[metric3d-vit-large@1-kernels]" --record -p no:cacheprovider < /dev/null > $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
rm -rf $TMPDIR
