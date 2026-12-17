#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q81; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/ema_vfi
T=$D/tests_gather.log; : > $T
.venv/bin/python -m pytest -v -p no:cacheprovider -m "not gpu" tests/test_interpolation_ema_vfi.py < /dev/null >> $T 2>&1; echo "rc=$? cpu" >> $T
O=$D/bench_graph.log; : > $O
for r in ema-vfi-small ema-vfi; do $L .venv/bin/python $D/bench_graph.py $r 1080 1920 < /dev/null >> $O 2>&1; echo "rc=$? $r" >> $O; done
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
for g in ema-vfi-small ema-vfi-small-t ema-vfi ema-vfi-t; do for md in kernels portable; do
  $L .venv/bin/python -m pytest -v -p no:cacheprovider -m gpu --slow "tests/test_golden.py::test_gpu[$g@1-$md]" < /dev/null >> $T 2>&1; echo "rc=$? $g $md" >> $T; done; done
$L .venv/bin/python -m pytest -v -p no:cacheprovider -m gpu --slow tests/test_interpolation_ema_vfi.py < /dev/null >> $T 2>&1; echo "rc=$? gpu" >> $T
rm -rf $TMPDIR
