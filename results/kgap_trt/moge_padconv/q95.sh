#!/bin/bash
# moge padded path (stale px freed) A/B + goldens; rtmo neck/head A/B; rtmw-x fp32-accumulate conv shapes.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q95; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/moge_padconv
R=results/kgap_trt/rtmo_neck
W=results/kgap_trt/rtmw_f32conv
: > $D/ab2.log
for r in moge-2-vits-normal moge-2-vitb-normal moge-2-vitl-normal moge-3-vitl; do
  $L .venv/bin/python $D/ab.py $r < /dev/null >> $D/ab2.log 2>&1; echo "rc=$?" >> $D/ab2.log
done
: > $R/ab.log
for r in rtmo-t rtmo-s rtmo-m rtmo-l; do
  $L .venv/bin/python $R/ab.py $r < /dev/null >> $R/ab.log 2>&1; echo "rc=$?" >> $R/ab.log
done
$L .venv/bin/python $W/shapes_ab.py < /dev/null > $W/shapes_ab.log 2>&1; echo "rc=$?" >> $W/shapes_ab.log
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $D/golden.log
for r in moge-2-vits-normal moge-2-vitb-normal moge-2-vitl-normal moge-3-vitl; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[$r@1-kernels]" -m gpu --slow -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
done
.venv/bin/python -m pytest tests/test_golden.py -k "kernels_validated and (moge or rtmo)" -m "not gpu" -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
rm -rf $TMPDIR
