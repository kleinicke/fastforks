#!/bin/bash
# pad_conv (fixed ctypes struct layout) tests + MoGe A/B + goldens, then the rtmo neck/head A/B + goldens.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q93; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/moge_padconv
R=results/kgap_trt/rtmo_neck
$L .venv/bin/python -m pytest tests/test_pad_conv.py -m gpu --slow -p no:cacheprovider -v --durations=5 < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
.venv/bin/python -m pytest tests/test_kernels.py tests/test_moge_pad.py tests/test_pose_rtmo.py tests/test_policy.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -vE " PASSED | SKIPPED " > $D/tests_cpu.log; echo "rc=${PIPESTATUS[0]}" >> $D/tests_cpu.log
: > $R/ab.log
for r in rtmo-t rtmo-s rtmo-m rtmo-l; do
  $L .venv/bin/python $R/ab.py $r < /dev/null >> $R/ab.log 2>&1; echo "rc=$?" >> $R/ab.log
done
$L .venv/bin/python -m pytest tests/test_pose_rtmo.py -m gpu --slow -p no:cacheprovider -v < /dev/null > $R/tests_gpu.log 2>&1; echo "rc=$?" >> $R/tests_gpu.log
grep -q "test_conv_padded.*PASSED" $D/tests_gpu.log && ! grep -q FAILED $D/tests_gpu.log && {
  : > $D/ab.log
  for r in moge-2-vits-normal moge-2-vitb-normal moge-2-vitl-normal moge-3-vitl; do
    $L .venv/bin/python $D/ab.py $r < /dev/null >> $D/ab.log 2>&1; echo "rc=$?" >> $D/ab.log
  done
}
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $R/golden.log
for r in rtmo-t rtmo-s rtmo-m rtmo-l; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[$r@1-kernels]" -m gpu --slow -p no:cacheprovider -v < /dev/null >> $R/golden.log 2>&1; echo "rc=$?" >> $R/golden.log
done
rm -rf $TMPDIR
