#!/bin/bash
# pad_conv rebuild (relu6/silu/hardswish epilogue, stride, precise cfgs) + tests; rtmw-x-384 FUSED_PRECISE A/B + goldens;
# rtmo neck on the precise convs A/B + goldens.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q97; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rtmw_f32conv
R=results/kgap_trt/rtmo_neck
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
.venv/bin/python tools/build_kernels.py pad_conv --cuda-home $CH --cutlass /home/florian/.cache/cutlass-4.7.1 --jobs 4 > $W/build.log 2>&1
echo "rc=$?" >> $W/build.log
$L .venv/bin/python -m pytest tests/test_pad_conv.py -m gpu -p no:cacheprovider -v < /dev/null > $W/tests_gpu.log 2>&1; echo "rc=$?" >> $W/tests_gpu.log
$L .venv/bin/python $W/ab.py rtmw-x-384 < /dev/null > $W/ab.log 2>&1; echo "rc=$?" >> $W/ab.log
: > $R/ab4.log
for r in rtmo-t rtmo-s rtmo-m rtmo-l; do
  $L .venv/bin/python $R/ab.py $r < /dev/null >> $R/ab4.log 2>&1; echo "rc=$?" >> $R/ab4.log
done
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $W/golden.log
for v in 0 1; do
  echo "VARIANT FUSED_PRECISE $v" >> $W/golden.log
  $L .venv/bin/python $W/golden_var.py $v rtmw-x-384 < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|p99|passed|failed" >> $W/golden.log; echo "rc=${PIPESTATUS[0]}" >> $W/golden.log
done
: > $R/golden4.log
echo "VARIANT neck/head 1 0 (precise neck)" >> $R/golden4.log
$L .venv/bin/python $R/golden_var.py 1 0 rtmo-t rtmo-s rtmo-m rtmo-l < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|p99|passed|failed" >> $R/golden4.log; echo "rc=${PIPESTATUS[0]}" >> $R/golden4.log
.venv/bin/python -m pytest tests/test_golden.py -k "kernels_validated and (rtmo or rtmw or rtmpose or moge)" -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -vE "PASSED|SKIPPED" > $W/kv.log; echo "rc=${PIPESTATUS[0]}" >> $W/kv.log
rm -rf $TMPDIR
