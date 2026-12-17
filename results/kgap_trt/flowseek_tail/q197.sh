#!/bin/bash
# LOG 197: flowseek goldens SEGON=1 (fvm_conv, LOG 196) / SEGON=2 (+ cutlass_conv block tails); test_flow_flowseek,
# test_kernel_bounds (batched cnn_kernels.conv_fused).
# Launch the whole script in one capped unit (MemoryMax=20G); each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q197; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_tail
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flowseek_tail
for seg in ${GOLD-1 2}; do
  echo "## goldens SEGON=$seg $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and flowseek" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
done
for seg in 1; do
  echo "## test_flow_flowseek + test_kernel_bounds" >> $W/golden.log
  $L .venv/bin/python -m pytest tests/test_flow_flowseek.py tests/test_kernel_bounds.py --slow -p segon -p no:cacheprovider -v < /dev/null 2>&1 \
    | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
done
echo "## test_igevpp_kernels batch_equals_singles (cnn_kernels.conv_fused at batch 1)" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_igevpp_kernels.py -k batch_equals_singles --slow -p no:cacheprovider -v < /dev/null 2>&1 \
  | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q197
echo done >> $W/golden.log
