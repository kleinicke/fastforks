#!/bin/bash
# LOG 199: flowseek GPU goldens (kernels card path, and SEGON with every gated library), test_flow_flowseek (GPU).
# Launch in one capped unit (MemoryMax=20G); each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q199; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flowseek_cat
ALL=fvm_conv,cutlass_conv,fastbb
for seg in "" $ALL; do
  echo "## GPU goldens SEGON=$seg $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and flowseek" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
done
for seg in "" $ALL; do
  echo "## test_flow_flowseek (GPU) SEGON=$seg" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_flow_flowseek.py --slow -p segon -p no:cacheprovider -v < /dev/null 2>&1 \
    | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q199
echo done >> $W/golden.log
