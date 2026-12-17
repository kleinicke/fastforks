#!/bin/bash
# LOG 198 part 2: the new fastbb test, goldens with all three gated libs (fvm_conv, cutlass_conv, fastbb). One capped unit.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q198; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/flowseek_vit
echo "## test_fastbb_runs_depth_anything_on_fast_vit (GPU)" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_flow_flowseek.py -k fastbb --slow -p no:cacheprovider -v < /dev/null 2>&1 \
  | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
seg=fvm_conv,cutlass_conv,fastbb
echo "## GPU goldens SEGON=$seg $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and flowseek" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY.*kernels\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q198
echo done >> $W/golden.log
