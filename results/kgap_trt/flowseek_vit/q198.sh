#!/bin/bash
# LOG 198: flowseek goldens (GPU kernels + portable) with SDPA (card path) and SEGON=fastbb (FastViT gated), the
# CPU fp32 portable goldens, test_flow_flowseek. Launch in one capped unit (MemoryMax=20G); each GPU step via
# gpulock-low, < 3 min.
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
for seg in "" fastbb; do
  echo "## GPU goldens SEGON=$seg $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
  SEGON=$seg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and flowseek" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
done
echo "## test_flow_flowseek (GPU) SEGON=fastbb" >> $W/golden.log
SEGON=fastbb $L .venv/bin/python -m pytest tests/test_flow_flowseek.py --slow -p segon -p no:cacheprovider -v < /dev/null 2>&1 \
  | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
echo "## CPU fp32 portable goldens" >> $W/golden.log
CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_golden.py -k "test_cpu_portable and flowseek" --slow \
  -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q198
echo done >> $W/golden.log
