#!/bin/bash
# LOG 204 step c: GPU fuzz (halo tests, 9 seeds) + goldens of waft (kernels) with halo_conv.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q204c; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/waft_res
echo "## $(git rev-parse --short=9 HEAD) + uncommitted halo_conv@acd4e07328f4 IN+SiLU prologue $(date '+%F %T')" >> $W/golden.log
FASTFORKS_FUZZ_SEEDS=9 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k halo -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -E "PASS|FAIL|Error|passed|failed" | tail -40 >> $W/golden.log
echo "SEGON=halo_conv" >> $W/golden.log
SEGON=halo_conv $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and waft-stereo and kernels" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -E "PARITY|passed|failed|FAIL|Error" | tail -20 >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q204c
echo done >> $W/golden.log
