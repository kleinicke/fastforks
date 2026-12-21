#!/bin/bash
# LOG 213: VDA goldens (kernels, --record: dpt_fused is new in the card) + targeted CPU tests.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=/home/florian/.cache/ff_r5_tmp/tmp_vdaq1
export TMPDIR=$T/tmp; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
echo "## [video_depth_anything] --record $(git rev-parse --short=9 HEAD) + uncommitted dpt_fused head $(date '+%F %T')" >> $W/golden.log
PYTHONPATH=$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and video" -m gpu --slow --record \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|ERRORS\|PASS\|FAIL\|SKIP\|Error\|passed\|failed\|skipped\|assert\|mean\|p99" >> $W/golden.log
echo done >> $W/golden.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py tests/test_depth_video_depth_anything.py "tests/test_golden.py::test_kernels_validated" -p no:cacheprovider -q < /dev/null > $W/cpu_tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vdaq1
