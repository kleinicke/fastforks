#!/bin/bash
# GPU goldens (kernels mode, no record) of the refs the conv_tc rule reroutes, with the rule active
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q110; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/conv_tc_rule
$L .venv/bin/python -m pytest tests/test_golden.py::test_gpu -k "hrnet-w48 or rtmpose-t or dwpose-t or rtmo-t" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -E "PASSED|FAILED|Error|assert|passed|failed" > $W/golden.log
.venv/bin/python -m pytest tests/test_optimize.py tests/test_policy.py -m "not gpu" -p no:cacheprovider -q -x < /dev/null 2>&1 | grep -vE "PASSED|SKIPPED" | tail -15 > $W/cpu_tests.log
rm -rf $TMPDIR
