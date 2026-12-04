#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q106; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_rtmw_precision.py tests/test_policy.py -m "not gpu" -p no:cacheprovider -q -k "not slow" < /dev/null 2>&1 | grep -v -E "PASSED|SKIPPED" | tail -15 > results/kgap_trt/rtmo_head/cpu_tests.log
echo "rc=${PIPESTATUS[0]}" >> results/kgap_trt/rtmo_head/cpu_tests.log
rm -rf $TMPDIR
