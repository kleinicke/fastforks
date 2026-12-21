#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cpu118; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_flow_flowseek.py tests/test_kernel_declarations.py tests/test_kernels_structure.py tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_testuser_fixes*.py tests/test_review*.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED\|USDT" > results/kgap_trt/flowseek_epi/cpu_tests.log
rm -rf $TMPDIR
