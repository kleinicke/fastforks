#!/bin/bash
# CPU checks for the swin_v1 window_norm fusion (O46): matting tests, validated records, policy, docs.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_swin_cpu146; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest $(ls tests/test_*matting*.py tests/test_*swin*.py 2>/dev/null) tests/test_policy.py tests/test_contract.py tests/test_docs.py "tests/test_golden.py::test_kernels_validated" tests/test_torch_free.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > results/kgap_trt/swin_norm/cpu_tests.log
rm -rf $TMPDIR
