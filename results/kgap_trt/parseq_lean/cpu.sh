#!/bin/bash
# CPU checks for the parseq lean decoding (O45) (validated records, policy, docs, the parseq family).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_parseq_cpu144; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_ocr_parseq.py tests/test_policy.py tests/test_contract.py tests/test_docs.py "tests/test_golden.py::test_kernels_validated" tests/test_torch_free.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > results/kgap_trt/parseq_lean/cpu_tests.log
rm -rf $TMPDIR
