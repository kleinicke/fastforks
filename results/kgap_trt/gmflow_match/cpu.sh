#!/bin/bash
# CPU checks for gmflow_match (kernels manifests, policy, docs, gmflow family).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gmm_cpu; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_kernels.py tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_flow_gmflow.py tests/test_torch_free.py tests/test_gmflow_match.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > results/kgap_trt/gmflow_match/cpu_tests.log
rm -rf $TMPDIR
