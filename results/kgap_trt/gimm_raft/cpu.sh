#!/bin/bash
# CPU checks for the gimm-vfi RAFT engine (and the RAFT family, engine moved to shared) (validated records, policy, docs, the gimm family).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gimm_raft_cpu; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
.venv/bin/python -m pytest tests/test_interpolation_gimm_vfi.py tests/test_flow_raft.py tests/test_policy.py tests/test_contract.py tests/test_docs.py "tests/test_golden.py::test_kernels_validated" tests/test_torch_free.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -v "PASSED\|SKIPPED" > results/kgap_trt/gimm_raft/cpu_tests.log
rm -rf $TMPDIR
