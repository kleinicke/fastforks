#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cpu100; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
O=results/kgap_trt/rtmw_f32conv/cpu_tests.log
.venv/bin/python -m pytest tests/test_pad_conv.py tests/test_pose_rtmo.py tests/test_rtmw_precision.py tests/test_pose_graphs.py tests/test_flow_memfof.py tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_sdpa_policy.py -m "not gpu" -p no:cacheprovider -v --deselect tests/test_contract.py::test_every_contract_resolves_without_weights < /dev/null 2>&1 | grep -vE "PASSED|SKIPPED" > $O; echo "rc=${PIPESTATUS[0]}" >> $O
rm -rf $TMPDIR
