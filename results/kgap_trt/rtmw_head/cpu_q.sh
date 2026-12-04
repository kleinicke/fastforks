#!/bin/bash
# CPU checks for PAD_HEAD: rtmpose tests + kernels_validated + policy/contract/docs
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q103; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
W=results/kgap_trt/rtmw_head
.venv/bin/python -m pytest tests/test_rtmw_precision.py tests/test_pose_graphs.py tests/test_pose_batch.py tests/test_mlx_pose.py tests/test_policy.py tests/test_contract.py tests/test_docs.py -m "not gpu" -p no:cacheprovider -v --deselect tests/test_contract.py::test_every_contract_resolves_without_weights < /dev/null 2>&1 | grep -vE "PASSED|SKIPPED" > $W/cpu_tests.log; echo "rc=${PIPESTATUS[0]}" >> $W/cpu_tests.log
.venv/bin/python -m pytest tests/test_golden.py -k "kernels_validated and (rtmpose or rtmw or dwpose)" -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -vE "PASSED|SKIPPED" > $W/kv.log; echo "rc=${PIPESTATUS[0]}" >> $W/kv.log
rm -rf $TMPDIR
