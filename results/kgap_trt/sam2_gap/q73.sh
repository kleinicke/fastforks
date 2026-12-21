#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q73; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/sam2_gap
.venv/bin/python -m pytest tests/test_contract.py -m "not gpu" -p no:cacheprovider -q -x -k "resolves_without_weights" < /dev/null 2>&1 | grep -nE "^(tests|src)/|ref|family|FAILED|_ test_" | head -30 > $D/contract_fail.log
rm -rf $TMPDIR
