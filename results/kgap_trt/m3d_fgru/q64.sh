#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q64; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/m3d_fgru
timeout 900 .venv/bin/python -m pytest -v -m "not gpu" tests/test_policy.py tests/test_contract.py tests/test_docs.py -p no:cacheprovider < /dev/null > $D/tests_cpu.log 2>&1; echo "rc=$?" >> $D/tests_cpu.log
rm -rf $TMPDIR
