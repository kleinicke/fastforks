#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmfuse4; mkdir -p $TMPDIR
W=results/kgap_trt/ofm_fuse
T=$(grep -rl --include=*.py "mask_semantic\|seginfer" tests | tr '\n' ' ')
echo "## rules + seginfer tests ($T) $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" > $W/rules.log
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_cards.py tests/test_torch_free.py $T "tests/test_golden.py::test_kernels_validated" -p no:cacheprovider -q -rf >> $W/rules.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmfuse4
