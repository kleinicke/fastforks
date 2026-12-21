#!/bin/bash
# LOG 209: CPU rule tests (light, no GPU).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_cnxq8; mkdir -p $TMPDIR
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_kernels_structure.py tests/test_cards.py -p no:cacheprovider -q < /dev/null > results/kgap_trt/cnx_dwln/cpu_tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnxq8
