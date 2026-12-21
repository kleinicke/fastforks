#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofm_q5; mkdir -p "$TMPDIR"
PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES= timeout 900 .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_cards.py tests/test_torch_free.py "tests/test_golden.py::test_kernels_validated" -p no:cacheprovider -q -rf 2>&1 | tail -40
