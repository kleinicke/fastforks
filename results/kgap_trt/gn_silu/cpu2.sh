#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gnsilu2; mkdir -p $TMPDIR
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
echo "## cpu tests 2 $(date '+%F %T')" >> results/kgap_trt/gn_silu/cpu.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_policy.py -k "multiview" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error\|assert" >> results/kgap_trt/gn_silu/cpu.log || true
rm -rf "$HOME/.cache/ff_r5_tmp/tmp_gnsilu2"
