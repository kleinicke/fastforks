#!/bin/bash
# card policy (all tasks) after the switched-off kernel-lib exemption
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_samrp4; mkdir -p $TMPDIR
echo "## policy $(git rev-parse --short=9 HEAD)+wip $(date '+%F %T')" >> results/kgap_trt/sam_rp/cpu3.log
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_policy.py -k "card_kernels or card_uses" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "FAIL\|passed\|failed\|Error\|^E " >> results/kgap_trt/sam_rp/cpu3.log || true
rmdir $TMPDIR 2>/dev/null || true
