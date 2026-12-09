#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
echo "== head $(git rev-parse --short HEAD) dirty $(git status --short | wc -l) $(date '+%F %T')"
$G timeout 300 .venv/bin/python results/kopt_2026-12-09/dedup4/reg_diff.py /home/florian/.cache/ff_r5_tmp/tmp_v042k/wt_before
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_stereo_regress.py $(cat results/kopt_2026-12-09/dedup4/reg_ids.txt)
