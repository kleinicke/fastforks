#!/bin/bash
# baseline speed_check rows (fresh process per ref/mode: load, first call, peaks, ms) for the survey candidates
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
OUT=${OUT:-results/kopt_2026-12-09/survey2/base.jsonl}
.venv/bin/python tools/speed_check.py run --out $OUT --prefix "/home/florian/projects/shared/bin/gpulock timeout 400" --only ${REFS:-ppocrv6-tiny ppocrv5-mobile geocalib-pinhole moge-2-vits-normal aliked-flexglue yolox-s any2full-b}
echo "== done $(date +%T)"
