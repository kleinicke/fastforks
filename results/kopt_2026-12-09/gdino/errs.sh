#!/bin/bash
# golden error rows: SDPA bi-attention (working tree) vs HEAD model.py
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
M=src/fastforks/detection/models/grounding_dino/model.py
O=results/kopt_2026-12-09/gdino/errs.jsonl
REFS="mm-grounding-dino-tiny@1 mm-grounding-dino-base@1 grounding-dino-tiny@1 llmdet-tiny@1"
cp $M $TMPDIR/gd_new.py
trap "cp $TMPDIR/gd_new.py $M" EXIT
: > $O
$G timeout 900 .venv/bin/python results/kopt_2026-12-09/gdino/errs.py sdpa $REFS >> $O
git show HEAD:$M > $M
$G timeout 900 .venv/bin/python results/kopt_2026-12-09/gdino/errs.py head $REFS >> $O
