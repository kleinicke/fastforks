#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V; export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock; D=results/kopt_2026-12-09/rife; R="rife-4.25 rife-4.26 rife-4.25-lite"
run() { .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "$G timeout 600" --only $R --out $D/$1.jsonl; }
run new1
git stash push -q -- src/fastforks/interpolation/models/rife; run old1; git stash pop -q
run new2
git stash push -q -- src/fastforks/interpolation/models/rife; run old2; git stash pop -q
git diff --stat
