#!/bin/bash
# speed sanity of the IGEV-derived families after moving their kernels blocks to shared/cnn_kernels/igev.py
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
.venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 900" --only igev-stereo-sceneflow selective-igev-sceneflow igev-plusplus-sceneflow great-igev-sceneflow monster-sceneflow monster-plusplus-mix-all mocha-v1-sceneflow --out results/kopt_2026-12-09/dedup/speed_igev.jsonl
