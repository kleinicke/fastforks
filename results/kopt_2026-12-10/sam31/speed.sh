#!/bin/bash
# sam3.1 speed / memory rows (speed_check protocol: first call, warm-up, peak reset, median of rounds), each worker locked
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
cd $V
G=/home/florian/projects/shared/bin/gpulock
O=results/kopt_2026-12-10/sam31/speed_rows.jsonl
.venv/bin/python tools/speed_check.py run --modes kernels portable --force --no-profile --prefix "$G timeout 600" --only sam3.1 --out $O
.venv/bin/python tools/speed_check.py check $O 2>&1 | tail -20
