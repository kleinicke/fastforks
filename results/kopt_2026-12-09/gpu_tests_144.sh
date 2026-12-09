#!/bin/bash
# pre_144 at 16 warps / AREG 0: rebuild, parity tests, swin goldens re-recorded (new lib id), HAT-S speed row
set -x
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G=/home/florian/projects/shared/bin/gpulock
.venv/bin/python tools/build_kernels.py swin_mlp --jobs 4 || exit 1
WIDTHS="[144]" $G timeout 300 .venv/bin/python results/kopt_2026-12-09/bench_swin_mlp_wide.py
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_swin_mlp.py
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_golden.py::test_gpu -k "kernels and (swinir or hat or drct or swin2sr)" --record
.venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "$G timeout 600" --only hat-s-x4 --out results/kopt_2026-12-09/speed_144.jsonl
