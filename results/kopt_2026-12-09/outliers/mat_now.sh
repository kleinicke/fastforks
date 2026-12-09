#!/bin/bash
# matanyone kernels vs portable on the current code (floor rows date from 2026-11-19)
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/outliers
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native
.venv/bin/python tools/speed_check.py run --out $R/mat_now.jsonl --modes kernels portable --only matanyone --force --prefix "/home/florian/projects/shared/bin/gpulock timeout 600"
