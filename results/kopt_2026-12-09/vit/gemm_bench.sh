#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
/home/florian/projects/shared/bin/gpulock timeout 280 .venv/bin/python results/kopt_2026-12-09/vit/gemm_bench.py > results/kopt_2026-12-09/vit/gemm_bench.jsonl
