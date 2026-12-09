#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
source ~/.cache/ff_r5_tmp/wp_line.sh
export OMP_NUM_THREADS=4 PYTHONPATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
rm -f results/kopt_2026-12-09/dedup/speed_tips.jsonl
.venv/bin/python tools/speed_check.py run --out results/kopt_2026-12-09/dedup/speed_tips.jsonl --only tipsv2-b14 dinov2-vitb14 --modes kernels --prefix "/home/florian/projects/shared/bin/gpulock timeout 300" --check
