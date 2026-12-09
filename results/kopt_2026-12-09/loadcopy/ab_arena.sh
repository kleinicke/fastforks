#!/bin/bash
# dwpose-t / rtmpose-t kernels peak reserved with the in-place build + FASTFORKS_ARENA=1 (compacted weights), x2
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/loadcopy
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native
G="/home/florian/projects/shared/bin/gpulock timeout 300"
rm -f $R/ab_arena.jsonl $R/ab_plain.jsonl
for i in 1 2; do FASTFORKS_ARENA=1 .venv/bin/python tools/speed_check.py run --out $R/ab_arena.jsonl --modes kernels --only dwpose-t rtmpose-t --force --prefix "$G"
  .venv/bin/python tools/speed_check.py run --out $R/ab_plain.jsonl --modes kernels --only dwpose-t rtmpose-t --force --prefix "$G"; done
