#!/bin/bash
# dwpose-t / rtmpose-t / rtmw-l kernels: in-place build variants (fragmentation of the reserved memory), x2 each
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/loadcopy; F=src/fastforks/pose/models/rtmpose/model.py
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native
G="/home/florian/projects/shared/bin/gpulock timeout 300"
trap "cp $R/model_inplace.py $F" EXIT
for v in v1_headfirst v2_cpu; do
  rm -f $R/ab_$v.jsonl; cp $R/model_$v.py $F
  for i in 1 2; do .venv/bin/python tools/speed_check.py run --out $R/ab_$v.jsonl --modes kernels --only dwpose-t rtmpose-t rtmw-l --force --prefix "$G"; done
done
