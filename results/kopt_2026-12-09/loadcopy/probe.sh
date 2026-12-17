#!/bin/bash
# usage: probe.sh TAG  -> appends rows to probe_TAG.jsonl (graph host runtime, one locked process per ref)
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/loadcopy
. ~/.cache/ff_r5_tmp/wp_line.sh
export OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
for a in "pose rtmpose-m kernels 1080 1920" "pose rtmpose-s kernels 1080 1920" "pose rtmpose-l-384 kernels 1080 1920" "pose rtmo-m kernels 1080 1920" "pose rtmo-l kernels 1080 1920" "pose rtmw-l kernels 1080 1920"; do
  for i in 1 2; do /home/florian/projects/shared/bin/gpulock timeout 200 .venv/bin/python $R/probe.py $a | tail -1 >> $R/probe_$1.jsonl; done
done
