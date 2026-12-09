#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
source ~/.cache/ff_r5_tmp/wp_line.sh
export OMP_NUM_THREADS=4 PYTHONPATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
for a in "yolox-m kernels 1" "rtmdet-m-coco kernels 1"; do
  /home/florian/projects/shared/bin/gpulock timeout 200 .venv/bin/python results/kopt_2026-12-09/gaps/mem_probe.py $a
done
