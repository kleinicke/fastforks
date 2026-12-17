#!/bin/bash
# Re-measure the 88-frame TUM VDA rows (archived 2026-11-20 harness, unchanged protocol) on the current code
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/outliers
. ~/.cache/ff_r5_tmp/wp_line.sh
export OUT_DIR=$V/$R FASTFORKS_DATA=/home/florian/projects/data OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv:$V/tools PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
for ref in video-depth-anything-s video-depth-anything-metric-s; do for size in 480x640 1080x1920; do for m in kernels portable; do
  /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python $R/tum_clip.py $ref $m $size
done; done; done
