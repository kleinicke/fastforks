#!/bin/bash
# metric-s 40x480x640 clips (first run failed before the metric field fix) + the CPU-in/CPU-out 32-frame scope of the website-vda-clip32 rows
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/stale
. ~/.cache/ff_r5_tmp/wp_line.sh
export OUT_DIR=$V/$R FASTFORKS_DATA=/home/florian/projects/data OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv:$V/tools PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
for m in kernels portable; do /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python $R/vda_clip.py video-depth-anything-metric-s $m 40 480x640; done
for ref in video-depth-anything-s video-depth-anything-metric-s; do for m in kernels portable; do
  /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python $R/vda_clip.py $ref $m 32 994x1482 cpu
done; done
echo RERUN_DONE
