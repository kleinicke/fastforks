#!/bin/bash
# VDA portable CPU-scope reserved: src of the 2026-11-25 website-vda-clip32 row (f035b2e6d) vs HEAD, same harness
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; D=results/kopt_2026-12-09/stale/memprobe; O=$HOME/.cache/ff_r5_tmp/tmp_v042k/oldsrc
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_DATA=/home/florian/projects/data OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
mkdir -p $D/vda_old $D/vda_head
OUT_DIR=$V/$D/vda_old PYTHONPATH=$O/f035b2e6d/src:$V/results/kgap2/graphenv:$V/tools /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/stale/vda_clip.py video-depth-anything-s portable 32 994x1482 cpu
OUT_DIR=$V/$D/vda_head PYTHONPATH=$V/src:$V/results/kgap2/graphenv:$V/tools /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/stale/vda_clip.py video-depth-anything-s portable 32 994x1482 cpu
echo VDAOLD_DONE
