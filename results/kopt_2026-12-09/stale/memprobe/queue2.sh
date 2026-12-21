#!/bin/bash
# mlsd portable 1080x1920 reserved +16 MB vs ec1d48ea: probe the release commits in between; xfeat-lighterglue HEAD vs c5a6257f8
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; D=results/kopt_2026-12-09/stale/memprobe; O=$HOME/.cache/ff_r5_tmp/tmp_v042k/oldsrc
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_DATA=/home/florian/projects/data OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G="/home/florian/projects/shared/bin/gpulock timeout 300"
run() {  # src commit ref task label scene
  local src=$V/src; [ "$1" != HEAD ] && src=$O/$1/src
  PYTHONPATH=$src:$V/results/kgap2/graphenv:$V/tools $G .venv/bin/python $D/probe.py "$2" "$3" portable "$4" "$5" "$1" >> $D/probe2.jsonl 2>> $D/probe2.err
}
for c in ec1d48ea 7d711e7cd 2ad546ac9 6b6dff639 905a5edc5 3d4f004de HEAD; do run $c mlsd edges 1080x1920 synthetic; done
for c in HEAD c5a6257f8; do run $c xfeat-lighterglue matching 768x1024 synthetic; done
echo PROBE2_DONE
