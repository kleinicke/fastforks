#!/bin/bash
# Reserved-memory regressions of the stale re-measure: HEAD src vs the src of the old floor row's commit (portable mode)
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; D=results/kopt_2026-12-09/stale/memprobe; O=$HOME/.cache/ff_r5_tmp/tmp_v042k/oldsrc
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_DATA=/home/florian/projects/data OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G="/home/florian/projects/shared/bin/gpulock timeout 300"
run() {  # src commit ref task label scene
  local src=$V/src; [ "$1" != HEAD ] && src=$O/$1/src
  PYTHONPATH=$src:$V/results/kgap2/graphenv:$V/tools $G .venv/bin/python $D/probe.py "$2" "$3" portable "$4" "$5" "$1" >> $D/probe.jsonl 2>> $D/probe.err
}
for c in HEAD ec1d48ea HEAD; do run $c mlsd edges 1080x1920 synthetic; done
for c in HEAD 33b2432c HEAD; do run $c wd-vit-tagger-v3 classification 448x448 synthetic; done
for c in HEAD c5a6257f8 HEAD; do run $c xfeat-lighterglue matching 768x1024 synthetic; done
for c in HEAD 520af6f4f HEAD; do run $c nmrf-sceneflow stereo 994x1482 "Middlebury 2014 trainingH Motorcycle"; done
echo PROBE_DONE
