#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock; R=results/kopt_2026-12-09/marimem
export OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=backend:native PYTHONPATH=$V/results/kgap2/graphenv
.venv/bin/python tools/speed_check.py run --out $R/speed_graphenv.jsonl --prefix "$G timeout 500" --modes kernels --only clipseg mobile-sam --no-profile > $R/speed_graphenv.txt 2>&1
.venv/bin/python tools/speed_check.py check $R/speed_graphenv.jsonl >> $R/speed_graphenv.txt 2>&1
