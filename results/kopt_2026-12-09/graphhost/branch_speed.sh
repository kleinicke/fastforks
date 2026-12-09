#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# proposal branch (dev/v0.4.2-graph-defaults), default host settings: no OMP, default torch threads, speed_check's default alloc conf
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/graphhost
unset OMP_NUM_THREADS PYTHONPATH PYTORCH_CUDA_ALLOC_CONF
.venv/bin/python tools/speed_check.py run --out $R/branch_speed.jsonl --prefix "$G timeout 400" --modes kernels --only clipseg big-lama mobile-sam geocalib-pinhole retinaface-mobilenet0.25 rtmo-s resnet50.tv2_in1k dfine-s-coco > $R/branch_speed.txt 2>&1
.venv/bin/python tools/speed_check.py check $R/branch_speed.jsonl >> $R/branch_speed.txt 2>&1
