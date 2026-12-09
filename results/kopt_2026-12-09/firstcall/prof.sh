#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/firstcall
unset OMP_NUM_THREADS PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
for a in "rtmo-s 480x640 720x1280" "rtdetrv2-s-coco 480x640 720x1280" "birefnet 480x640 720x1280" "big-lama 512x512 720x1280" "dfine-s-coco 480x640 720x1280"; do
  $G timeout 280 .venv/bin/python $R/prof.py $a >> $R/prof_${OUT:-before}.txt 2>> $R/prof_err.log
done
