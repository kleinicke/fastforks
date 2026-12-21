#!/bin/bash
# task 3 candidates: profile kernels (and portable) per call
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
while read ref h w; do
  [ -n "$ref" ] && /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/vit/prof.py $ref $h $w kernels
done <<LIST
rife-4.26 1080 1920
grounding-dino-tiny 320 320
rtmpose-m 1080 1920
ppocrv5-mobile 1080 1920
ppocrv5-server 1080 1920
LIST
