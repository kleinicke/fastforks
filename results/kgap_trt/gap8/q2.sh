#!/bin/bash
# HRNet profile with halo_conv (gated) at the bench input: where the fuse-layer adds / ReLUs go.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gap8q2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap8
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof2.log
for r in hrnet-w32-384 hrnet-w48-384; do
  echo "### $r 1080x1920 SEGON=halo_conv" >> $W/prof2.log
  SEGON=halo_conv $L .venv/bin/python $W/prof_seg.py $r kernels 1080 1920 40 < /dev/null 2>&1 | grep -v -i warn >> $W/prof2.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap8q2
