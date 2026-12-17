#!/bin/bash
# LOG 214: TUM video depth accuracy (110 frames x 3 sequences), kernels tier, frame_attn off / on.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_vda2q4; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vda2
echo "## $(git rev-parse --short=9 HEAD) + uncommitted frame_attn $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/tum.log
for seg in off frame_attn; do
  S=""; [ $seg = off ] || S=$seg
  echo "### SEGON=$seg" >> $W/tum.log
  SEGON=$S $L .venv/bin/python $W/eval_seg.py video-depth-anything-s video-depth-anything-metric-s --tiers kernels --frames 110 --out $W/tum_$seg < /dev/null 2>&1 | grep -v -i "warn\|USDT" | tail -12 >> $W/tum.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_vda2q4
