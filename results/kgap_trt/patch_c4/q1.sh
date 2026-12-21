#!/bin/bash
# LOG 208 A/B: FastViT / vitpose patch conv via PatchConv4 vs HEAD (git archive). One capped unit; GPU via gpulock-low.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qpc1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/patch_c4
B=/home/florian/.cache/ff_r5_tmp/pc_before1
mkdir -p $B && git archive HEAD src | tar -x -C $B
echo "## $(git rev-parse --short=9 HEAD) + uncommitted PatchConv4 $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for a in "dinov2-vits14 224 224" "dinov2-vitb14 224 224" "megaloc 480 640" "boq-dinov2 480 640" "depth-anything-v2-s 994 1482" "moge-2-vits-normal 994 1482" "foundationstereo-vit-s 480 640" "vggt-1b 518 518" "vitpose-plus-small 1080 1920"; do
  set -- $a
  for lab in before after; do
    if [ $lab = before ]; then S=$B/src; else S=$PWD/src; fi
    LABEL=$lab PYTHONPATH=$G:$S $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | grep -v -i "warn" | cut -c1-700 >> $W/ab.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/pc_before1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qpc1
echo done >> $W/ab.log
