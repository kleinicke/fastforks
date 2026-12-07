#!/bin/bash
# Rescan of uncliamed TRT gaps (docs rows): current kernels time + top kernels, default libs.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gap9q0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap9
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof0.log
for x in "rtmw-l-384 1080 1920" "coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k 384 384" "anycalib-pinhole 1080 1920" "triposr 512 512" "insid3-vitl16 1024 1024" "mask-rcnn-r50-fpn-3x-coco 800 1344"; do
  set -- $x
  echo "### $1 $2x$3" >> $W/prof0.log
  $L .venv/bin/python $W/prof_seg.py $1 kernels $2 $3 30 < /dev/null 2>&1 | grep -v -i warn | cut -c1-260 >> $W/prof0.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap9q0
