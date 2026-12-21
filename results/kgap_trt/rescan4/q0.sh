#!/bin/bash
# LOG 207 target scan: top kernels of the remaining relative kernels-vs-TRT gaps. One capped unit; GPU via gpulock-low.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qr40; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rescan4
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof0.log
for a in "wd-convnext-tagger-v3 448 448" "yolox-x 800 1344" "vitpose-base 1080 1920" "detr-r101-coco 800 1344" "hrnet-w32-384 1080 1920"; do
  set -- $a
  echo "### $1 $2x$3" >> $W/prof0.log
  $L .venv/bin/python results/kgap_trt/rescan/prof.py $1 kernels $2 $3 22 < /dev/null 2>&1 | grep -v "^USDT\|Warn\|warn" | cut -c1-200 >> $W/prof0.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qr40
echo done >> $W/prof0.log
