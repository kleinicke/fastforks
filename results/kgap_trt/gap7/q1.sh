#!/bin/bash
# gap7: top kernels of gap candidates (rescan/prof.py). One capped unit; each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qfl1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap7
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof1.log
for s in "ben2 kernels 1080 1920" "hrnet-w32-384 kernels 1080 1920" "recover-cx kernels 1080 1920" "vitpose-base kernels 1080 1920" "yolox-x kernels 800 1344" "wd-convnext-tagger-v3 kernels 448 448" "detr-r101-coco kernels 800 1344"; do $L .venv/bin/python results/kgap_trt/rescan/prof.py $s 30 < /dev/null 2>&1 | grep -v "^USDT\|Warn\|warn" >> $W/prof1.log; done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qfl1
echo done >> $W/prof1.log
