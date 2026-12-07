#!/bin/bash
# gap9: top kernels of the remaining gap candidates (gap8/prof_seg.py, SEGON = gated libs). One capped unit, gpulock-low.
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
while read seg s; do
  echo "### SEGON=$seg $s" >> $W/prof0.log
  SEGON=${seg#-} $L .venv/bin/python results/kgap_trt/gap8/prof_seg.py $s 30 < /dev/null 2>&1 | grep -v "^USDT\|Warn\|warn" >> $W/prof0.log
done <<'LIST'
pad_conv,dw_conv rtmw-l kernels 1080 1920
pad_conv,dw_conv rtmw-l-384 kernels 1080 1920
- anycalib-pinhole kernels 1080 1920
swin_attn oneformer-swinl-ade20k kernels 1080 1920
LIST
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap9q0
echo done >> $W/prof0.log
