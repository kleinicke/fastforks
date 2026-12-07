#!/bin/bash
# ben2 glue scan after LOG 205: profile with swin_attn on + SDPA census. One capped unit; GPU via gpulock-low.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qbg0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ben2_glue
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof0.log
for r in ben2 birefnet inspyrenet; do
  EXTRA=swin_attn $L .venv/bin/python $W/prof_x.py $r kernels 1080 1920 30 < /dev/null 2>&1 | grep -v "^USDT\|Warn\|warn" | cut -c1-200 >> $W/prof0.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qbg0
echo done >> $W/prof0.log
