#!/bin/bash
# gap8: top kernels of the remaining kernels-vs-TRT gaps (rtmw-x-384, yolox-x) at HEAD. One capped unit; GPU via gpulock-low.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gap8; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/gap8
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof0.log
for a in "rtmw-x-384 1080 1920" "yolox-x 800 1344"; do
  set -- $a
  echo "### $1 $2x$3" >> $W/prof0.log
  $L .venv/bin/python results/kgap_trt/rescan/prof.py $1 kernels $2 $3 30 < /dev/null 2>&1 | grep -v "^USDT\|Warn\|warn" | cut -c1-260 >> $W/prof0.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_gap8
echo done >> $W/prof0.log
