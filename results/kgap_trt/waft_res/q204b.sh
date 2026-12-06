#!/bin/bash
# LOG 204 step b: whole-call A/B, card libs / + halo_conv without (NOPRE=1) and with the IN + SiLU prologue; bits check.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q204b; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/waft_res
echo "## $(git rev-parse --short=9 HEAD) + uncommitted halo_conv@acd4e07328f4 IN+SiLU prologue $(date '+%F %T')" >> $W/ab.log
for cfg in "waft-stereo-s 994 1482" "waft-stereo-s 1080 1920" "waft-stereo-b 994 1482"; do
  set -- $cfg
  EXTRA= $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | tail -1 >> $W/ab.log
  NOPRE=1 EXTRA=halo_conv $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | tail -1 >> $W/ab.log
  EXTRA=halo_conv $L .venv/bin/python $W/ab.py $2 $3 $1 < /dev/null 2>&1 | tail -1 >> $W/ab.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q204b
echo done >> $W/ab.log
