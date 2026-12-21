#!/bin/bash
# Mask2Former decoder masked cross-attention through SDPA: goldens (kernels) + whole-call A/B
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_m2fdec0; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/m2f_dec
for c in 1 0; do
  echo "## goldens FF_M2F_SDPA=$c $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  FF_M2F_SDPA=$c $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and mask2former" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for hw in "1080 1920" "480 640"; do
  for c in 0 1 0 1; do
    FF_M2F_SDPA=$c $L .venv/bin/python $W/ab.py $hw mask2former-swinl-ade20k < /dev/null 2>&1 | grep "^{\|Error" | cut -c1-400 >> $W/ab.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_m2fdec0
