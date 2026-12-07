#!/bin/bash
# Swin vit_gemm / swin_attn: whole-call A/B (card, +vit_gemm, +vit_gemm+swin_attn), oneformer + mask2former
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmgemm2; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_gemm
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for ref in oneformer-swinl-ade20k mask2former-swinl-ade20k; do
  for hw in "1080 1920" "480 640"; do
    for e in "" vit_gemm vit_gemm,swin_attn; do
      EXTRA=$e $L .venv/bin/python $W/ab.py $hw $ref < /dev/null 2>&1 | grep "^{\|Error\|Errno" | cut -c1-500 >> $W/ab.log
    done
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmgemm2
