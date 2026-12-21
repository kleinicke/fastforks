#!/bin/bash
# aligned class probabilities: whole-call A/B (oneformer + mask_up, mask2former, eomt) then goldens
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmcls1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_cls
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for hw in "1080 1920" "480 640"; do
  for ref in oneformer-swinl-ade20k mask2former-swinl-ade20k eomt-l-dinov3-ade20k; do
    ex=""; [ $ref = oneformer-swinl-ade20k ] && ex=mask_up
    for c in 0 1 0 1; do
      FF_ALIGN=$c EXTRA=$ex $L .venv/bin/python $W/ab.py $hw $ref < /dev/null 2>&1 | grep "^{\|Error" | cut -c1-400 >> $W/ab.log
    done
  done
done
for s in "" mask_up; do
  echo "## goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and (oneformer or mask2former or eomt)" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmcls1
