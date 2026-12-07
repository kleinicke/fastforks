#!/bin/bash
# goldens SEGON=mask_up + whole-call A/B (before / after, 1080x1920 and 480x640)
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_kgap2ofm4; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_post
echo "## goldens SEGON=mask_up $(date '+%F %T')" >> $W/tests.log
SEGON=mask_up $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and oneformer" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
echo "## A/B $(git rev-parse --short=9 HEAD) + mask_up $(date '+%F %T')" >> $W/ab.log
for hw in "1080 1920" "480 640"; do
  for e in "" mask_up "" mask_up; do
    EXTRA=$e $L .venv/bin/python $W/ab.py $hw oneformer-swinl-ade20k < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab.log
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_kgap2ofm4
