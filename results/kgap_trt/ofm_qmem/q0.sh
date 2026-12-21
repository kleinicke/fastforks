#!/bin/bash
# query-transformer memory fp16 (qmem) + pixel-decoder fc1 ReLU epilogue (relu): whole-call A/B, goldens
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmqmem; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_qmem
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for ref in oneformer-swinl-ade20k mask2former-swinl-ade20k; do
  for hw in "1080 1920" "480 640"; do
    for e in "" swin_attn; do
      for b in qmem,relu relu qmem ""; do
        BEFORE=$b EXTRA=$e $L .venv/bin/python $W/ab.py $hw $ref < /dev/null 2>&1 | grep "^{\|Error\|Errno" | cut -c1-600 >> $W/ab.log
      done
    done
  done
done
for s in "" swin_attn; do
  echo "## goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and (oneformer or mask2former)" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmqmem
