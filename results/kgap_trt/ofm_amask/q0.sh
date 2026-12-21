#!/bin/bash
# decoder attention masks from resized features: whole-call A/B (before/new x card/+swin_attn), goldens, rules
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmamask; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_amask
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for ref in oneformer-swinl-ade20k mask2former-swinl-ade20k; do
  for hw in "1080 1920" "480 640"; do
    for e in "" swin_attn; do
      for b in 1 0; do
        BEFORE=$b EXTRA=$e $L .venv/bin/python $W/ab.py $hw $ref < /dev/null 2>&1 | grep "^{\|Error\|Errno" | cut -c1-600 >> $W/ab.log
      done
    done
  done
done
for s in "" swin_attn; do
  echo "## goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and (oneformer or mask2former)" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
echo "## rules $(date "+%F %T")" >> $W/tests.log
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_policy.py tests/test_contract.py tests/test_docs.py tests/test_testuser_fixes*.py tests/test_review*.py -p no:cacheprovider -q -x >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmamask
