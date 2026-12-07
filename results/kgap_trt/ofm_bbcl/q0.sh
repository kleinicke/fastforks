#!/bin/bash
# copy-free SwinBackbone forward (bb): whole-call A/B kernels (card, +swin_attn) and portable, goldens
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmbbcl; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_bbcl
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for ref in oneformer-swinl-ade20k mask2former-swinl-ade20k; do
  for hw in "1080 1920" "480 640"; do
    for e in "" swin_attn portable; do
      for b in bb ""; do
        md=kernels; x=$e; if [ "$e" = portable ]; then md=portable; x=""; fi
        MODE=$md BEFORE=$b EXTRA=$x $L .venv/bin/python $W/ab.py $hw $ref < /dev/null 2>&1 | grep "^{\|Error\|Errno" | cut -c1-600 >> $W/ab.log
      done
    done
  done
done
for s in "" swin_attn; do
  echo "## goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and (oneformer or mask2former)" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
echo "## cpu portable goldens $(date "+%F %T")" >> $W/tests.log
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_golden.py -k "test_cpu_portable and (oneformer or mask2former)" --slow -p no:cacheprovider -v >> $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmbbcl
