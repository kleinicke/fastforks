#!/bin/bash
# fused classify: whole-call A/B (before = card, rows = LOG 217 row blocks, after = fused), goldens, fuzz
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmfuse1; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/gap8
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/ofm_fuse
echo "## A/B $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/ab.log
for hw in "1080 1920" "480 640"; do
  for r in 1 2; do
    $L .venv/bin/python $W/ab.py $hw oneformer-swinl-ade20k < /dev/null 2>&1 | grep "^{\|Error" | cut -c1-400 >> $W/ab.log
    NOCLS=1 EXTRA=mask_up $L .venv/bin/python $W/ab.py $hw oneformer-swinl-ade20k < /dev/null 2>&1 | grep "^{\|Error" | cut -c1-400 >> $W/ab.log
    EXTRA=mask_up $L .venv/bin/python $W/ab.py $hw oneformer-swinl-ade20k < /dev/null 2>&1 | grep "^{\|Error" | cut -c1-400 >> $W/ab.log
  done
done
echo "## fuzz $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
FASTFORKS_FUZZ_SEEDS=6 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "mask_up or mask_cls" -m gpu -p no:cacheprovider -v >> $W/tests.log 2>&1
for s in "" mask_up; do
  echo "## goldens SEGON=$s $(git rev-parse --short=9 HEAD) + diff $(date '+%F %T')" >> $W/tests.log
  SEGON=$s $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and kernels and oneformer" -m gpu --slow -p segon -p no:cacheprovider -v -s >> $W/tests.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmfuse1
