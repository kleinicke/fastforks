#!/bin/bash
# cellpose-sam kernels: block attention on sam_attention.attend_rp (fp32 scores) vs shipped aug_prep + cuDNN.
# xtree base/new x2, DSB 2018 AP (tools/eval_cellpose.py --tiers kernels --every 5) base/new, goldens, card policy.
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_cprp1
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T/base $T/out; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/cp_rp
X=results/kgap_trt/layout_scan/xtree.py
set +e
echo "## xtree $(git rev-parse --short=9 HEAD)+cp_rp $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab2.log
for tree in base new base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  PYTHONPATH=$G:$S $L .venv/bin/python $X cellpose-sam 1024 1024 kernels $tree $T/out < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab2.log
done
for tree in base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  echo "## $tree $(date '+%F %T')" >> $W/dsb.log
  PYTHONPATH=$G:$S $L .venv/bin/python tools/eval_cellpose.py --tiers kernels --every 5 --out $W/dsb_$tree < /dev/null 2>&1 | grep "^{\|Error\|rror:" >> $W/dsb.log
done
echo "## goldens $(git rev-parse --short=9 HEAD)+cp_rp $(date '+%F %T')" >> $W/golden.log
PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and cellpose" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error\|assert" >> $W/golden.log
echo "## cpu tests $(date '+%F %T')" >> $W/cpu.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_policy.py -k "card_kernels_match_imports and detection" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error\|assert" >> $W/cpu.log
echo "rm $T"; rm -rf "$T"
