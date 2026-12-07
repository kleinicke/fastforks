#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_vmwin1
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T/base $T/out; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/vm_win
X=results/kgap_trt/layout_scan/xtree.py
set +e
echo "## xtree $(git rev-parse --short=9 HEAD)+vm_win $(date '+%F %T')" >> $W/ab2.log
for r in vitmatte-b vitmatte-s; do for tree in base new base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  PYTHONPATH=$G:$S $L .venv/bin/python $X $r 1080 1920 kernels $tree $T/out < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab2.log
done; done
for tree in base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  PYTHONPATH=$G:$S $L .venv/bin/python tools/eval_matting.py vitmatte-b vitmatte-s --tiers kernels --dataset aim500 --every 5 --out $W/eval_$tree < /dev/null > $W/eval_$tree.log 2>&1
done
echo "## goldens $(date '+%F %T')" >> $W/golden.log
PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and vitmatte" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error\|assert" >> $W/golden.log
echo "rm $T"; rm -rf "$T"
