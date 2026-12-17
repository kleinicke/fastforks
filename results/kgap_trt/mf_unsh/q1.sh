#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_mfun1
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T/base $T/out; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/mf_unsh
X=results/kgap_trt/layout_scan/xtree.py
set +e
echo "## xtree $(git rev-parse --short=9 HEAD)+mf_unsh $(date '+%F %T')" >> $W/ab.log
for mode in kernels portable; do for tree in base new base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  PYTHONPATH=$G:$S $L .venv/bin/python $X megaflow 1080 1920 $mode $tree $T/out < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab.log
done; done
echo "## goldens + tests $(date '+%F %T')" >> $W/golden.log
PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and megaflow" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error\|assert" >> $W/golden.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_pixel_unshuffle.py tests/test_nchw.py tests/test_sdpa_mask.py -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error" >> $W/golden.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_golden.py -k "test_cpu and megaflow" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error\|assert" >> $W/golden.log
echo "rm $T"; rm -rf "$T"
