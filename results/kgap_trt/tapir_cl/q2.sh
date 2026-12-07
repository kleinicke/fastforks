#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_tapcl2
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T/base; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/tapir_cl
set +e
echo "## goldens $(git rev-parse --short=9 HEAD)+tapir_cl $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/golden.log
PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and (tapir or bootstapir)" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error\|assert" >> $W/golden.log
echo "## cross-tree ab $(date '+%F %T')" >> $W/ab2.log
for r in tapir bootstapir; do for tree in base new base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  echo "# $r $tree" >> $W/ab2.log
  PYTHONPATH=$G:$S $L .venv/bin/python $W/ab.py $r 480 854 --out $W/ab2.jsonl base < /dev/null 2>&1 | grep "^{\|Error" | cut -c1-260 >> $W/ab2.log
done; done
echo "## cpu $(date '+%F %T')" >> $W/cpu.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_golden.py -k "test_cpu and (tapir or bootstapir)" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error" >> $W/cpu.log
echo "rm $T"; rm -rf "$T"
