#!/bin/bash
# DepthSplat / MVSplat kernels: UniMatch CNN instance norms on fastbb NHWC (shared.instance_norm.fuse_unimatch_encoder)
# vs shipped (NCHW instance_norm + layout copies). xtree base/new x2, DTU eval base/new, goldens, card policy.
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_unimin1
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T/base $T/out; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/unim_in
X=results/kgap_trt/layout_scan/xtree.py
set +e
echo "## xtree $(git rev-parse --short=9 HEAD)+unim_in $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab.log
for ref in depthsplat-small-re10k mvsplat-re10k; do
  for tree in base new base new; do
    S=$PWD/src; [ $tree = base ] && S=$T/base/src
    PYTHONPATH=$G:$S $L .venv/bin/python $X $ref 336 518 kernels $tree $T/out < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab.log
  done
done
for ref in depthsplat-small-re10k mvsplat-re10k; do
  for tree in base new; do
    S=$PWD/src; [ $tree = base ] && S=$T/base/src
    echo "## $ref $tree $(date '+%F %T')" >> $W/dtu.log
    PYTHONPATH=$G:$S $L .venv/bin/python tools/eval_multiview.py $ref kernels --reps 1 --out $W/dtu_${ref}_$tree.jsonl < /dev/null 2>&1 | grep "^{\|rror\|AbsRel\|delta" | tail -5 >> $W/dtu.log
  done
done
echo "## goldens $(git rev-parse --short=9 HEAD)+unim_in $(date '+%F %T')" >> $W/golden.log
for k in depthsplat mvsplat; do
  PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and $k" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error\|assert" >> $W/golden.log
done
echo "## cpu tests $(date '+%F %T')" >> $W/cpu.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_policy.py -k "multiview and (card_kernels or card_uses)" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error\|assert" >> $W/cpu.log
echo "rm $T"; rm -rf "$T"
