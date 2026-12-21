#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_samrp1
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T/base $T/out; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/sam_rp
X=results/kgap_trt/layout_scan/xtree.py
set +e
echo "## xtree $(git rev-parse --short=9 HEAD)+sam_rp $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/ab2.log
for r in sam-vit-b sam-vit-l sam-hq-vit-b sam-hq-vit-l; do for tree in base new base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  PYTHONPATH=$G:$S $L .venv/bin/python $X $r 1024 1024 kernels $tree $T/out < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab2.log
done; done
for tree in base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  PYTHONPATH=$G:$S $L .venv/bin/python $X vitmatte-b 1080 1920 kernels $tree $T/out < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab2.log
done
for tree in base new; do
  S=$PWD/src; [ $tree = base ] && S=$T/base/src
  for i in $(seq 1 15); do
    PYTHONPATH=$G:$S $L .venv/bin/python tools/eval_coco.py run --task promptable_segmentation --models sam-vit-b,sam-vit-l --tiers kernels --every 25 --budget 160 --out $W/coco_$tree < /dev/null >> $W/coco_$tree.log 2>&1
    rc=$?; echo "rc $rc" >> $W/coco_$tree.log; [ $rc = 3 ] || break
  done
  PYTHONPATH=$S .venv/bin/python tools/eval_coco.py summarize --out $W/coco_$tree >> $W/coco_$tree.log 2>&1
done
echo "## goldens $(git rev-parse --short=9 HEAD)+sam_rp $(date '+%F %T')" >> $W/golden.log
PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and (sam-vit or sam-hq-vit or vitmatte)" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error\|assert" >> $W/golden.log
echo "## cpu tests $(date '+%F %T')" >> $W/cpu.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_policy.py -k "card_kernels_match_imports and (promptable or matting or detection)" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error\|assert" >> $W/cpu.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_docs.py tests/test_contract.py -p no:cacheprovider -q -x < /dev/null 2>&1 | tail -n 15 >> $W/cpu.log
echo "rm $T"; rm -rf "$T"
