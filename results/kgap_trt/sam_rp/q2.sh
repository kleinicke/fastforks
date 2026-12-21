#!/bin/bash
# SAM / SAM-HQ / vitmatte goldens in small chunks (one lock each), then the card-kernels policy test on every task.
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_samrp2
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T; export TMPDIR=$T
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/sam_rp
set +e
echo "## goldens chunks $(git rev-parse --short=9 HEAD)+sam_rp $(date '+%F %T')" >> $W/golden2.log
for k in "sam-vit-b@" "sam-vit-l@" "sam-vit-h@" "sam-hq-vit-b@" "sam-hq-vit-l@" "sam-hq-vit-h@" "vitmatte"; do
  echo "# $k" >> $W/golden2.log
  PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and $k" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|deselected\|Error\|assert" >> $W/golden2.log
done
echo "## policy all tasks $(date '+%F %T')" >> $W/cpu2.log
CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD/src .venv/bin/python -m pytest tests/test_policy.py -k "card_kernels_match_imports or card_uses" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed\|Error\|assert" >> $W/cpu2.log
echo "rm $T"; rm -rf "$T"
