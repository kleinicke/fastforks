#!/bin/bash
# SAM / SAM-HQ / vitmatte goldens in small chunks (one lock each), then the card-kernels policy test on every task.
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_samrp3
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T; export TMPDIR=$T
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/sam_rp
set +e
echo "## goldens chunks $(git rev-parse --short=9 HEAD)+sam_rp $(date '+%F %T')" >> $W/golden3.log
for k in sam-vit-b sam-vit-l sam-vit-h sam-hq-vit-b sam-hq-vit-l sam-hq-vit-h; do
  echo "# $k" >> $W/golden3.log
  PYTHONPATH=$G:$PWD/src $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and $k" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|deselected\|Error\|assert" >> $W/golden3.log
done
echo "rm $T"; rm -rf "$T"
