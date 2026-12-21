#!/bin/bash
# det_cl: the two golden failures on the base tree (HEAD, no det_cl change) vs the working tree.
set -eu -o pipefail
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_detcl3
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo bad; exit 1;; esac
mkdir -p $T/base; export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/det_cl
for S in $T/base/src $PWD/src; do
  echo "## tree $S $(date '+%F %T')" >> $W/golden.log
  PYTHONPATH=$G:$S $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and rf-detr-seg-m-coco and kernels" -m gpu --slow \
    -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|Error\|passed\|failed\|mean |diff|" >> $W/golden.log || true
  PYTHONPATH=$G:$S CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_golden.py -k "test_cpu and rf-detr-keypoint" --slow \
    -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|passed\|failed" >> $W/golden.log || true
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detcl3
