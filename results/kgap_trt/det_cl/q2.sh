#!/bin/bash
# det_cl: GPU goldens of the rf-detr families (detection + pose keypoint), then targeted CPU tests.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_detcl2; mkdir -p $TMPDIR
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/det_cl
echo "## goldens $(git rev-parse --short=9 HEAD) + uncommitted det_cl $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/golden.log
for k in "rf-detr-seg-2xl-coco or rf-detr-seg-xl-coco" "rf-detr-seg-l-coco or rf-detr-seg-m-coco" "rf-detr-seg-s-coco or rf-detr-seg-n-coco" \
         "rf-detr-l-coco or rf-detr-m-coco" "rf-detr-s-coco or rf-detr-n-coco" "rf-detr-keypoint"; do
  echo "# -k test_gpu and ($k)" >> $W/golden.log
  $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and ($k)" -m gpu --slow \
    -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep "PASS\|FAIL\|SKIP\|Error\|passed\|failed\|skipped\|assert" >> $W/golden.log
done
echo "## cpu tests $(date '+%F %T')" >> $W/cpu.log
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_detection_rfdetr.py tests/test_pose_rfdetr.py -p no:cacheprovider -v < /dev/null 2>&1 | tail -40 >> $W/cpu.log
CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest tests/test_golden.py -k "test_cpu and (rf-detr-n-coco or rf-detr-seg-n-coco or rf-detr-keypoint)" --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep "PASS\|FAIL\|SKIP\|passed\|failed\|Error" >> $W/cpu.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detcl2
