#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_detgap1; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/det_gap
for r in "rf-detr-seg-xl-coco 800 1344" "rf-detr-seg-2xl-coco 800 1344" "rf-detr-seg-2xl-coco 1080 1920"; do
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/pin.py $r --out $W/pins.jsonl < /dev/null >> $W/pin.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detgap1
