#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_detcl0; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/det_cl
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/ab.log
for r in "rf-detr-seg-xl-coco 800 1344" "rf-detr-seg-n-coco 800 1344" "rf-detr-n-coco 800 1344" "rf-detr-l-coco 800 1344"; do
  echo "# $r" >> $W/ab.log
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/ab.py $r --out $W/ab.jsonl < /dev/null >> $W/ab.log 2>&1
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detcl0
