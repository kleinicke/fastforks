#!/bin/bash
set -eu -o pipefail
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_detcl8
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo bad; exit 1;; esac
mkdir -p $T/base $T/out
export TMPDIR=$T
git archive HEAD src | tar -x -C $T/base
export OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/det_cl
G=$PWD/results/kgap2/graphenv
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
echo "## ab2 $(git rev-parse --short=9 HEAD)+det_cl (C2f.cv1 NCHW) $(date '+%F %T')" >> $W/ab2.log
for r in "rf-detr-m-coco 800 1344" "rf-detr-seg-m-coco 800 1344" "rf-detr-seg-xl-coco 800 1344" "rf-detr-seg-n-coco 800 1344" "rf-detr-n-coco 800 1344" "rf-detr-l-coco 800 1344" "rf-detr-keypoint-preview 1080 1920"; do
  for mode in kernels portable; do
    for tag in base new base2 new2; do
      case $tag in base) S=$T/base/src; t=base;; base2) S=$T/base/src; t=cmp;; *) S=$PWD/src; t=$tag;; esac
      PYTHONPATH=$G:$S $L .venv/bin/python $W/ab2.py $r $mode $t $T/out < /dev/null 2>&1 | grep -v WARNING >> $W/ab2.log || echo "FAIL $r $mode $tag" >> $W/ab2.log
    done
  done
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detcl8
