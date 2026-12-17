#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_lscan4; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/layout_scan
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader) copy_ops.py" >> $W/copy_ops.log
for r in "waft-a1 1080 1920" "film 1080 1920" "cfnet-sceneflow 994 1482" "inspyrenet 1080 1920" "locotrack-b 480 854" "ben2 1080 1920" "moge-2-vitl-normal 994 1482" "birefnet 1080 1920"; do
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/copy_ops.py $r < /dev/null 2>&1 | grep -v "WARN\|USDT" | head -22 >> $W/copy_ops.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_lscan4
