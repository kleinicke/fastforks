#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_detgap2; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
W=results/kgap_trt/det_gap
echo "## $(git rev-parse --short=9 HEAD)+pin $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/prof.log
for r in "rf-detr-seg-xl-coco 800 1344" "rf-detr-seg-2xl-coco 800 1344"; do
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/prof.py $r < /dev/null >> $W/prof.log 2>&1
done
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_linux_graph_defaults.py > $W/tests.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_detgap2
