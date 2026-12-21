#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmupcl; mkdir -p $TMPDIR
W=results/kgap_trt/ofm_upcl
echo "## mb0 $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> $W/mb0.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb0.py 1080 1920 >> $W/mb0.log 2>&1
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb0.py 480 640 >> $W/mb0.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmupcl
