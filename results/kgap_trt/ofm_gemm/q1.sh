#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ofmgemm1; mkdir -p $TMPDIR
W=results/kgap_trt/ofm_gemm
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/mb0.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb0.py < /dev/null >> $W/mb0.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_ofmgemm1
