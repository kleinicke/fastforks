#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_cnx_b0
mkdir -p $TMPDIR
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
D=results/kgap_trt/cnx_dwln
.venv/bin/python tools/build_kernels.py dw_conv --cuda-home $CH --jobs 4 > $D/build.log 2>&1; echo "rc=$?" >> $D/build.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_cnx_b0
