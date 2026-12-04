#!/bin/bash
# Build the gmflow_match cubins (local only; never uploaded by agents).
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gmm_build; mkdir -p $TMPDIR
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
.venv/bin/python tools/build_kernels.py gmflow_match --cuda-home $CH --cutlass /home/florian/.cache/cutlass-4.7.1 --jobs 4 > results/kgap_trt/gmflow_match/build.log 2>&1
echo "rc=$?" >> results/kgap_trt/gmflow_match/build.log
rm -rf $TMPDIR
