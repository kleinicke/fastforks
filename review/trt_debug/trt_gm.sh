#!/bin/bash
# trt_gm.sh REF H W "variant list": build one ONNX (cached in TMPDIR) with several TRT builder-config variants via trt_try.py under gpulock-low; summary in $TMPDIR/variants.log.
ref=$1; H=$2; W=$3; shift 3
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/trtb PYTHONPATH=$HOME/.cache/ff_r5_tmp/trtpath LD_LIBRARY_PATH=$HOME/.cache/ff_r5_tmp/trtpath/tensorrt_libs
for v in "$@"; do
 # v = "opt ws extra..." e.g. "3 0 aux=0"
 /home/florian/projects/shared/bin/gpulock-low timeout 900 .venv/bin/python tools/trt_debug/trt_try.py $ref $H $W "v_${v// /_}" $v 2>&1 | grep -E "plan|ERR" | cut -c1-300 | sed "s/^/$ref $v: /" >> $TMPDIR/variants.log
done
