#!/bin/bash
# trt_rows.sh OUT.jsonl TIMEOUT_S ref...: TensorRT speed rows (tensorrt-cu13 11.4 from ~/.cache/ff_r5_tmp/trtpath) via speed_check under gpulock-low.
out=$1; to=$2; shift 2
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export PYTHONPATH=$HOME/.cache/ff_r5_tmp/trtpath LD_LIBRARY_PATH=$HOME/.cache/ff_r5_tmp/trtpath/tensorrt_libs TMPDIR=$HOME/.cache/ff_r5_tmp/trtb
for r in "$@"; do
 .venv/bin/python tools/speed_check.py run --sides lib --modes tensorrt --only $r --force --timeout $to --prefix "/home/florian/projects/shared/bin/gpulock-low timeout $to" --out $out
done
