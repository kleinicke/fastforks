#!/bin/bash
# trt_try.sh UNIT REF H W TAG [opt] [ws_gib] [aux=N|tac=N|flag=NAME]: run trt_try.py (export + TensorRT 11.4 build with full log) in a 20G cgroup under gpulock-low.
u=$1; shift
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
exec systemd-run --user --unit=$u --working-directory=$PWD -p MemoryMax=20G -E TMPDIR=$HOME/.cache/ff_r5_tmp/trtb -E PYTHONPATH=$HOME/.cache/ff_r5_tmp/trtpath -E LD_LIBRARY_PATH=$HOME/.cache/ff_r5_tmp/trtpath/tensorrt_libs --collect \
  /home/florian/projects/shared/bin/gpulock-low .venv/bin/python tools/trt_debug/trt_try.py "$@"
