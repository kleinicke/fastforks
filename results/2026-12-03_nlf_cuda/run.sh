#!/usr/bin/env bash
# usage: run.sh [--cpu] SCRIPT [args]  -- one capped, GPU-locked process (CPU: cpuslot, no GPU lock)
W=/home/florian/projects/experiments/017-fastforks-lib/wt-nlf-cuda
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_nlf; mkdir -p $TMPDIR
PY=$W/../wt-v031-clean/.venv/bin/python
[ "$1" = --trt ] && { PY=$W/../fastforks/.venv/bin/python; shift; }
export CUDA_LAUNCH_BLOCKING=${CLB:-0}
exec /home/florian/projects/shared/bin/gpulock-low systemd-run --user --wait --pipe -p MemoryMax=20G -p WorkingDirectory=$W \
  --setenv=PYTHONPATH=$W/src --setenv=FASTFORKS_WEIGHTS_PATH=/home/florian/projects/data/pose/nlf --setenv=FASTFORKS_NONCOMMERCIAL=1 \
  --setenv=TMPDIR=$TMPDIR --setenv=FASTFORKS_OFFLINE=1 --setenv=FF_NLF_REPO=/home/florian/projects/experiments/017-fastforks-lib/repos/NLF --setenv=CUDA_LAUNCH_BLOCKING=${CLB:-0} $PY "$@"
