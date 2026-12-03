#!/usr/bin/env bash
# usage: run_sc.sh [--trt] ARGS -- driver.py in a capped unit; each worker takes gpulock-low itself (--prefix)
W=/home/florian/projects/experiments/017-fastforks-lib/wt-nlf-cuda
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_nlf; mkdir -p $TMPDIR
PY=$W/../wt-v031-clean/.venv/bin/python
[ "$1" = --trt ] && { PY=$W/../fastforks/.venv/bin/python; shift; }
exec systemd-run --user --wait --pipe -p MemoryMax=20G -p WorkingDirectory=$W \
  --setenv=PYTHONPATH=$W/src --setenv=FASTFORKS_WEIGHTS_PATH=/home/florian/projects/data/pose/nlf --setenv=FASTFORKS_NONCOMMERCIAL=1 \
  --setenv=TMPDIR=$TMPDIR --setenv=FASTFORKS_OFFLINE=1 $PY $W/results/2026-12-03_nlf_cuda/driver.py "$@" \
  --prefix /home/florian/projects/shared/bin/gpulock-low
