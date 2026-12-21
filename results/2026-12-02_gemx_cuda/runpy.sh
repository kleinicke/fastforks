#!/usr/bin/env bash
W=/home/florian/projects/experiments/017-fastforks-lib/wt-gemx-cuda
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_gemx; mkdir -p $TMPDIR
exec /home/florian/projects/shared/bin/gpulock-low systemd-run --user --wait --pipe -p MemoryMax=20G -p WorkingDirectory=$W \
  --setenv=PYTHONPATH=$W/src --setenv=FASTFORKS_WEIGHTS_PATH=/home/florian/projects/data/pose/gemx --setenv=TMPDIR=$TMPDIR --setenv=FASTFORKS_GOLDEN_PATH=$W/../golden \
  $W/../wt-v031-clean/.venv/bin/python "$@"
