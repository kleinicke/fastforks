#!/bin/bash
# usage: [RAW=1] run.sh <unit> <gpu|cpu> <args...>  -- capped unit (16G), this worktree's src first on PYTHONPATH.
# gpu: the whole unit runs under gpulock-low. RAW=1 runs the args with bash instead of the venv python.
unit=$1; kind=$2; shift 2
WT=${WT:-/home/florian/projects/experiments/017-fastforks-lib/wt-xfeat-kspeed}
PY=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_xfk
mkdir -p "$TMPDIR"
CMD=$PY; [ -n "${RAW:-}" ] && CMD=/bin/bash
lock=""; [ "$kind" = gpu ] && lock=/home/florian/projects/shared/bin/gpulock-low
cd $WT && exec $lock systemd-run --user --wait --collect --quiet --unit="$unit" -p MemoryMax=16G \
  --setenv=PYTHONPATH=$WT/src --setenv=TMPDIR=$TMPDIR --setenv=COMMIT=${COMMIT:-} --setenv=FASTFORKS_KERNEL_PATH=${FASTFORKS_KERNEL_PATH:-$WT/build/kernels} \
  --setenv=FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden \
  --working-directory=$WT -p StandardOutput=file:$TMPDIR/$unit.out -p StandardError=file:$TMPDIR/$unit.err \
  $CMD "$@"
