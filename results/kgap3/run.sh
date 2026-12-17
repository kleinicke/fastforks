#!/bin/bash
# usage: [RAW=1] [KP=dir] run.sh <unit> <gpu|cpu> <args...>  -- capped unit (16G), this worktree's src first on PYTHONPATH.
# gpu: the whole unit runs under gpulock-low (keep it short). cpu: no lock (speed_check takes its own per-worker lock via --prefix).
unit=$1; kind=$2; shift 2
WT=/home/florian/projects/experiments/017-fastforks-lib/wt-kgap3
PY=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_kgap3
mkdir -p "$TMPDIR"
CMD=$PY; [ -n "${RAW:-}" ] && CMD=/bin/bash
lock=""; [ "$kind" = gpu ] && lock=/home/florian/projects/shared/bin/gpulock-low
KPENV=(); [ -n "${KP:-}" ] && KPENV=(--setenv=FASTFORKS_KERNEL_PATH=$KP)
cd $WT && exec $lock systemd-run --user --wait --collect --quiet --unit="$unit" -p MemoryMax=16G \
  --setenv=PYTHONPATH=$WT/src --setenv=TMPDIR=$TMPDIR --setenv=COMMIT=${COMMIT:-} "${KPENV[@]}" \
  --setenv=FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden \
  --setenv=PATH=$(dirname $PY):/home/florian/projects/shared/bin:/usr/bin:/bin \
  --working-directory=$WT -p StandardOutput=file:$TMPDIR/$unit.out -p StandardError=file:$TMPDIR/$unit.err \
  $CMD "$@"
