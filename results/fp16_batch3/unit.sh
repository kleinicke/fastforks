#!/bin/bash
# usage: unit.sh <unit> <seconds> <python script> [args...]   GPU job in a capped unit under gpulock-low (< 3 min per lock)
# HF_TOKEN is passed only if HFENV=1 (EnvironmentFile ~/.config/fastforks/hf.env; never printed).
U=${1:?}; S=${2:?}; shift 2
R=/home/florian/projects/experiments/017-fastforks-lib; W=$R/wt-fp16c; T=/home/florian/.cache/ff_r5_tmp/tmp_$U
mkdir -p "${T:?}/tmp"
EF=(); [ "$HFENV" = 1 ] && EF=(-p EnvironmentFile=/home/florian/.config/fastforks/hf.env)
$R/review/cpuslot --gpu systemd-run --user --unit=$U --collect --wait --quiet --pipe -p MemoryMax=16G \
  -p RuntimeMaxSec=$((S+30)) "${EF[@]}" --working-directory=$W -E PYTHONPATH=$W/src -E TMPDIR=$T/tmp \
  -E FASTFORKS_WEIGHTS_PATH="$(cat /home/florian/.cache/ff_r5_tmp/wp)" -E FASTFORKS_GOLDEN_PATH=$R/golden \
  -E HOME=$HOME -E PATH=$PATH \
  /home/florian/projects/shared/bin/gpulock-low timeout $S $R/fastforks/.venv/bin/python "$@"
rc=$?; rm -rf "${T:?}/tmp"; exit $rc
