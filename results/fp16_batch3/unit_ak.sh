#!/bin/bash
# usage: [CLASS=gpu|suite MEM=16G] unit_ak.sh <unit> <seconds> tools/fp16_autokeep.py args...
# The parent converts on the CPU in a capped unit; each model load runs in a child under gpulock-low (FF_GPULOCK): the GPU is held per load only.
U=${1:?}; S=${2:?}; shift 2
R=/home/florian/projects/experiments/017-fastforks-lib; W=$R/wt-fp16c; T=/home/florian/.cache/ff_r5_tmp/tmp_$U
mkdir -p "${T:?}/tmp"
$R/review/cpuslot --${CLASS:-gpu} systemd-run --user --unit=$U --collect --wait --quiet --pipe -p MemoryMax=${MEM:-16G} \
  -p RuntimeMaxSec=$((S+30)) --working-directory=$W -E PYTHONPATH=$W/src -E TMPDIR=$T/tmp \
  -E FASTFORKS_WEIGHTS_PATH="$(cat /home/florian/.cache/ff_r5_tmp/wp)" -E FASTFORKS_GOLDEN_PATH=$R/golden \
  -E FF_GPULOCK=/home/florian/projects/shared/bin/gpulock-low -E HOME=$HOME -E PATH=$PATH \
  timeout $S $R/fastforks/.venv/bin/python "$@"
rc=$?; rm -rf "${T:?}/tmp"; exit $rc
