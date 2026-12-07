#!/bin/bash
# usage: [CLASS=light|gpu|suite MEM=8G HFENV=1] unit_cpu.sh <unit> <seconds> <python script> [args...]   CPU-only job (prepare, staging, upload) in a capped unit
# HF_TOKEN is passed only if HFENV=1 (EnvironmentFile ~/.config/fastforks/hf.env; never printed).
U=${1:?}; S=${2:?}; shift 2
R=/home/florian/projects/experiments/017-fastforks-lib; W=$R/wt-fp16c; T=/home/florian/.cache/ff_r5_tmp/tmp_$U
mkdir -p "${T:?}/tmp"
EF=(); [ "$HFENV" = 1 ] && EF=(-p EnvironmentFile=/home/florian/.config/fastforks/hf.env)
$R/review/cpuslot --${CLASS:-light} systemd-run --user --unit=$U --collect --wait --quiet --pipe -p MemoryMax=${MEM:-8G} \
  -p RuntimeMaxSec=$((S+30)) "${EF[@]}" --working-directory=$W -E PYTHONPATH=$W/src -E TMPDIR=$T/tmp \
  -E FASTFORKS_WEIGHTS_PATH="$(cat /home/florian/.cache/ff_r5_tmp/wp)" -E FASTFORKS_GOLDEN_PATH=$R/golden \
  -E HOME=$HOME -E PATH=$PATH \
  timeout $S $R/fastforks/.venv/bin/python "$@"
rc=$?; rm -rf "${T:?}/tmp"; exit $rc
