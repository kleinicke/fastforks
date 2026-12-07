#!/bin/bash
# usage: verify_unit.sh <unit> ref...   GPU golden check of converted batch-1 files (capped unit, gpulock-low, < 3 min)
U=$1; shift
R=/home/florian/projects/experiments/017-fastforks-lib; W=$R/wt-hf-weights; T=/home/florian/.cache/ff_r5_tmp/tmp_hfw
exec $R/review/cpuslot --gpu systemd-run --user --unit=$U --collect --wait --quiet --pipe -p MemoryMax=16G \
  -p RuntimeMaxSec=200 --working-directory=$W -E PYTHONPATH=$W/src -E TMPDIR=$T/tmp \
  -E FASTFORKS_WEIGHTS_PATH="$(cat /home/florian/.cache/ff_r5_tmp/wp)" -E FASTFORKS_GOLDEN_PATH=$R/golden \
  -E FASTFORKS_CACHE=/home/florian/.cache/ff_r5_tmp/cache -E HOME=$HOME -E PATH=$PATH \
  /home/florian/projects/shared/bin/gpulock-low timeout 170 $R/fastforks/.venv/bin/python $W/results/weights_16bit_survey/verify_batch1.py $T/out "$@"
