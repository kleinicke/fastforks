#!/bin/bash
# usage: review/comfyui_validate.sh [--only TEXT]   Run tools/comfyui_validate.py's pending cases in chunks until none is left.
# Each chunk: cpuslot --gpu (RAM budget), gpulock (one GPU job), its own systemd unit with MemoryMax=14G and a hard
# 290 s limit (the harness stops starting cases after 150 s; a killed case is retried once, then recorded as crashed).
# Offline: only weights already on this machine (normal fastforks cache, ff_r5_tmp cache, data/ff-weights, gated).
W=$(cd "$(dirname "$0")/.." && pwd)
R=/home/florian/projects/experiments/017-fastforks-lib
PY=$R/fastforks/.venv/bin/python
EXTRA=/home/florian/.cache/ff_r5_tmp/comfyval/extra  # nibabel / pycolmap / pydicom (not in the shared venv)
for i in $(seq 1 ${COMFYVAL_CHUNKS:-200}); do
  $R/review/cpuslot --gpu /home/florian/projects/shared/bin/gpulock systemd-run --user --wait --quiet --pipe \
    --unit=comfyval-$$-$i -p MemoryMax=14G -p RuntimeMaxSec=290 --working-directory=$W \
    -E PYTHONPATH=$W/src:$EXTRA -E FASTFORKS_OFFLINE=1 \
    -E FASTFORKS_WEIGHTS_PATH=/home/florian/projects/data/ff-weights:/home/florian/projects/data/gated_models \
    -E COMFYVAL_DATE=${COMFYVAL_DATE:-2026-11-27} -E COMFYVAL_WORK=${COMFYVAL_WORK:-/home/florian/.cache/ff_r5_tmp/comfyval} -E FASTFORKS_READ_CACHES=/home/florian/.cache/ff_r5_tmp/cache -E HOME=$HOME -E PATH=$PATH \
    $PY tools/comfyui_validate.py run --budget 150 "$@"
  rc=$?
  [ $rc = 3 ] && break
done
COMFYVAL_WORK=${COMFYVAL_WORK:-/home/florian/.cache/ff_r5_tmp/comfyval} COMFYVAL_DATE=${COMFYVAL_DATE:-2026-11-27} $PY $W/tools/comfyui_validate.py report
