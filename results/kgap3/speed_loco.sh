#!/bin/bash
# usage: speed_loco.sh OUT [modes]  -- locotrack-s/-b (lib side) via speed_check, each worker under gpulock-low
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
OUT=$(realpath -m "$1")
$P tools/speed_check.py run --out "$OUT" --only ${REFS:-locotrack-s locotrack-b} --modes ${2:-kernels} --sides lib --force \
  --prefix "/home/florian/projects/shared/bin/gpulock-low" --timeout 900
