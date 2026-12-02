#!/bin/bash
# usage: speed_loco.sh OUT [base]  -- portable + kernels of locotrack-s/-b (lib side), each worker under gpulock-low
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
OUT=$(realpath -m "$1")
if [ "${2:-}" = base ]; then cd /home/florian/projects/experiments/017-fastforks-lib/wt-kgap2-base; export PYTHONPATH=$PWD/src; unset FASTFORKS_KERNEL_PATH; fi
$P tools/speed_check.py run --out "$OUT" --only locotrack-s locotrack-b --modes portable kernels --sides lib --force \
  --prefix "/home/florian/projects/shared/bin/gpulock-low" --timeout 900
