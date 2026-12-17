#!/bin/bash
# Build the soma_fit cubins (local only; never uploaded by agents). Run in a capped unit.
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_soma_build; mkdir -p "$TMPDIR"
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
rc=0
.venv/bin/python tools/build_kernels.py soma_fit --cuda-home $CH --jobs 4 > results/kgap_trt/soma_fit/build.log 2>&1 || rc=$?
echo "rc=$rc" >> results/kgap_trt/soma_fit/build.log
rm -rf "$HOME/.cache/ff_r5_tmp/tmp_soma_build"
