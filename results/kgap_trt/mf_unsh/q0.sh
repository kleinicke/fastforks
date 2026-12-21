#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_mfun0
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T; export TMPDIR=$T OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
echo "## mb $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> results/kgap_trt/mf_unsh/mb.log
set +e
PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python results/kgap_trt/mf_unsh/mb.py < /dev/null 2>&1 | grep -v Warning | tail -12 >> results/kgap_trt/mf_unsh/mb.log
rm -rf "$T"
