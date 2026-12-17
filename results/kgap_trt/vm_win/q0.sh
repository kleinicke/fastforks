#!/bin/bash
set -eu
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
T=$HOME/.cache/ff_r5_tmp/tmp_vmwin0
case "$T" in /home/florian/.cache/ff_r5_tmp/tmp_*) ;; *) echo "bad T $T"; exit 1;; esac
mkdir -p $T; export TMPDIR=$T OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
echo "## ab $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader)" >> results/kgap_trt/vm_win/ab.log
set +e
for r in "vitmatte-b 1080 1920" "vitmatte-s 1080 1920"; do
PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python results/kgap_trt/vm_win/ab.py $r < /dev/null 2>&1 | grep "^{\|Error" >> results/kgap_trt/vm_win/ab.log
done
rm -rf "$T"
