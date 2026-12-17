#!/bin/bash
# usage: env.sh UNIT script.py args...  (capped unit + gpulock-low, timeout 170 s)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
U=$1; shift
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_$U; mkdir -p $TMPDIR
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:${SRC:-$PWD/src}${XPP:+:$XPP}
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
systemd-run --user --wait --pipe --quiet -p MemoryMax=20G --unit=ff-$U-$$ --working-directory=$PWD \
  -E TMPDIR -E FASTFORKS_DATA -E PYTORCH_CUDA_ALLOC_CONF -E OMP_NUM_THREADS -E FASTFORKS_KERNEL_PATH -E PYTHONPATH $(for v in $XENV; do printf -- '-E %s ' $v; done) \
  /home/florian/projects/shared/bin/gpulock-low timeout ${TMO:-170} .venv/bin/python "$@" < /dev/null 2>&1 | grep -v USDT
rm -rf $TMPDIR
