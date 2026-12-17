#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# usage: OUT=label; first-call probe (../userfirst/probe.py) of refs.txt, 2 processes per ref, default user env
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/firstcall
unset OMP_NUM_THREADS PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
for rep in 1 2; do while read ref a b; do
  [ -z "$ref" ] && continue
  $G timeout 280 .venv/bin/python $V/results/kopt_2026-12-09/userfirst/probe.py $ref $a $b >> $R/first_$OUT.jsonl 2>> $R/first_err.log
done < $R/refs.txt; done
