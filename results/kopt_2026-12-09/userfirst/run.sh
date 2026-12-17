#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# default user env: no OMP, default threads, default allocator; one process per ref under gpulock
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/userfirst
unset OMP_NUM_THREADS PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
while read ref a b; do
  [ -z "$ref" ] && continue
  echo "== $ref" >> $R/err.log
  $G timeout 280 .venv/bin/python $R/probe.py $ref $a $b >> $R/rows.jsonl 2>> $R/err.log
done < $R/refs.txt
