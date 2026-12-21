#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# default user env (no OMP, default threads/allocator); auto_portable refs, portable vs kernels, 4 refs per locked process
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/userfirst
unset OMP_NUM_THREADS PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
refs=$(.venv/bin/python -c "import json;print(' '.join(json.load(open('src/fastforks/_core/auto_portable.json'))['portable']))")
set -- $refs
while [ $# -gt 0 ]; do
  chunk="$1 $2 $3 $4"; shift 4 2>/dev/null || shift $#
  for mode in portable kernels; do
    echo "== $mode $chunk" >> $R/modes_err.log
    $G timeout 280 .venv/bin/python $R/modes.py $mode $chunk >> $R/modes.jsonl 2>> $R/modes_err.log
  done
done
