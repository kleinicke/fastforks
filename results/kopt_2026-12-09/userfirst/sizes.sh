#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# auto_portable refs re-measured with the library bench path (tools/bench_sizes.py), default user env, 480x640 + 1080x1920
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/userfirst
unset OMP_NUM_THREADS PYTHONPATH PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
refs=$(.venv/bin/python -c "import json;print(' '.join(json.load(open('src/fastforks/_core/auto_portable.json'))['portable']))")
for i in $(seq 200); do
  $G timeout 280 .venv/bin/python tools/bench_sizes.py run --out $R/sizes.jsonl --sizes 640x480 1920x1080 --fresh mode \
    --budget 90 --commit 8645839ae $refs >> $R/sizes_err.log 2>&1
  rc=$?; [ $rc -ne 3 ] && [ $rc -ne 124 ] && break
done
echo "rc=$rc i=$i" >> $R/sizes_err.log
