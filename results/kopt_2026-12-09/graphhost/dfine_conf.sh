#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# dfine-s reserved on the proposal branch, default threads: native allocator without conf vs expandable_segments (x2)
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/graphhost
unset OMP_NUM_THREADS PYTHONPATH
for c in backend:native expandable_segments:True backend:native expandable_segments:True; do
  echo "== $c" >> $R/dfine_conf.txt
  PYTORCH_CUDA_ALLOC_CONF=$c .venv/bin/python tools/speed_check.py run --out $R/dfine_conf_${c%%:*}.jsonl --prefix "$G timeout 400" --modes kernels --only dfine-s-coco > /dev/null 2>&1
  .venv/bin/python tools/speed_check.py check $R/dfine_conf_${c%%:*}.jsonl >> $R/dfine_conf.txt 2>&1
done
