#!/bin/bash
# FASTFORKS_ARENA=1: (a) off, (b) on as shipped (it also turns off the measured Linux graph defaults), (c) on with the
# graph defaults kept (local patch of linux_graph_defaults.allows); kernels, speed_check protocol, 3 graph-pinned families
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/arena; F=src/fastforks/_core/linux_graph_defaults.py
. ~/.cache/ff_r5_tmp/wp_line.sh
export OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G="/home/florian/projects/shared/bin/gpulock timeout 300"
REFS="dwpose-t convnext_large.fb_in1k dfine-x-coco dinov2-vitl14"
rm -f $R/a_off.jsonl $R/b_on.jsonl $R/c_on_graphs.jsonl
cp $F $R/linux_graph_defaults.orig.py; trap "cp $R/linux_graph_defaults.orig.py $F" EXIT
for i in 1 2; do
  .venv/bin/python tools/speed_check.py run --out $R/a_off.jsonl --modes kernels --only $REFS --force --prefix "$G"
  FASTFORKS_ARENA=1 .venv/bin/python tools/speed_check.py run --out $R/b_on.jsonl --modes kernels --only $REFS --force --prefix "$G"
  sed -i '/or os.getenv("FASTFORKS_ARENA") == "1"/d' $F
  FASTFORKS_ARENA=1 .venv/bin/python tools/speed_check.py run --out $R/c_on_graphs.jsonl --modes kernels --only $REFS --force --prefix "$G"
  cp $R/linux_graph_defaults.orig.py $F
done
echo ARENA_DONE
