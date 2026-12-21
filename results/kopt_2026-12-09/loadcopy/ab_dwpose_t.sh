#!/bin/bash
# dwpose-t kernels peak reserved: new (in place) x2, old (deepcopy) x2, same speed_check protocol
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/loadcopy
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native
G="/home/florian/projects/shared/bin/gpulock timeout 300"
rm -f $R/ab_dwpose_t_*.jsonl
for i in 1 2; do .venv/bin/python tools/speed_check.py run --out $R/ab_dwpose_t_new.jsonl --modes kernels --only dwpose-t rtmpose-t --force --prefix "$G"; done
git checkout -- src/fastforks/pose
trap "git apply $R/pose_inplace.patch" EXIT
for i in 1 2; do .venv/bin/python tools/speed_check.py run --out $R/ab_dwpose_t_old.jsonl --modes kernels --only dwpose-t rtmpose-t --force --prefix "$G"; done
