#!/bin/bash
# geocalib-pinhole kernels A/B (module_conv vs module_conv_fused_bias with the multiple-of-8 rule) on the host runtime
# of the shipped graph profiles (native allocator, OMP 4, 1 torch thread: results/kgap2/graphenv), so the CUDA graph is admitted
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv
M=src/fastforks/calibration/models/geocalib/model.py
O=results/kopt_2026-12-09/geocalib
trap 'sed -i "s/override(m, cudnn_hacc.module_conv)/override(m, cudnn_hacc.module_conv_fused_bias)/" $M' EXIT
for r in 1 2; do
  .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only geocalib-pinhole --out $O/ab_fused_r$r.jsonl
  sed -i "s/override(m, cudnn_hacc.module_conv_fused_bias)/override(m, cudnn_hacc.module_conv)/" $M
  .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only geocalib-pinhole --out $O/ab_plain_r$r.jsonl
  sed -i "s/override(m, cudnn_hacc.module_conv)/override(m, cudnn_hacc.module_conv_fused_bias)/" $M
done
