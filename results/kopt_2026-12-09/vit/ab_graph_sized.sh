#!/bin/bash
# classifier libnet Kernels: graph_sized() for small graph-admitted calls (new) vs not (old), kernels mode, on the host
# runtime of the shipped graph profiles (results/kgap2/graphenv) so the graphs are admitted; 2 rounds, alternating
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv
M=src/fastforks/shared/libnet/_torch.py
O=results/kopt_2026-12-09/vit
REFS="deit_base_patch16_224.fb_in1k vit_base_patch16_224.augreg2_in21k_ft_in1k dinov2_vitl14_lc falconsai-nsfw-vit swin_base_patch4_window7_224.ms_in22k_ft_in1k davit_tiny.msft_in1k fastvit_t8.apple_dist_in1k repvit_m1_0.dist_450e_in1k efficientvit_b2.r288_in1k coatnet_0_rw_224.sw_in1k shvit_s1.in1k"
ON='if small and graph_replay_allowed() else'; OFF='if False and small and graph_replay_allowed() else'
trap "sed -i 's/$OFF/$ON/' $M" EXIT
for r in 1 2; do
  .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only $REFS --out $O/ab_gs_new_r$r.jsonl
  sed -i "s/$ON/$OFF/" $M
  .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only $REFS --out $O/ab_gs_old_r$r.jsonl
  sed -i "s/$OFF/$ON/" $M
done
