#!/bin/bash
# kernels vs portable load / steady memory of the other refs where kernels reserve > 1.4x portable (survey)
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/loadcopy
. ~/.cache/ff_r5_tmp/wp_line.sh
export OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
for a in "classification coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k" "classification efficientformer_l1.snap_dist_in1k" "pose retinaface-mobilenet0.25" "promptable_segmentation insid3-vitl16" "promptable_segmentation mobile-sam"; do
  case "$a" in *coatnet*) s="384 384";; *efficientformer*) s="224 224";; *retinaface*) s="1080 1920";; *) s="1024 1024";; esac
  for m in portable kernels; do /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python $R/probe.py $a $m $s 2>&1 | tail -1 >> $R/probe2.jsonl; done
done
