#!/bin/bash
# Re-measure the stalest speed-floor refs (kernels/portable ratio > 0.9 or 2026-11-03 kernels rows) and the VDA clip rows
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V; R=results/kopt_2026-12-09/stale
. ~/.cache/ff_r5_tmp/wp_line.sh
export OUT_DIR=$V/$R FASTFORKS_DATA=/home/florian/projects/data OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv:$V/tools PYTORCH_CUDA_ALLOC_CONF=backend:native FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
G="/home/florian/projects/shared/bin/gpulock timeout 300"
for ref in video-depth-anything-s video-depth-anything-metric-s; do for c in "40 480x640" "32 994x1482"; do for m in kernels portable; do
  $G .venv/bin/python $R/vda_clip.py $ref $m $c
done; done; done
.venv/bin/python tools/speed_check.py run --out $R/rows_raw.jsonl --modes kernels portable --force --prefix "$G" --only \
  wd-vit-tagger-v3 aliked-flexglue vit_so400m_patch14_siglip_378.webli_ft_in1k lvface-t lvface-s lvface-b lvface-l \
  wd-vit-large-tagger-v3 vjepa2-vitg-fpc64-256 xfeat-lighterglue mlsd nmrf-sceneflow monster-plusplus-mix-all \
  great-igev-kitti fast-foundationstereo
echo QUEUE_DONE
