#!/bin/bash
# profile ViT families portable vs kernels (one gpulock per model)
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
while read ref h w; do
  /home/florian/projects/shared/bin/gpulock timeout 300 .venv/bin/python results/kopt_2026-12-09/vit/prof.py $ref $h $w portable kernels
done <<LIST
${LIST:-wd-vit-tagger-v3 448 448
vit_so400m_patch14_siglip_378.webli_ft_in1k 224 224
lvface-l 480 640

tipsv2-l14 224 224
dinov2_vitl14_lc 224 224}
LIST
