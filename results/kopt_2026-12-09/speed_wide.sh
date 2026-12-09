#!/bin/bash
# After the swin_mlp wide widths + HAT OCAB + fused-bias switch: kernels-mode speed rows; then the fused-bias A/B for vggt / lingbot-map.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. /home/florian/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k
R=results/kopt_2026-12-09
S=".venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix '/home/florian/projects/shared/bin/gpulock timeout 600' --only"
eval $S drct-x4 drct-l-x4 hat-s-x4 hat-x4 swinir-m-x4 swinir-l-x4-real swin2sr-x4 swin2sr-x2 anysplat mvsplat-re10k megaflow --out $R/speed_wide.jsonl
AB="vggt-1b lingbot-map"
eval $S $AB --out $R/ab_fuse2_a1.jsonl
PYTHONPATH=$PWD/$R/fusebias_site eval $S $AB --out $R/ab_fuse2_b.jsonl
eval $S $AB --out $R/ab_fuse2_a2.jsonl
