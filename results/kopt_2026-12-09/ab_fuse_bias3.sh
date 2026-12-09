#!/bin/bash
# A/B: module_conv (bias after the conv) vs module_conv_fused_bias for the families that use module_conv / route_convs.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. /home/florian/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k/build/kernels TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k
REFS="swinir-m-x4 drct-x4 swin2sr-x4 lw-detr-medium-coco anycalib-pinhole"
S=".venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix '/home/florian/projects/shared/bin/gpulock timeout 600' --only $REFS"
eval $S --out results/kopt_2026-12-09/ab_fuse3_a1.jsonl
PYTHONPATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k/results/kopt_2026-12-09/fusebias_site eval $S --out results/kopt_2026-12-09/ab_fuse3_b.jsonl
eval $S --out results/kopt_2026-12-09/ab_fuse3_a2.jsonl
