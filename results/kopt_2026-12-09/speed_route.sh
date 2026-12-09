#!/bin/bash
# Speed rows after route_convs always fuses the bias (vggt / lingbot-map switched)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. /home/florian/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k
.venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix '/home/florian/projects/shared/bin/gpulock timeout 600' --only vggt-1b vggt-omega-1b-512 lingbot-map --out results/kopt_2026-12-09/speed_route.jsonl
