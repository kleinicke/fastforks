#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
R=results/kopt_2026-12-09/prof3
.venv/bin/python tools/speed_check.py run --out $R/rows.jsonl --prefix "$G timeout 400" --modes kernels --only grounding-dino-tiny birefnet sam3 depth-pro realesrgan-x4plus loftr-outdoor sam2.1-hiera-large depth-anything-v2-l gmflow-scale2-regrefine6-things big-lama > $R/run.txt 2>&1
