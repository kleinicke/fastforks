#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
R=results/kopt_2026-12-09/vitmem
$G timeout 400 bash -c "for mode in portable kernels; do .venv/bin/python $R/calls2.py depth metric3d-vit-large \$mode 518 770; .venv/bin/python $R/calls2.py depth metric3d-vit-large \$mode 994 1482; done" > $R/m3d_after.txt 2>&1
$G timeout 500 .venv/bin/python -m pytest -v -p no:cacheprovider "tests/test_golden.py::test_gpu[metric3d-vit-large@1-kernels]" "tests/test_golden.py::test_gpu[metric3d-vit-large@1-portable]" > $R/m3d_golden.txt 2>&1
.venv/bin/python tools/speed_check.py run --out $R/m3d_speed.jsonl --prefix "$G timeout 400" --only metric3d-vit-large --modes kernels > $R/m3d_speed.txt 2>&1
