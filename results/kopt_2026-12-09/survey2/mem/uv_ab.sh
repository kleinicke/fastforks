#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
R=results/kopt_2026-12-09/survey2/mem
REFS="moge-2-vits-normal moge-2-vitl-normal moge-3-vitl lingbot-depth"
echo "== goldens $(date '+%F %T')"
$G timeout 900 .venv/bin/python -m pytest -v -p no:cacheprovider $(cat $R/uv_kids.txt) 2>&1 | grep -E "PASSED|FAILED|ERROR|passed|failed" 
echo "== after $(date '+%F %T')"
.venv/bin/python tools/speed_check.py run --out $R/uv_after.jsonl --prefix "$G timeout 400" --only $REFS --modes kernels
bash $R/run.sh
git stash
echo "== before $(git rev-parse --short HEAD) $(date '+%F %T')"
.venv/bin/python tools/speed_check.py run --out $R/uv_before.jsonl --prefix "$G timeout 400" --only $REFS --modes kernels
git stash pop
echo "== done $(date '+%F %T')"
