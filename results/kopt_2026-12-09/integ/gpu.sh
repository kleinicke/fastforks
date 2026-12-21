#!/bin/bash
# integration check on dev/v0.4.2 head: goldens (one ref per family selected by the fold agent's CUDA-side files today; all refs of families both agents touched)
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock-low
echo "== head $(git rev-parse --short HEAD) $(date +%T)"
split -l 40 -d results/kopt_2026-12-09/integ/gpu_ids.txt $TMPDIR/integ_chunk_
for f in $TMPDIR/integ_chunk_*; do $G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short $(cat $f); done
rm -f $TMPDIR/integ_chunk_*
echo "== done $(date +%T)"
