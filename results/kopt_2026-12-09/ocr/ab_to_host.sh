#!/bin/bash
# OCR read-backs through pinned buffers with one wait per group (`_core.upload.to_host`, new) vs pageable .cpu() each
# (old = the committed ocr/_runner.py), kernels mode, 2 alternating rounds
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data
mkdir -p $TMPDIR
M=src/fastforks/ocr/_runner.py
O=results/kopt_2026-12-09/ocr
cp $M $TMPDIR/_runner_new.py
trap "cp $TMPDIR/_runner_new.py $M" EXIT
REFS="ppocrv5-mobile ppocrv5-server ppocrv6-tiny ppocrv6-small ppocrv6-medium"
for r in 1 2; do
  cp $TMPDIR/_runner_new.py $M
  .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only $REFS --out $O/ab_new_r$r.jsonl
  git show HEAD:$M > $M
  .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only $REFS --out $O/ab_old_r$r.jsonl
done
