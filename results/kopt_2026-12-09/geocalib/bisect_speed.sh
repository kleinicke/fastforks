#!/bin/bash
# geocalib-pinhole kernels 1080x1920: floor 30.4 ms (27ab08414) vs ~52 ms today; measure at the commits around the conv override change
. ~/.cache/ff_r5_tmp/wp_line.sh
V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k
export FASTFORKS_KERNEL_PATH=$V/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
mkdir -p $TMPDIR
for c in 27ab08414 77a220461 282a839a4; do
  d=$HOME/.cache/ff_r5_tmp/wt_bisect_$c
  cd $d && PYTHONPATH=$d/src $V/.venv/bin/python -c "import fastforks; print('fastforks from', fastforks.__file__)"
  PYTHONPATH=$d/src $V/.venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "/home/florian/projects/shared/bin/gpulock timeout 600" --only geocalib-pinhole --out $V/results/kopt_2026-12-09/geocalib/bisect_$c.jsonl
done
