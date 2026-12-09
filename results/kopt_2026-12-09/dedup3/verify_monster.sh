#!/bin/bash
# verify: MonSter++ kernels forward = MonSter's (shared); old vs new outputs, goldens, speed + memory A/B
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock; D=results/kopt_2026-12-09/dedup3
M=src/fastforks/stereo/models/monster/kernels/inference.py; P=src/fastforks/stereo/models/monster_plusplus/kernels/inference.py
O=$HOME/.cache/ff_r5_tmp/tmp_v042k/monster_old; cp $M $O/m_new.py; cp $P $O/mpp_new.py
old() { cp $O/m.py $M; cp $O/mpp.py $P; }; new() { cp $O/m_new.py $M; cp $O/mpp_new.py $P; }
trap new EXIT
R="monster-sceneflow monster-mix-all monster-plusplus-mix-all"
spd() { .venv/bin/python tools/speed_check.py run --modes kernels --force --no-profile --prefix "$G timeout 900" --only $R --out $D/speed_monster_$1.jsonl; }
echo "== ab $(date +%T)"
old; $G timeout 900 .venv/bin/python $D/ab_monster.py dump old
new; $G timeout 900 .venv/bin/python $D/ab_monster.py dump new
.venv/bin/python $D/ab_monster.py cmp
echo "== goldens $(date +%T)"
$G timeout 1200 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_golden.py::test_gpu -k "(kernels or portable) and monster"
echo "== speed $(date +%T)"
rm -f $D/speed_monster_*.jsonl
new; spd new; old; spd old; new; spd new; old; spd old; new
echo "== done $(date +%T)"
