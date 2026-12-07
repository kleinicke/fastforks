#!/bin/bash
# usage: cpu_tests.sh [--light] <worktree dir> <unit name> [pytest args...]
# CPU-only pytest in a cpuslot (FIFO). Default: full suite (coordinator only, once per release), suite slot, 20 GB cgroup, 8 threads.
# Always -v: every test name + result is logged as it finishes (user 2026-12-02: long runs must give intermediate results, so they can be stopped midway).
# --light: targeted tests (a few files / -k) in the light slot, 6 GB cgroup, 4 threads; workers use only this. OOM there = use heavy.
L=--suite; MEM=20G; THR=8; SLOW=
if [ "$1" = --light ]; then L=--light; MEM=6G; THR=4; SLOW=; shift; fi  # light: pass --slow yourself (slow tests of changed code)
W=$1; U=$2; shift 2
C=/home/florian/.cache/ff_r5_tmp; WP=$(cat $C/wp); mkdir -p $C/tmp_$U
systemctl --user reset-failed $U 2>/dev/null; : > $C/$U.log  # append below: ExecStopPost would truncate it again
cd $W && /home/florian/projects/experiments/017-fastforks-lib/review/cpuslot $L systemd-run --user --unit=$U --collect --wait -q -p MemoryMax=$MEM -p "ExecStopPost=/bin/rm -rf -- $C/tmp_$U" -p StandardOutput=append:$C/$U.log -p StandardError=append:$C/$U.log \
  -E CUDA_VISIBLE_DEVICES= -E TMPDIR=$C/tmp_$U -E FASTFORKS_WEIGHTS_PATH=$WP -E FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden \
  -E FASTFORKS_CACHE=$C/cache ${FASTFORKS_ONNX_TESTS:+-E FASTFORKS_ONNX_TESTS=$FASTFORKS_ONNX_TESTS} -E HOME=$HOME -E PATH=$PATH -E OMP_NUM_THREADS=$THR -E MKL_NUM_THREADS=$THR -d uv run --quiet --group vision ${FASTFORKS_UV_WITH:+--with $FASTFORKS_UV_WITH} ${FASTFORKS_ONNX_TESTS:+--group export} pytest -v -rfE --tb=short -p no:cacheprovider $SLOW "${@:-tests}"
tail -3 $C/$U.log
rm -rf -- "$C/tmp_$U"  # also ExecStopPost: the unit cleans up when this caller was killed
