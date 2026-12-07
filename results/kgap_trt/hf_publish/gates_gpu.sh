#!/bin/bash
# GPU goldens (--record) for the gates enabled after the 2026-12-07 kernel publish; one gpulock-low step per group.
E=/home/florian/projects/experiments/017-fastforks-lib; W=$E/wt-hf-upload; C=/home/florian/.cache/ff_r5_tmp; WP=$(cat $C/wp)
OUT=$W/results/kgap_trt/hf_publish/gates_gpu.log; : > $OUT
step() {  # name, pytest args...
  local U=ff-hfpub-g$1; shift; mkdir -p $C/tmp_$U; systemctl --user reset-failed $U 2>/dev/null
  echo "=== $U $(date -Is): $*" >> $OUT
  cd $W && $E/review/cpuslot --gpu systemd-run --user --unit=$U --collect --wait -q -p MemoryMax=10G \
    -p StandardOutput=append:$OUT -p StandardError=append:$OUT -E HOME=$HOME -E TMPDIR=$C/tmp_$U \
    -E FASTFORKS_WEIGHTS_PATH=$WP -E FASTFORKS_GOLDEN_PATH=$E/golden -E OMP_NUM_THREADS=4 -d \
    /home/florian/projects/shared/bin/gpulock-low timeout 175 $W/.venv/bin/python -m pytest -v -rfE --tb=short -p no:cacheprovider "$@"
  rm -rf -- $C/tmp_$U
}
G=tests/test_golden.py
step 1 $G --record -k "test_gpu and kernels and (psmnet-sceneflow or gwcnet-g-sceneflow or gwcnet-gc-sceneflow or gwcnet-c-sceneflow)"
step 2 $G --record -k "test_gpu and kernels and moge"
step 3 $G --record -k "test_gpu and kernels and (gmflow-scale1 or gmflow-scale2-mixdata or gmflow-scale2-sintel or gmflow-scale2-things)"
step 4 $G --record -k "test_gpu and kernels and gmflow-scale2-regrefine6"
step 5 $G --record -k "test_gpu and kernels and cotracker3"
step 6 tests/test_gmflow_match.py tests/test_pad_conv.py $(cd $W; ls tests/test_cotracker_window*.py tests/test_stereo_regress*.py tests/test_cascade_volume*.py 2>/dev/null)
echo "=== done $(date -Is)" >> $OUT
