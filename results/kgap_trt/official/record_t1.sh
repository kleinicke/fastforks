#!/bin/bash
# GPU golden re-record, one ref per gpulock-low (< 3 min): record_t1.sh REF ...   (log: official/rec_<ref>.log)
W=/home/florian/projects/experiments/017-fastforks-lib/wt-t1fix
cd $W
T=$HOME/.cache/ff_r5_tmp/tmp_t1rec; mkdir -p $T
export TMPDIR=$T FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden
export FASTFORKS_KERNEL_PATH=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export OMP_NUM_THREADS=4
for r in "$@"; do
  /home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python -m pytest -v -rfEs --tb=short -p no:cacheprovider \
    -m gpu --slow --record "tests/test_golden.py::test_gpu[$r@1-kernels]" < /dev/null > results/kgap_trt/official/rec_$r.log 2>&1
  echo "$r: $(grep -E '^(=+ .*(passed|failed|skipped|error).* in |FAILED)' results/kgap_trt/official/rec_$r.log | tail -2 | tr '\n' ' ')"
done
rm -rf "$T"
