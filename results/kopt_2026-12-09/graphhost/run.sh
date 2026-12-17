#!/bin/bash
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=/home/florian/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
# usage: run.sh CONFIG REF... : off then on, each its own process under gpulock, env per CONFIG only
G=/home/florian/projects/shared/bin/gpulock; R=$V/results/kopt_2026-12-09/graphhost
C=$1; shift
unset OMP_NUM_THREADS PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF PYTHONPATH TRITON_DEFAULT_FP_FUSION
case $C in
  pins) E=(OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv) ;;
  noomp) E=(PYTHONPATH=$V/results/kgap2/graphenv) ;;
  omp4) E=(OMP_NUM_THREADS=4) ;;
  pins_exp) E=(OMP_NUM_THREADS=4 PYTHONPATH=$V/results/kgap2/graphenv PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True) ;;
  default) E=() ;;
  default_exp) E=(PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True) ;;
  default_async) E=(PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync) ;;
esac
for M in off on; do
  $G env "${E[@]}" .venv/bin/python $R/probe.py $C $M "$@" >> $R/rows.jsonl 2>> $R/err_$C.log
done
