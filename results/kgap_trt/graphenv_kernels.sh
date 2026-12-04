#!/bin/bash
# kernels rows of the models with admitted CUDA graphs on the host runtime of the shipped profiles
# (native allocator, OMP 4, 1 torch thread), at the floor inputs. One gpulock-low per worker.
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_mp FASTFORKS_DATA=/home/florian/projects/data
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 PYTHONPATH=$PWD/results/kgap2/graphenv
.venv/bin/python tools/speed_check.py run --out ${OUT:-results/kgap_trt/kernels_graphenv.jsonl} --sides lib --force --modes kernels \
  --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 600" --timeout 700 --only "$@"
