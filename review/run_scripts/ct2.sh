#!/bin/bash
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_ct2 FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_KERNEL_PATH=$PWD/build/kernels
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
unset PYTORCH_ALLOC_CONF
export OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src:$PWD
../fastforks/.venv/bin/python tools/speed_check.py run --out results/kgap_trt/final/rerun_trt_2026-12-04.jsonl --sides lib --force --modes tensorrt \
 --prefix "/home/florian/projects/shared/bin/gpulock-low timeout 1500" --timeout 1700 --only locotrack-b locotrack-s efficientformerv2_s0.snap_dist_in1k efficientformerv2_s2.snap_dist_in1k efficientformerv2_l.snap_dist_in1k clipseg vitpose-plus-small anyline
