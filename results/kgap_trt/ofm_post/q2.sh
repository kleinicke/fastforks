#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_kgap2ofm2; mkdir -p $TMPDIR
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels PYTHONPATH=$PWD/src
W=results/kgap_trt/ofm_post
/home/florian/projects/shared/bin/gpulock-low timeout 175 /usr/local/cuda/bin/ncu --kernel-name mu_sig_h --launch-skip 1 --launch-count 1 --section SpeedOfLight --section Occupancy --section WarpStateStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis .venv/bin/python $W/ncu0.py > $W/ncu0.log 2>&1
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_kgap2ofm2
