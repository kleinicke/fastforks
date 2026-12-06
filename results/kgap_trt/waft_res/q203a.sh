#!/bin/bash
# LOG 203 step a: rebuilt halo_conv (fp32 bias, early prefetch): waft microbench + HRNet regression (bits + time) + fuzz.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q203a; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/waft_res
echo "## $(git rev-parse --short=9 HEAD) + uncommitted halo_conv@f1e146548a57 (res in registers, C=48 only) $(date '+%F %T')" | tee -a $W/mb1.log $W/mb1_hrnet.log
$L .venv/bin/python $W/mb.py < /dev/null >> $W/mb1.log 2>&1
$L .venv/bin/python results/kgap_trt/hrnet_halo/mb.py < /dev/null >> $W/mb1_hrnet.log 2>&1
$L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "halo or conv_fused" -m gpu --slow -p no:cacheprovider -q < /dev/null 2>&1 | tail -3 >> $W/mb1.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q203a
echo done >> $W/mb1.log
