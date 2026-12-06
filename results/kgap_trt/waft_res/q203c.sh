#!/bin/bash
# LOG 203 step c: GPU goldens of waft (kernels), card libs vs + halo_conv (segon plugin prints error + bound).
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q203c; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/waft_res
echo "## $(git rev-parse --short=9 HEAD) + uncommitted halo_conv@f1e146548a57 $(date '+%F %T')" >> $W/golden.log
for sg in "" halo_conv; do
  echo "SEGON=$sg" >> $W/golden.log
  SEGON=$sg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and waft-stereo and kernels" -m gpu --slow -p segon \
    -p no:cacheprovider -v -s < /dev/null 2>&1 | tail -40 >> $W/golden.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q203c
echo done >> $W/golden.log
