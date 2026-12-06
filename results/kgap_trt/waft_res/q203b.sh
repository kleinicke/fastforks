#!/bin/bash
# LOG 203 step b: WAFT-Stereo whole-call A/B (before = card libs, after = + halo_conv), then GPU goldens with halo_conv.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q203b; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/waft_res
echo "## $(git rev-parse --short=9 HEAD) + uncommitted halo_conv@f1e146548a57 $(date '+%F %T')" >> $W/ab.log
while read ref h w; do
  for e in "" halo_conv; do
    EXTRA=$e $L .venv/bin/python $W/ab.py $h $w $ref < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab.log
  done
done <<LIST
waft-stereo-s 994 1482
waft-stereo-s 1080 1920
waft-stereo-b 994 1482
LIST
for sg in "" halo_conv; do
  PYTHONPATH=$PYTHONPATH:$PWD/results/kgap_trt/flowseek_vit SEGON=$sg $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and waft and kernels" -m gpu --slow -p segon -p no:cacheprovider -v -s < /dev/null 2>&1 | grep "PARITY\|PASS\|FAIL\|Error\|passed\|failed" >> $W/golden.log
done
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q203b
echo done >> $W/ab.log
