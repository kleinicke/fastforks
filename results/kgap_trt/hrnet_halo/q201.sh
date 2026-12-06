#!/bin/bash
# LOG 201: HRNet 32 / 48-channel 3x3 convs on halo_conv (gated). Whole-call A/B (before = same tree without halo_conv),
# GPU goldens, test_pose_hrnet and the halo_conv fuzz test on GPU.
# Launch in one capped unit (MemoryMax=20G); each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q201; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src:$PWD/results/kgap_trt/flowseek_vit
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/hrnet_halo
echo "## fuzz (GPU) $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
FASTFORKS_FUZZ_SEEDS=6 $L .venv/bin/python -m pytest tests/test_kernel_fuzz.py -k "halo_conv or fvm_conv_fused" -p no:cacheprovider -v --durations=3 \
  < /dev/null 2>&1 | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped\|s call\|assert" >> $W/golden.log
for ref in hrnet-w32 hrnet-w32-384 hrnet-w48 hrnet-w48-384; do
  for e in "" "halo_conv"; do
    EXTRA=$e $L .venv/bin/python $W/ab.py 1080 1920 $ref < /dev/null 2>&1 | grep "^{\|Error" >> $W/ab.log
  done
done
echo "## GPU goldens SEGON=halo_conv $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/golden.log
SEGON=halo_conv $L .venv/bin/python -m pytest tests/test_golden.py -k "test_gpu and hrnet" -m gpu --slow -p segon \
  -p no:cacheprovider -v -s < /dev/null 2>&1 | grep -v USDT | grep "PARITY\|ERRORS\|PASS\|FAIL\|Error\|passed\|failed\|assert" >> $W/golden.log
echo "## test_pose_hrnet (GPU) SEGON=halo_conv" >> $W/golden.log
SEGON=halo_conv $L .venv/bin/python -m pytest tests/test_pose_hrnet.py --slow -p segon -p no:cacheprovider -v < /dev/null 2>&1 \
  | grep "PASS\|FAIL\|Error\|passed\|failed\|skipped" >> $W/golden.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q201
echo done >> $W/golden.log
