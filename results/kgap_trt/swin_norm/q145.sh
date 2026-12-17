#!/bin/bash
# swin_v1 window_norm fusion: A/B per ref (graphenv protocol), goldens of the three Swin families.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q145; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/swin_norm
echo "## q145b fused vs base (fixed AB)" >> $W/ab.log
for s in birefnet@1:1024x1024 birefnet-lite@1:1024x1024 ben2@1:1024x1024 inspyrenet-fast@1:1080x1920 inspyrenet@1:1024x1024; do
  $L .venv/bin/python $W/ab.py $s < /dev/null 2>&1 | grep -v USDT | tail -4 >> $W/ab.log
done
exit 0
echo "## q145 goldens" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "birefnet or rmbg or ben2 or inspyrenet" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" | grep "PASS\|FAIL\|Error\|passed\|failed\|undeclared" | tail -30 >> $W/golden.log
rm -rf $TMPDIR
