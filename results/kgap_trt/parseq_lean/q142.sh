#!/bin/bash
# parseq lean decoding (eager path): A/B per model (graphenv protocol), goldens.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q142; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/parseq_lean
echo "## q142 lean vs base (eager, graphenv)" >> $W/ab.log
for s in parseq@1:kernels parseq-tiny@1:kernels parseq@1:portable parseq-tiny@1:portable; do
  $L .venv/bin/python $W/ab.py $s < /dev/null 2>&1 | grep -v USDT | tail -5 >> $W/ab.log
done
echo "## q142 goldens" >> $W/golden.log
$L .venv/bin/python -m pytest tests/test_golden.py -k "parseq" -m gpu --slow -p no:cacheprovider -v < /dev/null 2>&1 | grep -v USDT | grep -v "^$" | tail -15 >> $W/golden.log
rm -rf $TMPDIR
