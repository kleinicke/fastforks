#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q91; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/sam2_addln
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
$CH/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -cubin -Xptxas -v -o $TMPDIR/f.cubin src/fastforks/kernels/window_norm/window_norm.cu > $D/ptxas.log 2>&1; echo "rc=$?" >> $D/ptxas.log
.venv/bin/python tools/build_kernels.py window_norm --cuda-home $CH --jobs 4 > $D/build.log 2>&1; echo "rc=$?" >> $D/build.log
grep -q "rc=0" $D/build.log || exit 1
$L .venv/bin/python -m pytest tests/test_window_norm.py tests/test_sam2_fused.py -m gpu --slow -p no:cacheprovider -v --durations=5 < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
.venv/bin/python -m pytest tests/test_kernels.py tests/test_sam2_fused.py tests/test_window_norm.py tests/test_policy.py tests/test_contract.py tests/test_docs.py -m "not gpu" -p no:cacheprovider -v < /dev/null > $D/tests_cpu.log 2>&1; echo "rc=$?" >> $D/tests_cpu.log
: > $D/ab.log
for r in sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large; do
  $L .venv/bin/python $D/ab.py $r < /dev/null >> $D/ab.log 2>&1; echo "rc=$?" >> $D/ab.log
done
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $D/golden.log
for r in sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[$r@1-kernels]" -m gpu --slow --record -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
done
$L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[sam2.1-hiera-tiny@1-portable]" -m gpu --slow -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
.venv/bin/python -m pytest tests/test_golden.py -k "kernels_validated and sam2" -m "not gpu" -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
rm -rf $TMPDIR
