#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q92; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/moge_padconv
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
CUT=$HOME/.cache/cutlass-4.7.1
.venv/bin/python tools/build_kernels.py pad_conv --cuda-home $CH --cutlass $CUT --jobs 4 > $D/build.log 2>&1; echo "rc=$?" >> $D/build.log
grep -q "rc=0" $D/build.log || exit 1
$CH/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -I$CUT/include -arch=sm_120 -cubin -Xptxas -v -o $TMPDIR/f.cubin src/fastforks/kernels/pad_conv/pad_conv.cu 2>&1 | grep -E "Compiling entry|registers|spill" | grep -B1 -A1 "spill" | grep -v "0 bytes spill" > $D/ptxas_spills.log; echo "rc=$?" >> $D/ptxas_spills.log
$L .venv/bin/python -m pytest tests/test_pad_conv.py -m gpu --slow -p no:cacheprovider -v --durations=5 < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
.venv/bin/python -m pytest tests/test_kernels.py tests/test_moge_pad.py tests/test_policy.py tests/test_contract.py tests/test_docs.py -m "not gpu" -p no:cacheprovider -v < /dev/null 2>&1 | grep -vE " PASSED | SKIPPED " > $D/tests_cpu.log; echo "rc=${PIPESTATUS[0]}" >> $D/tests_cpu.log
: > $D/ab.log
for r in moge-2-vits-normal moge-2-vitb-normal moge-2-vitl-normal moge-3-vitl; do
  $L .venv/bin/python $D/ab.py $r < /dev/null >> $D/ab.log 2>&1; echo "rc=$?" >> $D/ab.log
done
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FF_TEST_DEFAULT_CACHES=1
: > $D/golden.log
for r in moge-2-vits-normal moge-2-vitb-normal moge-2-vitl-normal moge-3-vitl; do
  $L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[$r@1-kernels]" -m gpu --slow --record -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
done
$L .venv/bin/python -m pytest "tests/test_golden.py::test_gpu[moge-2-vits-normal@1-portable]" -m gpu --slow -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
.venv/bin/python -m pytest tests/test_golden.py -k "kernels_validated and (moge or lingbot)" -m "not gpu" -p no:cacheprovider -v < /dev/null >> $D/golden.log 2>&1; echo "rc=$?" >> $D/golden.log
rm -rf $TMPDIR
