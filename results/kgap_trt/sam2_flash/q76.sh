#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q76; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="timeout 175 /home/florian/projects/shared/bin/gpulock-low"
D=results/kgap_trt/sam2_flash
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
$CH/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -cubin -Xptxas -v -o $TMPDIR/f.cubin src/fastforks/kernels/flash_hacc/flash_hacc.cu > $D/ptxas.log 2>&1
echo "ptxas rc=$?" >> $D/ptxas.log
.venv/bin/python tools/build_kernels.py flash_hacc --cuda-home $CH --jobs 4 > $D/build.log 2>&1
echo "build rc=$?" >> $D/build.log
.venv/bin/python -m pytest tests/test_sam2_fused.py -m "not gpu" -p no:cacheprovider -v < /dev/null > $D/tests_cpu.log 2>&1; echo "rc=$?" >> $D/tests_cpu.log
$L .venv/bin/python -m pytest tests/test_flash_hacc.py -m gpu -p no:cacheprovider -v < /dev/null > $D/test_flash_hacc.log 2>&1; echo "rc=$?" >> $D/test_flash_hacc.log
$L .venv/bin/python $D/ab_proc.py sam2.1-hiera-tiny sam2.1-hiera-small sam2.1-hiera-base-plus sam2.1-hiera-large < /dev/null > $D/ab_proc.log 2>&1; echo "rc=$?" >> $D/ab_proc.log
rm -rf $TMPDIR
