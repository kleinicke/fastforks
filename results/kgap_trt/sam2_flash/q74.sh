#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q74; mkdir -p $TMPDIR
D=results/kgap_trt/sam2_flash
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
$CH/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -cubin -Xptxas -v -o $TMPDIR/f.cubin src/fastforks/kernels/flash_hacc/flash_hacc.cu > $D/ptxas.log 2>&1
echo "ptxas rc=$?" >> $D/ptxas.log
.venv/bin/python tools/build_kernels.py flash_hacc --cuda-home $CH --jobs 4 > $D/build.log 2>&1
echo "build rc=$?" >> $D/build.log
rm -rf $TMPDIR
