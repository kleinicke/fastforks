#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q88; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
D=results/kgap_trt/rtm_warp
CH=/home/florian/projects/experiments/001-gsplat-runtime/.venv/lib/python3.12/site-packages/nvidia/cu13
$CH/bin/nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -cubin -Xptxas -v -o $TMPDIR/f.cubin src/fastforks/kernels/monster_gwc/correlation.cu > $D/ptxas.log 2>&1; echo "rc=$?" >> $D/ptxas.log
.venv/bin/python tools/build_kernels.py monster_gwc --cuda-home $CH --jobs 4 > $D/build.log 2>&1; echo "rc=$?" >> $D/build.log
grep -q "rc=0" $D/build.log || exit 1
$L .venv/bin/python -m pytest tests/test_stereo_monster_gwc.py tests/test_rt_monster_relu_fusion.py -m gpu --slow -p no:cacheprovider -v --durations=5 < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
.venv/bin/python -m pytest tests/test_stereo_monster_gwc.py tests/test_kernels.py -m "not gpu" -k "monster or manifest" -p no:cacheprovider -v < /dev/null > $D/tests_cpu.log 2>&1; echo "rc=$?" >> $D/tests_cpu.log
: > $D/ab.log
for s in "994 1482" "1080 1920"; do
  $L .venv/bin/python $D/ab.py rt-monster-plusplus-mix-all $s < /dev/null >> $D/ab.log 2>&1; echo "rc=$?" >> $D/ab.log
done
rm -rf $TMPDIR
