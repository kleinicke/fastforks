#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q56; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
D=results/kgap_trt/triposr_epi
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python -m pytest -p no:cacheprovider -v -rfE -m gpu tests/test_triposr_fused.py tests/test_vit_gemm.py --durations=5 < /dev/null > $D/tests_gpu.log 2>&1; echo "rc=$?" >> $D/tests_gpu.log
.venv/bin/python -m pytest -p no:cacheprovider -v -rfE tests/test_multiview_triposr.py tests/test_triposr_fused.py --durations=5 < /dev/null > $D/tests_cpu.log 2>&1; echo "rc=$?" >> $D/tests_cpu.log
rm -rf $TMPDIR
