#!/bin/bash
# verify: shared sam_prompt.scale_prompts / postprocess_masks in SAM, SAM-HQ, MobileSAM, EfficientViT-SAM
. ~/.cache/ff_r5_tmp/wp_line.sh; V=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k; cd $V
export FASTFORKS_KERNEL_PATH=$V/build/kernels FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k FASTFORKS_DATA=/home/florian/projects/data FASTFORKS_WEIGHTS_PATH=$(cat $HOME/.cache/ff_r5_tmp/wp)
G=/home/florian/projects/shared/bin/gpulock
echo "== cpu tests $(date +%T)"
.venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_sam_prompt_scale.py tests/test_mobile_sam.py tests/test_tasks.py tests/test_weights_arg.py -k "sam or prompt" 2>&1 | grep -E "FAIL|ERROR|passed|failed"
echo "== goldens $(date +%T)"
$G timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider --tb=short tests/test_golden.py::test_gpu -k "(kernels or portable) and (sam-vit-b or sam-hq-vit-b or mobile-sam or efficientvit-sam-l0 or efficientvit-sam-xl0)"
echo "== done $(date +%T)"
