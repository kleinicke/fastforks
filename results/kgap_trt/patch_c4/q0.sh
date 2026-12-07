#!/bin/bash
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_qpc0; mkdir -p $TMPDIR
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
W=results/kgap_trt/patch_c4
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T') $(nvidia-smi --query-gpu=name --format=csv,noheader) torch $(.venv/bin/python -c 'import torch;print(torch.__version__, torch.backends.cudnn.version())')" >> $W/mb0.log
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python $W/mb.py < /dev/null 2>&1 | grep -v -i warn >> $W/mb0.log
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_qpc0
