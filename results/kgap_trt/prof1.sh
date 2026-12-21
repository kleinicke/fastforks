#!/bin/bash
# profile kernels mode of the small-gap models (one gpulock-low each, ~1-2 min)
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_mp FASTFORKS_DATA=/home/florian/projects/data
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
P=../fastforks/.venv/bin/python
export PYTHONPATH=$PWD/src:$PWD
while read task ref size; do
  /home/florian/projects/shared/bin/gpulock-low timeout 600 $P results/kgap2/profile_kernels.py $task $ref $size kernels --top 25 --out results/kgap_trt/prof1.jsonl 2>&1 | tail -45
done <<L
restoration uvdoc 512x512
retrieval lvface-t 480x640
classification docling-figure-classifier-v2.5 224x224
classification coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k 384x384
restoration codeformer 512x512
pose rtmo-m 1080x1920
L
