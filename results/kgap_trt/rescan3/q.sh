#!/bin/bash
# LOG 201 rescan: current kernels-mode wall time of the table-h rows that were > 1.15x TRT and > 3 ms behind
# (prof.py, no profile). One capped unit; each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q201; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/rescan3
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/now.log
while read ref h w; do
  $L .venv/bin/python results/kgap_trt/rescan/prof.py $ref kernels $h $w 0 < /dev/null 2>&1 | grep "^{\|Error" >> $W/now.log || echo "{\"ref\": \"$ref\", \"error\": 1}" >> $W/now.log
done <<LIST
rmbg-2.0 1080 1920
birefnet 1080 1920
ben2 1080 1920
inspyrenet 1080 1920
recover-cx 1080 1920
recover-rn 1080 1920
recover-mn 1080 1920
rtmw-x-384 1080 1920
hrnet-w48-384 1080 1920
hrnet-w32-384 1080 1920
lineart 1080 1920
codeformer 512 512
realesr-general-x4v3 512 512
detr-r101-coco 800 1344
waft-stereo-s 994 1482
mvsplat-re10k 336 518
ema-vfi-small 1080 1920
rt-monster-plusplus-mix-all 994 1482
cfnet-sceneflow 994 1482
vitmatte-b 1080 1920
sam3 1024 1024
metric3d-vit-large 994 1482
wd-convnext-tagger-v3 448 448
vitpose-base 1080 1920
yolox-x 800 1344
LIST
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q201
echo done >> $W/now.log
