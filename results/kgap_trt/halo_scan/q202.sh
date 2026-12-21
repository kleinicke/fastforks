#!/bin/bash
# LOG 202 scan: halo_conv (cnn.to_halo3) on every fx-optimized family. Count pass first; refs with rewritten convs get
# before / after. One capped unit (MemoryMax=20G); each GPU step via gpulock-low, < 3 min.
set -u
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q202; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4 FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/halo_scan
echo "## $(git rev-parse --short=9 HEAD) $(date '+%F %T')" >> $W/scan.log
while read ref h w; do
  c=$(HALO=1 COUNT=1 $L .venv/bin/python $W/scan.py $ref $h $w < /dev/null 2>&1 | grep "^{\|Error" | tee -a $W/scan.log)
  if echo "$c" | grep -q '"count": \[[0-9]*[1-9]'; then
    for hv in 0 1; do
      HALO=$hv $L .venv/bin/python $W/scan.py $ref $h $w < /dev/null 2>&1 | grep "^{\|Error" >> $W/scan.log
    done
  fi
done <<LIST
yolox-tiny 800 1344
yolox-s 800 1344
yolox-m 800 1344
yolox-x 800 1344
rtmdet-tiny-coco 800 1344
rtmdet-s-coco 800 1344
rtmdet-m-coco 800 1344
rtmdet-nano-person 800 1344
yunet-n 1080 1920
yunet-s 1080 1920
rtmpose-t 1080 1920
rtmpose-s 1080 1920
rtmpose-m 1080 1920
dwpose-t 1080 1920
rtmw-m 1080 1920
rtmw-x-384 1080 1920
rtmpose-t-face6 1080 1920
retinaface-mobilenet0.25 1080 1920
retinaface-resnet50 1080 1920
nlf-l 1080 1920
edgetam 1024 1024
efficientvit-sam-l0 1024 1024
mobile-sam 1024 1024
starnet_s1.in1k 224 224
LIST
rm -rf /home/florian/.cache/ff_r5_tmp/tmp_q202
echo done >> $W/scan.log
