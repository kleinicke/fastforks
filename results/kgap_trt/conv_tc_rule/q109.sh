#!/bin/bash
# conv_tc routing A/B on the refs with 48-channel (K % 32 == 16) small-C KxK convs, + hrnet-w32 control
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q109; mkdir -p $TMPDIR
export PYTHONPATH=$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/conv_tc_rule
for s in "hrnet-w48:1080x1920 hrnet-w48-384:1080x1920 hrnet-w32:1080x1920" "yolox-tiny:800x1344 rtmdet-tiny-coco:800x1344 rtmpose-t:1080x1920" "rtmo-t:1080x1920 dwpose-t:1080x1920 hrnet-w48-fcn-ade20k:1024x2048"; do
  $L .venv/bin/python $W/ab.py $s < /dev/null 2>&1 | grep -v USDT >> $W/ab.log
done
rm -rf $TMPDIR
