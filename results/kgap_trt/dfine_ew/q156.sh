#!/bin/bash
# TF32 head GEMM probe (flag scoped per head Linear): speed (A B A B processes) and COCO-500 mAP (dfine-s, deim-m) with TF32=1.
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
export TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_q156; mkdir -p $TMPDIR
unset PYTORCH_ALLOC_CONF
export PYTORCH_CUDA_ALLOC_CONF=backend:native OMP_NUM_THREADS=4
export FASTFORKS_DATA=/home/florian/projects/data
export PYTHONPATH=$PWD/results/kgap2/graphenv:$PWD/src
export FASTFORKS_KERNEL_PATH=$PWD/build/kernels:/home/florian/projects/experiments/017-fastforks-lib/wt-vit-family-tune/build/kernels
L="/home/florian/projects/shared/bin/gpulock-low timeout 175"
W=results/kgap_trt/dfine_ew
for t in 0 1 0 1; do
  TF32=$t $L .venv/bin/python $W/tf32.py dfine-s-coco:800x1344 deim-m-coco:800x1344 dfine-x-coco:800x1344 < /dev/null 2>&1 | grep "^TF32" >> $W/tf32.log
done
cat > $TMPDIR/ev.py <<'PY'
import runpy, sys
sys.path.insert(0, "results/kgap_trt/dfine_ew"); import tf32patch; tf32patch.apply()
sys.path.insert(0, "tools"); sys.argv = ["tools/eval_coco.py", *sys.argv[1:]]
runpy.run_path("tools/eval_coco.py", run_name="__main__")
PY
O=$HOME/.cache/ff_r5_tmp/coco_tf32; mkdir -p $O
for i in 1 2 3 4 5 6; do
  $L .venv/bin/python $TMPDIR/ev.py run --task detection --every 10 --budget 140 --models dfine-s-coco,deim-m-coco --tiers kernels --out $O < /dev/null > /dev/null 2>&1
done
echo "## q156 TF32 heads COCO-500" >> $W/coco.log
.venv/bin/python tools/eval_coco.py summarize --out $O 2>&1 | grep "^|" >> $W/coco.log
rm -rf $TMPDIR $O
