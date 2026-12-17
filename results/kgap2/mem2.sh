P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo after; $P results/kgap2/loco_mem.py locotrack-s fused
echo before; cd ../wt-kgap2-base; unset FASTFORKS_KERNEL_PATH; PYTHONPATH=$PWD/src $P loco_mem_diag.py locotrack-s fused
