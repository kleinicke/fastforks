P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for w in fused torch; do $P results/kgap2/loco_mem.py locotrack-s $w; done
