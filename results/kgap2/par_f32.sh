#!/bin/bash
P=/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python
R=$PWD/results/kgap2/raw
echo after; $P results/kgap2/loco_parity.py locotrack-s kernels float32 cmp $R/locotrack-s_p32.pt 2>&1 | tail -n 2
echo before; cp results/kgap2/loco_parity.py ../wt-kgap2-base/loco_parity_diag.py; cd ../wt-kgap2-base; unset FASTFORKS_KERNEL_PATH
PYTHONPATH=$PWD/src $P loco_parity_diag.py locotrack-s kernels float32 cmp $R/locotrack-s_p32.pt 2>&1 | tail -n 2
