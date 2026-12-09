#!/bin/bash
# route_convs always fuses the bias: its test + the goldens of the two families that switched (vggt, lingbot-map)
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v042k
. ~/.cache/ff_r5_tmp/wp_line.sh
export FASTFORKS_GOLDEN_PATH=/home/florian/projects/experiments/017-fastforks-lib/golden FASTFORKS_KERNEL_PATH=$PWD/build/kernels TMPDIR=$HOME/.cache/ff_r5_tmp/tmp_v042k
/home/florian/projects/shared/bin/gpulock timeout 1500 .venv/bin/python -m pytest -v -p no:cacheprovider tests/test_cudnn_hacc.py::test_route_convs_runs_the_plain_convs_as_module_conv tests/test_golden.py::test_gpu -k "route_convs or (kernels and (vggt or lingbot-map))"
