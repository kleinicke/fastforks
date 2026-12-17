#!/bin/bash
# usage: cpu_tests.sh <pytest args>  -- CPU only (CUDA hidden: gpu-marked tests skip instead of running unlocked)
export CUDA_VISIBLE_DEVICES=
exec /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/.venv/bin/python -m pytest -p no:cacheprovider "$@"
