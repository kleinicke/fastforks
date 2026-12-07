#!/bin/bash
cd /home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean
/home/florian/projects/shared/bin/gpulock-low timeout 175 .venv/bin/python results/kgap_trt/ofm_splitkv/dbg.py
