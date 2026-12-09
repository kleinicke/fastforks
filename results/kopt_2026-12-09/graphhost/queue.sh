#!/bin/bash
R=/home/florian/projects/experiments/017-fastforks-lib/wt-v042k/results/kopt_2026-12-09/graphhost
for C in ${CONFIGS:-pins default noomp omp4 pins_exp default_exp}; do $R/run.sh $C $REFS; done
