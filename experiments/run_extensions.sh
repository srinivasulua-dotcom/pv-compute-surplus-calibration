#!/usr/bin/env bash
# Extensions for the revised paper: battery and cost (main grid rerun), a second year (2017),
# and sensitivity of the joint bound to its settings.  TRACE_DIR must hold the *_5min.npz arrays.
set -u
export OMP_NUM_THREADS=1 WORKERS=${WORKERS:-4}
mkdir -p results/v2 results/y2017 results/sens
OUT=results/v2 ALPHAS=0.01,0.02,0.05,0.1,0.2 python experiments/run_netcal_grid.py
OUT=results/y2017 YEAR=2017 python experiments/run_netcal_grid.py
export SITES=51 TRACES=google2019
for e in 10 50 100; do OUT=results/sens EPS=$e SUFFIX=_eps$e python experiments/run_netcal_grid.py; done
for l in 0.05 0.1 0.5; do OUT=results/sens LR=$l SUFFIX=_lr$l python experiments/run_netcal_grid.py; done
for g in 0.001 0.02; do OUT=results/sens GAMMA=$g SUFFIX=_gamma$g python experiments/run_netcal_grid.py; done
OUT=results/sens LOAD=0.05,0.25 SUFFIX=_loadlow python experiments/run_netcal_grid.py
OUT=results/sens LOAD=0.3,0.7 SUFFIX=_loadhigh python experiments/run_netcal_grid.py
echo extensions done
