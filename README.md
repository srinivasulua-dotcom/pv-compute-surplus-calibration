# Joint calibration of on-site PV surplus for minute-level compute scheduling

Code for Paper 3 of the PhD project (Vijay Kumar Lakshetty, Lingaya's Vidyapeeth).

An edge cluster next to a PV array runs deferrable batch work on PV whenever the
forecast surplus allows. The scheduler commits that work against a lower bound
on the surplus S = PV - interactive load, and the operator sets a tolerated rate
alpha of slots where PV falls short of what was committed. We compare ways of
forming that bound at a 5-min (and 15-min) lead:

| method | bound |
|---|---|
| `median` | median forecast of S (no margin) |
| `pv_only` | conformal lower bound on PV at alpha, load at its median |
| `separate` | PV lower bound at alpha/2 minus load upper bound at alpha/2 |
| `joint` | one conformal bound on S from a normalised joint score (ours) |
| `joint_aci` | joint, with adaptive conformal inference |
| `joint_ctrl` | joint, with quantile tracking on the margin |
| `oracle` | the actual surplus |

## Run on Google Colab

Open `colab/run_paper3.ipynb` in Colab (File > Open notebook > GitHub, paste this repository's URL). Part A rebuilds every table and figure from the stored results; Part B refetches the NREL PVDAQ data and reruns the grid.

## Install

```bash
pip install -r requirements.txt
```

## Data

* PV: NREL PVDAQ systems 51 (~6.7 kW) and 4 (~1 kW), Golden CO, 1-min, 2016,
  from the public OEDI data lake (`experiments/fetch_pvdaq.py`).
* Interactive load and job sizes: the Google 2011, Google 2019 and Alibaba 2018
  cluster traces at 5-min resolution (prepared as in the Paper 2 repository,
  `joint-conformal-vm-packing`). Each simulated day draws one whole trace day and
  resamples the trace's instances, so days differ.

## Reproduce

```bash
python experiments/fetch_pvdaq.py --system 51 --year 2016
python experiments/fetch_pvdaq.py --system 4 --year 2016
python -c "from pvsc import data as D; D.load('data/raw/pvdaq_51_2016.csv.gz',51).to_pickle('data/pv51_2016.pkl')"
python -c "from pvsc import data as D; D.load('data/raw/pvdaq_4_2016.csv.gz',4).to_pickle('data/pv4_2016.pkl')"
OMP_NUM_THREADS=1 python experiments/run_netcal_grid.py          # 2 sites x 3 traces x 5 seeds, 5-min lead
OMP_NUM_THREADS=1 H=3 python experiments/run_netcal_grid.py      # 15-min lead
python experiments/summarise_netcal.py
python experiments/run_shading_ablation.py                       # shading-state ablation
python experiments/figures_netcal.py
```

Split: train January-April, calibrate May, test June-December 2016.

## Shading ablation

`pvsc/shading.py`, `pvsc/events.py` and `pvsc/classify.py` add simulated partial
shading to the measured power through a bypass-diode array model and train a
1-D CNN on simulated I-V sweeps (the Paper 1 shading classes). The ablation
tests whether the array's electrical shading state improves minute-level
forecasts and their calibrated bounds. It barely does on this data; see
`results/shading_ablation.csv`.

## Layout

```
pvsc/        data loading, shading model, classifier, forecasters, calibration, scheduler
experiments/ runners, summaries, figures
results/     CSV outputs (one file per site x trace x seed)
paper/       manuscript source and figures
```
