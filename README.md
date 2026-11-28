# Variance Estimation of Survival Predictions from Weighted Bootstrap Aggregation

Code and results for the paper

> **Variance Estimation of Survival Predictions from Weighted Bootstrap Aggregation**
> Rehan Butt and Antje Jahn-Eimermacher (2026).
> *Journal of Statistical Computation and Simulation* (accepted).
> DOI: [10.1080/00949655.2026.2769362](https://doi.org/10.1080/00949655.2026.2769362)

**Authors**

- Rehan Butt, Darmstadt University of Applied Sciences, Darmstadt, Germany
- Prof. Dr. Antje Jahn-Eimermacher (corresponding author, antje.jahn@h-da.de),
  Department of Mathematics and Natural Sciences, Darmstadt University of Applied Sciences,
  64295 Darmstadt, Germany

Inverse-probability-of-censoring (IPC) weighted bagging predicts survival probabilities by
resampling observations with the IPC weights as sampling probabilities. This repository contains
an implementation of IPC-weighted bagging of decision trees and three standard-error estimators
for its predictions:

| Estimator | Paper | Column in results / code |
|---|---|---|
| adjusted infinitesimal jackknife $\hat V^{wB}_{IJ-U}$ (Eq. 11) | proposed | `ijk_u_jahn_var` (`calculate_ijk_jahn_variance`) |
| simplified infinitesimal jackknife $\hat V^{B}_{IJ-U}$ (Eq. 12) | proposed | `ijk_u_wager_var` (`calculate_ijk_wager_variance`) |
| bootstrap $\hat V_{Boot}$ ($B_{out}=200$) | comparison | `boot_var` (`calculate_bootstrap_variance`) |
| $\hat V_{IJ}^{wB}$, $\hat V_{IJ}^{B}$ without bias correction | Fig. 11 | `ijk_jahn_var`, `ijk_wager_var` |

The estimators are implemented in [`simulation_study/utils.py`](simulation_study/utils.py). The
bagged learner is [`simulation_study/class_DecisionTreeBaggingClassifier.py`](simulation_study/class_DecisionTreeBaggingClassifier.py).
It stores the bootstrap count vectors $N^{*b}$ in `nbi`.

## Repository structure

```
simulation_study/          Section 3 and Appendix A.4 (Monte Carlo simulation study)
  run_simulation.py          command-line entry point: simulate or re-create figures
  utils.py                   data generation, IPC weights, estimators, simulation loop
  class_DecisionTreeBaggingClassifier.py
  simulation.ipynb           notebook route used to generate the stored results
  find_data_parameters.ipynb calibration of lambda_0 and rho (Table 2, Appendix A.4.1)
  stripplot_and_CP.ipynb     Fig. 1-3, 11-13, Tables 3 and 6
  corr_plots.ipynb           Fig. 10
  results/                   stored simulation results (setting.json + one CSV per censoring level)
real_data/                 Section 4 (GBSG2 data example)
  gbsg2_utils.py             data loading, IPC weights, preprocessing, settings
  real_data.ipynb            Fig. 4, Table 5
  covariance_analysis.ipynb  Fig. 5, Fig. 6
  results/                   stored real-data results
illustrating_example/      Appendix A.1 (step-function example of Wager et al., 2014)
  weighted_vs_unweighted_trees.ipynb   Fig. 7, Fig. 8
  empirical_std.ipynb                  Fig. 9
  utils.py
```

## Installation

Python 3.12 was used.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The GBSG2 data set is shipped with `scikit-survival` (`sksurv.datasets.load_gbsg2`). You do not
need to download any data.

## Figures and tables

| Paper | Produced by | Input / results folder |
|---|---|---|
| Table 2, Appendix A.4.1 (parameters) | `simulation_study/find_data_parameters.ipynb`; values in `run_simulation.py` | – |
| Fig. 1, Fig. 2, Fig. 3 | `simulation_study/stripplot_and_CP.ipynb` | `results/scenario1_x0`, `results/scenario2_x0` |
| Table 3 (CP and bCP) | `simulation_study/stripplot_and_CP.ipynb` → `coverage_table.txt` | `results/scenario1_x0`, `results/scenario2_x0` |
| Fig. 10 | `simulation_study/corr_plots.ipynb` | `results/scenario1_x0`, `results/scenario2_x0` |
| Fig. 11 | `simulation_study/stripplot_and_CP.ipynb` (`dctb_all_variances_*`) | `results/scenario1_x0`, `results/scenario2_x0` |
| Fig. 12, Fig. 13, Table 6 | `simulation_study/stripplot_and_CP.ipynb` | `results/scenario1_xlow`, `results/scenario1_xhigh` |
| Fig. 14 | `simulation_study/stripplot_and_CP.ipynb` (`dctb_variances_*`) | `results/scenario1_n2000`, `results/scenario1_n5000` |
| Table 4, Table 5 | `real_data/real_data.ipynb` → `results/_<tau>.txt` | GBSG2 |
| Fig. 4 | `real_data/real_data.ipynb` | `real_data/results/var_results_B1_200.csv` |
| Fig. 5, Fig. 6 | `real_data/covariance_analysis.ipynb` | `real_data/results/covariances_patient2_B50000.csv` |
| Fig. 7, Fig. 8 | `illustrating_example/weighted_vs_unweighted_trees.ipynb` | – |
| Fig. 9 | `illustrating_example/empirical_std.ipynb` | – (simulated, not stored) |

Simulation results folders:

| Folder | Setting |
|---|---|
| `scenario1_x0` | Scenario 1 (~20 % events before τ), average patient $x_0=(0,1,80,40)$ |
| `scenario2_x0` | Scenario 2 (~40 % events before τ), $x_0$ |
| `scenario1_xlow` | Scenario 1, $x_{low}=(1,1,89,40)$ |
| `scenario1_xhigh` | Scenario 1, $x_{high}=(0,0,69,40)$ |
| `scenario1_n2000`, `scenario1_n5000` | Scenario 1, $x_0$, training sample size 2,000 and 5,000 (B = 2,000 / 5,000 trees). The bootstrap estimator was not computed (`boot_var = 0`), so only the two jackknife rows of the plots are meaningful. |

Each folder contains `setting.json` with all parameters, including the true survival probabilities.
It also contains `results{1,3,5}__(zero_weights)…csv` for $p_{w_0} \approx 0.1, 0.3, 0.5$, with one
row per Monte Carlo replicate ($n_{sim}=1000$).

## Reproducing the results

### Figures and tables from the stored simulation results (fast)

Run these from `simulation_study/`:

```bash
python run_simulation.py --mode plots-only --results-path results/scenario1_x0
python run_simulation.py --mode plots-only --results-path results/scenario2_x0
python run_simulation.py --mode plots-only --results-path results/scenario1_xlow  --patient-label lowerS
python run_simulation.py --mode plots-only --results-path results/scenario1_xhigh --patient-label higherS
python run_simulation.py --mode plots-only --results-path results/scenario1_n2000
python run_simulation.py --mode plots-only --results-path results/scenario1_n5000
```

Each call executes `corr_plots.ipynb` and `stripplot_and_CP.ipynb` for the given folder. The figures,
`coverage_table.txt` and the executed notebooks are written to `<results folder>/figures/`.
Optional axis limits: `--strip-xlim`, `--var-xlim-1/3/5`, `--corr-xlim-1/3/5`, `--rb-xlim`
(see `python run_simulation.py --help`).

The coverage table reports CP (bCP) for 95 % confidence intervals on the logit scale (Section 3.4).
A Wald version is written to `coverage_table_wald.txt` for comparison.

### Re-running the simulation study (slow)

```bash
cd simulation_study
python run_simulation.py --scenario 1 --n-sim 1000 --seed 42 --n 1429 --b-rf 1000 --b-1 200 --n-jobs -1
python run_simulation.py --scenario 2 --n-sim 1000 --seed 42 --n 1429 --b-rf 1000 --b-1 200 --n-jobs -1
```

* `--n` is the size of the generated data set. 70 % of it is used for training
  (`--n 1429` gives n = 1000); the remaining 30 % are only used for a test MSE.
* Each run fits 3 censoring levels × 1000 replicates. Each replicate needs B = 1000 trees for the
  jackknife estimators plus 200 × 1000 trees for the bootstrap estimator, so expect a long runtime
  on many CPU cores.
* The prediction horizon is fixed at `tau = 37` on the time scale of the simulated data
  (interpreted as months, i.e. approximately three years). Event times, censoring times, the
  Weibull scale $\lambda_0$, the censoring rate $\rho$ and τ are all on this common time scale.
  The figure labels refer to this horizon as three-year survival ($T^* > 3$).
* Tree parameters: `max_depth=4`, `min_samples_split=5`, `max_features="log2"`.
* In the real-data example (GBSG2), τ is given in days (745, 1500, 2135).
* New results are written to `simulation_study/results/(n_train)…/<suffix>/`.

The stored results were generated with `simulation.ipynb`, which implements the same pipeline as a
notebook. Use it for the additional covariate profiles (`X_pred_point`) and sample sizes:
`run_simulation.py` uses $x_0$ only.

`run_simulation.py --study binary` runs an additional experiment with binary covariates. It is
**not** part of the paper.

### Real data example (GBSG2)

Open and run `real_data/real_data.ipynb` (Fig. 4, Table 5). The variance estimates are loaded from
`real_data/results/var_results_B1_200.csv` if that file exists. Delete it to recompute them; the
bootstrap with $B_{out}=200$ takes a while.

`real_data/covariance_analysis.ipynb` produces Fig. 5 and Fig. 6. It fits B = 50,000 trees per τ
(about 4 minutes and roughly 1 GB of memory per fit). Set the environment variable `B_COV=2000` for a
quick test.

### Illustrating example (Appendix A.1)

* `weighted_vs_unweighted_trees.ipynb`: Fig. 7 and Fig. 8 (seconds).
* `empirical_std.ipynb`: Fig. 9 (2 × 2000 simulations × 10,000 trees, expensive). Reduce `n_sim`
  and `B` in the second cell for a test run.

## Citation

```bibtex
@article{butt2026variance,
  title   = {Variance Estimation of Survival Predictions from Weighted Bootstrap Aggregation},
  author  = {Butt, Rehan and Jahn-Eimermacher, Antje},
  journal = {Journal of Statistical Computation and Simulation},
  year    = {2026},
  note    = {Accepted for publication},
  doi     = {10.1080/00949655.2026.2769362}
}
```

## License

MIT, see [LICENSE](LICENSE).
