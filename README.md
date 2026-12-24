# F1 Race Prediction Engine

**Can a learned model beat the qualifying order before lights out?** This project tests nine approaches over nine seasons. For every qualifier it produces a unique predicted position, an expected finishing position and probabilities of winning, reaching the podium and finishing in the top ten.

The most useful finding is that the preferred model depends on the question. The calibrated qualifying baseline won the predeclared validation comparison. On the 2026 holdout, LightGBM had the lowest order error, XGBoost Ranker assigned the most probability to the eventual winners on a log-loss basis, and logistic regression achieved the best podium Brier score. The dashboard keeps the validation winner as the default.

![Race forecast with qualifying lap trace and per-driver probabilities](reports/figures/dashboard.jpg)

## Run the dashboard

This repository includes the processed snapshot, backtests and explanations. Viewing them requires no F1 account, model fitting or network access after installation. Use Python 3.12 from the project root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

Open [the local app](http://localhost:8501). On Windows activate with `.venv\Scripts\Activate.ps1`. For training on macOS install OpenMP with `brew install libomp`, or use the Makefile, which can locate the runtime shipped with the pinned scikit-learn macOS wheel. On Debian-based Linux, ensure `libgomp1` is installed.

1. In **Race forecast**, choose the 2026 Abu Dhabi replay. Switch between Qualifying, Gradient Boosting and Ranker. Compare the favorite with the rest of the field and export the forecast as CSV.
2. In **Driver comparison**, select a race and compare two entrants. Only earlier results appear in their form charts.
3. In **Model performance**, compare tuning, validation and test periods. Inspect the actual versus predicted scatter, calibration and event history.
4. In **Explainability**, choose a held-out driver. The tree models show SHAP values for their ranking scores. The simple baselines show their direct effects.

[Technical walkthrough](docs/methodology.md) · [Exploration](reports/exploration.md) · [Operating guide](docs/operations.md) · [Error analysis](reports/findings.md)

## Experimental design

| Stage | Seasons | Use |
|---|---|---|
| Initial history | 2018–21 | Establish form, fit initial models and calibrate on earlier data |
| Tuning | 2022–23 | 44 race groups for two seeded Optuna searches |
| Selection | 2024–25 | 46 race groups for comparing nine candidates |
| Final test | 2026 | 21 complete fields, 462 driver results, no tuning |

Each fold expands the training history by a season. Within each evaluation season, the model weights stay fixed while rolling statistics update after each completed Grand Prix. A driver never appears in training for the same race being scored. The 2026 results are historical replays generated after the season. There is no claim of live performance.

**Selection rule** — minimize mean race MAE + 0.5 × winner log loss + 5 × podium Brier score. These weights are a project design choice. They give finishing order the greatest influence while allowing probability quality to affect the decision. The selected model and tuned hyperparameters are recorded in [selection.json](models/selection.json) before test evaluation.

## Measured benchmarks

Only the selection score is from 2024–25. All other columns use the same held-out 2026 races. MAE and RMSE refer to the unique order. Lower errors, log loss and Brier scores are better. Higher correlation, hit rate and F1 are better.

| Model | Selection score | MAE | RMSE | Spearman | Winner hit | Winner log loss | Podium F1 | Podium Brier | Top-10 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qualifying** | **4.119** | 3.351 | 4.850 | 0.708 | 61.9% | 1.250 | 0.540 | 0.086 | 0.762 |
| Gradient Boosting | 4.145 | 3.229 | 4.666 | 0.730 | 47.6% | 1.329 | 0.619 | 0.078 | 0.790 |
| XGBoost | 4.170 | 3.299 | 4.704 | 0.725 | 33.3% | 1.463 | 0.603 | 0.075 | 0.776 |
| LightGBM | 4.186 | 3.212 | 4.602 | 0.737 | 47.6% | 1.321 | 0.587 | 0.072 | 0.781 |
| Ranker | 4.227 | 3.316 | 4.753 | 0.719 | 61.9% | 1.034 | 0.603 | 0.077 | 0.776 |
| Logistic | 4.241 | 3.255 | 4.802 | 0.714 | 52.4% | 1.142 | 0.603 | 0.069 | 0.795 |
| Forest | 4.245 | 3.333 | 4.725 | 0.723 | 57.1% | 1.053 | 0.619 | 0.077 | 0.771 |
| Ridge | 4.337 | 3.277 | 4.723 | 0.722 | 42.9% | 1.810 | 0.603 | 0.070 | 0.781 |
| Recent mean | 5.439 | 3.965 | 5.394 | 0.639 | 19.0% | 2.168 | 0.381 | 0.102 | 0.752 |

The default identified **13 of 21 winners** and exactly matched the three podium drivers twice. LightGBM's MAE difference versus qualifying was −0.139 positions. The paired race bootstrap interval was [−0.333, +0.061]. This sample cannot establish a reliable advantage. Top-ten probabilities are overconfident, especially for front-row starters who retire.

[Full metrics](reports/benchmark.csv) · [Race backtests](reports/backtest.csv) · [Seasons](reports/seasons.csv) · [Circuits](reports/by_circuit.csv) · [Calibration bins](reports/calibration.csv) · [Bootstrap intervals](reports/mae_difference.csv)

![Benchmark dashboard](reports/figures/performance.jpg)

## Architecture

```mermaid
flowchart LR
  F[FastF1 calendar and Jolpica classifications] --> R[(Raw Parquet)]
  O[OpenF1 session archives] --> R
  R --> P[Qualifying roster and UTC cutoff]
  R --> H[Historical results and race control]
  H --> L[Aggregate by event then lag]
  P --> X[46 allowed features]
  L --> X
  X --> T[Expanding training folds]
  T --> S[Scoring and calibration]
  S --> J[Joint order probabilities]
  J --> B[Held-out evaluation]
  S --> E[Score explanations]
  B --> A[Streamlit and Plotly]
  E --> A
  J --> A
```

### Data and leakage controls

- [FastF1](https://docs.fastf1.dev/) supplies the UTC schedule and the primary classification feed through its [Jolpica interface](https://docs.fastf1.dev/ergast.html). The snapshot covers 196 Grands Prix from 2018 through Abu Dhabi on 6 December 2026, with 3,964 race, 3,956 qualifying and 612 sprint records. See [coverage](reports/coverage.csv).
- [OpenF1](https://openf1.org/docs/) supplies supplemental practice, qualifying and sprint timing from 2023, including 151,884 pre-race lap records before quality filtering. Sector times, speed traps, stints, compounds and weather support pace features. Qualifying position samples draw the circuit traces. Race control informs historical safety-car frequency. Position exchanges support descriptive analysis.
- The cutoff is five minutes before scheduled race start. Qualifying supplies the roster. A subsequent race entry cannot add a driver to an earlier forecast. Six mismatched fields are audited and excluded from grouped model fitting and scoring. The Australia and Spain rounds are the two exclusions in 2026.
- Driver form uses shifted starts. Constructor form first collapses teammates into team-event rows. Championship rank uses prior GP and sprint points plus any completed current sprint. Circuit features use earlier visits. The target grid, race weather, race laps, pit stops, status, points and final classification never enter the feature matrix.
- The archived feeds can contain retrospective corrections. The tests verify the time logic of the pipeline. They cannot recover exactly what a provider had published at a historical instant.

### Reproduce and extend

```bash
python -m pip install -r requirements.txt
make verify                         # Offline tests and lint
make enrich                         # Fetch supplemental timing data before rebuilding
make reproduce                      # Rebuild, fit and test
python -m src.predict 2026-23       # Replay using the frozen model choice
python -m src.predict 2026-23 --model Ranker
```

Run `make verify` locally for lint and tests. The [GitHub Actions template](docs/checks.yml) is included for optional CI. See the [activation instructions](docs/operations.md#artifacts-and-deployment).

The repository excludes downloaded session archives, HTTP caches, serialized estimators and local settings. The dashboard and test suite work offline after installation. For a clean collection use `make collect`, then `make enrich`, then `make reproduce`. The collector checks Bahrain 2024 before processing whole seasons. Use `python -m src.outlines` for optional circuit graphics. See the [operating guide](docs/operations.md) for live scoring, refreshing data, deployment, system libraries and the individual commands.

### Read the experiments

Notebook outputs are cleared for safe sharing. The [saved results](reports/findings.md) include figures and interpretation. Install `requirements-notebooks.txt` in a Python 3.12 notebook environment to rerun them.

- [01 · Exploratory analysis](notebooks/01_exploratory_analysis.ipynb) covers qualifying, consistency, teams, circuits, practice, temperature, position changes, reliability and regulation periods.
- [02 · Feature engineering](notebooks/02_feature_engineering.ipynb) reconstructs a lagged input and removes race labels to test invariance.
- [03 · Model experiments](notebooks/03_model_experiments.ipynb) reconstructs a race distribution and inspects selection, error and SHAP plots.

![Individual and global explanations](reports/figures/explain.jpg)

### Limits and next experiments

The 2026 field expanded to 22 and the technical rules changed. There are few examples of those conditions. Pace data before 2023 are sparse, the last weather observation is often from the day before the race, and historical qualifying can miss late replacements. A separate non-finish classifier produced mixed validation results. The next iteration should archive point-in-time entry lists and grid penalties, test a retirement-aware race simulation and evaluate probability calibration separately at each depth on a new season. Reserve fresh races before changing the selection criterion.

Independent educational research. Formula 1 and team names belong to their respective owners. No affiliation or endorsement. Review the underlying providers' terms before distributing data or deploying a public service.
