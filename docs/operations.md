# Operating guide

## Choose the right entry point

This checkout includes the classification snapshot, processed tables and reports. Run `make enrich` before rebuilding to download the optional timing archives. Training regenerates the model files. Refreshing sources can change classifications and measured scores. Keep a copy of the original snapshot before refreshing.

| Goal | Entry point |
|---|---|
| Browse the saved experiments | `python -m streamlit run app.py` |
| Smoke-test FastF1 on Bahrain 2024 | `python -m src.data_collection --sample` |
| Refresh FastF1 classifications and calendars | `make collect` |
| Add optional OpenF1 timing archives from 2023 | `make enrich` |
| Rebuild derived tables after refreshing all data sources | `make features` |
| Rerun analysis, tuning, evaluation, explanations and tests | `make reproduce` |
| Test saved outputs with no network calls | `make verify` |
| Replay the last 2026 race with a challenger | `python -m src.predict 2026-23 --model "Gradient Boosting"` |

Run commands in the project root with the Python 3.12 virtual environment activated. On a Mac without a system OpenMP runtime, the Makefile locates scikit-learn's bundled library. For direct Python commands in that installation, use the following in the activated shell.

```bash
export DYLD_FALLBACK_LIBRARY_PATH="$(python -c "import sysconfig; print(sysconfig.get_path('purelib') + '/sklearn/.dylibs')")"
```

The pinned direct dependencies are in [requirements.txt](../requirements.txt). Parallel floating-point libraries and package builds can cause small numerical differences. The reference run used Apple Silicon, Python 3.12, one OpenMP thread and one OpenBLAS thread.

## Collection and storage

[FastF1 calendars](https://docs.fastf1.dev/events.html) supply scheduled UTC starts. [FastF1's Ergast-compatible client](https://docs.fastf1.dev/ergast.html) calls Jolpica for schedules, qualifying, sprint and GP classifications. Season queries are paginated by driver rows, so the collector flattens every page before validating unique keys. FastF1's HTTP cache lives in `data/cache`. The sample has its own filename and is excluded from training. Completed past seasons are skipped. The current season is queried again through the cache. To request a fresh copy for one year, run the following.

```bash
python -m src.data_collection --start 2026 --end 2026 --refresh
python -m src.calendar_data
python -m src.sessions --start 2026 --end 2026
make features
```

The [FastF1 authentication guide](https://docs.fastf1.dev/api_reference/accounts_auth.html) describes the F1 TV subscription required for many detailed timing features. The included workflow uses public FastF1 interfaces and [OpenF1 session archives](https://openf1.org/docs/). It requires no saved account credentials. Pre-2023 practice, speed, weather and safety-car coverage stays missing. The optional collector checkpoints batches by year and endpoint. Use `--refresh` with a bounded year range to retry incomplete old batches. HTTP failures trigger backoff. A missing optional session yields a warning or empty join. Invalid core classifications stop the affected season. On a FastF1 hard rate limit, wait for the provider's limit to reset and resume with the same cache.

The collector saves extra timing data in `data/raw/sessions/`. That directory is ignored by Git to reduce redistribution and repository size. A source checkout without these files can display the saved forecasts and run tests. Recollect the sessions before rebuilding if the enriched benchmark is required. Without optional archives the model can still train using fewer observed inputs and its scores will differ. Check [coverage.csv](../reports/coverage.csv) after each build. Orders are grouped and scored only where the qualifier and result sets agree.

## Individual build steps

These commands are the portable alternative to Make. The first four and the last circuit-outline command access remote services on a clean install. The middle steps run locally.

```bash
python -m src.data_collection --sample
python -m src.data_collection
python -m src.calendar_data
python -m src.sessions
python -m src.preprocessing
python -m src.feature_engineering
python -m src.eda
python -m src.reliability
python -m src.backtest
python -m src.diagnostics
python -m src.explainability
python -m pytest -q
python -m src.outlines
```

The optional outline step stores simplified coordinates from one available qualifying lap per circuit. Future traces never appear on earlier races. A missing circuit outline does not affect predictions.

## Produce a prospective forecast

1. Once the final qualifying results have been published, refresh the active season and timing feeds. Repeat after a later sprint or practice session if relevant. Check that the driver list in the qualifying feed matches the intended field. The program cannot infer a late substitute or withdrawal.
2. Run `make features`. Find the event identifier in `reports/coverage.csv`. A race awaiting results is expected to have an incomplete label field.
3. Before lights out run `python -m src.predict YYYY-RR --live` with the actual year and two-digit round. The CLI rejects a race with observed finishes, a request before scheduled qualifying or a request at or after the scheduled start. It checks latest weather time and uses the earlier of the requested time and scheduled cutoff. It relies on the source having published the completed qualifying classification.
4. Open or refresh the dashboard. It reads `data/processed/live.parquet` while the event is upcoming. A live file holds one forecast at a time. Copy it to an immutable event-specific location if tracking prospective accuracy. Offline replays use `replay.parquet` and never overwrite the live file.

The CLI uses the frozen model family and hyperparameters and fits using complete seasons before the forecast year, consistent with the backtest. Earlier events in the forecast year update features. Use `--model Ranker` or another listed candidate to inspect a challenger. A live forecast may have fewer supported features than a historical replay if timing data are delayed. Live mode has been rehearsed by removing historical race results. It has not been verified on a future weekend.

## Artifacts and deployment

- `data/raw/YYYY.parquet` contains the three classification types. `calendar.parquet` holds UTC starts. `entries.parquet` and `features.parquet` in the processed folder contain both historical labels and pre-race inputs.
- `predictions.parquet` holds out-of-sample rows, split names, inverse temperatures, timestamps and labels for evaluation. `attributions.parquet` stores local additive contributions for test rows. Prediction CSV export drops race labels.
- `models/selection.json` records the choice and tuning settings. Joblib files contain the fitted preprocessing and estimator per test candidate. `holdout.joblib` is the selected scorer. Load only trusted local Joblib artifacts. The Streamlit viewer reads data tables and JSON without unpickling models.
- The local viewer can run with just `python -m pip install -r requirements-dashboard.txt`. For a managed Streamlit service use `app.py` as the entry point, Python 3.12, the saved processed tables, model selection JSON, reports, configuration, CSS and Python source. A separate immutable viewer deployment avoids fitting during page requests. The viewer runs locally by default.
- Streamlit usage telemetry and the filesystem watcher are disabled. Restart after a source change. The app reloads tables when their modification times change on rerun.
- The [GitHub Actions template](checks.yml) defines the same lint and offline tests as `make verify`. Automatic runs are disabled in this checkout. To enable them, a maintainer with workflow access can move the template to `.github/workflows/checks.yml` and commit it. The workflow requests read-only access to repository contents.

## Reproducibility notes

Seed 73 controls model randomness, Optuna and the bootstrap. Race draws derive a seed from the event ID. Two complete runs on the original enriched snapshot produced identical benchmark CSVs and all 20,349 driver-model predictions matched exactly after excluding the wall-clock generation timestamp. Runtime durations, acquisition times and screenshot timestamps can differ. The notebooks are stored with cleared outputs. To work interactively use a notebook-capable editor and the environment created from `requirements-notebooks.txt`.

The evaluation windows in [config.yaml](../config.yaml) describe the published experiment. Set a new untouched test season and move the validation years forward for independent future experiments. Update the dashboard's descriptive period labels, snapshot-specific integration tests, notebooks and README when changing this research design.
