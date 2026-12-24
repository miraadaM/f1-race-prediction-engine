"""Expanding-window tuning, model selection, then a sealed test year."""

import json
import logging

import joblib
import optuna
import pandas as pd

from src.baselines import predict
from src.common import CFG, DATA, MODEL, REPORT, save, setup
from src.evaluate import by_event, summary
from src.train import MODELS, fit_before

logger = logging.getLogger(__name__)


def fold(
    d: pd.DataFrame, name: str, year: int, params: dict, split: str, draws: int
) -> pd.DataFrame:
    scorer = fit_before(name, d, year, params)
    target = d[(d.season == year) & d.complete]
    if target.empty:
        raise ValueError("No complete races for " + str(year))
    if split == "test":
        joblib.dump(
            scorer, MODEL / (name.lower().replace(" ", "_") + ".joblib"), compress=3
        )
    return (
        predict(scorer, target, draws)
        .join(target[["finish", "dnf"]])
        .assign(split=split, beta=scorer.scale)
    )


def tune(dev: pd.DataFrame, years: list[int], name: str) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 180, step=30),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.025, 0.12, log=True
            ),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 20.0, log=True),
        }
        preds = pd.concat([fold(dev, name, y, params, "tuning", 3000) for y in years])
        return float(by_event(preds).objective.mean())

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=CFG["seed"], n_startup_trials=4)
    )
    study.optimize(objective, n_trials=CFG["trials"])
    study.trials_dataframe().to_csv(REPORT / f"trials_{name}.csv", index=False)
    return study.best_params


def run() -> None:
    x = pd.read_parquet(DATA / "features.parquet")
    years = CFG["validation"]
    test = CFG["holdout"]
    if len(years) < 3 or years != sorted(set(years)) or max(years) >= test:
        raise ValueError("Invalid validation seasons")
    dev = x[x.season < test]
    params = {
        name: tune(dev[dev.season <= years[1]], years[:2], name)
        for name in ["XGBoost", "Ranker"]
    }
    preds = []
    for name in MODELS:
        logger.info("Evaluating %s", name)
        for year in years:
            preds.append(
                fold(
                    dev,
                    name,
                    year,
                    params.get(name, {}),
                    "tuning" if year in years[:2] else "validation",
                    CFG["draws"],
                )
            )
    val = pd.concat(preds)
    table = summary(by_event(val[val.split == "validation"]), ["model"])
    chosen = table.model.iloc[0]
    plan = {
        "selected": chosen,
        "parameters": params,
        "config": CFG,
        "selection": "MAE + 0.5 winner NLL + 5 podium Brier",
    }
    (MODEL / "selection.json").write_text(json.dumps(plan, indent=2))
    logger.info(
        "Frozen selection: %s\n%s",
        chosen,
        table[["model", "objective", "mae", "win_logloss", "podium_brier"]],
    )
    for name in MODELS:
        preds.append(fold(x, name, test, params.get(name, {}), "test", CFG["draws"]))
    data = pd.concat(preds, ignore_index=True)
    data["generated_at"] = pd.Timestamp.now(tz="UTC")
    save(data, DATA / "predictions.parquet")
    events = by_event(data)
    events.to_csv(REPORT / "backtest.csv", index=False)
    for key, file in [
        (["split", "model"], "benchmark"),
        (["season", "model"], "seasons"),
        (["split", "circuit", "model"], "by_circuit"),
    ]:
        summary(events, key).to_csv(REPORT / f"{file}.csv", index=False)
    final = fit_before(chosen, dev, test, params.get(chosen, {}))
    joblib.dump(final, MODEL / "holdout.joblib", compress=3)
    print(summary(events.query("split=='test'"), ["model"]).to_string(index=False))


if __name__ == "__main__":
    setup()
    run()
