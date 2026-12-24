"""Fit scoring models. Calibration parameters always come from an earlier temporal split."""

import warnings

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRanker, XGBRegressor

from src.baselines import BASELINES, Scorer, calibrate
from src.common import CFG

ADVANCED = ["Forest", "Gradient Boosting", "XGBoost", "LightGBM", "Ranker"]
MODELS = BASELINES + ADVANCED


def create(name: str, params: dict | None = None) -> Scorer:
    if name in BASELINES:
        return Scorer(name)
    options = {"random_state": CFG["seed"], "n_estimators": 100, "max_depth": 3}
    if name == "Forest":
        options.update(max_depth=8, min_samples_leaf=9, n_jobs=1, max_features=0.55)
        cls = RandomForestRegressor
    elif name == "Gradient Boosting":
        options.update(learning_rate=0.045, min_samples_leaf=14, loss="huber")
        cls = GradientBoostingRegressor
    else:
        options.update(
            learning_rate=0.05, n_jobs=1, colsample_bytree=0.8, reg_lambda=5.0
        )
        if name == "LightGBM":
            options.update(
                num_leaves=12, verbosity=-1, deterministic=True, force_col_wise=True
            )
            cls = LGBMRegressor
        elif name == "XGBoost":
            options.update(objective="reg:squarederror", tree_method="hist")
            cls = XGBRegressor
        elif name == "Ranker":
            options.update(objective="rank:pairwise", tree_method="hist")
            cls = XGBRanker
        else:
            raise KeyError(name)
    return Scorer(name, cls(**(options | (params or {}))))


def fit_before(
    name: str, d: pd.DataFrame, year: int, params: dict | None = None
) -> Scorer:
    earlier = d[(d.season < year) & d.complete]
    train = earlier[earlier.season < year - 1]
    cal = earlier[earlier.season == year - 1]
    if train.empty or cal.empty:
        raise ValueError(f"Insufficient history for {year}")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        beta = calibrate(create(name, params).fit(train), cal)
    model = create(name, params).fit(earlier)
    model.scale = beta
    return model
