"""Common race scoring and Plackett–Luce probability layer."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp, softmax
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common import CFG
from src.feature_engineering import CATEGORIES, FEATURES, NUMERIC

BASELINES = ["Qualifying", "Recent mean", "Ridge", "Logistic"]


def transform() -> ColumnTransformer:
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC),
            (
                "identity",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORIES,
            ),
        ],
        verbose_feature_names_out=False,
    )


@dataclass
class Scorer:
    """Higher scores are better. Only model inputs on the allowlist reach estimators."""

    name: str
    estimator: object = None
    prep: ColumnTransformer | None = None
    scale: float = 1.0

    def fit(self, d: pd.DataFrame) -> "Scorer":
        if self.name in BASELINES[:2]:
            return self
        if self.name == "Ridge":
            self.estimator = Ridge(alpha=100)
        if self.name == "Logistic":
            self.estimator = LogisticRegression(alpha=12.5, max_iter=2000)
        self.prep = transform()
        x = self.prep.fit_transform(d[FEATURES])
        if self.name == "Ranker":
            if d.event.ne(d.event.shift()).sum() != d.event.nunique():
                raise ValueError("Noncontiguous races")
            self.estimator.fit(
                x,
                32 - d.finish.to_numpy(int),
                group=d.groupby("event", sort=False).size().to_numpy(),
            )
        else:
            y = (d.finish <= 3).astype(int) if self.name == "Logistic" else d.finish
            self.estimator.fit(x, y)
        return self

    def score(self, d: pd.DataFrame) -> np.ndarray:
        if self.name == "Qualifying":
            return -d.qualifying.to_numpy(float)
        if self.name == "Recent mean":
            return -d.driver_finish.fillna(d.qualifying).to_numpy(float)
        x = self.prep.transform(d[FEATURES])
        if self.name == "Logistic":
            return self.estimator.decision_function(x)
        score = self.estimator.predict(x)
        return score.astype(float) if self.name == "Ranker" else -score.astype(float)


def normalize(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean()) / max(scores.std(), 1e-8)


def calibrate(model: Scorer, cal: pd.DataFrame) -> float:
    """Fit a single inverse temperature on held-forward winner likelihood."""
    scored = cal.assign(raw=model.score(cal))
    races = [
        (normalize(g.raw.to_numpy()), g.finish.to_numpy().argmin())
        for _, g in scored.groupby("event")
    ]
    if not races:
        raise ValueError("Empty calibration season")

    def loss(beta: float) -> float:
        return np.mean([logsumexp(z * beta) - z[i] * beta for z, i in races])

    return float(minimize_scalar(loss, bounds=(0.05, 6), method="bounded").x)


def distribution(scores: np.ndarray, scale: float, draws: int, seed: int) -> dict:
    """Exact winner and expectation. Simulate joint permutations for top-k marginals."""
    strength = normalize(scores) * scale
    if len(scores) < 10 or not np.isfinite(strength).all():
        raise ValueError("Invalid field")
    expected = 0.5 + expit(strength[None, :] - strength[:, None]).sum(axis=1)
    order = np.argsort(np.argsort(-strength, kind="stable"), kind="stable") + 1
    rng = np.random.default_rng(seed)
    # Stratify on first place. Draw remaining order conditionally, retaining exact
    # winner mass even for long shots. This guarantees nested top-k probabilities.
    winner = softmax(strength)
    counts = 1 + rng.multinomial(max(0, draws - len(scores)), winner)
    first = np.repeat(np.arange(len(scores)), counts)
    weights = np.repeat(winner / counts, counts)
    latent = strength + rng.gumbel(size=(len(first), len(scores)))
    latent[np.arange(len(first)), first] = np.inf
    permutations = np.argsort(-latent, axis=1)

    def marginal(k: int) -> np.ndarray:
        return np.clip(
            np.bincount(
                permutations[:, :k].ravel(),
                weights=np.repeat(weights, k),
                minlength=len(scores),
            ),
            winner,
            1.0,
        )

    return {
        "predicted": order,
        "expected": expected,
        "p_win": softmax(strength),
        "p_podium": marginal(3),
        "p_top10": marginal(10),
    }


def predict(
    model: Scorer, field: pd.DataFrame, draws: int = CFG["draws"]
) -> pd.DataFrame:
    cols = [
        "event",
        "season",
        "gp",
        "circuit",
        "driver",
        "team",
        "name",
        "qualifying",
        "cutoff",
        "race_time",
    ]
    result = field[cols].assign(score=model.score(field), model=model.name)
    rows = []
    for event, g in result.groupby("event", sort=False):
        seed = CFG["seed"] + int(event.replace("-", ""))
        rows.append(
            g.assign(**distribution(g.score.to_numpy(), model.scale, draws, seed))
        )
    return pd.concat(rows)
