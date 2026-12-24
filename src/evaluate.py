"""Race-first scoring. All summary statistics give every Grand Prix equal weight."""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def event_metrics(g: pd.DataFrame) -> dict:
    y = g.finish.to_numpy()
    r = g.predicted.to_numpy()
    diff = r - y
    if not (
        np.array_equal(np.sort(y), np.arange(1, len(y) + 1))
        and np.array_equal(np.sort(r), np.arange(1, len(y) + 1))
    ):
        raise ValueError("Incomplete or tied order")
    out = {
        "mae": abs(diff).mean(),
        "mse": (diff**2).mean(),
        "expected_mae": abs(g.expected.to_numpy() - y).mean(),
        "spearman": np.corrcoef(y, r)[0, 1],
        "kendall": kendalltau(y, r).statistic,
    }
    for k, label in [(1, "win"), (3, "podium"), (10, "top10")]:
        truth = y <= k
        hit = r <= k
        p = g["p_" + label].to_numpy()
        tp = (truth & hit).sum()
        out[label + "_accuracy"] = float((hit == truth).all())
        for metric in ["precision", "recall", "f1"]:
            out[label + "_" + metric] = tp / k
        out[label + "_brier"] = np.mean((p - truth) ** 2)
        out[label + "_logloss"] = (
            -np.log(np.clip(p[truth], 1e-15, 1)).item()
            if k == 1
            else -np.log(np.clip(np.where(truth, p, 1 - p), 1e-15, 1)).mean()
        )
    out["objective"] = out["mae"] + 0.5 * out["win_logloss"] + 5 * out["podium_brier"]
    return out


def by_event(d: pd.DataFrame) -> pd.DataFrame:
    keys = ["split", "season", "event", "gp", "circuit", "model"]
    return pd.DataFrame(
        [
            dict(zip(keys, key, strict=False)) | event_metrics(g)
            for key, g in d.groupby(keys, sort=False)
        ]
    )


def summary(events: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    group = events.groupby(keys)
    cols = list(events.columns[events.columns.get_loc("mae") :])
    result = group[cols].mean()
    result["rmse"] = np.sqrt(result.pop("mse"))
    result["races"] = group.size()
    return result.reset_index().sort_values(keys[:-1] + ["objective"])
