"""Generate calibration tables, held-out errors and paired race bootstrap intervals."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import CFG, DATA, MODEL, REPORT


def calibration(test: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for k, col in [(1, "win"), (3, "podium"), (10, "top10")]:
        p = test["p_" + col]
        bins = pd.cut(
            p, [-0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
        )
        tab = (
            test.assign(probability=p, actual=test.finish <= k, bin=bins)
            .groupby(["model", "bin"], observed=True)
            .agg(
                forecast=("probability", "mean"),
                observed=("actual", "mean"),
                n=("event", "size"),
            )
            .reset_index()
        )
        tables.append(tab.assign(target=col))
    return pd.concat(tables)


def main() -> None:
    data = pd.read_parquet(DATA / "predictions.parquet")
    test = data[data.split == "test"]
    selected = json.loads((MODEL / "selection.json").read_text())["selected"]
    s = test[test.model == selected]
    events = pd.read_csv(REPORT / "backtest.csv")
    hold = events[events.split == "test"]
    c = calibration(test)
    c.to_csv(REPORT / "calibration.csv", index=False)
    matrix = hold.pivot(index="event", columns="model", values="mae")
    delta = matrix.sub(matrix[selected], axis=0)
    rng = np.random.default_rng(CFG["seed"])
    dist = delta.to_numpy()[rng.integers(0, len(delta), (10000, len(delta)))].mean(
        axis=1
    )
    ci = pd.DataFrame(
        np.quantile(dist, [0.025, 0.975], axis=0).T,
        index=delta.columns,
        columns=["low", "high"],
    )
    ci.assign(mean=delta.mean()).to_csv(REPORT / "mae_difference.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    a, b, e, f = axes.flat
    for risk, color, label in [
        (0, "#116b7c", "Finished"),
        (1, "#dd4b41", "Non-finish"),
    ]:
        sub = s[s.dnf == risk]
        a.scatter(sub.predicted, sub.finish, color=color, s=18, alpha=0.55, label=label)
    a.plot([1, 22], [1, 22], ls=":", color="grey")
    a.set(
        xlabel="Predicted order", ylabel="Official position", title="Order vs. result"
    )
    a.legend()
    b.hist(s.predicted - s.finish, bins=np.arange(-22.5, 23), color="#116b7c")
    b.set(
        title="Signed position errors",
        xlabel="Predicted minus official",
        ylabel="Drivers",
    )
    e.plot([0, 1], [0, 1], ls=":", color="grey")
    for label in ["win", "podium", "top10"]:
        tab = c[(c.model == selected) & (c.target == label)]
        e.plot(tab.forecast, tab.observed, "o-", label=label)
    e.legend()
    e.set(
        title="Reliability by probability bin",
        xlabel="Mean forecast",
        ylabel="Observed share",
    )
    for model in [selected, "Gradient Boosting", "Ranker"]:
        g = hold[hold.model == model].sort_values("event")
        f.plot(g.event.str[-2:].astype(int), g.mae, "o-", markersize=3, label=model)
    f.set(title="Race-by-race backtest", xlabel="Round", ylabel="MAE")
    f.legend()
    fig.suptitle(
        f"{CFG['holdout']}   /   {selected}   /   held-out results", fontsize=17
    )
    fig.savefig(REPORT / "figures/diagnostics.png", dpi=145)
    plt.close(fig)
    print(ci.round(3))


if __name__ == "__main__":
    main()
