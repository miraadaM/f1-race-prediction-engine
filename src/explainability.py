"""Out-of-sample additive attributions on the pre-calibration ranking score."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.common import CFG, DATA, MODEL, REPORT, save
from src.feature_engineering import FEATURES
from src.train import MODELS, fit_before


def explain(name: str, frame: pd.DataFrame, params: dict) -> pd.DataFrame:
    year = CFG["holdout"]
    test = frame[(frame.season == year) & frame.complete]
    train = frame[(frame.season < year) & frame.complete]
    scorer = fit_before(name, frame, year, params)
    if scorer.prep is None:
        base = scorer.score(train).mean()
        key = "qualifying" if name == "Qualifying" else "driver_finish_or_qualifying"
        phi = pd.DataFrame({key: scorer.score(test) - base}, index=test.index)
    else:
        names = scorer.prep.get_feature_names_out().tolist()
        x = scorer.prep.transform(test[FEATURES])
        if name in ["Ridge", "Logistic"]:
            center = scorer.prep.transform(train[FEATURES]).mean(axis=0)
            sign = 1 if name == "Logistic" else -1
            values = sign * (x - center) * scorer.estimator.coef_.ravel()
            base = sign * (
                center @ scorer.estimator.coef_.ravel()
                + float(np.squeeze(scorer.estimator.intercept_))
            )
        else:
            engine = shap.TreeExplainer(scorer.estimator)
            sign = 1 if name == "Ranker" else -1
            values = sign * engine.shap_values(x)
            base = sign * float(np.squeeze(engine.expected_value))
        phi = pd.DataFrame(values, index=test.index, columns=names)
        if name == "Gradient Boosting":
            plt.figure()
            shap.summary_plot(
                values,
                x,
                feature_names=names,
                max_display=12,
                show=False,
                plot_size=(9, 6),
            )
            plt.xlabel("Contribution to score  ·  positive favors a better finish")
            plt.savefig(
                REPORT / "figures/shap_summary.png", dpi=150, bbox_inches="tight"
            )
            plt.close()
    np.testing.assert_allclose(phi.sum(axis=1) + base, scorer.score(test), atol=2e-4)
    phi = phi.loc[:, phi.abs().max() > 0]
    return pd.concat([test[["event", "driver", "name"]], phi], axis=1).assign(
        model=name, base=base
    )


def main() -> None:
    frame = pd.read_parquet(DATA / "features.parquet")
    plan = json.loads((MODEL / "selection.json").read_text())
    tables = []
    for name in MODELS:
        print("Explaining", name, flush=True)
        p = explain(name, frame, plan["parameters"].get(name, {}))
        tables.append(
            p.melt(
                id_vars=["event", "driver", "name", "model", "base"],
                var_name="feature",
                value_name="contribution",
            )
        )
    table = pd.concat(tables, ignore_index=True)
    save(table, DATA / "attributions.parquet")
    importance = (
        table.assign(importance=table.contribution.abs())
        .groupby(["model", "feature"])
        .importance.mean()
        .reset_index()
        .sort_values(["model", "importance"], ascending=[True, False])
    )
    importance.to_csv(REPORT / "importance.csv", index=False)
    one = table[
        (table.model == "Gradient Boosting") & (table.event == table.event.max())
    ]
    driver = one.groupby("name").contribution.sum().idxmax()
    vals = one[one.name == driver].set_index("feature").contribution
    vals = vals.loc[vals.abs().nlargest(10).index][::-1]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    vals.plot.barh(ax=ax, color=np.where(vals > 0, "#116b7c", "#cc433b"))
    ax.set(
        title=f"{driver}  /  {one.event.iloc[0]}  /  Gradient Boosting",
        xlabel="Contribution to negative predicted finishing position",
        ylabel="",
    )
    fig.savefig(REPORT / "figures/driver.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
